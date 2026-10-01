"""The simultaneous (collocation) transcription of the DIFFERENTIAL reactor.

One transcription (`collocation.CollocationPlan`), one arbiter of what a
solution is (`collocation.ReferenceEvaluator`, JAX, the kinetics library's own
rates), two NLP lowerings (discopt/pounce, Pyomo/Ipopt). The tests hold the
arbiter to discopt's evaluator and to finite differences, hold both lowerings
to the arbiter, hold the fixed-constant solve to the marching integrator and
to discopt's independent Radau, and hold the fit driver to its own rules:
the certificate gates, a held slot never reports itself identifiable, a
hashed knob is read or refused.

Ipopt is a BINARY: tests that solve with it skip when none is named
(`TCAT_IPOPT` or `ipopt` on PATH). Pounce solves are kept to the fixed-
constant feasibility problem, where it converges in a second.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("discopt", reason="the simultaneous transcription needs discopt")

from tcat_kinetics import data as _data                  # noqa: E402
from tcat_kinetics import integrate as it                # noqa: E402
from tcat_kinetics import mechanism as mech_mod          # noqa: E402

from tcat_fit import collocation as C                    # noqa: E402
from tcat_fit import fit as F                            # noqa: E402
from tcat_fit import simultaneous_differential as sd     # noqa: E402

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
IRREV = SPECS / "model-spec-co-ox-irreversible.json"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"

pytestmark = pytest.mark.skipif(not IRREV.exists(), reason="spec examples not generated")

#: The saturated regime of tcat-kinetics' step tests (the worst startup) and a
#: milder one the fits use.
SATURATED = np.array([6.6, 2.3, 4.0, 0.9, 3.9, 5.4, 3.6, 2.4])
TRUE = np.array([4.6, 2.3, 3.0, 0.9, 3.9, 5.4, 2.6, 1.4])
LOG10_SCALE = -3.8
DT = 0.05
N = 201

_ipopt = None


def ipopt_or_skip():
    global _ipopt
    if _ipopt is None:
        pytest.importorskip("pyomo.environ")
        from tcat_fit import simultaneous_pyomo as P

        _ipopt = P.ipopt_executable() or False
    if not _ipopt:
        pytest.skip("no Ipopt binary (set TCAT_IPOPT or put ipopt on PATH)")
    return _ipopt


def _mech(path=IRREV):
    return mech_mod.from_document(json.loads(path.read_text("utf-8")))


def _gas(n=N):
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    return np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])


def _synthetic_run(mech, log10_k=TRUE, log10_scale=LOG10_SCALE, noise=0.02, seed=1):
    y = _gas()
    # Backward Euler, named: every tolerance in this file was measured against data
    # from it (and the transcription's fills march with it). Under SDIRK2 data -- the
    # fitting default since 2026-09-29 -- the held-parameter fit from TRUE + 0.2 ran
    # Ipopt to its iteration cap at violation 0.34: the square wave's fronts again
    # (LESSONS 54), not the transcription.
    _integ, production = it.compile_integrator(mech, it.BACKWARD_EULER_SOLVER)
    prod = np.asarray(production(jnp.asarray(10.0 ** log10_k), jnp.asarray(y), DT,
                                 jnp.zeros(len(mech.adsorbates)), "CO2"))
    obs = 10.0 ** log10_scale * prod
    rng = np.random.default_rng(seed)
    obs = obs + rng.normal(0, noise * obs.max(), len(obs))
    return _data.Run(label="synthetic", temperature_K=460.0, dt=DT, y=y, observed=obs)


def _fills(mech, run, log10_free, **prepare_kwargs):
    prep = sd.prepare(mech, run, **prepare_kwargs)
    m = sd.march(mech, run, log10_free, fine_startup_s=prep.fine_startup_s)
    prep.ref.initial_theta = sd.initial_condition(mech, m)
    return prep, m, sd.layout_fills(prep.ref, m, log10_free, LOG10_SCALE)


def _fixed_k_solve(mech, run, log10_free, backend="ipopt", **prepare_kwargs):
    """The square feasibility solve at pinned constants, from the marching fills."""
    prep, m, x_fill = _fills(mech, run, log10_free, **prepare_kwargs)
    held = {j: float(log10_free[j]) for j in range(mech.n_constants)}
    extra = {"executable": ipopt_or_skip()} if backend == "ipopt" else {}
    b = sd.make_backend(backend, mech, run, prep.plan, prep.ref, bounds=F.constant_bounds(mech),
                        held_at=held, fix_log10_scale=LOG10_SCALE, feasibility=True, **extra)
    status, x, _info = b.solve(x_fill, max_iter=1000)
    return prep, m, x_fill, x, status, b


def _grid_gap(ref, x, m):
    """Per-row |theta_collocation - theta_march| on the grid, all adsorbates."""
    plan = ref.plan
    theta, _aux, _k, _s = ref.unpack(x)
    grid_t = np.asarray(ref.run.grid_t)[1:]
    gaps = []
    for a in range(ref.layout.n_ads):
        vals = np.array([sum(C.lagrange_basis(plan.tp[plan.locate(t)], t, k) * theta[a, plan.locate(t), k]
                             for k in range(plan.ncp + 1)) for t in grid_t])
        gaps.append(np.abs(vals - m.traj[1:, a]))
    return np.max(np.stack(gaps), axis=0)


# ------------------------------------------------------------- the plan


def test_radau_collocation_matches_discopts_collocation_matrix_to_rounding():
    from discopt.dae.polynomials import collocation_matrix

    for ncp in (1, 2, 3, 4, 5):
        a, w, _nodes = C.radau_collocation(ncp)
        a_d, w_d = collocation_matrix(ncp, "radau")
        assert np.allclose(a, a_d, rtol=0, atol=1e-13)
        assert np.allclose(w, w_d, rtol=0, atol=1e-13)


def test_the_element_boundaries_split_the_first_element_geometrically_and_end_at_the_horizon():
    b = sd.element_boundaries_uniform(0.0, 1.0, 0.15)
    assert b[0] == 0.0 and b[-1] == 1.0
    assert np.allclose(b[1:3], [0.15 * 0.02, 0.15 * 0.14])
    assert np.allclose(np.diff(b[3:-1]), 0.15)
    assert (np.diff(b) > 0).all()


def test_prepare_drops_and_counts_the_stamps_inside_the_split_first_element():
    mech = _mech()
    run = _synthetic_run(mech)
    prep = sd.prepare(mech, run)
    assert prep.n_dropped == 1                      # the stamp at t = 0
    assert prep.plan.stamps[0] >= prep.boundaries[2]
    assert len(prep.plan.stamps) + prep.n_dropped == len(run.observed_t)


# ------------------------------------------------------- the arbiter


def test_the_reference_rows_and_objective_equal_discopts_evaluator_at_a_fill():
    """discopt's evaluator on the discopt lowering and the JAX reference on the
    same point must be one number: the lowering says what the integrator says."""
    from discopt._relax.nlp_evaluator import NLPEvaluator
    from discopt.mkm.transient import _build_x0

    mech = _mech()
    run = _synthetic_run(mech)
    prep, _m, x_fill = _fills(mech, run, TRUE)
    b = sd.DiscoptBackend(mech, run, prep.plan, prep.ref, bounds=F.constant_bounds(mech),
                          held_at={}, fix_log10_scale=None)
    ev = NLPEvaluator(b.model)
    x0 = _build_x0(b.model, b._to_fills(x_fill))
    theirs = np.abs(np.asarray(ev.evaluate_constraints(x0))).max()
    assert theirs == pytest.approx(prep.ref.violation(x_fill), rel=1e-12)
    assert float(ev.evaluate_objective(x0)) == pytest.approx(prep.ref.objective(x_fill), rel=1e-12)
    assert b.objective(x_fill) == pytest.approx(prep.ref.objective(x_fill), rel=1e-12)


def test_the_pyomo_lowering_says_the_same_rows_and_objective_as_the_reference_at_a_fill():
    exe = ipopt_or_skip()
    import pyomo.environ as pyo
    from tcat_fit import simultaneous_pyomo as P

    mech = _mech()
    run = _synthetic_run(mech)
    prep, _m, x_fill = _fills(mech, run, TRUE)
    b = sd.IpoptBackend(mech, run, prep.plan, prep.ref, bounds=F.constant_bounds(mech),
                        held_at={}, fix_log10_scale=None, executable=exe)
    P.set_point(b.model, b.layout, x_fill)
    worst = max(abs(pyo.value(c.body) - (pyo.value(c.upper) if c.upper is not None else 0.0))
                for c in b.model.component_data_objects(pyo.Constraint, active=True))
    assert worst == pytest.approx(prep.ref.violation(x_fill), rel=1e-10)
    assert b.objective(x_fill) == pytest.approx(prep.ref.objective(x_fill), rel=1e-10)


def test_the_reference_jacobian_matches_finite_differences_along_random_directions():
    mech = _mech()
    run = _synthetic_run(mech)
    prep, _m, x = _fills(mech, run, TRUE)
    jac = prep.ref.jacobian(x)
    assert jac.shape == (prep.ref.layout.k_offset, prep.ref.layout.size)
    rng = np.random.default_rng(0)
    for _ in range(4):
        v = rng.normal(size=prep.ref.layout.size)
        v /= np.linalg.norm(v)
        h = 1e-6
        fd = (prep.ref.rows(x + h * v) - prep.ref.rows(x - h * v)) / (2 * h)
        ad = jac @ v
        assert np.linalg.norm(fd - ad) <= 1e-6 * np.linalg.norm(ad)


# ------------------------------------------------------ the fixed-k solve


def test_the_fine_startup_fill_sits_within_a_few_units_of_the_manifold():
    """The arbiter of the startup question. From the clean surface, the 50 ms
    march fills the split first element badly and the 0.1 ms march brings the
    violation down by two orders -- at the SATURATED constants, the worst case
    measured (1230 -> 4.1 on 2026-09-29)."""
    mech = _mech()
    run = _synthetic_run(mech, log10_k=SATURATED)
    prep = sd.prepare(mech, run)
    coarse = sd.march(mech, run, SATURATED, fine_startup_s=None)
    fine = sd.march(mech, run, SATURATED, fine_startup_s=prep.fine_startup_s)
    v_coarse = prep.ref.violation(sd.layout_fills(prep.ref, coarse, SATURATED, LOG10_SCALE))
    v_fine = prep.ref.violation(sd.layout_fills(prep.ref, fine, SATURATED, LOG10_SCALE))
    assert v_coarse > 100.0
    assert v_fine < 10.0
    assert v_fine < v_coarse / 50


def test_a_fixed_constant_solve_from_the_clean_surface_matches_the_marching_trajectory():
    """Same equations, two time discretisations: radau collocation on 0.15 s
    elements with the forcing's linear interpolant, backward Euler on 50 ms with
    the right-endpoint value. They agree to rounding where the forcing is flat
    and by backward Euler's first-order error at a switching front (measured
    2026-09-29: median 1e-10, max 0.15 on the square wave)."""
    mech = _mech()
    run = _synthetic_run(mech, log10_k=SATURATED)
    prep, m, _fill, x, status, _b = _fixed_k_solve(mech, run, SATURATED)
    assert status == "optimal"
    assert prep.ref.violation(x) < 1e-6
    gap = _grid_gap(prep.ref, x, m)
    assert np.median(gap) < 1e-6                # the plateaus: one solution
    assert gap.max() < 0.2                       # the fronts: an envelope, not agreement


def test_the_fixed_constant_solve_reaches_the_same_point_under_both_backends():
    mech = _mech()
    run = _synthetic_run(mech)
    prep_i, _m, _f, x_i, s_i, _b = _fixed_k_solve(mech, run, TRUE, backend="ipopt")
    prep_p, _m, _f, x_p, s_p, _b = _fixed_k_solve(mech, run, TRUE, backend="pounce")
    assert s_i == "optimal" and s_p in ("optimal", "feasible")
    assert prep_i.ref.violation(x_i) < 1e-6 and prep_p.ref.violation(x_p) < 1e-6
    theta_i = prep_i.ref.unpack(x_i)[0]
    theta_p = prep_p.ref.unpack(x_p)[0]
    assert np.abs(theta_i - theta_p).max() < 1e-6


def test_the_collocation_solution_matches_discopts_radau_on_a_constant_feed():
    """On a CONSTANT feed the forcing question disappears and the two solve the
    identical problem: our collocation against discopt's adaptive implicit
    Radau, an independent implementation by other people."""
    import discopt.mkm.numeric as num

    mech = _mech()
    n = 81
    y = np.column_stack([np.full(n, 0.02), np.full(n, 0.185), np.full(n, 0.0)])
    run = _data.Run(label="constant", temperature_K=460.0, dt=DT, y=y, observed=np.full(n, 1e-4))
    prep, _m, _fill, x, status, _b = _fixed_k_solve(mech, run, TRUE)
    assert status == "optimal"
    theta, _aux, _k, _s = prep.ref.unpack(x)
    ours = theta[:, -1, -1]                                   # the last node of the last element
    model, _reactor = mech_mod.build(mech, 10.0 ** TRUE, run.temperature_K)
    gas = {s.name: s for s in model.gas_species}
    ads = {a.name: a for a in it._adsorbates(model)}
    conc = {gas[name]: float(y[0, i]) for i, name in enumerate(mech.gas)}
    theirs = num.integrate_coverages(model, conc, run.temperature_K,
                                     np.array([0.0, float(run.grid_t[-1])]),
                                     theta0={ads[a]: 0.0 for a in mech.adsorbates},
                                     rtol=1e-10, atol=1e-13)
    names = [a.name for a in it._adsorbates(model)]
    ref = np.array([float(np.asarray(theirs.y)[names.index(a), -1]) for a in mech.adsorbates])
    assert np.abs(ours - ref).max() < 1e-6


def test_discopt_mkms_own_transient_estimator_agrees_with_the_transcription_at_fixed_constants():
    """The oracle: Kitchin's packaged collocation estimator on the same
    mechanism, a constant feed (so its switch-aligned mesh is our uniform one,
    first element split the same way), one constant boxed to a hair."""
    import discopt.mkm as mk

    mech = _mech()
    n = 81
    y = np.column_stack([np.full(n, 0.02), np.full(n, 0.185), np.full(n, 0.0)])
    run = _data.Run(label="constant", temperature_K=460.0, dt=DT, y=y, observed=np.full(n, 1e-4))
    prep, _m, _fill, x, status, _b = _fixed_k_solve(mech, run, TRUE, element_s=0.5)
    assert status == "optimal"
    model, _reactor = mech_mod.build(mech, 10.0 ** TRUE, run.temperature_K)
    gas = {s.name: s for s in model.gas_species}
    ads = {a.name: a for a in it._adsorbates(model)}
    tf = float(run.grid_t[-1])
    t_meas = np.linspace(0.5, tf, 9)
    fit = [mk.FitParam(model.reactions[3], "kf", lb=10.0 ** TRUE[6] * (1 - 1e-9),
                       ub=10.0 ** TRUE[6] * (1 + 1e-9), init=10.0 ** TRUE[6], name="k4")]
    tr_run = mk.TransientRun(response=ads["CO*"], t=t_meas, y=np.zeros(len(t_meas)), T=run.temperature_K,
                             pressures={gas[name]: float(y[0, i]) for i, name in enumerate(mech.gas)},
                             t_span=(0.0, tf))
    res = mk.fit_kinetics_transient(model, [tr_run], fit, nfe=int(round(tf / 0.5)))
    theirs = res.trajectories["run0"]["CO*"]
    times = res.times["run0"]
    theta, _aux, _k, _s = prep.ref.unpack(x)
    a = list(mech.adsorbates).index("CO*")
    ours = np.array([sum(C.lagrange_basis(prep.plan.tp[prep.plan.locate(t)], t, k)
                         * theta[a, prep.plan.locate(t), k] for k in range(prep.plan.ncp + 1))
                     for t in times])
    assert np.abs(ours - theirs).max() < 1e-6


# ----------------------------------------------------------- the driver


def _collocation_synthetic_run(mech, log10_k=TRUE, log10_scale=LOG10_SCALE, noise=0.02, seed=1):
    """A run whose observation the COLLOCATION model generated. A fit recovers
    its constants only from data its own model can represent: on the abrupt
    square wave the backward-Euler observation differs from the collocation
    prediction by ~18% of the peak at every front (the forcing interpolant),
    and fitting that with this model biased k_2 by 0.5 decades (2026-09-29)."""
    base = _synthetic_run(mech, log10_k=log10_k, log10_scale=log10_scale, noise=0.0)
    prep, _m, _f, x, status, _b = _fixed_k_solve(mech, base, log10_k)
    assert status == "optimal"
    pred = prep.ref.prediction(x) * 10.0 ** (log10_scale - LOG10_SCALE)
    rng = np.random.default_rng(seed)
    obs = pred + rng.normal(0, noise * pred.max(), len(pred))
    return _data.Run(label="synthetic-collocation", temperature_K=460.0, dt=DT, y=base.y,
                     observed=obs, observed_t=prep.plan.stamps)


def test_a_synthetic_fit_recovers_its_constants_within_its_own_intervals():
    exe = ipopt_or_skip()
    mech = _mech()
    run = _collocation_synthetic_run(mech)
    x0 = np.concatenate([TRUE + 0.5, [LOG10_SCALE + 0.3]])
    r = sd.fit_run_simultaneous_differential(mech, run, n_multistart=1, x0=x0, max_nfev=100,
                                             guards=True, ipopt_executable=exe)
    assert r.converged and r.newton_residual_max <= 1e-6
    assert r.jacobian_source == "kkt-ift" and r.derivative_audit["nlp_backend"] == "ipopt"
    assert r.r_squared > 0.97
    assert r.geometry["flat_directions"] and r.geometry["free"]
    assert r.multistart_total == 1 and r.multistart_refused == 0
    # An identifiable constant sits within its own interval of the truth.
    for j, ok in enumerate(r.identifiable):
        if ok:
            assert abs(r.log10_k[j] - TRUE[j]) < 3 * r.log10_k_stderr[j] + 0.05
    assert any(r.identifiable)
    assert len(r.direction_rises) == mech.n_constants + 1


# The fit tests start 0.2 decades off with the scale 0.12 off: one of the starts
# the 2026-09-29 sweep measured convergent (`optimal` in ~1 s). The interior point
# method is START-SENSITIVE on this nonconvex NLP -- the same constants with the
# scale at its true value hit the iteration cap after 190 s -- and the driver's
# multistart plus certificate gate is what absorbs that in a fit; a functional
# test asserts the machinery, not the solver's basin luck.
def test_a_scoring_fit_without_guards_carries_the_certificate_and_no_interval():
    exe = ipopt_or_skip()
    mech = _mech()
    run = _synthetic_run(mech)
    x0 = np.concatenate([TRUE + 0.2, [LOG10_SCALE + 0.12]])
    r = sd.fit_run_simultaneous_differential(mech, run, n_multistart=1, x0=x0, max_nfev=100,
                                             guards=False, ipopt_executable=exe)
    assert r.jacobian_source == "skipped" and not any(r.identifiable)
    assert np.isinf(r.log10_k_stderr).all()
    assert np.isfinite(r.newton_residual_max) and r.newton_residual_max <= 1e-6
    assert r.derivative_audit["march_gap_max"] < 0.5
    assert r.derivative_audit["fill_violation"] > r.newton_residual_max


def test_the_certificate_gates_the_multistart_and_the_refusal_is_counted(monkeypatch):
    """A solve that returns a point off the manifold is refused BY OUR ROWS,
    whatever status the solver claims, and the refusal leaves a trace."""
    exe = ipopt_or_skip()
    mech = _mech()
    run = _synthetic_run(mech)

    def off_manifold(self, x0, *, max_iter):
        x = np.array(x0)
        x[:10] += 0.3                          # ten coverage nodes displaced
        return "optimal", x, {"wall_s": 0.0, "status": "optimal"}

    monkeypatch.setattr(sd.IpoptBackend, "solve", off_manifold)
    with pytest.raises(RuntimeError, match="INADMISSIBLE"):
        sd.fit_run_simultaneous_differential(mech, run, n_multistart=2, max_nfev=10,
                                             ipopt_executable=exe)


def test_a_start_ending_above_its_warm_start_is_refused(monkeypatch):
    exe = ipopt_or_skip()
    mech = _mech()
    run = _synthetic_run(mech)
    x0 = np.concatenate([TRUE, [LOG10_SCALE]])

    def worse_but_feasible(self, x0_, *, max_iter):
        x = np.array(x0_)
        x[self.ref.layout.scale_offset] += 0.5            # the prediction moves, the rows do not
        return "optimal", x, {"wall_s": 0.0, "status": "optimal"}

    monkeypatch.setattr(sd.IpoptBackend, "solve", worse_but_feasible)
    monkeypatch.setattr(C.ReferenceEvaluator, "violation", lambda self, x: 0.0)
    with pytest.raises(RuntimeError, match="ABOVE its own warm start"):
        sd.fit_run_simultaneous_differential(mech, run, n_multistart=1, x0=x0, max_nfev=10,
                                             ipopt_executable=exe)


def test_a_lowering_that_disagrees_with_the_reference_is_an_error_not_a_number(monkeypatch):
    exe = ipopt_or_skip()
    mech = _mech()
    run = _synthetic_run(mech)
    x0 = np.concatenate([TRUE + 0.2, [LOG10_SCALE + 0.12]])
    monkeypatch.setattr(sd.IpoptBackend, "objective", lambda self, x: 1.0)
    with pytest.raises(RuntimeError, match="do not mirror the integrator"):
        sd.fit_run_simultaneous_differential(mech, run, n_multistart=1, x0=x0, max_nfev=100,
                                             guards=False, ipopt_executable=exe)


def test_a_censored_objective_is_refused_by_name():
    mech = _mech()
    with pytest.raises(ValueError, match="one_sided"):
        sd.check_supported(mech, censoring="one_sided")


def test_a_mechanism_with_both_an_equilibrated_and_a_lumped_step_is_refused():
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][0]["constraint"] = {"kind": "equilibrated"}
    doc["mechanism"]["steps"][3] = {"equation": "CO* + O* -> CO2 + 2 *", "reversible": False,
                                    "name": "S4+S5 lumped", "rate_law": {"site_exponent": -1}}
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    doc["free_parameters"] = [p for p in doc["free_parameters"]
                              if p["name"] not in ("k_4", "k5", "k_5")]
    mech = mech_mod.from_document(doc)
    with pytest.raises(ValueError, match="both an equilibrated step and a lumped step"):
        sd.check_supported(mech)


def test_an_unknown_backend_and_a_missing_ipopt_binary_refuse_rather_than_fall_back(monkeypatch):
    mech = _mech()
    run = _synthetic_run(mech)
    with pytest.raises(ValueError, match="nlp_backend"):
        sd.fit_run_simultaneous_differential(mech, run, nlp_backend="cplex")
    from tcat_fit import simultaneous_pyomo as P

    monkeypatch.setattr(P, "ipopt_executable", lambda explicit=None: None)
    with pytest.raises(RuntimeError, match="does not fall back"):
        sd.fit_run_simultaneous_differential(mech, run, n_multistart=1,
                                             x0=np.concatenate([TRUE, [LOG10_SCALE]]))


def test_a_held_scale_and_a_held_constant_are_boxed_not_deleted_and_never_identifiable():
    exe = ipopt_or_skip()
    mech = _mech()
    run = _synthetic_run(mech)
    x0 = np.concatenate([TRUE + 0.2, [LOG10_SCALE + 0.12]])
    r = sd.fit_run_simultaneous_differential(
        mech, run, n_multistart=1, x0=x0, max_nfev=100, guards=True, ipopt_executable=exe,
        fix_log10_scale=LOG10_SCALE, pins={"k_2": float(TRUE[3])})
    assert r.log10_scale == pytest.approx(LOG10_SCALE, abs=2e-6)
    assert r.log10_k[3] == pytest.approx(TRUE[3], abs=2e-6)
    assert not r.scale_was_free and r.pinned == {"k_2": float(TRUE[3]), "log10_scale": LOG10_SCALE}
    assert r.log10_k_stderr[3] == 0.0 and r.log10_scale_stderr == 0.0
    assert not r.identifiable[3]
    assert r.covariance.shape == (mech.n_constants + 1,) * 2
    assert r.covariance[3].sum() == 0.0 and r.covariance[-1].sum() == 0.0


def test_fit_run_dispatches_the_simultaneous_name_and_refuses_its_knobs_under_a_marching_solver(monkeypatch):
    mech = _mech()
    run = _synthetic_run(mech)
    seen = {}

    def fake(mech_, run_, **kwargs):
        seen.update(kwargs)
        return "result"

    monkeypatch.setattr(sd, "fit_run_simultaneous_differential", fake)
    out = F.fit_run(mech, run, solver="collocation-simultaneous", n_multistart=2,
                    simultaneous_options={"element_s": 0.3, "nlp_backend": "pounce"})
    assert out == "result"
    assert seen["element_s"] == 0.3 and seen["nlp_backend"] == "pounce" and seen["n_multistart"] == 2
    with pytest.raises(ValueError, match="fragile 47"):
        F.fit_run(mech, run, simultaneous_options={"element_s": 0.3})


# ------------------------------------------------------------ Stage 2


def _equilibrated_child(pos):
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][pos]["constraint"] = {"kind": "equilibrated"}
    return mech_mod.from_document(doc)


EQ_LOG10 = {"k1": 6.6, "k_1": 2.3, "k2": 4.0, "k_2": 0.9, "k3": 3.9, "k_3": 5.4,
            "k4": 3.6, "k_4": 2.4, "k5": 3.0, "k_5": 1.0}


def test_the_equilibrated_transcription_is_the_large_rate_limit_of_its_parent():
    """S5 equilibrated (K5 two decades): the parent at k_-5 = 10^m, k5 = K 10^m,
    both transcribed HERE at fixed constants, converges to the child as 1/k^2
    (measured 1.5e-5, 1.5e-7, 1.5e-9 at m = 4, 6, 8). Never against discopt,
    which cannot integrate the child (fragile 51)."""
    ipopt_or_skip()
    pos = 4
    child = _equilibrated_child(pos)
    parent = _mech(PARENT)
    K = EQ_LOG10["k5"] - EQ_LOG10["k_5"]
    child_log10 = np.array([EQ_LOG10[n] if n in EQ_LOG10 else K for n in child.constant_names])
    run = _data.Run(label="synthetic", temperature_K=460.0, dt=DT, y=_gas(), observed=np.full(N, 1e-4))
    prep_c, m_c, _f, x_c, status, _b = _fixed_k_solve(child, run, child_log10)
    assert status == "optimal" and prep_c.ref.violation(x_c) < 1e-9
    assert prep_c.ref.layout.n_aux == 1
    theta_c = prep_c.ref.unpack(x_c)[0]
    gaps = []
    for m in (4, 6, 8):
        log10 = dict(EQ_LOG10)
        log10["k_5"], log10["k5"] = float(m), float(m) + K
        plog = np.array([log10[n] for n in parent.constant_names])
        prep_p, _mp, _f, x_p, status_p, _b = _fixed_k_solve(parent, run, plog)
        assert status_p == "optimal"
        # From the second element on: the child starts ON its manifold, the
        # parent on the clean surface, so the initial node differs by design.
        gaps.append(np.abs(theta_c[:, 3:, :] - prep_p.ref.unpack(x_p)[0][:, 3:, :]).max())
    assert gaps[0] < 1e-3 and gaps[1] < gaps[0] / 10 and gaps[2] < gaps[1] / 10


LUMPED_LOG10 = {"k1": 3.4, "k_1": 0.6, "k2": -0.3, "k_2": -3.0, "k3": 0.2, "k_3": 5.0,
                "k4": 4.0, "k_4": 4.5, "k5": 3.0, "k_5": -6.0}


def _lumped_pair():
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][3]["constraint"] = {"kind": "equilibrated"}
    doc["mechanism"]["steps"][4]["reversible"] = False
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] != "k_5"]
    eq_parent = mech_mod.from_document(doc)
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][3] = {"equation": "CO* + O* -> CO2 + 2 *", "reversible": False,
                                    "name": "S4+S5 lumped", "rate_law": {"site_exponent": -1}}
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    doc["free_parameters"] = [p for p in doc["free_parameters"]
                              if p["name"] not in ("k_4", "k5", "k_5")]
    return eq_parent, mech_mod.from_document(doc)


def test_the_lumped_transcription_is_the_fixed_product_limit_of_the_equilibrated_parent():
    """K4 -> 0, k5 -> inf at fixed k5 K4: the equilibrated parent converges to
    the lumped child, both transcribed here (the vacancy as ln theta_v,
    fragile 52). Measured 2.6e-5, 1.9e-7, 1.4e-7 at shifts 0, 2, 4."""
    ipopt_or_skip()
    eq_parent, lumped = _lumped_pair()
    keff = LUMPED_LOG10["k5"] + (LUMPED_LOG10["k4"] - LUMPED_LOG10["k_4"])
    child_log10 = np.array([LUMPED_LOG10[n] if n != "k4" else keff for n in lumped.constant_names])
    run = _data.Run(label="synthetic", temperature_K=460.0, dt=DT, y=_gas(), observed=np.full(N, 1e-4))
    prep_l, m_l, _f, x_l, status, _b = _fixed_k_solve(lumped, run, child_log10)
    assert status == "optimal" and prep_l.ref.violation(x_l) < 1e-9
    assert prep_l.ref.lumped and prep_l.ref.layout.n_aux == 1
    theta_l, aux_l, _k, _s = prep_l.ref.unpack(x_l)
    assert (aux_l <= 0.0).all() and aux_l.min() > it.LOG_VACANCY_FLOOR     # z = ln theta_v, positive vacancy
    common = [eq_parent.adsorbates.index(a) for a in lumped.adsorbates]
    gaps = []
    for shift in (0, 2, 4):
        log10 = dict(LUMPED_LOG10)
        log10["k4"], log10["k5"] = LUMPED_LOG10["k4"] - shift, LUMPED_LOG10["k5"] + shift
        plog = np.array([log10[n] if n != "K4" else log10["k4"] - log10["k_4"]
                         for n in eq_parent.constant_names])
        prep_p, _mp, _f, x_p, status_p, _b = _fixed_k_solve(eq_parent, run, plog)
        assert status_p == "optimal"
        gaps.append(np.abs(theta_l[:, 3:, :] - prep_p.ref.unpack(x_p)[0][common][:, 3:, :]).max())
    assert gaps[0] < 1e-3 and gaps[1] < gaps[0] / 10 and gaps[2] < 1e-5


def test_every_mechanism_starts_on_the_clean_surface_as_the_marching_path_does():
    child = _equilibrated_child(4)
    K = EQ_LOG10["k5"] - EQ_LOG10["k_5"]
    child_log10 = np.array([EQ_LOG10[n] if n in EQ_LOG10 else K for n in child.constant_names])
    run = _data.Run(label="synthetic", temperature_K=460.0, dt=DT, y=_gas(), observed=np.full(N, 1e-4))
    prep = sd.prepare(child, run)
    m = sd.march(child, run, child_log10, fine_startup_s=prep.fine_startup_s)
    theta0 = sd.initial_condition(child, m)
    assert np.array_equal(theta0, np.zeros(4))          # clean, like the marching path (see initial_condition)
    assert np.array_equal(sd.initial_condition(_mech(), m), np.zeros(4))


# ----------------------------------------------------------------- CLI


def test_the_cli_canonicalises_the_default_backend_and_hashes_an_explicit_one():
    from types import SimpleNamespace

    from tcat_fit.cli import _fit_hashed

    args = SimpleNamespace(model="microkinetic", method="laplace", solver=None, rtol=1e-8,
                           dt=0.05, multistart=8, max_nfev=600, censoring="ignore", seed=None)
    assert "nlp_backend" not in _fit_hashed(args, {"nlp_backend": sd.DEFAULT_BACKEND})
    assert _fit_hashed(args, {"nlp_backend": "pounce"})["nlp_backend"] == "pounce"


def test_the_cli_reads_the_transcription_knobs_typed_and_refuses_an_unknown_backend():
    from types import SimpleNamespace

    from tcat_fit.cli import ToolError, _simultaneous_options

    ctx = SimpleNamespace(parameters={"element_s": "0.3", "ncp": "4", "window_s": "60",
                                      "nlp_backend": "pounce"})
    assert _simultaneous_options(ctx) == {"element_s": 0.3, "ncp": 4, "window_s": 60.0,
                                          "nlp_backend": "pounce"}
    assert _simultaneous_options(SimpleNamespace(parameters={})) == {}
    with pytest.raises(ToolError, match="nlp_backend"):
        _simultaneous_options(SimpleNamespace(parameters={"nlp_backend": "cplex"}))


def test_the_joint_path_refuses_a_solver_it_does_not_run():
    from types import SimpleNamespace

    from tcat_fit.cli import ToolError, _fit_joint

    ctx = SimpleNamespace(parameters={"solver": "collocation-simultaneous"}, log=lambda s: None)
    with pytest.raises(ToolError, match="does not run"):
        _fit_joint(ctx, None, None, None, None)
    ctx = SimpleNamespace(parameters={"element_s": 0.3}, log=lambda s: None)
    with pytest.raises(ToolError, match="collocation-simultaneous"):
        _fit_joint(ctx, None, None, None, None)
