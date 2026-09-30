"""The 2026-09-29 hardening of the fitters: what the reduction notebook's second
execution needed. A joint fit carries the integrator's certificate and can be
scored without its guards; every fit records the optimiser's first-order
optimality and reads the EXACT Hessian against the Gauss-Newton one the
covariance stands on; the winner restart repeats until a round stops paying.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tcat_kinetics import data as _data                  # noqa: E402
from tcat_kinetics import integrate as it                # noqa: E402
from tcat_kinetics import mechanism as mech_mod          # noqa: E402

from tcat_fit import derivcheck                          # noqa: E402
from tcat_fit import fit as F                            # noqa: E402
from tcat_fit import joint                               # noqa: E402

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
IRREV = SPECS / "model-spec-co-ox-irreversible.json"
THERMO = SPECS / "model-spec-co-ox-thermo.json"

pytestmark = pytest.mark.skipif(not IRREV.exists(), reason="spec examples not generated")

TRUE = np.array([4.6, 2.3, 3.0, 0.9, 3.9, 5.4, 2.6, 1.4])
LOG10_SCALE = -3.8
DT = 0.05
N = 201


def _gas(n=N):
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    return np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])


def _smooth_gas(n=N):
    """Switches with a finite rise, as every measured feed has: the joint fixture's
    trajectories must be solutions (the joint fitter refuses non-solutions since
    2026-09-30), and on the instantaneous square wave the backward-Euler step at the
    fronts certifies at 1.5e-6 from the joint default start."""
    co = 0.01 + 0.004 * np.tanh(4.0 * np.sin(np.arange(n) * 0.05))
    return np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])


def _run(mech, temperature_K=460.0, seed=1, log10_k=TRUE, label="synthetic", gas=None):
    y = _gas() if gas is None else gas
    _integ, production = it.compile_integrator(mech)
    prod = np.asarray(production(jnp.asarray(10.0 ** log10_k), jnp.asarray(y), DT,
                                 jnp.zeros(len(mech.adsorbates)), "CO2"))
    obs = 10.0 ** LOG10_SCALE * prod
    rng = np.random.default_rng(seed)
    obs = obs + rng.normal(0, 0.02 * obs.max(), len(obs))
    return _data.Run(label=label, temperature_K=temperature_K, dt=DT, y=y, observed=obs)


def _joint_model():
    if not THERMO.exists():
        pytest.skip("thermo example not generated")
    from tcat_kinetics.thermo_model import build_from_spec

    mech = mech_mod.from_document(json.loads(THERMO.read_text("utf-8")))
    runs = [_run(mech_mod.from_document(json.loads(IRREV.read_text("utf-8"))), T, seed=s, label=f"T{T:.0f}",
                 gas=_smooth_gas())
            for T, s in ((459.15, 1), (464.15, 2), (473.15, 3))]
    model = build_from_spec(mech, runs)
    # The data come from the model that is fitted (fragile 53), at its own default
    # start: every point an optimiser visits near it is then a solution, so these
    # tests read what a joint fit RECORDS rather than where a cold start wanders
    # (from the per-T mechanism's data the first steps reached a 1.3e-6
    # certificate, which the fitter refuses since 2026-09-30).
    x0 = joint.default_start(model)
    integrate, production = model.integrator()
    clean = it.clean_surface(model.mech)
    for i, run in enumerate(model.runs):
        k = 10.0 ** model.log10_constants(jnp.asarray(x0), run.temperature_K, model.gas_terms[i])
        prod = np.asarray(production(k, jnp.asarray(run.y), run.dt, clean, "CO2"))
        obs = 10.0 ** x0[-1] * prod
        run.observed = obs + np.random.default_rng(i).normal(0, 0.02 * obs.max(), len(obs))
    return model


# ------------------------------------------------------------- the joint fit


def test_a_scoring_joint_fit_without_guards_carries_the_certificate_and_no_interval():
    model = _joint_model()
    x0 = joint.default_start(model)
    r = joint.fit_joint(model, x0, n_multistart=1, max_nfev=4, guards=False)
    assert r.jacobian_source == "skipped" and r.derivative_audit == {"verdict": "skipped"}
    assert np.isnan(r.covariance).all()
    assert r.newton_residual_max is not None and np.isfinite(r.newton_residual_max)
    assert r.optimality is not None and np.isfinite(r.optimality)
    assert r.n_restarts == 0                                  # no polish on a scoring fit
    assert r.geometry["flat_directions"] == [] and "skipped" in r.geometry["note"]
    assert len(r.theta) == model.n_params and np.isfinite(r.rss)


def test_a_guarded_joint_fit_records_its_certificate_restarts_and_curvature():
    model = _joint_model()
    x0 = joint.default_start(model)
    r = joint.fit_joint(model, x0, n_multistart=1, max_nfev=6, guards=True)
    assert r.newton_residual_max is not None and np.isfinite(r.newton_residual_max)
    assert 0 <= r.n_restarts <= joint.RESTART_ROUNDS
    assert r.optimality is not None
    curvature = r.derivative_audit["curvature"]
    assert set(curvature) >= {"kept", "ratios", "min_eigenvalue", "flagged", "negative", "note"}
    assert r.jacobian_source != "unaudited"


def test_the_restart_loop_stops_when_a_round_stops_paying(monkeypatch):
    """Three rounds at most; a round that gains less than the tolerance, or
    declines, ends the loop -- and the count is what the report carries."""
    model = _joint_model()
    x0 = joint.default_start(model)
    calls = {"n": 0}
    real = F.restart_at_winner

    class Sol:
        def __init__(self, base, cost):
            self.x, self.jac, self.fun, self.cost = base.x, base.jac, base.fun, cost
            self.success, self.message, self.optimality = True, "stub", 0.0

    last = {"cost": None}

    def stub(residual, x, jac, bounds, max_nfev, log=None):
        calls["n"] += 1
        polish = real(residual, x, jac, bounds, 2, log=log)
        if polish is None:
            return None
        # first round: a large gain on the real cost; second: a gain below
        # the tolerance ON THE COST THE FIRST ROUND RETURNED -> the loop stops.
        base = polish.cost if last["cost"] is None else last["cost"]
        factor = 0.5 if calls["n"] == 1 else 1.0 - 0.1 * joint.RESTART_STOP_RTOL
        last["cost"] = base * factor
        return Sol(polish, last["cost"])

    monkeypatch.setattr(F, "restart_at_winner", stub)
    r = joint.fit_joint(model, x0, n_multistart=1, max_nfev=4, guards=True)
    assert calls["n"] == 2 and r.n_restarts == 2


# ------------------------------------------------------- the per-run fit


def test_fit_run_reports_the_optimality_and_a_curvature_certificate():
    mech = mech_mod.from_document(json.loads(IRREV.read_text("utf-8")))
    run = _run(mech)
    r = F.fit_run(mech, run, n_multistart=1, max_nfev=20,
                  x0=np.concatenate([TRUE + 0.1, [LOG10_SCALE]]))
    assert r.optimality is not None and np.isfinite(r.optimality)
    assert r.as_dict()["optimality"] == pytest.approx(r.optimality)
    curvature = r.derivative_audit["curvature"]
    assert curvature["kept"] and isinstance(curvature["ratios"], list)
    assert all("ratio_exact_over_gauss_newton" in row for row in curvature["ratios"])
    assert np.isfinite(curvature["min_eigenvalue"])
    unguarded = F.fit_run(mech, run, n_multistart=1, max_nfev=3, guards=False,
                          x0=np.concatenate([TRUE, [LOG10_SCALE]]))
    assert unguarded.optimality is not None and "curvature" not in (unguarded.derivative_audit or {})


# -------------------------------------------------- the curvature certificate


def test_the_curvature_certificate_reads_a_linear_model_as_one_and_a_saddle_as_negative():
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(40, 4))
    gn = jac.T @ jac
    names = ["a", "b", "c", "d"]
    linear = derivcheck.curvature_certificate(gn, jac, 1.0, names)
    assert all(abs(row["ratio_exact_over_gauss_newton"] - 1.0) < 1e-12 for row in linear["ratios"])
    assert linear["flagged"] == [] and linear["negative"] == [] and linear["min_eigenvalue"] > 0
    # subtract three times the curvature along the leading right-singular vector
    _u, _s, vt = np.linalg.svd(jac, full_matrices=False)
    v = vt[0]
    saddle = gn - 3.0 * float(v @ gn @ v) * np.outer(v, v)
    report = derivcheck.curvature_certificate(saddle, jac, 1.0, names)
    assert report["ratios"][0]["ratio_exact_over_gauss_newton"] == pytest.approx(-2.0)
    assert 0 in report["flagged"] and 0 in report["negative"] and report["min_eigenvalue"] < 0
    assert report["parameters_on_flagged_directions"]


def test_the_curvature_certificate_excludes_held_and_unusable_columns_like_the_covariance():
    rng = np.random.default_rng(1)
    jac = rng.normal(size=(30, 3))
    gn = jac.T @ jac
    report = derivcheck.curvature_certificate(gn, jac, 1.0, ["x", "y", "z"], at_bounds=[2],
                                              unusable_extra=[0])
    assert report["kept"] == ["y"] and len(report["ratios"]) == 1
