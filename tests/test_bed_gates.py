"""The bed is gated and guarded like the gradientless path (rulings 32-34).

Every start of a bed fit is gated on the integrator's certificate and the winner is
the minimum over ADMISSIBLE starts; a fit with none is refused by name; the joint bed
fit computes and reports its certificate; the rise test, the width refusal and the
geometry run at the optimum; an anchor run that did not fit is refused; the two
removed bed solvers are refused by name; and a specification that names no outlet
closure gets the conservative one. The bed is the INVENTED one of
`test_axial_window.py` (no real rig's numbers).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import test_axial_window as W                                   # noqa: E402
from tcat_fit import axial_fit as af                            # noqa: E402
from tcat_fit import starts as st                               # noqa: E402
from tcat_kinetics import mechanism as mech_mod                 # noqa: E402


@pytest.fixture(scope="module")
def bed():
    mech, reactor = W._mech_and_reactor()
    prepared = af.prepare(mech, reactor, W._synthetic_run(), dt=0.008,
                          start_time=W.START, end_time=W.END)
    return mech, reactor, prepared


def test_a_bed_fit_whose_every_start_is_a_non_solution_is_refused_by_name(bed, monkeypatch):
    mech, reactor, prepared = bed
    monkeypatch.setattr(af, "certificate_at", lambda prepared, k: 1.0)
    with pytest.raises(st.NoAdmissibleStart, match="not solutions of the model"):
        af.fit_run_axial(mech, reactor, prepared, mode="co2", n_multistart=2, max_nfev=1,
                         x0=[W.SEED])


def test_the_bed_winner_is_the_minimum_over_admissible_starts_only(bed, monkeypatch):
    """The seed is refused (its certificate is patched to fail), so the winner is the
    other start even where the seed's cost would have been lower."""
    mech, reactor, prepared = bed
    seed_k = af.per_run_constants(mech, prepared.run, W.SEED)
    real = af.certificate_at

    def gated(prep, k):
        return 1.0 if np.allclose(np.asarray(k), seed_k) else real(prep, k)

    monkeypatch.setattr(af, "certificate_at", gated)
    other = W.SEED + 0.05
    result = af.fit_run_axial(mech, reactor, prepared, mode="co2", n_multistart=2, max_nfev=1,
                              x0=[W.SEED, other])
    assert result.starts["refused"] == 1 and result.starts["tried"] == 2
    assert not np.allclose(result.log10_k, W.SEED)
    assert result.newton_residual_max <= 1e-6


def test_a_bed_fit_runs_the_gradientless_guards_and_records_them(bed):
    mech, reactor, prepared = bed
    result = af.fit_run_axial(mech, reactor, prepared, mode="co2", n_multistart=1, max_nfev=1,
                              x0=[W.SEED])
    assert len(result.beyond_linearization) == mech.n_constants + 1
    assert result.geometry, "the solution geometry was not computed"
    assert len(result.direction_rises) > 0, "the rise test did not run"
    assert result.starts["rule"] == st.RULE
    assert result.solver == "backward-euler-damped"
    assert result.channels == ("CO2",)
    # identifiable only where the rise test did not refuse
    for ok, beyond in zip(result.identifiable, result.beyond_linearization):
        assert not (ok and beyond)


def test_an_unusable_bed_anchor_is_refused_before_it_seeds_the_others(monkeypatch):
    dead = SimpleNamespace(r_squared=-0.2, log10_k=np.zeros(2), label="hot",
                           descent={"flat_at_start": False})
    calls = []

    def fake(mech, reactor, prepared, **kw):
        calls.append(prepared.run.label)
        return dead

    monkeypatch.setattr(af, "fit_run_axial", fake)
    runs = [SimpleNamespace(run=SimpleNamespace(label=f"r{t}", temperature_K=t)) for t in (450.0, 470.0)]
    with pytest.raises(RuntimeError, match="anchor run r470.0 is unusable"):
        af.fit_campaign_axial(SimpleNamespace(spec_id="spec"), {}, runs)
    assert calls == ["r470.0"]


@pytest.mark.parametrize("solver", ["linear-cn-damped", "qss-gas-damped"])
def test_the_removed_bed_solvers_are_refused_by_name(solver):
    mech, reactor = W._mech_and_reactor()
    with pytest.raises(ValueError, match="reserved and no longer implemented"):
        af.prepare(mech, reactor, W._synthetic_run(), dt=0.008, solver=solver)


def test_a_specification_that_names_no_outlet_closure_gets_the_conservative_one():
    mech, reactor = W._mech_and_reactor()
    reactor = {k: v for k, v in reactor.items() if k not in ("outlet", "velocity")}
    prepared = af.prepare(mech, reactor, W._synthetic_run(), dt=0.008)
    assert prepared.grid.outlet == "convective"
    stated = af.prepare(mech, {**reactor, "outlet": "psu"}, W._synthetic_run(), dt=0.008)
    assert stated.grid.outlet == "psu"


def test_the_joint_bed_fit_computes_and_reports_its_certificate_and_guards():
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_fit import joint

    spec = W._EXAMPLES / "model-spec-co-ox-axial-thermo.json"
    mech = mech_mod.from_document(json.loads(spec.read_text("utf-8")))
    reactor = dict(mech_mod.spec_reactor(mech))
    reactor["nodes"] = 6
    run = W._synthetic_run()
    model = build_from_spec(mech, [run])
    prepared = [af.prepare(mech, reactor, run, dt=0.008, start_time=W.START, end_time=W.END)]
    result = af.fit_joint_axial(model, prepared, joint.default_start(model), mode="co2",
                                n_multistart=1, max_nfev=1)
    assert result.newton_residual_max is not None and np.isfinite(result.newton_residual_max)
    assert result.newton_residual_max <= 1e-6
    assert result.starts["tried"] == 1
    assert len(result.direction_rises) > 0 and result.geometry


def test_the_simultaneous_certificate_is_computed_for_every_returned_point(monkeypatch):
    """`solve` returns the violation of the point it returns, whatever the status: it
    used to write a module global on the rejected branch only, so an accepted winner
    reported None or another start's value."""
    pytest.importorskip("discopt")
    import discopt.mkm.transient as transient

    from tcat_fit import simultaneous as sim

    monkeypatch.setattr(transient, "_solve_feasibility",
                        lambda model, **kw: SimpleNamespace(status="optimal", x={"v": 1}))
    monkeypatch.setattr(sim, "max_violation", lambda tr, x: 3e-9)
    status, x, violation = sim.solve(SimpleNamespace(model=None), {})
    assert (status, violation) == ("optimal", 3e-9)
    assert not hasattr(sim, "_LAST_VIOLATION")
