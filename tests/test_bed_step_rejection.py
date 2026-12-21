"""The bed fitters reject every trial step whose trajectory is not a solution.

On 2026-12-19 the Pd seven-temperature joint bed fit walked from a start whose
every run certified at 1e-8 into a region where the hottest runs' surface solves
had not converged, because those trajectories fit better than any solution there;
only the endpoint was gated, so every start was refused after hours. The
gradientless joint fitter rejects such steps during the search
(`joint._joint_problem`); these tests hold the bed fitters to the same rule, and
check the rule GATES (a guard is tested on whether it acts, never on whether its
number is present). The bed is the INVENTED one of `test_axial_window.py`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                         # noqa: E402

import test_axial_window as W                                   # noqa: E402
from tcat_fit import axial_fit as af                            # noqa: E402
from tcat_kinetics import mechanism as mech_mod                 # noqa: E402


@pytest.fixture(scope="module")
def bed():
    mech, reactor = W._mech_and_reactor()
    prepared = af.prepare(mech, reactor, W._synthetic_run(), dt=0.008,
                          start_time=W.START, end_time=W.END)
    return mech, reactor, prepared


def test_the_search_traces_are_bit_identical_to_the_fit_traces(bed):
    """One integration serves the residual and the certificate; if its traces
    differed from `outlet.all` by one ULP, every fit would move."""
    mech, _reactor, prepared = bed
    k = jnp.asarray(af.per_run_constants(mech, prepared.run, W.SEED))
    names = ("CO", "CO2")
    plain = af._outlet_traces(prepared, k, names)
    both, worst = af._traces_and_certificate(prepared, k, names)
    for name in names:
        assert np.array_equal(np.asarray(plain[name]), np.asarray(both[name])), name
    assert worst == af.certificate_at(prepared, k)


def test_a_trial_step_onto_a_non_solution_is_rejected_and_the_start_is_not(bed, monkeypatch):
    """Every point but the start is made a non-solution: the search can only stay
    at its start, and the endpoint gate (the real certificate) accepts it."""
    mech, reactor, prepared = bed
    seed_k = np.asarray(af.per_run_constants(mech, prepared.run, W.SEED))
    real = af._traces_and_certificate

    def poisoned(prep, k, names):
        traces, worst = real(prep, k, names)
        return traces, (worst if np.allclose(np.asarray(k), seed_k) else 1.0)

    monkeypatch.setattr(af, "_traces_and_certificate", poisoned)
    result = af.fit_run_axial(mech, reactor, prepared, mode="co2", n_multistart=1,
                              max_nfev=5, x0=[W.SEED])
    assert result.starts["rejected_trial_steps"] > 0
    assert np.allclose(result.log10_k, W.SEED)
    assert result.newton_residual_max <= 1e-6


def test_a_fit_that_meets_no_non_solution_is_unchanged_by_the_rejection(bed, monkeypatch):
    """Where every trial point solves, the search residual is the fit residual to
    the bit, so the fit is the one minted before the rejection existed. (On this
    invented bed the real search DOES meet non-solutions, certificates 0.15-0.48,
    so every certificate is reported admissible here to isolate the arithmetic.)"""
    mech, reactor, prepared = bed
    real = af._traces_and_certificate
    monkeypatch.setattr(af, "_traces_and_certificate",
                        lambda prep, k, names: (real(prep, k, names)[0], 0.0))
    monkeypatch.setattr(af, "certificate_at", lambda prep, k: 0.0)
    kw = dict(mode="co2", n_multistart=1, max_nfev=3, x0=[W.SEED])
    gated = af.fit_run_axial(mech, reactor, prepared, **kw)
    assert gated.starts["rejected_trial_steps"] == 0
    monkeypatch.setattr(af, "_rejecting", lambda _f, _t, plain_np, _r, _s: plain_np)
    ungated = af.fit_run_axial(mech, reactor, prepared, **kw)
    assert np.array_equal(gated.log10_k, ungated.log10_k)
    assert gated.r_squared == ungated.r_squared


def test_the_invented_bed_fit_refused_without_the_rejection_is_admissible_with_it(bed, monkeypatch):
    """The Pd failure in miniature: on this bed the unguarded search walks into a
    non-solution (certificate ~1) and the only start is refused at its endpoint;
    with the rejection the same start ends on a solution."""
    from tcat_fit import starts as st

    mech, reactor, prepared = bed
    kw = dict(mode="co2", n_multistart=1, max_nfev=3, x0=[W.SEED])
    result = af.fit_run_axial(mech, reactor, prepared, **kw)
    assert result.newton_residual_max <= 1e-6
    assert result.starts["rejected_trial_steps"] > 0
    monkeypatch.setattr(af, "_rejecting", lambda _f, _t, plain_np, _r, _s: plain_np)
    with pytest.raises(st.NoAdmissibleStart, match="not solutions of the model"):
        af.fit_run_axial(mech, reactor, prepared, **kw)


def test_the_joint_bed_fit_rejects_trial_steps_onto_non_solutions(monkeypatch):
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_fit import joint

    spec = W._EXAMPLES / "model-spec-co-ox-axial-thermo.json"
    mech = mech_mod.from_document(json.loads(spec.read_text("utf-8")))
    reactor = dict(mech_mod.spec_reactor(mech))
    reactor["nodes"] = 6
    run = W._synthetic_run()
    model = build_from_spec(mech, [run])
    prepared = [af.prepare(mech, reactor, run, dt=0.008, start_time=W.START, end_time=W.END)]
    x0 = joint.default_start(model)
    calls = {"n": 0}
    real = af._traces_and_certificate

    def poisoned(prep, k, names):
        traces, worst = real(prep, k, names)
        calls["n"] += 1
        return traces, 1.0                     # every trial point is a non-solution

    monkeypatch.setattr(af, "_traces_and_certificate", poisoned)
    result = af.fit_joint_axial(model, prepared, x0, mode="co2", n_multistart=1, max_nfev=5)
    assert calls["n"] > 0, "the search never asked for a certificate"
    assert result.rejected_steps == result.starts["rejected_trial_steps"] > 0
    assert result.newton_residual_max <= 1e-6
