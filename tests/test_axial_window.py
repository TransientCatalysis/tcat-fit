"""The scoring window (`start_time` / `end_time`) on the axially dispersed bed.

tcat-reduce#13: a gate on an axial fit needs the RSS and n_eff of the same
window the gradientless gate uses. The bed integrates from a clean bed
`data.PULSE_BUFFER_S` before the window and scores only the stamps inside it;
the inlet is reconstructed over the whole record FIRST and then cut, because
the tracer shift needs the upstream signal.

The run here is synthetic -- an INVENTED lab-scale bed (round numbers, no real rig's
geometry or flows) with a square-wave pulse train -- so the tests run in CI, with no measured data.
They test the plumbing; a campaign's real-data tests test the physics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tcat_fit import axial_fit as af
from tcat_kinetics import axial as ax
from tcat_kinetics import data as data_mod
from tcat_kinetics import mechanism as mech_mod

_EXAMPLES = Path(os.environ.get("TCAT_STANDARD_EXAMPLES")
                 or Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples")
SPEC = _EXAMPLES / "model-spec-co-ox-axial-irreversible.json"
pytestmark = pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")

#: Constants whose trajectory CONVERGES on this coarse grid (6 nodes, 8 ms,
#: Courant below one): Newton residual at machine precision, a CO2 outlet that moves.
#: Constants two decades higher do not converge on this synthetic run, and two
#: non-solutions agreeing would prove nothing.
SEED = np.array([4.00, 1.00, 2.00, -1.00, 2.00, 3.00, 1.90, 3.00])
START, END = 18.0, 34.0


def _mech_and_reactor():
    mech = mech_mod.from_document(json.loads(SPEC.read_text(encoding="utf-8")))
    reactor = dict(mech_mod.spec_reactor(mech))
    reactor["nodes"] = 6
    return mech, reactor


def _synthetic_run():
    """An invented bed and flows (round numbers, not a real rig's), with three CO pulses
    on a quadrupole's staggered clocks."""
    sccm = data_mod.SCCM_TO_M3_S
    carrier, injector = 100.0 * sccm, 7.5 * sccm
    on = lambda t: ((t % 10.0) >= 5.0) & (t >= 10.0)          # pulses from 15 s
    share = injector / (carrier + injector)
    channels = {}
    for i, (name, low, high) in enumerate((
            ("CO", 0.0, 0.4 * share), ("O2", 0.2 * (1 - share), 0.2 * (1 - share) * 0.98),
            ("CO2", 1e-5, 2e-4))):
        stamps = np.arange(0.05 + 0.06 * i, 40.0, 0.3)
        channels[name] = (stamps, np.where(on(stamps), high, low))
    # The tracer: the carrier's Ar plus the injector's while the valve is open.
    stamps = np.arange(0.05 + 0.06 * 3, 40.0, 0.3)
    channels["Ar"] = (stamps, 0.004 + np.where(on(stamps), 0.04 * share, 0.0))
    return af.AxialRun(
        label="synthetic-bed",
        temperature_K=460.0,
        bed=ax.Bed(length_m=0.01, diameter_m=0.004, void_fraction=0.85,
                   particle_diameter_m=1.0e-4, catalyst_mass_kg=2.0e-6,
                   site_density_mol_per_kg=5.0e-3),
        channels=channels,
        censored={},
        conditions={
            "pressure_Pa": 1.0e5,
            "carrier_m3_s": carrier,
            "injector_m3_s": injector,
            "total_flow_m3_s": carrier + injector,
            "injector_mol_frac": {"CO": 0.4, "Ar": 0.04},
            "carrier": "He",
            "carrier_mol_frac": {"O2": 0.2},
            "feed_mol_frac": {"O2": 0.2, "Ar": 0.004},
        },
    )


@pytest.fixture(scope="module")
def pair():
    mech, reactor = _mech_and_reactor()
    run = _synthetic_run()
    whole = af.prepare(mech, reactor, run, dt=0.008)
    windowed = af.prepare(mech, reactor, run, dt=0.008, start_time=START, end_time=END)
    return mech, reactor, whole, windowed


def test_without_a_window_nothing_about_the_preparation_changes(pair):
    """The default path must stay the computation every minted axial fit ran."""
    _mech, _reactor, whole, _w = pair
    assert whole.score_window is None
    assert whole.times[0] == 0.0
    observed = af._observations(whole, ("CO", "CO2"), "ignore")
    stamps, _v = whole.run.channels["CO2"]
    assert len(observed["CO2"][0]) == int((stamps <= whole.times[-1]).sum())


def test_the_window_is_cut_from_an_inlet_reconstructed_over_the_whole_record(pair):
    """Same rows, bit for bit: the tracer shift saw the whole record either way."""
    _mech, _reactor, whole, windowed = pair
    assert windowed.score_window == (START, END)
    assert windowed.times[0] == pytest.approx(START - data_mod.PULSE_BUFFER_S, abs=0.008)
    assert windowed.times[-1] == pytest.approx(END, abs=0.008)
    first = int(np.searchsorted(whole.times, windowed.times[0] - 1e-9))
    rows = slice(first, first + len(windowed.times))
    assert np.array_equal(whole.times[rows], windowed.times)
    assert np.array_equal(np.asarray(whole.inlet)[rows], np.asarray(windowed.inlet))


def test_only_stamps_inside_the_window_are_scored(pair):
    _mech, _reactor, _whole, windowed = pair
    observed = af._observations(windowed, ("CO", "CO2"), "ignore")
    for name in ("CO", "CO2"):
        stamps = observed[name][0]
        assert stamps.min() >= START and stamps.max() <= END
        every, _v = windowed.run.channels[name]
        assert len(stamps) == int(((every >= START) & (every <= END)).sum())


def test_after_the_buffer_the_windowed_bed_is_the_whole_record_bed(pair):
    """The clean-bed start has washed out by the first scored stamp, and the two
    clocks agree: the model is read at ABSOLUTE stamps in both."""
    import jax.numpy as jnp

    mech, _reactor, whole, windowed = pair
    k = af.per_run_constants(mech, whole.run, SEED)
    for prepared in (whole, windowed):
        _gas, _theta, worst = prepared.integrate(
            jnp.asarray(k), prepared.inlet, prepared.theta0, prepared.c0)
        assert float(worst) < 1e-6, f"not a solution: certificate {float(worst):.2e}"
    stamps = af._observations(windowed, ("CO2",), "ignore")["CO2"][0]
    full = np.interp(stamps, whole.times, np.asarray(af._outlet_traces(
        whole, jnp.asarray(k), ("CO2",))["CO2"]))
    cut = np.interp(stamps, windowed.times, np.asarray(af._outlet_traces(
        windowed, jnp.asarray(k), ("CO2",))["CO2"]))
    span = float(np.ptp(full))
    assert span > 1e-5, "the CO2 trace does not move; the comparison would be vacuous"
    # Measured on this synthetic run: about 0.4% of span at the first scored stamp,
    # shrinking ~0.75x per stamp (a ~1 s surface relaxation at these slow constants)
    # to below 1e-9 by the window's end. The 5 s buffer is a constant of what the window
    # MEANS (data.window), so what survives it is reported, not tuned away; a
    # CLOCK error would not decay, and would show at the pulse edges instead.
    gap = np.abs(full - cut) / span
    assert gap.max() < 1e-2
    assert gap[-10:].max() < 1e-6
    assert gap[0] == gap.max()


def test_a_windowed_fit_scores_the_window_and_reports_what_it_scored(pair):
    """The fitter is RUN on a windowed preparation (budget-starved: plumbing),
    and the scoring summary's counts are the residual the fit used. One evaluation
    from the certified seed, because every start is gated on the certificate: two
    evaluations used to walk this coarse grid onto a non-solution and report it."""
    mech, reactor, _whole, windowed = pair
    result = af.fit_run_axial(mech, reactor, windowed, mode="co-and-co2",
                              n_multistart=1, max_nfev=1, x0=[SEED])
    assert result.newton_residual_max <= 1e-6
    summary = af.scoring_summary(
        windowed, af.per_run_constants(mech, windowed.run, result.log10_k),
        ("CO", "CO2"))
    assert summary["score_window_s"] == [START, END]
    assert summary["integrated_from_s"] == pytest.approx(START - data_mod.PULSE_BUFFER_S, abs=0.008)
    assert sum(summary["stamps"].values()) == result.n_points
    assert 0.0 < summary["n_eff"] <= result.n_points


def test_a_window_that_is_empty_or_reversed_is_refused():
    mech, reactor = _mech_and_reactor()
    run = _synthetic_run()
    with pytest.raises(ValueError, match="not after"):
        af.prepare(mech, reactor, run, dt=0.008, start_time=30.0, end_time=20.0)
    with pytest.raises(ValueError, match="holds no"):
        af.prepare(mech, reactor, run, dt=0.008, start_time=500.0, end_time=600.0)


def test_the_simultaneous_transcription_refuses_the_window():
    """It windows by its own window_s; accepting start_time there would hash a
    parameter the computation does not read."""
    from tcat_fit import simultaneous as sim

    mech, reactor = _mech_and_reactor()
    with pytest.raises(ValueError, match="start_time/end_time are not implemented"):
        af.prepare(mech, reactor, _synthetic_run(), dt=0.008,
                   solver=sim.SOLVER_NAME, start_time=START)
