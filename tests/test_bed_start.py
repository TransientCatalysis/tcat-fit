"""`bed_start` (contract 0.14.0; `carrier` replaced `feed` in 0.15.0): what the bed holds when a bed fit's integration begins.

`clean` -- an empty tube and a bare surface -- is what every bed fit before the
option computed, and stays the default with its spelling canonicalised away, so
those ids stand. `carrier` starts from the run's declared carrier stream at every
node over the equilibrium surface under it (`tcat_kinetics.axial.BED_STARTS`): the
state a reactor that has run on its carrier starts a recording from. On
tcat-kinetics#7's real-data sweep the clean start's first front was where the bed's
failures lived. `feed` (0.14.0) is withdrawn and refused.

The run is the invented synthetic bed of `test_axial_window.py` (no measured
data): these tests hold the plumbing, the hashing and the refusals.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                             # noqa: E402

from test_axial_window import (END, SEED, SPEC, START,              # noqa: E402
                               _mech_and_reactor, _synthetic_run)
from tcat_fit import axial_fit as af                                # noqa: E402
from tcat_fit import cli                                            # noqa: E402
from tcat_kinetics import axial as ax                               # noqa: E402
from tcat_kinetics.integrate import NEWTON_ADMISSIBLE               # noqa: E402
from tcat_tool.sdk.contract import ToolError                        # noqa: E402

pytestmark = pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")


@pytest.fixture(scope="module")
def beds():
    mech, reactor = _mech_and_reactor()
    run = _synthetic_run()
    window = dict(start_time=START, end_time=END)
    return (mech, reactor,
            af.prepare(mech, reactor, run, dt=0.008, **window),
            af.prepare(mech, reactor, run, dt=0.008, bed_start="carrier", **window))


def _k(mech):
    return jnp.asarray(10.0 ** SEED[:mech.n_constants])


def test_absent_and_clean_are_one_preparation_and_one_id(beds):
    mech, reactor, clean, _carrier = beds
    assert clean.bed_start == "clean" == ax.DEFAULT_BED_START
    explicit = af.prepare(mech, reactor, _synthetic_run(), dt=0.008, start_time=START,
                          end_time=END, bed_start="clean")
    k = _k(mech)
    np.testing.assert_array_equal(
        np.asarray(clean.outlet.all(k, clean.inlet, clean.theta0, clean.c0)),
        np.asarray(explicit.outlet.all(k, explicit.inlet, explicit.theta0, explicit.c0)))
    args = SimpleNamespace(model="microkinetic", method="laplace", solver=None, rtol=None,
                           dt=0.05, multistart=8, max_nfev=600, censoring="ignore")
    assert "bed_start" not in cli._fit_hashed(args, {})
    assert "bed_start" not in cli._fit_hashed(args, {"bed_start": "clean"})
    assert cli._fit_hashed(args, {"bed_start": "carrier"})["bed_start"] == "carrier"


def test_the_carrier_start_is_read_and_its_trajectory_begins_at_the_carrier(beds):
    """A hashed parameter must change the computation: the bed starts from the
    declared carrier (O2 0.2 in He), not from zero gas and not from the
    reconstructed first row -- which here carries CO, because the synthetic
    injector always flows -- and the start certifies."""
    mech, _reactor, clean, carrier = beds
    k = _k(mech)
    assert carrier.bed_start == "carrier"
    assert float(carrier.inlet[0, 0]) > 0.0
    gas, theta, worst = carrier.integrate(k, carrier.inlet, carrier.theta0, carrier.c0)
    o2 = mech.gas.index("O2")
    first = np.asarray(gas[0])
    assert np.all(first[:, [i for i in range(len(mech.gas)) if i != o2]] == 0.0)
    assert np.ptp(first[:, o2]) == 0.0 and first[0, o2] > 0.0
    assert np.asarray(theta[0]).min() >= 0.0
    assert float(worst) <= NEWTON_ADMISSIBLE
    assert af.admissible(af.certificate_at(carrier, k))
    gas_clean, _t, _w = clean.integrate(k, clean.inlet, clean.theta0, clean.c0)
    assert np.abs(np.asarray(gas_clean[0])).max() == 0.0


def test_the_withdrawn_feed_start_is_refused_by_name():
    """`feed` (contract 0.14.0) started from the reconstructed first row; on measured
    runs that row carries trace CO from the tracer shift, under which it was not a
    steady state. It is refused, not silently re-meant."""
    mech, reactor = _mech_and_reactor()
    with pytest.raises(ValueError, match="bed_start 'feed' is not implemented"):
        af.prepare(mech, reactor, _synthetic_run(), dt=0.008, bed_start="feed")


def test_the_scoring_summary_and_the_log_say_which_bed_the_run_began_from(beds):
    mech, _reactor, _clean, carrier = beds
    assert "(carrier bed)" in cli._window_note(carrier)
    unwindowed = af.prepare(mech, _reactor, _synthetic_run(), dt=0.008, bed_start="carrier")
    assert "carrier bed" in cli._window_note(unwindowed)
    assert cli._window_note(af.prepare(mech, _reactor, _synthetic_run(), dt=0.008)) == ""


@pytest.mark.parametrize("solver", [af.ADAPTIVE_SOLVER, "collocation-simultaneous",
                                    "plugin:anything"])
def test_carrier_is_refused_where_the_solver_would_start_from_a_clean_bed(solver):
    mech, reactor = _mech_and_reactor()
    with pytest.raises(ValueError, match="bed_start='carrier' is implemented by the marching bed"):
        af.prepare(mech, reactor, _synthetic_run(), dt=0.008, solver=solver, bed_start="carrier")


def test_an_unknown_bed_start_is_refused_by_name():
    mech, reactor = _mech_and_reactor()
    with pytest.raises(ValueError, match="bed_start 'warm' is not implemented"):
        af.prepare(mech, reactor, _synthetic_run(), dt=0.008, bed_start="warm")


@pytest.mark.parametrize("path", ["differential", "joint", "axial-simultaneous",
                                  "differential-simultaneous"])
def test_bed_start_is_read_on_the_bed_paths_and_refused_on_every_other(path):
    base = {"model": "microkinetic", "method": "laplace", "dt": 0.05, "multistart": 8,
            "max_nfev": 600, "censoring": "ignore"}
    for bed_path in ("axial", "joint-axial"):
        cli._check_reads(SimpleNamespace(parameters={**base, "bed_start": "carrier"}, log=print),
                         bed_path, None)
    with pytest.raises(ToolError, match=f"bed_start is not read on the {path} path"):
        cli._check_reads(SimpleNamespace(parameters={**base, "bed_start": "carrier"}, log=print),
                         path, None)


def test_the_gated_bed_solver_is_selectable_by_name_and_implements_the_carrier_start():
    """`backward-euler-gated-20x20` (contract 0.16.0) is a marching bed: it compiles
    under its own name, starts from the carrier, and certifies the invented bed's
    seed as the default does."""
    mech, reactor = _mech_and_reactor()
    for start in ("clean", "carrier"):
        prepared = af.prepare(mech, reactor, _synthetic_run(), dt=0.008, start_time=START,
                              end_time=END, solver=af.GATED_SOLVER, bed_start=start)
        assert prepared.solver == af.GATED_SOLVER and prepared.bed_start == start
        k = af.per_run_constants(mech, prepared.run, SEED)
        assert af.certificate_at(prepared, k) <= 1e-6
