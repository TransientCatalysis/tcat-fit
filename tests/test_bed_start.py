"""`bed_start` (contract 0.14.0): what the bed holds when a bed fit's integration begins.

`clean` -- an empty tube and a bare surface -- is what every bed fit before the
option computed, and stays the default with its spelling canonicalised away, so
those ids stand. `feed` starts from the first inlet row at every node over the
steady surface under it (`tcat_kinetics.axial.BED_STARTS`): the state a reactor
that has run on its feed starts a recording from. On tcat-kinetics#7's real-data
sweep the clean start's first front was where the bed's failures lived.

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
            af.prepare(mech, reactor, run, dt=0.008, bed_start="feed", **window))


def _k(mech):
    return jnp.asarray(10.0 ** SEED[:mech.n_constants])


def test_absent_and_clean_are_one_preparation_and_one_id(beds):
    mech, reactor, clean, _feed = beds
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
    assert cli._fit_hashed(args, {"bed_start": "feed"})["bed_start"] == "feed"


def test_the_feed_start_is_read_and_its_trajectory_begins_at_the_feed(beds):
    """A hashed parameter must change the computation: the bed starts from the
    first inlet row, so the gas at t0 is that row, not zero. The synthetic run
    feeds CO from its first row (the injector stream always flows), so here its
    CO column is removed: an O2-only feed, the state a PRBS recording opens on."""
    import dataclasses

    mech, _reactor, clean, feed = beds
    k = _k(mech)
    assert feed.bed_start == "feed"
    oxygen_only = dataclasses.replace(feed, inlet=feed.inlet.at[:, 0].set(0.0))
    gas, _theta, worst = oxygen_only.integrate(k, oxygen_only.inlet, oxygen_only.theta0,
                                               oxygen_only.c0)
    np.testing.assert_array_equal(
        np.asarray(gas[0]), np.tile(np.asarray(oxygen_only.inlet[0]), (gas.shape[1], 1)))
    assert float(worst) <= NEWTON_ADMISSIBLE
    assert af.admissible(af.certificate_at(oxygen_only, k))
    gas_clean, _t, _w = clean.integrate(k, clean.inlet, clean.theta0, clean.c0)
    assert np.abs(np.asarray(gas_clean[0])).max() == 0.0


def test_a_run_whose_first_row_reacts_is_inadmissible_from_the_feed(beds):
    """With CO and O2 in the first row the uniform feed is not a steady state of
    the bed, so the start's residual fails the certificate every start is gated
    on: such a fit is refused, never started from a state that is not one. The
    clean start of the same run certifies."""
    mech, _reactor, clean, feed = beds
    k = _k(mech)
    assert float(feed.inlet[0, 0]) > 0.0
    assert not af.admissible(af.certificate_at(feed, k))
    assert af.admissible(af.certificate_at(clean, k))


def test_the_scoring_summary_and_the_log_say_which_bed_the_run_began_from(beds):
    mech, _reactor, _clean, feed = beds
    assert "(feed bed)" in cli._window_note(feed)
    unwindowed = af.prepare(mech, _reactor, _synthetic_run(), dt=0.008, bed_start="feed")
    assert "feed bed" in cli._window_note(unwindowed)
    assert cli._window_note(af.prepare(mech, _reactor, _synthetic_run(), dt=0.008)) == ""


@pytest.mark.parametrize("solver", [af.ADAPTIVE_SOLVER, "collocation-simultaneous",
                                    "plugin:anything"])
def test_feed_is_refused_where_the_solver_would_start_from_a_clean_bed(solver):
    mech, reactor = _mech_and_reactor()
    with pytest.raises(ValueError, match="bed_start='feed' is implemented by the marching bed"):
        af.prepare(mech, reactor, _synthetic_run(), dt=0.008, solver=solver, bed_start="feed")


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
        cli._check_reads(SimpleNamespace(parameters={**base, "bed_start": "feed"}, log=print),
                         bed_path, None)
    with pytest.raises(ToolError, match=f"bed_start is not read on the {path} path"):
        cli._check_reads(SimpleNamespace(parameters={**base, "bed_start": "feed"}, log=print),
                         path, None)
