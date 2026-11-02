"""tcat-fit#29: a start that never moved must not win, and a dead anchor must not set a campaign.

The reported case: on b27 at 240 C the winning vector was EXACTLY a seeded draw
(nfev 1, gtol, `converged: true`, R^2 -0.39), and fit_campaign pinned its scale
onto every other run.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tcat_fit import fit


def _sol(cost, x, nfev):
    return SimpleNamespace(cost=cost, x=np.asarray(x, float), nfev=nfev)


def test_a_start_returned_unmoved_after_one_evaluation_is_a_stall():
    assert fit.stalled_at_start(_sol(1.0, [1, 2], 1), [1, 2])


def test_a_start_returned_unmoved_after_many_evaluations_is_still_a_stall():
    assert fit.stalled_at_start(_sol(1.0, [1, 2], 9), np.array([1.0, 2.0]))


def test_a_descent_that_moved_is_not_a_stall():
    assert not fit.stalled_at_start(_sol(1.0, [1, 2.5], 9), [1, 2])


def _ranked(cost, stalled):
    s = _sol(cost, [0], 1 if stalled else 9)
    s.stalled_at_start = stalled
    return s


def test_a_start_that_moved_beats_a_cheaper_stall():
    assert fit.prefer(_ranked(10.0, False), _ranked(1.0, True))
    assert not fit.prefer(_ranked(1.0, True), _ranked(10.0, False))


def test_among_starts_that_moved_the_lower_cost_wins():
    assert fit.prefer(_ranked(1.0, False), _ranked(2.0, False))
    assert not fit.prefer(_ranked(2.0, False), _ranked(1.0, False))


def test_a_stall_still_wins_when_every_start_stalled():
    assert fit.prefer(_ranked(1.0, True), None)
    assert fit.prefer(_ranked(1.0, True), _ranked(2.0, True))


def _anchor(r2, stalled):
    return SimpleNamespace(r_squared=r2, log10_scale=-3.0, log10_k=np.zeros(2),
                           descent={"stalled_at_start": stalled, "nfev": 1 if stalled else 40,
                                    "stop": "gtol"})


def _campaign(monkeypatch, anchor):
    calls = []

    def fake_fit_run(mech, run, **kw):
        calls.append(run.label)
        return anchor

    monkeypatch.setattr(fit, "fit_run", fake_fit_run)
    runs = [SimpleNamespace(label=f"r{t}", temperature_K=t) for t in (473.0, 513.0)]
    mech = SimpleNamespace(spec_id="spec-x")
    return calls, lambda: fit.fit_campaign(mech, runs, n_multistart=2)


@pytest.mark.parametrize("r2,stalled,why", [(-0.3931, False, "no better than the data's mean"),
                                            (0.9, True, "never moved")])
def test_fit_campaign_refuses_an_unusable_anchor_before_sharing_its_scale(monkeypatch, r2, stalled, why):
    calls, run = _campaign(monkeypatch, _anchor(r2, stalled))
    with pytest.raises(RuntimeError, match=f"anchor run r513.0 is unusable.*{why}"):
        run()
    assert calls == ["r513.0"], "a non-anchor run was fitted with the dead anchor's scale"


def test_fit_campaign_proceeds_from_a_good_anchor(monkeypatch):
    calls, run = _campaign(monkeypatch, _anchor(0.93, False))
    results, scale = run()
    assert calls == ["r513.0", "r473.0"] and scale == -3.0
