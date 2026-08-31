"""The shared pieces of `fit.py` that every fitter in this package leans on.

`restart_at_winner` is here rather than beside one fitter because all three
(`fit_run_axial`, `fit_joint_axial`, `campaign.fit_joint`) had the same defect
and now share the same fix -- so the behaviour is pinned once.
"""

from __future__ import annotations

import numpy as np

from tcat_coox import fit as _f


def test_a_winner_restart_declines_instead_of_taking_the_run_down():
    """Measured 2026-08-31: the TST joint pulse fit reached a winner whose AD
    Jacobian held a non-finite column, and the unguarded restart killed a
    nine-minute run inside scipy's SVD. The multistart loop ahead of it already
    tolerated exactly this, so only the restart was exposed."""
    calls = []

    def residual(v):
        return np.asarray([v[0] - 1.0, v[1] + 2.0])

    def bad_jac(v):
        return np.array([[np.inf, 0.0], [0.0, 1.0]])

    out = _f.restart_at_winner(residual, [0.0, 0.0], bad_jac,
                               ([-10.0, -10.0], [10.0, 10.0]), 50,
                               log=calls.append)
    assert out is None, "a non-finite Jacobian must decline, not raise"
    assert calls and "declined" in calls[0], "and it must say so"


def test_a_winner_restart_still_improves_a_healthy_fit():
    def residual(v):
        return np.asarray([v[0] - 1.0, 2.0 * (v[1] + 2.0)])

    def jac(v):
        return np.array([[1.0, 0.0], [0.0, 2.0]])

    out = _f.restart_at_winner(residual, [0.5, 0.0], jac,
                               ([-10.0, -10.0], [10.0, 10.0]), 50)
    assert out is not None
    assert np.allclose(out.x, [1.0, -2.0], atol=1e-6)
