"""Guard only the winner (PI, 2026-10-16).

The joint tool runs two start families. It used to call `fit_joint` for each,
which guarded each family's best point -- audit, covariance, rise test,
geometry -- and then kept one, discarding the other's guards. Measured on
a joint TST fit: one guard pass is several percent of the walltime, and the loser's
was one of four. Now the tool descends every family and guards the one it keeps.

The descent is unchanged, so what gets guarded is bit for bit what `fit_joint`
returned before; these tests hold that, and that the scoring path
(``guards=False``) is untouched.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

pytest.importorskip("jax")

import test_joint_admissibility as A                      # noqa: E402  (the synthetic joint model)
from tcat_fit import cli, derivcheck, joint              # noqa: E402

pytestmark = A.pytestmark


def _same(a, b):
    """Two JointFitResults, field by field; arrays bit for bit (NaN equal to NaN:
    a refused direction's rise is NaN on both sides)."""
    import json

    for name in ("theta", "covariance", "per_run_r2", "beyond_linearization",
                 "direction_half_widths", "start_costs", "direction_rises"):
        x, y = np.asarray(getattr(a, name), dtype=float), np.asarray(getattr(b, name), dtype=float)
        assert np.array_equal(x, y, equal_nan=True), name
    for name in ("rss", "n_points", "message", "n_restarts", "rejected_steps", "jacobian_source",
                 "n_starts_tried", "converged", "newton_residual_max", "optimality"):
        assert getattr(a, name) == getattr(b, name), name
    for name in ("geometry", "pinned", "descent", "derivative_audit"):
        assert json.dumps(getattr(a, name), sort_keys=True, default=str) == \
            json.dumps(getattr(b, name), sort_keys=True, default=str), name


def test_fit_joint_is_a_descent_followed_by_its_guard():
    model = A._model()
    x0 = joint.default_start(model)
    whole = joint.fit_joint(model, x0, n_multistart=2, max_nfev=4)
    split = joint.descend_joint(model, x0, n_multistart=2, max_nfev=4).guard()
    _same(whole, split)
    assert whole.jacobian_source != "skipped"


def test_the_scoring_path_is_unchanged_and_never_polishes(monkeypatch):
    """``guards=False`` has never restarted at its winner; a reduction's scores
    depend on that, so the split keeps it."""
    model = A._model()
    x0 = joint.default_start(model)
    restarts = []
    original = joint._fit.restart_at_winner
    monkeypatch.setattr(joint._fit, "restart_at_winner",
                        lambda *a, **k: restarts.append(1) or original(*a, **k))
    whole = joint.fit_joint(model, x0, n_multistart=1, max_nfev=3, guards=False)
    split = joint.descend_joint(model, x0, n_multistart=1, max_nfev=3, polish=False).unguarded()
    _same(whole, split)
    assert restarts == [] and whole.jacobian_source == "skipped"


def test_two_families_are_descended_but_only_the_kept_one_is_guarded(monkeypatch):
    """What the tool does, done here: one derivative audit for two families, and
    the losing family still has the residual the tool logs for it."""
    model = A._model()
    audits = []
    original = derivcheck.audit_jacobian
    monkeypatch.setattr(derivcheck, "audit_jacobian",
                        lambda *a, **k: audits.append(1) or original(*a, **k))
    x0 = joint.default_start(model)
    families = (("anchored", x0), ("physical-scale", x0 + 0.01))
    attempts = [joint.descend_joint(model, start, n_multistart=1, max_nfev=3,
                                    seed_label=f"test:{label}") for label, start in families]
    assert all(np.isfinite(a.rss) for a in attempts)
    best = min(range(len(attempts)),
               key=lambda i: (not attempts[i].jacobian_was_finite, attempts[i].rss))
    result = attempts[best].guard()
    assert audits == [1], "one guard pass for two families"
    assert result.rss == attempts[best].rss
    assert result.jacobian_was_finite == attempts[best].jacobian_was_finite


def test_the_tool_descends_each_family_and_guards_the_winner_once():
    """The wiring, read from the tool's source: the family loop descends, and
    `.guard()` is called exactly once, on the selected attempt. A second guard
    call creeping back in is how the waste returns."""
    src = inspect.getsource(cli._fit_joint)
    assert "descend_joint(model, start" in src
    assert src.count(".guard()") == 1
    assert "fit_joint(model, start" not in src
