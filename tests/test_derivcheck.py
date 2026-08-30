"""The mint-time derivative audit and the shared artifact guard.

A checker that passes a broken Jacobian certifies the thing it was meant to
catch, so the fixtures here are one healthy problem, one with deliberately
lying tangents, and one whose objective finite differences cannot measure.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcat_coox import derivcheck as dc


def _quadratic_residual(x):
    """Smooth, exactly differentiable: r_i = A_i . x - b_i, plus a curved term."""
    A = np.array([[1.0, 2.0, -0.5],
                  [0.3, -1.0, 2.0],
                  [2.0, 0.1, 0.4],
                  [-1.0, 1.0, 1.0]])
    return A @ np.asarray(x) + 0.05 * np.asarray(x)[0] ** 2 * np.ones(4)


def _true_jacobian(x):
    A = np.array([[1.0, 2.0, -0.5],
                  [0.3, -1.0, 2.0],
                  [2.0, 0.1, 0.4],
                  [-1.0, 1.0, 1.0]])
    J = A.copy()
    J[:, 0] += 0.1 * x[0]
    return J


def test_a_correct_jacobian_is_verified():
    x = np.array([0.3, -0.2, 1.1])
    audit = dc.audit_jacobian(_quadratic_residual, x, _true_jacobian(x))
    assert audit.verdict == "verified"
    assert audit.jacobian_source == "ad-verified"
    assert audit.max_column_error < 1e-3
    assert audit.unverifiable_columns == []


def test_a_lying_tangent_is_caught_and_replaced_by_finite_differences():
    """The 2026-08-29 defect in miniature: one soft column fabricated. The
    audit must flip to the FD Jacobian, not just warn."""
    x = np.array([0.3, -0.2, 1.1])
    lying = _true_jacobian(x)
    lying[:, 2] *= 3.0                       # 200% error on one column
    audit = dc.audit_jacobian(_quadratic_residual, x, lying)
    assert audit.verdict == "fd-fallback"
    assert audit.jacobian_source == "fd"
    # the returned Jacobian is the measured one, not the lie
    assert np.linalg.norm(audit.jacobian - _true_jacobian(x)) < 1e-3


def test_an_unmeasurable_objective_is_reported_as_unverifiable():
    """Finite differences of a jumpy objective disagree between step sizes,
    so NOTHING can be certified -- the verdict must say so rather than pick
    a side."""
    rng = np.random.default_rng(7)
    jumps = rng.normal(size=(4096, 3))

    def rough(x):
        # value jumps on a fine lattice: FD ~ jump/h grows as h shrinks,
        # exactly the measured 1/h signature of the old integrator.
        idx = (np.floor(np.asarray(x) * 2e3).astype(int) % 4096)
        return jumps[idx].sum(axis=1) * 0.05 + np.asarray(x)

    x = np.array([0.31, -0.21, 1.13])
    audit = dc.audit_jacobian(rough, x, np.eye(3))
    assert audit.verdict == "unverifiable"
    assert audit.jacobian_source == "none"


def test_the_guard_reports_infinite_stderr_for_unusable_columns():
    J = np.array([[1.0, 1e120, 0.0],
                  [0.5, 1e120, 0.0],
                  [2.0, 1e120, 0.0]])
    cov, stderr, artifact = dc.guarded_covariance(J, s2=0.1)
    assert np.isinf(stderr[1])          # overflow column
    assert np.isinf(stderr[2])          # zero column -> collapsed width
    assert np.isfinite(stderr[0])
    assert artifact[1] and artifact[2] and not artifact[0]


def test_the_guard_honours_columns_the_audit_could_not_certify():
    J = np.eye(3)
    _cov, stderr, artifact = dc.guarded_covariance(
        J, s2=0.1, unusable_extra=[2])
    assert np.isinf(stderr[2]) and artifact[2]
    assert np.isfinite(stderr[0]) and np.isfinite(stderr[1])
