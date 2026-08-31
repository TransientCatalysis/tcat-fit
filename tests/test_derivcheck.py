"""The derivative audit and the null-space-aware covariance.

A checker that passes a broken Jacobian certifies the thing it was meant to
catch, and a checker that fails a correct one destroys real intervals. Both
directions are fixtured here: a correct tangent on a strongly curved
objective, a wrong tangent, and an objective finite differences cannot
measure at all.
"""

from __future__ import annotations

import numpy as np

from tcat_coox import derivcheck as dc

A = np.array([[1.0, 2.0, -0.5],
              [0.3, -1.0, 2.0],
              [2.0, 0.1, 0.4],
              [-1.0, 1.0, 1.0]])


#: Curvature rate. At the audit's steps a central difference of exp(RATE*x)
#: overshoots the tangent by sinh(RATE*h)/(RATE*h) - 1: ~4% at h=0.01 and ~42%
#: at h=0.03. So the two finite differences disagree with EACH OTHER by nearly
#: 40% while both converge to the same, correct tangent -- the shape of a real
#: stiff kinetic objective, and the case a FD-vs-FD criterion gets wrong.
RATE = 50.0


def _curved_residual(x):
    x = np.asarray(x, dtype=float)
    return A @ x + np.exp(RATE * x[0]) * np.ones(4)


def _curved_jacobian(x):
    J = A.copy()
    J[:, 0] += RATE * np.exp(RATE * np.asarray(x, dtype=float)[0])
    return J


def test_a_correct_tangent_on_a_curved_objective_is_verified():
    """The regression that matters most: strong curvature makes FD(h) and
    FD(3h) disagree by tens of per cent while both converge to the same
    tangent. Certifying on FD-vs-FD agreement would reject this correct
    Jacobian and report infinite uncertainty for a well-determined fit."""
    x = np.array([0.0, -0.2, 1.1])
    audit = dc.audit_jacobian(_curved_residual, x, _curved_jacobian(x))
    assert audit.fd_step_instability > 0.20, audit.fd_step_instability
    assert audit.max_column_error > dc.AGREE_TOL   # not certified outright
    assert audit.verdict == "verified"
    assert audit.jacobian_source == "ad-verified"
    assert audit.unverifiable_columns == []
    assert audit.disagreeing_columns == []


def test_a_wrong_tangent_is_caught_and_replaced_by_finite_differences():
    x = np.array([0.0, -0.2, 1.1])
    lying = _curved_jacobian(x)
    lying[:, 2] *= 3.0
    audit = dc.audit_jacobian(_curved_residual, x, lying)
    assert audit.verdict == "fd-fallback"
    assert audit.jacobian_source == "fd"
    assert 2 in audit.disagreeing_columns
    assert np.linalg.norm(audit.jacobian - _curved_jacobian(x)) \
        < 0.1 * np.linalg.norm(_curved_jacobian(x))


def test_an_unmeasurable_objective_is_reported_as_unverifiable():
    """A gap that GROWS as the step shrinks is the finite differences' own
    noise floor: nothing can be certified either way."""
    rng = np.random.default_rng(7)
    jumps = rng.normal(size=(4096, 3))

    def rough(x):
        idx = (np.floor(np.asarray(x) * 2e3).astype(int) % 4096)
        return jumps[idx].sum(axis=1) * 0.05 + np.asarray(x)

    audit = dc.audit_jacobian(rough, np.array([0.31, -0.21, 1.13]), np.eye(3))
    assert audit.verdict == "unverifiable"
    assert audit.jacobian_source == "none"


def test_a_direction_the_data_cannot_resolve_reports_infinite_error():
    """A pseudo-inverse projects its null space away and returns variance
    ZERO along it, so the least determined parameter comes back the tightest.
    The guard must report it unbounded instead."""
    J = np.column_stack([A[:, 0], A[:, 1], np.zeros(4)])
    cov, stderr, undetermined = dc.guarded_covariance(J, s2=1e-4)
    assert np.isinf(stderr[2]) and undetermined[2]
    assert np.isfinite(stderr[0]) and np.isfinite(stderr[1])
    naive = np.sqrt(1e-4 * np.diag(np.linalg.pinv(J.T @ J)))
    assert naive[2] < 1e-8            # what pinv alone would have claimed


def test_a_nearly_null_direction_reports_an_enormous_interval_not_a_tiny_one():
    """A small-but-nonzero singular value is poorly determined, not
    undetermined: its variance is finite and enormous, and reporting it as
    such is the honest answer. What must never happen is the pseudo-inverse's
    answer -- squaring the Jacobian pushes that direction under the default
    rank tolerance, it is truncated away, and the least determined parameter
    comes back with the TIGHTEST interval in the table."""
    # Scaled so that squaring the Jacobian pushes this direction under
    # pinv's own rank tolerance -- which is how the failure actually arises.
    J = np.column_stack([A[:, 0], A[:, 1], 1e-9 * A[:, 2]])
    _cov, stderr, undetermined = dc.guarded_covariance(J, s2=1e-4)
    assert np.isfinite(stderr[2]) and not undetermined[2]
    assert stderr[2] > 1e4 * max(stderr[0], stderr[1])
    naive = np.sqrt(1e-4 * np.diag(np.linalg.pinv(J.T @ J)))
    assert naive[2] < stderr[0], (naive[2], stderr[2])   # the guarded failure


def test_a_parameter_at_an_active_bound_reports_no_symmetric_interval():
    cov, stderr, undetermined = dc.guarded_covariance(
        A[:, :3], s2=1e-4, at_bounds=[1])
    assert np.isinf(stderr[1]) and undetermined[1]
    assert np.isfinite(stderr[0]) and np.isfinite(stderr[2])


def test_the_determined_combinations_are_reported_with_their_widths():
    """The constructive half: a ridged fit can determine a COMBINATION tightly
    while determining neither parameter in it, and the per-parameter numbers
    alone would hide that entirely."""
    J = np.column_stack([A[:, 0], A[:, 0] + 1e-6 * A[:, 1]])
    _cov, stderr, _u = dc.guarded_covariance(J, s2=1e-6)
    dirs = dc.determined_directions(J, 1e-6, ["a", "b"])
    assert dirs, "a resolved combination must be reported"
    assert dirs[0]["half_width_decades"] < dc.DETERMINED_HALF_WIDTH_DECADES
    assert {n for n, _w in dirs[0]["loading"]} <= {"a", "b"}
    # ... and each parameter on its own is orders of magnitude looser.
    assert min(stderr) > 1e3 * dirs[0]["half_width_decades"]


def test_a_held_parameter_is_removed_from_the_parameter_space():
    """Zeroing a held column is NOT the same as removing it: the column stays
    in the factorisation, and a near-null one drags the whole inverse with it.
    Measured on the pinned B29 fit -- a held constant whose column norm was
    1e-3 against ~4 for the others inflated a free parameter's interval 104x
    and the condition number 19x."""
    rng = np.random.default_rng(5)
    good = rng.normal(size=(40, 3))
    # The held column is nearly PARALLEL to one of the free ones, which is
    # what makes J^T J singular -- a merely small independent column is
    # harmless, and it was the near-parallelism that cost 104x on real data.
    nearly_null = 1e-4 * good[:, [0]] + 1e-9 * rng.normal(size=(40, 1))
    J = np.hstack([good, nearly_null])          # column 3 is the held one

    _cov, stderr, undetermined = dc.guarded_covariance(J, s2=1e-3, at_bounds=[3])
    assert np.isinf(stderr[3]) and undetermined[3]

    # The free three must match a fit that never had the held column at all.
    _c2, reference, _u2 = dc.guarded_covariance(good, s2=1e-3)
    assert np.allclose(stderr[:3], reference, rtol=1e-10)

    # ... and leaving it in would have inflated them, which is the bug.
    _c3, contaminated, _u3 = dc.guarded_covariance(J, s2=1e-3)
    assert contaminated[:3].max() > 10 * reference.max()
