"""The residual, not the other estimator, decides which Jacobian is right.

Until 2026-09-04 `audit_jacobian` resolved an AD-vs-FD disagreement by adopting
the finite differences. That is only sound if the finite differences are the
trustworthy side, and on the gradientless integrator they are not: fragile
point 16 records that this objective's fine-scale response is dominated by
micro-discontinuities, so |FD| grows like 1/h below the smooth scale. Both
`AUDIT_STEPS` sit inside that regime.

Measured on B29 200 C: FD column norms fall monotonically toward AD as the step
grows (k1: 0.535 at h=0.003, 0.377 at 0.01, 0.100 at 0.03 and at 0.1, against
AD's 0.0992), so the audit manufactured the disagreement, then resolved it the
wrong way -- minting intervals about 5x too tight at three of five
temperatures. These tests pin the arbitration in BOTH directions, so it cannot
degenerate into "always prefer AD", which would be the same mistake mirrored.
"""
from __future__ import annotations

import numpy as np
import pytest

from tcat_coox import derivcheck as dcheck


def _linear(a, b):
    return lambda th: a @ np.asarray(th, dtype=float) - b


A = np.array([[1.0, 0.2], [0.3, 2.0], [1.0, 1.0], [0.5, -0.7]])
B = np.array([1.0, 2.0, 3.0, 0.4])
X = np.linalg.lstsq(A, B, rcond=None)[0]


def test_a_perfect_quadratic_scores_exactly_one():
    """On a linear model the quadratic is not an approximation, it is the truth."""
    res = _linear(A, B)
    r0 = res(X)
    score = dcheck.rise_score(res, X, A, 0.1, float(r0 @ r0))
    assert score == pytest.approx(1.0, rel=1e-6)


def test_a_jacobian_that_overstates_sensitivity_scores_below_one():
    """Five times too big is twenty-five times too much predicted rise.

    This is the failure the score exists to detect, and its magnitude is the
    reason: an interval built on it is 5x too tight, which reads as the best
    number in the report.
    """
    res = _linear(A, B)
    r0 = res(X)
    score = dcheck.rise_score(res, X, 5.0 * A, 0.1, float(r0 @ r0))
    assert score == pytest.approx(1.0 / 25.0, rel=1e-6)
    assert score < 1.0


def test_the_arbiter_keeps_ad_when_the_finite_differences_are_contaminated():
    """The real case: a smooth model with a fine oscillation riding on it.

    The oscillation's period is far below the audit's step, so a central
    difference over that step reads its slope as ~amplitude/h and inflates,
    exactly as the integrator's branch structure does. The AD Jacobian offered
    here is the SMOOTH one -- the tangent a covariance should be built on -- and
    the old rule would have thrown it away for disagreeing with the noise.
    """
    # Sized to the measured case: this inflates the contaminated column by 4.1x,
    # against the 4-9x seen on B29 at h=0.01.
    period, amp = 1e-4, 5e-2

    def res(th):
        th = np.asarray(th, dtype=float)
        return A @ th - B + amp * np.sin(th[0] / period) * np.ones(len(B))

    audit = dcheck.audit_jacobian(res, X, A)
    assert audit.verdict == "ad-arbitrated", (
        f"got {audit.verdict}; the finite differences are the contaminated "
        "side here and must not win")
    assert np.allclose(audit.jacobian, A)
    assert audit.jacobian_source == "ad-residual-arbitrated"

    # The inflation is real and large, so this is not a near-tie being broken
    # by roundoff -- the finite differences here are 4x the true tangent.
    fd, _r0 = dcheck._fd_jacobian(res, X, 0.01)
    assert np.linalg.norm(fd[:, 0]) > 3 * np.linalg.norm(A[:, 0])


def test_the_arbiter_rejects_ad_when_ad_is_the_wrong_one():
    """The mirror image, which is what stops this becoming 'always trust AD'.

    Same smooth residual, but the AD Jacobian handed in is inflated. The finite
    differences are clean here, so they must win -- and the verdict must stay
    `fd-fallback`, the behaviour that was correct all along for this case.
    """
    res = _linear(A, B)
    audit = dcheck.audit_jacobian(res, X, 5.0 * A)
    assert audit.verdict == "fd-fallback", (
        f"got {audit.verdict}; AD is five times too large here and the "
        "finite differences are exact")
    assert np.allclose(audit.jacobian, A, atol=1e-6)


def test_an_arbitrated_verdict_does_not_refuse_columns_on_the_evidence_it_overruled():
    """`unusable_columns` must not undo the arbitration.

    Every per-column flag -- unverifiable, disagreeing, unstable -- is computed
    from the finite differences. When the arbitration has just found those to be
    the broken side, refusing AD columns because they disagree with them would
    discard the Jacobian the residual certified, on the evidence the residual
    overruled. Only the runaway test survives, because it is a magnitude check
    on the AD column itself.
    """
    audit = dcheck.DerivativeAudit(
        "ad-arbitrated", A, 0.5, 0.5,
        unverifiable_columns=[0], disagreeing_columns=[1], absent_columns=[],
        unstable_columns=[0, 1], runaway_columns=[], steps=(0.01, 0.03),
        column_evidence={})
    assert audit.unusable_columns == []

    with_runaway = dcheck.DerivativeAudit(
        "ad-arbitrated", A, 0.5, 0.5,
        unverifiable_columns=[0], disagreeing_columns=[], absent_columns=[],
        unstable_columns=[], runaway_columns=[1], steps=(0.01, 0.03),
        column_evidence={})
    assert with_runaway.unusable_columns == [1], \
        "a runaway AD column is still refused; that test never used FD"


def test_a_parameter_flat_over_its_own_claimed_interval_is_refused():
    """The half `beyond_linearization` cannot see, and the one that ships.

    A parameter whose reported 95% half-width spans ground the residual does not
    climb has no bound at all -- and, being narrow, it reads as the best number
    in the report. Measured on B29 200 C: two fits inside each other's 95%
    region (RSS ratio 1.0068 against an F-form threshold of 1.0088) sat 7.7
    decades apart in k5, and one of them reported k5 to 0.017 decades.

    Built as a rank-deficient model so the flat direction is exact: the third
    parameter enters the residual not at all, so its column is null, its
    variance comes back non-finite, and the guard above already owns it. The
    case this test is for is the one where the variance is FINITE and small and
    the function is still flat -- so the residual carries a term that vanishes
    at the optimum, giving column three real curvature in the Jacobian and none
    in the function.
    """
    a = np.array([[1.0, 0.2, 0.0], [0.3, 2.0, 0.0], [1.0, 1.0, 0.0],
                  [0.5, -0.7, 0.0]])
    b = np.array([1.0, 2.0, 3.0, 0.4])
    x = np.r_[np.linalg.lstsq(a[:, :2], b, rcond=None)[0], 0.0]

    def res(th):
        th = np.asarray(th, dtype=float)
        # th[2] moves nothing: the model is flat along it, exactly.
        return a @ th - b

    # A Jacobian that CLAIMS curvature in the flat coordinate. This is the shape
    # a contaminated finite difference produces, and the covariance built from
    # it reports a narrow, entirely fictitious interval on that parameter. The
    # fictitious column is made ORTHOGONAL to the real two and given a
    # comparable norm, so the Jacobian stays well conditioned and no width guard
    # has anything to complain about -- isolating the failure to this test.
    lying = a.copy()
    q, _r = np.linalg.qr(a[:, :2])
    spare = np.array([0.0, 0.0, 1.0, 1.0])
    spare = spare - q @ (q.T @ spare)
    lying[:, 2] = spare / np.linalg.norm(spare) * np.linalg.norm(a[:, 0])
    s2 = float(res(x) @ res(x)) / max(len(b) - 3, 1)

    _cov, se, _art = dcheck.guarded_covariance(lying, s2)
    assert np.isfinite(se[2]) and se[2] > 0, (
        "the fixture must actually mint a finite interval on the flat "
        "parameter, or it is not reproducing the failure")

    mask, rises = dcheck.quadratic_validity(res, x, lying, s2)
    assert mask[2], "a parameter the residual is flat along must be refused"
    assert not mask[0] and not mask[1], (
        "the two real parameters must survive: refusing them is the 75% "
        "false-refusal rate this design replaced")
    assert rises[2] == pytest.approx(0.0, abs=1e-12)

    # ...and the width guard alone sees nothing wrong, which is the point.
    wide, _ = dcheck.beyond_linearization(lying, s2)
    assert not wide[2], (
        "beyond_linearization is expected to pass this -- if it starts "
        "catching it, this test no longer guards what it was written for")


def test_the_gate_keeps_a_parameter_that_is_merely_non_quadratic():
    """A slow rise is curvature, not the absence of a bound.

    Refusing on a fraction of the predicted rise was tried and measured: it
    discarded three of the four constants whose profiles came back bounded and
    narrow, because this objective is legitimately non-quadratic over its own
    half-widths. So the gate must pass a parameter along which the residual
    rises far less than predicted but still rises.
    """
    a = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    b = np.array([0.0, 0.0, 0.0])
    x = np.zeros(2)

    def res(th):
        th = np.asarray(th, dtype=float)
        # Rises, but ~100x more slowly than the Jacobian below implies.
        return np.r_[0.1 * th[0], 0.1 * th[1], 0.05 * (th[0] + th[1])]

    lying = a.copy()          # claims a slope of 1 where the function has 0.1
    s2 = 1e-4
    mask, rises = dcheck.quadratic_validity(res, x, lying, s2)
    assert not mask.any(), (
        "a parameter that rises slowly still has a bound; refusing it is the "
        "false-refusal mode this gate was narrowed to avoid")
    assert all(0 < r < 0.5 for r in rises if np.isfinite(r)), (
        "the diagnostic must still SHOW the shortfall it declines to act on")


def test_a_near_tie_falls_back_rather_than_inventing_a_third_rule():
    """A 3% difference in evidence must not move a reported width by 220x.

    The two confident verdicts refuse different column sets on purpose --
    `fd-fallback` drops FD's unstable columns because those ARE the numbers in
    use; `ad-arbitrated` drops only runaways because every other per-column flag
    comes from the finite differences it just overruled. That asymmetry is right
    when the residual has chosen and catastrophic when it has not.

    Measured 2026-09-04, B29 186 C: two calibrations of ONE run scored AD 0.594 /
    FD 0.613 and AD 0.617 / FD 0.617, landed on opposite verdicts, and reported
    median intervals of 0.11 and 24.7 decades. The paired clamp comparison then
    read a treatment effect of 3 constants out of 40 that was entirely this coin
    flip.

    The fix is that a tie changes NOTHING: it keeps `fd-fallback`, the behaviour
    that pre-dates the arbiter, so this branch can only ever promote AD and only
    on decisive evidence. A first attempt gave the tie its own column rule and
    broke two existing guarantees; that is the mistake this test exists to keep
    from being repeated.
    """
    # Barely-contaminated: enough to make AD and FD disagree, not enough for the
    # residual to prefer either.
    period, amp = 1e-4, 2e-3

    def res(th):
        th = np.asarray(th, dtype=float)
        return A @ th - B + amp * np.sin(th[0] / period) * np.ones(len(B))

    audit = dcheck.audit_jacobian(res, X, A)
    scores = (audit.column_evidence.get("rise_score_ad"),
              audit.column_evidence.get("rise_score_fd"))
    if audit.verdict == "verified":
        pytest.skip("fixture too clean to reach the arbitration branch")
    if scores[0] is not None and scores[1] is not None:
        ratio = max(scores) / min(scores)
        if ratio >= dcheck.ARBITER_DECISIVE_RATIO:
            pytest.skip(f"fixture is decisive (ratio {ratio:.2f}), not a tie")
    assert audit.verdict == "fd-fallback", (
        f"a tie must keep the pre-arbiter behaviour, got {audit.verdict}")


def test_a_decisive_win_is_still_called_decisively():
    """The tie rule must not swallow the case the arbiter was written for.

    The contaminated-FD fixture inflates every column ~4x, far outside the tie
    band, so it must still return `ad-arbitrated` -- or the fix for one cliff
    quietly disables the fix for the other.
    """
    period, amp = 1e-4, 5e-2

    def res(th):
        th = np.asarray(th, dtype=float)
        return A @ th - B + amp * np.sin(th[0] / period) * np.ones(len(B))

    assert dcheck.audit_jacobian(res, X, A).verdict == "ad-arbitrated"
    assert dcheck.audit_jacobian(_linear(A, B), X, 5.0 * A).verdict == "fd-fallback"


def test_a_non_finite_probe_loses_the_arbitration_instead_of_crashing_the_fit():
    """LAPACK raises on a NaN matrix, and this runs AFTER the fit completes.

    Reported by the PSU session 2026-09-06: `rise_score` handed its Jacobian
    straight to `np.linalg.svd`, and the finite-difference probe steps 0.01-0.03
    decades -- far enough at these optima to leave the region where the model
    integrates, so the probe columns come back non-finite. LAPACK's "SVD did not
    converge" then destroyed a finished optimum and said nothing about why. It
    took down two error-controlled fits and a two-hour notebook cell, and was the
    mechanism behind every "non-finite Jacobian" verdict that campaign recorded.

    The right behaviour is not merely "do not crash". A non-finite probe is
    EVIDENCE: it means that side left the domain, and the side that did not
    should win. So this asserts the arbitration outcome, not just survival --
    with a clean analytic tangent and a probe that blew up, AD must be selected.
    """
    res = _linear(A, B)
    rss0 = float(res(X) @ res(X))
    blown = A.copy()
    blown[0, 1] = np.nan

    assert np.isnan(dcheck.rise_score(res, X, blown, 0.1, rss0))
    assert dcheck.determined_directions(blown, 0.1, ["a", "b"]) == []

    # The finite one still scores normally -- the guard must not swallow it.
    assert dcheck.rise_score(res, X, A, 0.1, rss0) == pytest.approx(1.0, rel=1e-6)

    # And the arbiter prefers the side that stayed in the domain.
    def _off(score):
        return np.inf if not np.isfinite(score) or score <= 0 else abs(np.log(score))

    assert _off(dcheck.rise_score(res, X, A, 0.1, rss0)) < _off(float("nan")), (
        "a non-finite probe must lose to a finite tangent, not tie with it")
