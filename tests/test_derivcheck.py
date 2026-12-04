"""The derivative audit and the null-space-aware covariance.

A checker that passes a broken Jacobian certifies the thing it was meant to
catch, and a checker that fails a correct one destroys real intervals. Both
directions are fixtured here: a correct tangent on a strongly curved
objective, a wrong tangent, and an objective finite differences cannot
measure at all.
"""

from __future__ import annotations

import numpy as np

from tcat_fit import derivcheck as dc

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
    Measured on a pinned fit -- a held constant whose column norm was thousands
    of times smaller than the others' inflated a free parameter's interval a
    hundredfold and the condition number more than tenfold."""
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


def test_a_wobbling_finite_difference_column_is_refused_when_fd_is_in_use():
    """The measured 2026-08-31 failure: on `fd-fallback` the FD Jacobian is what
    the covariance is built from, so a column whose own secants disagree between
    the two steps carries no usable number -- and unchecked it mints the
    TIGHTEST interval in the report."""
    x = np.array([0.0, -0.2, 1.1])

    def cliff(v):
        # Column 1 is smooth at the coarse step and explodes at the fine one,
        # which is what a stiff trajectory losing its Newton solve looks like.
        out = _curved_residual(v)
        return out + np.sign(v[1] + 0.2) * 1e6 * abs(v[1] + 0.2) ** 0.25

    lying = _curved_jacobian(x)
    lying[:, 2] *= 3.0                      # force the fd-fallback verdict
    audit = dc.audit_jacobian(cliff, x, lying)
    assert audit.verdict == "fd-fallback"
    # Caught as a RUNAWAY rather than as merely unstable: the cliff makes the
    # column enormous against the residual, which is the sharper signal. What
    # the test pins is the outcome -- an FD column in use that carries no
    # usable number must be refused, by whichever class sees it first.
    assert 1 in audit.runaway_columns
    assert 1 in audit.unusable_columns, "an FD column in use must be refused"

    # And the whole point: refusing it is what keeps the fabricated interval out.
    s2 = 1e-3
    _cov, kept, _u = dc.guarded_covariance(audit.jacobian, s2,
                                           unusable_extra=audit.unusable_columns)
    _cov2, passed, _u2 = dc.guarded_covariance(audit.jacobian, s2)
    assert not np.isfinite(kept[1])
    others = [passed[i] for i in (0, 2) if np.isfinite(passed[i])]
    assert np.isfinite(passed[1]) and passed[1] < 1e-3 * min(others), \
        ("unrefused, the exploding column reports the TIGHTEST error in the "
         "table -- which is how it gets quoted")


def test_a_certified_tangent_survives_a_wobbling_secant():
    """The instability diagnostic must NOT condemn an AD column that agreed:
    two secants over different intervals of a curved function differ by the
    curvature, which is not evidence about the tangent between them."""
    x = np.array([0.4, -0.7, 0.9])
    audit = dc.audit_jacobian(_curved_residual, x, _curved_jacobian(x))
    assert audit.verdict == "verified"
    assert audit.unusable_columns == [], \
        "a verified AD Jacobian is not disqualified by FD's own movement"


def test_a_blown_up_column_does_not_make_ordinary_columns_look_absent():
    """Measured 2026-08-31: eight runaway columns near 1e11 pushed two ordinary
    columns (norms 0.02 and 2.8) below 1e-12 of the reference, which classed
    them ABSENT -- and `live = ~absent` then exempted them from the audit
    altogether, so they reached the covariance unchecked and minted half-widths
    of 6922 and 6.2e4.

    The reference is the RESIDUAL's norm, which is why this works when the
    runaways are a MAJORITY of the columns -- as they were on the real fit (8 of
    13). A first version compared each column to the column-norm median, which
    a majority moves.
    """
    x = np.array([0.0, 0.0, 0.0])

    def with_a_cliff(v):
        base = np.asarray([v[0] * 1.0, v[1] * 0.02, 0.0])
        # Column 2's secant explodes: a blow-up under the probe, not a stiff
        # parameter.
        return base + np.asarray([0.0, 0.0, np.sign(v[2]) * 2e9 * abs(v[2])])

    j_ad = np.array([[1.0, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 2e9]])
    audit = dc.audit_jacobian(with_a_cliff, x, j_ad)
    assert 0 not in audit.absent_columns, \
        "a unit-sensitivity column is not absent"
    assert 1 not in audit.absent_columns, \
        "a 0.02-sensitivity column is small, not absent"
    # And having stayed live, they were actually audited.
    live = set(range(3)) - set(audit.absent_columns)
    assert {0, 1} <= live


def test_the_runaway_reference_survives_a_majority_of_blown_up_columns():
    """The real fit had 8 of 13 columns near 1e11, so any reference computed
    FROM the columns -- max, median, any quantile below the majority -- is
    itself inflated and flags nothing. The residual's norm is the one scale in
    the problem a blown-up derivative cannot move."""
    x = np.zeros(9)
    huge = np.full(9, 2e9)
    huge[:3] = [1.0, 0.02, 2.8]          # the ordinary minority

    def blowing_up(v):
        v = np.asarray(v, dtype=float)
        return np.concatenate([huge * v, [0.5]])   # residual norm ~0.5

    j_ad = np.zeros((10, 9))
    j_ad[:9, :] = np.diag(huge)
    audit = dc.audit_jacobian(blowing_up, x, j_ad)

    for i, norm in enumerate(huge[:3]):
        assert i not in audit.absent_columns, (
            f"column {i} (norm {norm}) must stay live: it is small only "
            f"relative to columns that blew up")
    assert set(range(3, 9)) <= set(
        i for i in range(9)
        if np.linalg.norm(audit.jacobian[:, i]) > dc.RUNAWAY_RESIDUAL_FACTOR)


def test_a_curved_objective_is_not_condemned_by_its_own_curvature():
    """The 2026-08-31 regression this pins down. `AGREE_TOL` is a TANGENT test
    (how far AD sits from FD); instability is a CURVATURE measure (how far two
    secants sit from each other). Using the tangent constant as the stability
    threshold condemned every column of a fit whose instability was 0.28-1.5 --
    reporting ZERO determined parameters for a parameterisation that is an
    affine image of one reporting three.

    This fixture is strongly curved and its tangent is exactly right.
    """
    x = np.array([0.0, -0.2, 1.1])
    audit = dc.audit_jacobian(_curved_residual, x, _curved_jacobian(x))
    assert audit.fd_step_instability > 0.20, audit.fd_step_instability
    assert audit.unstable_columns == [], \
        "curvature at the audit's own steps is not instability"
    assert audit.unusable_columns == []


def test_a_column_too_large_to_be_a_derivative_is_refused_under_every_verdict():
    """Runaway columns need their own class because the instability test cannot
    see them: when both secants are huge and differ by their own size, the
    RATIO saturates near 1 and looks ordinary. Measured on the real fit --
    columns of norm 1e7 to 1e10 against a residual of 1.09, every one of them
    reporting instability ~1 and an implied FD error of 0.125."""
    x = np.zeros(3)

    def blowing_up(v):
        v = np.asarray(v, dtype=float)
        return np.asarray([v[0], 0.5 * v[1], 4e9 * v[2], 0.7])

    j_ad = np.diag([1.0, 0.5, 4e9])
    j_ad = np.vstack([j_ad, np.zeros((1, 3))])
    audit = dc.audit_jacobian(blowing_up, x, j_ad)
    assert 2 in audit.runaway_columns, "a 4e9 column against a 0.7 residual"
    assert 2 in audit.unusable_columns
    assert 0 not in audit.unusable_columns and 1 not in audit.unusable_columns


def test_a_broken_ad_column_does_not_disqualify_a_healthy_fd_one():
    """On `fd-fallback` the finite differences are what gets used, so a column
    is judged by ITS OWN magnitude in that Jacobian. Measured 2026-08-31: three
    columns of FD norm ~8-10 against a residual of 1.09, whose AD tangents had
    run away to 1e8, were refused for the AD's sake and took three determined
    parameters with them."""
    x = np.zeros(3)

    def residual(v):
        v = np.asarray(v, dtype=float)
        return np.asarray([8.0 * v[0], 9.0 * v[1], 3.0 * v[2], 0.6])

    # Column 0's AD tangent has run away; its finite differences are healthy.
    j_ad = np.zeros((4, 3))
    j_ad[0, 0], j_ad[1, 1], j_ad[2, 2] = 5e8, 9.0, 3.0
    audit = dc.audit_jacobian(residual, x, j_ad)

    assert audit.verdict == "fd-fallback", audit.verdict
    assert 0 not in audit.unusable_columns, (
        "the FD column is healthy and it is the one in use")
    assert np.linalg.norm(audit.jacobian[:, 0]) < 100


def test_guarded_covariance_takes_no_half_width_argument():
    """`determined_half_width` was in the signature and read by nothing.

    A parameter that silently does nothing is the same failure shape the rest of
    this module exists to catch: a number reaching the report without having
    been checked. It promised that a direction wider than three decades would be
    reported `inf`, and the code refused only the numerically null ones -- which
    is how a 95% "interval" hundreds of decades wide was minted and printed in
    a clamp-treatment comparison table (found 2026-09-02).

    Deleting it is the fix, not implementing it: `determined_directions` is
    where `DETERMINED_HALF_WIDTH_DECADES` belongs, and the covariance's own
    inline argument for keeping enormous-but-finite variances is the one the
    code has always followed. This test pins that they cannot drift apart again.
    """
    import inspect
    sig = inspect.signature(dc.guarded_covariance)
    assert "determined_half_width" not in sig.parameters
    assert "determined_half_width" in inspect.signature(
        dc.determined_directions).parameters

    # And the behaviour the corrected docstring now promises: a poorly
    # determined direction is finite and large, not infinite.
    # Two INDEPENDENT columns -- a multiple of the first would be exactly null,
    # which the rank test refuses for a different and correct reason.
    J = np.zeros((6, 2))
    J[:, 0] = 1.0
    J[:, 1] = 1e-4 * np.array([1., -1., 1., -1., 1., -1.])
    _cov, stderr, _u = dc.guarded_covariance(J, s2=1e-4)
    half = 1.96 * stderr[1]
    assert np.isfinite(half) and half > dc.DETERMINED_HALF_WIDTH_DECADES, \
        "the guard does not cap half-widths, and the docstring must not say it does"


def test_no_minting_path_refuses_columns_on_the_discarded_tangent():
    """Every covariance a TOOL mints must be guarded by `unusable_columns`.

    `unverifiable_columns` is a verdict about the AD tangent. On `fd-fallback`
    that tangent has been thrown away, so refusing a column on it both
    over-refuses (a column the FD numbers resolve fine) and under-refuses (a
    runaway column that IS in the matrix being inverted, which `unusable_columns`
    catches and this does not).

    This has now been wrong twice. Measured 2026-09-02 on a real run, the shipped
    wiring left under half the constants with a finite interval where
    `unusable_columns` leaves nearly all -- and its refusal set was decided by `gap_fine > 2 * gap_coarse`,
    a ratio that degenerates to noise once AD and FD are simply unrelated, which
    is the gradientless path's normal condition. That is why two fits with
    bit-identical constants and bit-identical R^2 came back with different error
    bars, and it is not something a reviewer can see.

    A source check rather than an end-to-end one because the end-to-end version
    costs a real fit per call site, and what must not regress is the wiring.
    """
    import re
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent / "src" / "tcat_fit"
    offenders = []
    # campaign.py's fit half became joint.py when the packages were laid out (2026-09-08)
    for name in ("fit.py", "axial_fit.py", "joint.py", "simultaneous_differential.py"):
        text = (src / name).read_text()
        for call in re.finditer(r"guarded_covariance\((?:[^()]|\([^()]*\))*\)", text):
            body = call.group(0)
            if "unusable_extra" not in body:
                offenders.append(f"{name}: guarded_covariance with no unusable_extra")
            elif re.search(r"unusable_extra\s*=\s*\w+\.unverifiable_columns", body):
                line = text[:call.start()].count("\n") + 1
                offenders.append(f"{name}:{line}: passes unverifiable_columns")
    assert not offenders, "\n".join(offenders)


def test_the_mask_and_the_variances_describe_the_same_free_set():
    """The mask qualifies the variances, so it must be indexed against them.

    `guarded_covariance` and `beyond_linearization` each decide which columns are
    in play. If those decisions could differ, the mask would qualify a different
    free set than the numbers it applies to -- the same class of defect as
    reading a covariance off columns the guard refused, and just as
    invisible. They share `_excluded_columns` for exactly this reason; this pins
    that they agree on a case where columns are dropped for BOTH available
    reasons at once.
    """
    rng = np.random.default_rng(11)
    J = rng.normal(size=(40, 5))
    J[:, 3] = 1e-9 * J[:, 0]            # a near-null direction
    J[:, 4] = np.inf                    # an unusable column
    s2 = 1e-4
    at_bounds = [1]

    _cov, stderr, _undet = dc.guarded_covariance(J, s2, at_bounds=at_bounds)
    mask, halves = dc.beyond_linearization(J, s2, at_bounds=at_bounds)

    assert len(mask) == len(stderr) == 5
    # Every column excluded from the covariance is excluded from the mask's
    # free set too, and reads as "not an interval" rather than as silently fine.
    assert mask[4], "an unusable column must not read as quotable"
    assert mask[1], "a parameter held at a bound must not read as quotable"
    assert not np.isfinite(stderr[4]) and not np.isfinite(stderr[1])
    # And the directions that survived are reported widest-first as evidence.
    assert halves == sorted(halves, reverse=True)


def test_a_wide_direction_is_flagged_without_destroying_the_ordering():
    """The whole point of the mask: keep the numbers, qualify them.

    Reporting `inf` for an unresolved direction loses which of two unresolved
    parameters is closer to being measurable -- the ordering a design criterion
    needs. Keeping the variance finite and flagging it separately keeps both.
    """
    J = np.zeros((8, 3))
    J[:, 0] = 1.0
    J[:, 1] = 1e-3 * np.array([1., -1, 1, -1, 1, -1, 1, -1])
    J[:, 2] = 1e-5 * np.arange(8)
    s2 = 1e-4
    _cov, stderr, _u = dc.guarded_covariance(J, s2)
    mask, halves = dc.beyond_linearization(J, s2)

    assert np.isfinite(stderr).all(), "no variance is discarded"
    assert stderr[1] < stderr[2], "the ordering between the two weak ones survives"
    assert mask[2], "the widest direction's parameter is flagged"
    assert not mask[0], "a well-determined parameter is not"
    assert max(halves) > dc.DETERMINED_HALF_WIDTH_DECADES
