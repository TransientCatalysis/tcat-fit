"""Mint-time derivative audit, and a covariance that knows its own null space.

Two silent failure modes sit between a converged fit and a reported interval,
and this module is the standing detection for both.

**An unverified tangent.** A covariance is a Jacobian statement, so the
Jacobian is checked where it is used -- at the optimum, in the residual's own
units -- by asking whether central finite differences CONVERGE TOWARD it as
the step shrinks. Verdicts: ``verified`` (use AD), ``fd-fallback`` (the
finite differences converge somewhere else; the covariance is built on them,
and the report says so), ``unverifiable`` (the finite differences are noise at
both steps, so neither rule can be certified). The test is never FD against
FD: two secants over different intervals of a curved function differ from each
other by the curvature, which is a fact about the objective and not about the
tangent between them.

**A pseudo-inverse's silent projection.** ``pinv`` reports variance ZERO along
directions it drops, so on a ridged problem the least determined parameter can
come back with the tightest interval. `guarded_covariance` therefore works in
the singular basis, keeps only directions the data resolves, and reports any
parameter with weight on the rest as ``inf`` -- undetermined, stated as such.
`determined_directions` returns the constructive half: the combinations that
ARE resolved, with their widths.

Cost: 4p residual evaluations at the optimum.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: FD step pair, in the parameter's own (log10) units. Absolute, not relative:
#: log10 constants sit near zero often enough that a relative rule degenerates.
AUDIT_STEPS = (0.01, 0.03)

#: A column whose fine-step FD agrees with AD to better than this is
#: certified outright.
AGREE_TOL = 0.02

#: Refining the step must SHRINK the FD-vs-AD gap if the tangent is right:
#: central-difference truncation falls like h^2, so a 3x refinement should buy
#: ~9x. Requiring only this factor leaves generous room for the h^4 term.
#: The comparison that matters is FD-toward-AD, never FD-against-FD: two
#: secants over different intervals of a curved function differ from each
#: OTHER by the curvature, which says nothing about the tangent between them.
CONVERGENCE_FACTOR = 0.5

#: A gap that GROWS as the step shrinks is finite-difference noise, not a
#: derivative error -- nothing can be certified from such a column.
DIVERGENCE_FACTOR = 2.0

#: A column whose sensitivity is below this fraction of the largest column's
#: carries no measurable signal; rank, not the audit, is what speaks to it.
ABSENT_COLUMN_FRACTION = 1e-12

#: Instability above which the FINE-STEP finite differences are not usable as
#: numbers. Central differences truncate at O(h^2 C), and fd(h) - fd(3h) = -8h^2C,
#: so a column's implied FD error is about `instability / 8`; this limit is
#: therefore roughly a 25% error on that column, and hence on any interval read
#: from it.
#:
#: It is NOT `AGREE_TOL`. That is a tangent test -- how far AD sits from FD --
#: and this is a curvature measure. Using one constant for both was a measured
#: mistake (2026-08-31): at 0.02 it condemned every column of a perfectly
#: ordinary fit whose instability was 0.28-1.5, reporting zero determined
#: parameters for a parameterisation that is an affine image of one reporting
#: three. This module's own fixture has instability 0.42 on a CORRECT tangent,
#: which is what a curved objective looks like and must never be disqualifying.
FD_INSTABILITY_LIMIT = 2.0

#: How many times the RESIDUAL's own norm a column may reach before it is
#: disqualified as the reference for the absent test. A column is d(residual)/
#: d(parameter) over a step of one natural unit, so on any sensibly scaled
#: problem it is the same order as the residual it differentiates; a thousand
#: times larger is a trajectory that blew up under the probe, not a stiff
#: parameter.
#:
#: The residual is the reference because it is the only scale in the problem
#: that cannot be captured. An earlier version compared each column to the
#: column-norm MEDIAN, on the reasoning that no minority of blown-up columns
#: can move a median -- true, and useless here, because on the joint pulse fit
#: the runaways were a MAJORITY (8 of 13), so the median was itself ~1e11 and
#: nothing was flagged. Sensitivities span decades legitimately; residual norms
#: do not.
RUNAWAY_RESIDUAL_FACTOR = 1e3

#: The artifact-column thresholds shared by every covariance in this package.
COLUMN_SCALE_LIMIT = 1e100

#: A direction whose own 95% half-width exceeds this many decades tells us
#: nothing useful about a rate constant. This is a REPORTING threshold, used to
#: classify and to list the combinations worth quoting -- it never nulls a
#: number. A poorly determined direction still contributes a finite variance,
#: and discarding it would turn "large" into "infinite", which is a different
#: and false claim.
DETERMINED_HALF_WIDTH_DECADES = 3.0

#: What counts as numerically null: the standard rank tolerance. A direction
#: below it carries no information at any precision, so a parameter with weight
#: on it genuinely has unbounded variance -- and a pseudo-inverse would instead
#: report ZERO variance there, which is how the least determined parameter ends
#: up looking like the tightest.
RANK_RTOL = 1e-12

#: Squared weight of a parameter's own axis on the undetermined subspace above
#: which its marginal variance is unbounded. Any nonzero weight is unbounded
#: in exact arithmetic; this is the numerical threshold for "nonzero".
NULL_LEAK_TOL = 1e-6


@dataclass
class DerivativeAudit:
    """The audit's evidence, small enough to live inside every fit report."""

    verdict: str
    jacobian: np.ndarray
    max_column_error: float
    fd_step_instability: float
    unverifiable_columns: list[int] = field(default_factory=list)
    disagreeing_columns: list[int] = field(default_factory=list)
    absent_columns: list[int] = field(default_factory=list)
    #: Columns whose OWN finite differences move between the two steps by more
    #: than `AGREE_TOL`. Diagnostic when the AD Jacobian is the one in use;
    #: disqualifying when the FD Jacobian is (see `unusable_columns`).
    #: Per-column evidence, so a borderline refusal can be argued with rather
    #: than taken on trust: the finite-difference and analytic column norms, the
    #: residual norm they are judged against, and each column's instability.
    #: Small, and it is the difference between "the audit refused it" and
    #: "the audit refused it because its FD norm was 6e8 against a residual
    #: of 1.09".
    column_evidence: dict = field(default_factory=dict)
    unstable_columns: list[int] = field(default_factory=list)
    #: Columns whose norm is so far above the residual's that they cannot be a
    #: derivative of it -- a blown-up trajectory, not a sensitivity. Unusable
    #: under EVERY verdict, and the only class that separates those cleanly:
    #: their `instability` saturates near 1 (both secants are huge and differ
    #: by their own size), so the instability test alone lets them through.
    runaway_columns: list[int] = field(default_factory=list)
    steps: tuple[float, float] = AUDIT_STEPS

    @property
    def unusable_columns(self) -> list[int]:
        """Columns no covariance may be built on, given the verdict.

        The audit's job is to judge the AD tangent, and for that FD's own
        step-to-step movement is only a curvature diagnostic -- a certified AD
        column stays good next to a wobbling secant. But on `fd-fallback` the
        returned Jacobian IS the fine-step FD one, and then that wobble is
        evidence about the numbers being used: a column that moves by 1e10
        between two steps has no value at either.

        Measured 2026-08-31, the joint one-pulse fit at 13 free parameters:
        seven columns came back with scaled norms near 1e11 -- a hundredth of a
        decade in an adsorption enthalpy sends the trajectory off -- and their
        `fd_step_instability` was 2.4e10. Passed through unchecked they minted
        95% half-widths of 1e-8 to 1e-12 decades, which read as the tightest
        numbers in the report and were the least real. Absent columns are NOT
        included: a genuinely zero column is null, and the covariance's own
        rank test already reports its parameter unbounded.
        """
        bad = set(int(i) for i in self.runaway_columns)
        if self.verdict == "fd-fallback":
            # The FD Jacobian is what will be used, so what disqualifies a
            # column is ITS OWN instability. `unverifiable` is a verdict about
            # the AD tangent, which is not the Jacobian in play -- refusing on
            # it here was the second half of the same 2026-08-31 mistake, and it
            # is what took a fit from six usable columns to two.
            bad |= set(int(i) for i in self.unstable_columns)
        else:
            # AD is in use, so a column it could not certify is refused.
            bad |= set(int(i) for i in self.unverifiable_columns)
        return sorted(bad)

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "jacobian_source": self.jacobian_source,
            "max_column_error": float(self.max_column_error),
            "fd_step_instability": float(self.fd_step_instability),
            "unverifiable_columns": [int(i) for i in self.unverifiable_columns],
            "disagreeing_columns": [int(i) for i in self.disagreeing_columns],
            "absent_columns": [int(i) for i in self.absent_columns],
            "unstable_columns": [int(i) for i in self.unstable_columns],
            "runaway_columns": [int(i) for i in self.runaway_columns],
            "column_evidence": self.column_evidence,
            "unusable_columns": list(self.unusable_columns),
            "steps": [float(h) for h in self.steps],
        }

    @property
    def jacobian_source(self) -> str:
        return {"verified": "ad-verified",
                "fd-fallback": "fd",
                "unverifiable": "none"}[self.verdict]


def _fd_jacobian(residual, x, h):
    """Central differences at `x`, and the residual there.

    `r0` is returned because the runaway test needs the RESIDUAL's scale
    and this function has already paid for it -- the alternative is another
    solve, on a path that is already the expensive part of a mint.
    """
    x = np.asarray(x, dtype=float)
    r0 = np.asarray(residual(x))
    J = np.zeros((len(r0), len(x)))
    for j in range(len(x)):
        e = np.zeros(len(x)); e[j] = 1.0
        J[:, j] = (np.asarray(residual(x + h * e))
                   - np.asarray(residual(x - h * e))) / (2 * h)
    return J, r0


def audit_jacobian(residual, x_hat, j_ad, *, steps=AUDIT_STEPS,
                   agree_tol=AGREE_TOL) -> DerivativeAudit:
    """Audit an AD Jacobian against central finite differences at ``x_hat``.

    ``residual`` maps a parameter vector to the residual vector, in the SAME
    parameterisation and units the covariance will be built in -- hand it the
    optimiser's own residual closure, nothing re-derived.

    The test is CONVERGENCE TOWARD the analytic tangent, per column: a correct
    tangent is approached like h^2 as the step shrinks, so the fine-step gap
    must be either small outright or clearly smaller than the coarse-step gap.
    A gap that stays the same size under refinement means the finite
    differences are converging somewhere else -- the tangent is wrong. A gap
    that GROWS under refinement means the finite differences have hit their own
    noise floor and certify nothing either way.
    """
    j_ad = np.asarray(j_ad, dtype=float)
    h_fine, h_coarse = sorted(steps)
    fd_fine, r0_fine = _fd_jacobian(residual, x_hat, h_fine)
    fd_coarse, _r0_coarse = _fd_jacobian(residual, x_hat, h_coarse)

    norm_fine = np.linalg.norm(fd_fine, axis=0)
    norm_ad = np.linalg.norm(j_ad, axis=0)

    # "Absent" is relative to the biggest column, so the reference must not be
    # a RUNAWAY one. Measured 2026-08-31 on the joint pulse fit: eight columns
    # came back near 1e11 (a hundredth of a decade in an adsorption enthalpy
    # sends the trajectory off), and against that reference two perfectly
    # ordinary columns of norm 0.02 and 2.8 fell below 1e-12 of it and were
    # classed absent -- which EXEMPTED them from the audit entirely, since
    # `live = ~absent`, and let them through to mint 95% half-widths of 6922
    # and 6.2e4. A silent hole in the audit is worse than a wrong number.
    per_column = np.maximum(norm_fine, norm_ad)
    residual_norm = float(np.linalg.norm(r0_fine))
    ceiling = RUNAWAY_RESIDUAL_FACTOR * max(residual_norm, 1e-300)
    # Judged per Jacobian, because only one of them will be USED. A broken AD
    # column sitting beside a healthy finite-difference one must not disqualify
    # the finite-difference one: measured 2026-08-31, that cost three good
    # columns (norms 8.1, 9.7, 8.1 against a residual of 1.09) whose AD tangents
    # had run away to 1e8 and whose own secants were stable to 1%.
    runaway_ad = norm_ad > ceiling
    runaway_fd = norm_fine > ceiling
    # The ABSENT reference is a structural question -- what does a normal column
    # look like here -- so it discounts a column blown up by either measure.
    runaway = runaway_ad | runaway_fd
    reference = per_column[~runaway]
    biggest = max(float(reference.max(initial=0.0)),
                  float(per_column.max(initial=0.0)) if runaway.all() else 0.0,
                  1e-300)
    scale = np.maximum(np.maximum(norm_fine, norm_ad),
                       biggest * ABSENT_COLUMN_FRACTION)

    gap_fine = np.linalg.norm(j_ad - fd_fine, axis=0) / scale
    gap_coarse = np.linalg.norm(j_ad - fd_coarse, axis=0) / scale
    # Not evidence about the TANGENT -- two secants over different intervals of
    # a curved function differ by the curvature -- so this never condemns a
    # certified AD column. It is evidence about the SECANTS, which matters only
    # when they are the numbers in use: see `unusable_columns`.
    instability = (np.linalg.norm(fd_fine - fd_coarse, axis=0) / scale)

    absent = np.maximum(norm_fine, norm_ad) <= biggest * ABSENT_COLUMN_FRACTION
    agrees = gap_fine <= agree_tol
    converging = gap_fine <= CONVERGENCE_FACTOR * gap_coarse
    diverging = gap_fine > DIVERGENCE_FACTOR * gap_coarse

    live = ~absent
    certified = (agrees | converging) & live
    unverifiable = diverging & live & ~agrees
    disagreeing = live & ~certified & ~unverifiable

    unstable = live & (instability > FD_INSTABILITY_LIMIT)

    max_error = float(gap_fine[live].max()) if live.any() else 0.0
    max_instability = float(instability[live].max()) if live.any() else 0.0
    columns = dict(unverifiable_columns=[int(i) for i in np.where(unverifiable)[0]],
                   disagreeing_columns=[int(i) for i in np.where(disagreeing)[0]],
                   absent_columns=[int(i) for i in np.where(absent)[0]],
                   unstable_columns=[int(i) for i in np.where(unstable)[0]],
                   steps=(h_fine, h_coarse))

    evidence = {
        "residual_norm": float(residual_norm),
        "runaway_ceiling": float(ceiling),
        "norm_fd": [float(v) for v in norm_fine],
        "norm_ad": [float(v) for v in norm_ad],
        "instability": [float(v) for v in instability],
        "ad_fd_gap": [float(v) for v in gap_fine],
    }
    columns["column_evidence"] = evidence

    def _runaway_for(verdict):
        """Runaway in the Jacobian that verdict actually returns."""
        mask = runaway_fd if verdict == "fd-fallback" else runaway_ad
        return [int(i) for i in np.where(mask)[0]]

    if live.any() and unverifiable.sum() == live.sum():
        # Nothing measurable anywhere: the objective's own noise exceeds the
        # signal at both steps, so neither derivative rule can be certified.
        return DerivativeAudit("unverifiable", j_ad, max_error,
                               max_instability,
                               runaway_columns=_runaway_for("unverifiable"),
                               **columns)
    if disagreeing.any():
        return DerivativeAudit("fd-fallback", fd_fine, max_error,
                               max_instability,
                               runaway_columns=_runaway_for("fd-fallback"),
                               **columns)
    return DerivativeAudit("verified", j_ad, max_error, max_instability,
                           runaway_columns=_runaway_for("verified"), **columns)


def guarded_covariance(jacobian, s2, *, unusable_extra=(), at_bounds=()):
    """Laplace covariance restricted to the subspace the data determines.

    Returns ``(cov, stderr, undetermined_mask)``.

    A least-squares covariance is a pseudo-inverse, and a pseudo-inverse is
    silent about its own null space: it projects undetermined directions away
    and returns a variance of zero along them, so the parameter that is
    determined LEAST can be reported as the tightest. The guard therefore works
    in the singular basis, and refuses only the NUMERICALLY NULL directions
    (``RANK_RTOL``): a parameter with weight on one of those has genuinely
    unbounded variance and is reported ``inf``.

    It does NOT apply ``DETERMINED_HALF_WIDTH_DECADES``. A merely
    poorly-determined direction contributes its finite variance, however large,
    because "enormous" and "infinite" are different claims and collapsing the
    first into the second loses the ordering between them. The consequence is
    that this function can return a half-width of tens or hundreds of decades,
    which is a real output and not an interval anyone should quote: over that
    range the quadratic this is read off does not hold. Use
    ``determined_directions`` -- which is where ``DETERMINED_HALF_WIDTH_DECADES``
    lives -- for the 3-decade view, and ``fit.IDENTIFIABLE_HALF_WIDTH_DECADES``
    for the claim about a single constant.

    This paragraph exists because the docstring said the opposite for as long as
    the function has existed, while ``determined_half_width`` sat in the
    signature and was never read (found 2026-09-02, via a minted "95% interval"
    249.88 decades wide). Code and prose now agree; which convention is RIGHT is
    a separate, open question.

    Parameters listed in ``at_bounds`` are reported ``inf`` as well: at an
    active constraint the unconstrained quadratic is not the local shape of the
    objective, so a symmetric interval around the estimate has no meaning. A
    profile bound is the statement to make there.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    n_params = jacobian.shape[1]
    column_scale = np.abs(jacobian).max(axis=0, initial=0.0)
    unusable = (~np.isfinite(jacobian).all(axis=0)) | \
        (column_scale > COLUMN_SCALE_LIMIT)
    for i in unusable_extra:
        unusable[int(i)] = True
    held = np.zeros(n_params, dtype=bool)
    for i in at_bounds:
        held[int(i)] = True

    # A held parameter is NOT part of the parameter space, and zeroing its
    # column is not the same as removing it: the column stays in the
    # factorisation, and a near-null one drags the whole inverse with it.
    # Measured on the pinned B29 fit -- k5's column norm is 1e-3 against ~4
    # for the others, and leaving it in inflated k4's marginal interval by
    # 104x and the condition number by 19x. So the covariance is formed on
    # the FREE columns and scattered back.
    excluded = unusable | held
    keep_cols = np.where(~excluded)[0]
    if len(keep_cols) == 0:
        cov = np.zeros((n_params, n_params))
        return cov, np.full(n_params, np.inf), np.ones(n_params, dtype=bool)
    free_j = jacobian[:, keep_cols]
    n_free = len(keep_cols)

    _u, sigma, vt = np.linalg.svd(free_j, full_matrices=False)
    if len(sigma) < n_free:                       # fewer rows than parameters
        sigma = np.concatenate([sigma, np.zeros(n_free - len(sigma))])
        vt = np.vstack([vt, np.zeros((n_free - vt.shape[0], n_free))])

    # Numerically null directions carry no information at any precision; a
    # parameter with weight on one has unbounded variance. Every OTHER
    # direction contributes its finite variance, however large -- excluding
    # the merely poorly-determined ones would report "infinite" where the
    # truth is "enormous", and those are different claims.
    live = sigma > RANK_RTOL * max(float(sigma.max(initial=0.0)), 1e-300)
    cov_free = np.zeros((n_free, n_free))
    if live.any():
        vd = vt[live]
        cov_free = s2 * (vd.T * (1.0 / sigma[live] ** 2)) @ vd

    leak_free = (vt[~live] ** 2).sum(axis=0) if (~live).any() \
        else np.zeros(n_free)
    stderr_free = np.sqrt(np.clip(np.diag(cov_free), 0.0, np.inf))
    stderr_free[leak_free > NULL_LEAK_TOL] = np.inf

    cov = np.zeros((n_params, n_params))
    cov[np.ix_(keep_cols, keep_cols)] = cov_free
    stderr = np.full(n_params, np.inf)
    stderr[keep_cols] = stderr_free
    undetermined = np.ones(n_params, dtype=bool)
    undetermined[keep_cols] = ~np.isfinite(stderr_free)
    return cov, stderr, undetermined


def determined_directions(jacobian, s2, names,
                          determined_half_width=DETERMINED_HALF_WIDTH_DECADES):
    """The combinations the data DOES determine, widest-first.

    A ridged fit determines few individual constants and several combinations
    of them. Reporting only per-parameter intervals hides that entirely; this
    returns, per determined singular direction, its 95% half-width and the
    parameters that make it up, which is the constructive half of the same
    linear algebra.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    _u, sigma, vt = np.linalg.svd(jacobian, full_matrices=False)
    out = []
    for i, s in enumerate(sigma):
        half = 1.96 * np.sqrt(max(s2, 0.0)) / s if s > 0 else np.inf
        if not np.isfinite(half) or half > determined_half_width:
            continue
        weights = vt[i] ** 2
        order = np.argsort(weights)[::-1]
        out.append({
            "half_width_decades": float(half),
            "loading": [(str(names[j]), float(vt[i][j])) for j in order
                        if weights[j] > 0.02],
        })
    return sorted(out, key=lambda d: -d["half_width_decades"])
