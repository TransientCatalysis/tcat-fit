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

#: How decisively the residual must prefer one Jacobian before the winner's own
#: column rules are trusted. Below this the verdict is `arbitration-tied` and the
#: refusals are the UNION of what either side would refuse.
#:
#: The cliff this removes was measured 2026-09-04 on a real run. Two calibrations
#: of the same run scored AD and FD within a few percent of each other in the
#: deciding quantity and landed on opposite verdicts. Those
#: verdicts refuse different column sets (`fd-fallback` drops FD's unstable
#: columns; `ad-arbitrated` drops only runaways), so the reported median interval
#: came out a tenth of a decade one way and tens of decades the other, and the paired clamp
#: comparison read a treatment effect that was entirely this coin flip.
#: A near-tie means the residual does not know which linearisation is right, and
#: the safe reading of "do not know" is neither side's permissions.
ARBITER_DECISIVE_RATIO = 1.5

#: How many of the stiffest live directions the residual-rise arbiter scores.
#: These are the directions that set the TIGHT intervals, which is where a
#: Jacobian scale error does its damage; the flat ones are already handled by
#: the width guards. Four keeps the arbiter at ~16 residual evaluations.
ARBITER_DIRECTIONS = 4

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
        if self.verdict == "ad-arbitrated":
            # The arbitration already ruled, and it ruled on evidence these
            # per-column flags do not have: the residual itself. Every one of
            # them -- `unverifiable`, `disagreeing`, `unstable` -- is computed
            # from the finite differences, and this verdict exists precisely
            # because those finite differences were found to be the broken side.
            # Refusing AD columns on their say-so would undo the arbitration
            # with the evidence it overruled. Runaway columns still go, since
            # that test is a magnitude check on the AD column itself.
            return sorted(bad)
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
                "ad-arbitrated": "ad-residual-arbitrated",
                "fd-fallback": "fd",
                "unverifiable": "none"}[self.verdict]


def _fd_jacobian(residual, x, h, evaluate=None):
    """Central differences at `x`, and the residual there.

    `r0` is returned because the runaway test needs the RESIDUAL's scale
    and this function has already paid for it -- the alternative is another
    solve, on a path that is already the expensive part of a mint.

    ``evaluate(points)`` evaluates the residual at a list of points and returns
    the residuals in point order -- `tcat_fit.parallel.evaluator`, which runs
    them in a worker pool. The 2p + 1 evaluations are independent, so the
    arithmetic is the serial loop's exactly; only the wall time moves (57-70 s
    per audit on the joint fit, 2026-10-16).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    points = [x]
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        points += [x + h * e, x - h * e]
    rs = [np.asarray(r) for r in (evaluate(points) if evaluate is not None
                                  else [residual(p) for p in points])]
    r0 = rs[0]
    J = np.zeros((len(r0), n))
    for j in range(n):
        J[:, j] = (rs[1 + 2 * j] - rs[2 + 2 * j]) / (2 * h)
    return J, r0


def audit_jacobian(residual, x_hat, j_ad, *, steps=AUDIT_STEPS,
                   agree_tol=AGREE_TOL, evaluate=None) -> DerivativeAudit:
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
    fd_fine, r0_fine = _fd_jacobian(residual, x_hat, h_fine, evaluate)
    fd_coarse, _r0_coarse = _fd_jacobian(residual, x_hat, h_coarse, evaluate)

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
    # Exactly rounded (parallel.sum_of_squares): `r0_fine` may have come back
    # from a worker, and a BLAS norm's last bit follows the buffer's alignment.
    from .parallel import sum_of_squares as _ssq
    residual_norm = float(np.sqrt(_ssq(r0_fine)))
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
        # ASK THE FUNCTION, not the other estimator.
        #
        # AD-versus-FD agreement can only ever say the two differ; it cannot say
        # WHICH is wrong, and this path assumed the finite differences. On the
        # gradientless integrator that assumption is backwards. Measured
        # 2026-09-04 on a real run: FD column norms fall monotonically toward AD as
        # the step grows, reaching it only at steps larger than either audit
        # step, so BOTH audit steps sit inside the integrator's
        # micro-discontinuity regime and both FD estimates
        # are inflated several-fold. The audit therefore found a disagreement it had
        # manufactured, adopted the contaminated Jacobian, and discarded the
        # correct one -- minting intervals ~5x too tight at three of the five
        # temperatures, and convicting AD because FD was the referee.
        #
        # The residual is the arbiter that cannot be fooled that way: whichever
        # Jacobian's own quadratic actually predicts the rise in the objective is
        # the one describing this function. Widening the steps would only move
        # the arbitrary choice, since the norms have still not converged at 0.1.
        n_res = len(r0_fine)
        n_par = j_ad.shape[1]
        rss0 = _ssq(r0_fine)                 # exactly rounded: r0_fine may be a worker's
        s2_hat = rss0 / max(n_res - n_par, 1)
        ad_score = rise_score(residual, x_hat, j_ad, s2_hat, rss0)
        fd_score = rise_score(residual, x_hat, fd_fine, s2_hat, rss0)
        evidence["rise_score_ad"] = float(ad_score)
        evidence["rise_score_fd"] = float(fd_score)

        def _off(score):
            """Distance from a perfect quadratic, symmetric in log."""
            if not np.isfinite(score) or score <= 0:
                return np.inf
            return abs(np.log(score))

        if np.isinf(_off(fd_score)) and np.isinf(_off(ad_score)):
            return DerivativeAudit("unverifiable", j_ad, max_error,
                                   max_instability,
                                   runaway_columns=_runaway_for("unverifiable"),
                                   **columns)
        # A NEAR-TIE IS NOT A SELECTION. See ARBITER_DECISIVE_RATIO: when the two
        # scores sit within that factor the residual has not distinguished them,
        # and granting the nominal winner its own permissive column rules turns a
        # 3% difference into an order of magnitude in every reported width.
        decisive = (max(_off(ad_score), _off(fd_score))
                    >= np.log(ARBITER_DECISIVE_RATIO) + min(_off(ad_score),
                                                            _off(fd_score)))
        if not decisive:
            # A TIE FALLS BACK TO THE BEHAVIOUR THAT PRE-DATES THE ARBITER.
            # This branch only ever PROMOTES the AD tangent, and only when the
            # residual decisively prefers it; anything short of that keeps
            # `fd-fallback` with all of its column rules intact.
            #
            # The first version of the tie invented a third column rule, and
            # inventing one was the mistake. The two confident verdicts refuse
            # different sets for good reasons -- `fd-fallback` drops FD's
            # unstable columns because those ARE the numbers in use, while
            # `ad-arbitrated` drops only runaways because every other flag comes
            # from the finite differences it overruled -- so a near-tie that
            # picked the permissive set turned a 3% difference in evidence into
            # an order of magnitude in every width. Measured 2026-09-04: two
            # calibrations of ONE run scored AD and FD within a few percent,
            # landed on opposite verdicts, and reported median intervals two
            # orders of magnitude apart. Falling back needs
            # no new rule and cannot regress anything that worked before.
            return DerivativeAudit("fd-fallback", fd_fine, max_error,
                                   max_instability,
                                   runaway_columns=_runaway_for("fd-fallback"),
                                   **columns)
        if _off(ad_score) < _off(fd_score):
            return DerivativeAudit("ad-arbitrated", j_ad, max_error,
                                   max_instability,
                                   runaway_columns=_runaway_for("verified"),
                                   **columns)
        return DerivativeAudit("fd-fallback", fd_fine, max_error,
                               max_instability,
                               runaway_columns=_runaway_for("fd-fallback"),
                               **columns)
    return DerivativeAudit("verified", j_ad, max_error, max_instability,
                           runaway_columns=_runaway_for("verified"), **columns)


def rise_score(residual, x_hat, jacobian, s2, rss0, *,
               n_dirs=ARBITER_DIRECTIONS):
    """How well a Jacobian's own quadratic predicts the residual it approximates.

    Along a singular direction of ``jacobian`` with singular value sigma,
    stepping out by t raises the residual sum of squares by exactly
    ``(sigma * t)**2`` if the linearisation is right. So step there and divide.
    A score of 1 is a Jacobian whose quadratic is exact over its own 95%
    half-width; below 1 it OVERSTATES sensitivity and its intervals are too
    tight; above 1 it understates, which is merely conservative.

    Returned as the median over the stiffest live directions, because one
    direction can cross a micro-discontinuity and jump.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    x_hat = np.asarray(x_hat, dtype=float)
    # A NON-FINITE JACOBIAN IS AN ANSWER, NOT AN EXCEPTION.
    #
    # LAPACK raises "SVD did not converge" on a matrix containing NaN or inf,
    # and this is called from `audit_jacobian` AFTER the fit has completed --
    # so the crash destroys a finished optimum and reports nothing about why.
    # It arrives routinely rather than exceptionally: the FD probe steps
    # 0.01-0.03 decades, which at these optima is far enough to leave the region
    # where the model integrates, and the probe columns come back non-finite.
    # Reported 2026-09-06 from an axial-bed session, where it took down two
    # error-controlled fits and a long-running cell, and where it turned out to be
    # the mechanism behind every "non-finite Jacobian" verdict that campaign had
    # recorded.
    #
    # NaN is the right value rather than a raise or a zero: `_off()` in the
    # arbiter maps a non-finite score to infinite distance, so the side whose
    # probe left the domain simply loses the arbitration to the side that did
    # not -- which is the correct outcome, and is exactly the case where the
    # analytic tangent is fine and only the finite differences failed.
    if not np.isfinite(jacobian).all():
        return float("nan")
    _u, sigma, vt = np.linalg.svd(jacobian, full_matrices=False)
    top = float(sigma.max(initial=0.0))
    live = np.where(sigma > RANK_RTOL * max(top, 1e-300))[0][:n_dirs]
    if len(live) == 0:
        return float("nan")
    root_s2 = np.sqrt(max(float(s2), 0.0))
    scores = []
    for i in live:
        t = 1.96 * root_s2 / sigma[i]
        step = t * vt[i]
        got = []
        for sign in (+1.0, -1.0):
            r = np.asarray(residual(x_hat + sign * step), dtype=float)
            from .parallel import sum_of_squares as _ssq_
            value = _ssq_(r)                 # exactly rounded, like every reported sum of squares
            got.append(value - rss0 if np.isfinite(value) else np.inf)
        predicted = (sigma[i] * t) ** 2
        if predicted > 0:
            scores.append(min(got) / predicted)
    return float(np.median(scores)) if scores else float("nan")


def _excluded_columns(jacobian, unusable_extra, at_bounds):
    """The columns a covariance must not be formed on, and those merely held.

    Shared by `guarded_covariance` and `beyond_linearization` so the two cannot
    disagree about which columns are in play -- if they did, the mask would be
    indexed against a different free set than the variances it qualifies, which
    is the same class of defect as reading a covariance off columns the guard
    refused.
    """
    n_params = jacobian.shape[1]
    column_scale = np.abs(jacobian).max(axis=0, initial=0.0)
    unusable = (~np.isfinite(jacobian).all(axis=0)) | \
        (column_scale > COLUMN_SCALE_LIMIT)
    for i in unusable_extra:
        unusable[int(i)] = True
    held = np.zeros(n_params, dtype=bool)
    for i in at_bounds:
        held[int(i)] = True
    return unusable, held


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
    unusable, held = _excluded_columns(jacobian, unusable_extra, at_bounds)

    # A held parameter is NOT part of the parameter space, and zeroing its
    # column is not the same as removing it: the column stays in the
    # factorisation, and a near-null one drags the whole inverse with it.
    # Measured on a pinned fit -- the held constant's column norm was thousands
    # of times smaller than the others', and leaving it in inflated another
    # constant's marginal interval a hundredfold and the condition number
    # more than tenfold. So the covariance is formed on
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


def beyond_linearization(jacobian, s2, *, unusable_extra=(), at_bounds=(),
                         determined_half_width=DETERMINED_HALF_WIDTH_DECADES,
                         weight_tol=NULL_LEAK_TOL):
    """Which parameters lean on a direction the local quadratic does not describe.

    The COMPANION to `guarded_covariance`, and deliberately not folded into it.
    That function answers *what is the variance*; this one answers *may that
    variance be quoted as an interval*. They are different claims, and
    collapsing them into one number is what put a 249.88-decade figure in a
    results table and a gain of 4.8e9 in a design report.

    Keeping the variance finite preserves two things `inf` destroys: the
    ORDERING between two unresolved parameters, which is what tells you which is
    closest to being measurable; and the ability to build a design target
    subspace, which needs numbers rather than infinities. Keeping the mask
    beside it means no consumer has to infer the verdict from the magnitude.

    **Why a threshold in decades at all.** The covariance is a quadratic
    approximation, and on this problem its measured validity radius is
    HUNDREDTHS of a decade -- the soft Jacobian columns move by tens of per cent
    between finite-difference steps of 0.01 and 0.03 (2026-08-29 audit). A
    half-width of three decades is already a factor of 1e6 in the rate constant,
    so a direction wider than that is not a wide interval; it is the
    linearisation reporting outside its own domain. The default is generous on
    purpose: it is the point past which the number is certainly meaningless, not
    the point past which it is doubtful.

    The test is per DIRECTION and inherited by every parameter with weight on
    it, mirroring the null-space leak rule -- a parameter can carry a modest
    marginal while leaning on a direction that is not there, and a per-parameter
    width test would pass it.

    Returns ``(mask, half_widths)``: a boolean over all parameters, and the 95%
    half-width of every live singular direction, widest first, for the report.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    n_params = jacobian.shape[1]
    unusable, held = _excluded_columns(jacobian, unusable_extra, at_bounds)
    excluded = unusable | held
    keep_cols = np.where(~excluded)[0]
    mask = excluded.copy()
    if len(keep_cols) == 0:
        return mask, []

    free_j = jacobian[:, keep_cols]
    _u, sigma, vt = np.linalg.svd(free_j, full_matrices=False)
    n_free = len(keep_cols)
    if len(sigma) < n_free:
        sigma = np.concatenate([sigma, np.zeros(n_free - len(sigma))])
        vt = np.vstack([vt, np.zeros((n_free - vt.shape[0], n_free))])

    live = sigma > RANK_RTOL * max(float(sigma.max(initial=0.0)), 1e-300)
    root_s2 = np.sqrt(max(float(s2), 0.0))
    half = np.where(live, 1.96 * root_s2 / np.where(live, sigma, 1.0), np.inf)

    # A direction is refused when it is null (no information at any precision)
    # or wider than the quadratic can describe. Both are "not an interval"; only
    # the first is "no information".
    refused = (~live) | (half > determined_half_width)
    if refused.any():
        leak = (vt[refused] ** 2).sum(axis=0)
        mask[keep_cols] |= leak > weight_tol
    return mask, [float(h) for h in np.sort(half[live])[::-1]]


#: Roundoff allowance on the rise, as a fraction of the residual sum of squares.
#:
#: THE THRESHOLD IS ZERO, and that is a measured decision. A fractional cutoff
#: was tried first -- refuse a direction climbing at less than a quarter of the
#: predicted rate -- and it refused three of the four constants whose profiles
#: came back BOUNDED AND NARROW (linearised and profile half-widths both
#: well under a fifth of a decade), a high false-refusal rate. The reason is
#: specific and worth keeping: this objective's quadratic validity radius is
#: HUNDREDTHS of a decade while its genuine half-widths are TENTHS, so the
#: function is legitimately non-quadratic over the width being claimed and still
#: perfectly well bounded there. A slow rise is evidence about curvature, not
#: about whether a bound exists. What survives is the statement that cannot be
#: argued with -- the residual does not rise at all -- and everything above it is
#: reported as a number and refused by nobody.
RISE_NOISE_FRACTION = 1e-9


def quadratic_validity(residual, theta, jacobian, s2, *, unusable_extra=(),
                       at_bounds=(), evaluate=None):
    """Does the residual rise over the width each PARAMETER claims for itself?

    THE HALF `beyond_linearization` CANNOT SEE, and the more dangerous half.
    That function refuses a direction whose half-width is ENORMOUS -- the
    linearisation reporting from outside its own domain, loudly. This one
    refuses a parameter whose half-width is SMALL and wrong, which reads as a
    good result and therefore ships.

    Measured 2026-09-04 on real data, and it is why this exists. Two fits of the
    same mechanism to the same campaign, differing only in a calibration floor,
    landed many decades apart in one constant at residuals whose ratio sat inside
    the F-form 95% threshold, so each point sits in the other's
    confidence region and neither is the better fit. One reported the constant
    unbounded. The other reported a 95% interval of hundredths of a decade, which
    cannot be true of a parameter that moves many decades for no loss of fit:
    wrong by orders of magnitude, and every existing guard passed it, because nothing checked the
    quadratic against the function it approximates.

    THE TEST IS PER PARAMETER, AND CONDITIONAL. Both choices are measured.

    *Per parameter*, because the obvious design -- walk the Jacobian's singular
    directions and let every parameter with weight on a bad one inherit the
    refusal, as `beyond_linearization` does -- has a high false-refusal rate
    here. One flat direction condemns everything with any weight on it, and on
    one real run that discarded three constants, all three of whose profiles
    came back BOUNDED AND NARROW.
    A gate that refuses three real intervals to catch one fake one is not a gate.

    *Conditional* -- every other parameter held while this one moves -- because
    that is the direction of the inequality that makes the test sound. A profile
    re-optimises the others and can only lower the residual, so
    ``RSS_profile <= RSS_conditional``. If the CONDITIONAL slice does not rise,
    the profile cannot either, and the claimed bound does not exist. The
    converse does not hold, which is exactly why this is a necessary condition
    and a profile remains the sufficient one.

    So: step each parameter by its own 95% half-width, holding the rest, and
    require the residual to rise at all. Two residual evaluations per parameter.
    Everything between "does not rise" and "rises as predicted" is reported as a
    number and refused by nobody -- this objective's quadratic validity radius is
    hundredths of a decade while its genuine half-widths are tenths, so a slow
    rise is evidence about curvature, not about whether a bound exists.

    Returns ``(mask, rises)`` -- refusals over all parameters, and the measured
    rise divided by what the quadratic predicts, per parameter, for the report.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    theta = np.asarray(theta, dtype=float)
    unusable, held = _excluded_columns(jacobian, unusable_extra, at_bounds)
    excluded = unusable | held
    mask = excluded.copy()
    keep_cols = np.where(~excluded)[0]
    rises = [float("nan")] * len(theta)
    if len(keep_cols) == 0:
        return mask, rises

    # The marginal half-widths the report will quote, on the same columns the
    # covariance is built from -- so this judges the numbers actually shipped.
    covariance, _stderr, _artifact = guarded_covariance(
        jacobian, s2, unusable_extra=unusable_extra, at_bounds=at_bounds)
    variance = np.diag(np.asarray(covariance, dtype=float))

    from .parallel import sum_of_squares as _ssq     # exactly rounded; see audit_jacobian
    r0 = np.asarray(residual(theta), dtype=float)
    rss0 = _ssq(r0)
    noise = RISE_NOISE_FRACTION * max(rss0, 0.0)
    # The 2 evaluations per parameter are independent: gathered first, run
    # through ``evaluate`` (a worker pool, or the serial loop), then judged in
    # parameter order with the arithmetic unchanged.
    todo, points = [], []
    for j in keep_cols:
        v = float(variance[j]) if j < len(variance) else np.inf
        if not np.isfinite(v) or v <= 0:
            continue                  # already unbounded; not this test's job
        half = 1.96 * np.sqrt(v)
        todo.append((j, half))
        for sign in (+1.0, -1.0):
            step = np.zeros_like(theta)
            step[j] = sign * half
            points.append(theta + step)
    rs = evaluate(points) if evaluate is not None else [residual(p) for p in points]
    for i, (j, half) in enumerate(todo):
        got = []
        for r in rs[2 * i: 2 * i + 2]:
            value = _ssq(np.asarray(r, dtype=float))
            got.append(value - rss0 if np.isfinite(value) else np.inf)
        # An interval is TWO-sided: a parameter flat on one side is unbounded on
        # that side however steeply it climbs on the other.
        worst = min(got)
        # What the quadratic promises over one MARGINAL half-width along a
        # coordinate is the conditional curvature (J^T J)_jj times half^2 --
        # not the 1.96^2 s^2 that holds along a singular direction.
        gram_jj = float(jacobian[:, j] @ jacobian[:, j])
        predicted = gram_jj * half ** 2
        rises[j] = float(worst / predicted) if predicted > 0 else float("inf")
        if worst <= noise:
            mask[j] = True
    return mask, rises


#: A singular value below this fraction of the leading one is a flat direction.
#: Matches the cut the axial-bed workflow's geometry report uses, so the two
#: reactor models describe their manifolds on the same scale. Since 2026-10-11 it
#: is applied to the COLUMN-SCALED spectrum (see `solution_geometry`); the
#: unscaled one is still reported, as `singular_values_relative_unscaled`.
FLAT_DIRECTION_CUT = 0.05

#: The rank is ROBUST when the singular values across the cut are at least this
#: far apart. On one joint fit the two values straddling the cut were within a
#: factor of two of each other and the rank flipped between machines; where the
#: rank was stable the gap at the cut was several-fold.
RANK_GAP_MIN = 3.0

#: Below this relative singular value a direction is NUMERICALLY null: under
#: sqrt(machine epsilon), double precision on J^T J cannot resolve it, and where an
#: optimiser stops along it is set by last-bit arithmetic (#28: four or five of
#: fourteen such directions, sigma_min / sigma_max ~ 1e-22).
NUMERICALLY_NULL = float(np.sqrt(np.finfo(float).eps))

#: A parameter within this fraction of its box width of a bound is reported as
#: NEAR it, whether or not it is close enough (the fitters' absolute 1e-3) to be
#: held there. #28: `log10_scale` sat on its bound on x86 and just off it on the
#: laptop, and that discrete difference renormalised the whole spectrum.
NEAR_BOUND_FRACTION = 0.01


def solution_geometry(jacobian, s2, names, *, unusable_extra=(), at_bounds=(),
                      flat_cut=FLAT_DIRECTION_CUT, theta=None, lower=None, upper=None):
    """The local manifold structure at a solution -- computed ONCE, here.

    WHY THIS EXISTS AS ONE FUNCTION. Until 2026-09-07 the fit and the design each
    decided independently which directions the data does not resolve, by
    different criteria, and they disagreed. Measured on the same optimum and the
    same Jacobian: the fit's orthogonalisation called `dSact_k4`, `dSact_k5` and
    `dS_CO2*` unrankable, while the design's leave-out named `dSact_k2`,
    `dSact_k4` and `dHact_k4`. One name in common out of six -- and `dS_CO2*`,
    which the fit says has no sensitivity at ANY position, was simultaneously one
    of the design's eight Ds targets. The design was optimising to shrink a
    direction the fit already knew was absent. It reached the right answer for
    that target by an independent route, which is luck rather than soundness.

    So: the geometry is a property of (model, data, theta-hat). It is computed
    at fit time, recorded in the fit artifact, and CONSUMED by the design. The
    design's own geometry -- at candidate data, which is a different object and
    genuinely its work -- is computed there and nowhere else.

    `free` is the set both must agree on: columns the guard kept and that carry
    sensitivity. It is deliberately NOT the Yao ranking's cutoff, which is a
    sequential ordering answering a different question (which parameter to add
    next), and which stays reported alongside rather than folded in. One free
    set, two readings of order.

    THE RANK IS COLUMN-SCALED (2026-10-11). It used to
    be read off the raw spectrum relative to sigma_max, so it moved whenever one
    dominant column entered or left the free set: `log10_scale` landing on its
    bound on one machine (and so being held) lifted sigma_2/sigma_max several-fold
    and the rank by two, with predictions equal to five digits. Each free
    column is now scaled to unit norm before the decomposition, so no single
    column sets the scale for the rest; `flat_directions` are mapped back to
    parameter space (J D^-1 v = 0 means J (D^-1 v) = 0), so a loading still
    reads as "these constants trade off". Reported beside the rank: the gap
    across the cut and `rank_robust`, the count of numerically null directions,
    and (given `theta`, `lower`, `upper` in the same column order) every
    parameter near a bound, held or not.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    names = list(names)
    unusable, held = _excluded_columns(jacobian, unusable_extra, at_bounds)
    excluded = unusable | held
    norms = np.linalg.norm(np.where(np.isfinite(jacobian), jacobian, 0.0), axis=0)
    # A column is NULL when it is numerically zero RELATIVE to the largest kept
    # column, not only when it is exactly zero. Scaling a column of norm 1e-13
    # to unit norm magnifies its last-bit noise to order one, and mapping a flat
    # direction back to parameter space divides by that norm: on a six-run
    # synthetic fit one such column (a reverse constant the data never saw) read
    # as the whole of BOTH flat directions, `{k_2: -1}` twice, while the
    # covariance showed the real ridge, k1 against k_1 at correlation 1.
    kept_norms = [norms[j] for j in range(jacobian.shape[1]) if not excluded[j]]
    reference = max(kept_norms, default=0.0)
    null = (norms <= 0.0) | (norms <= NUMERICALLY_NULL * reference)
    free = [j for j in range(jacobian.shape[1]) if not excluded[j] and not null[j]]

    report = {
        "free": [names[j] for j in free],
        "refused_by_guard": [names[j] for j in range(len(names)) if excluded[j]],
        "null_columns": [names[j] for j in range(len(names)) if null[j]],
        "flat_cut": float(flat_cut),
        "rank_basis": "column-scaled",
    }
    if theta is not None and lower is not None and upper is not None:
        report["near_bounds"] = _near_bounds(names, theta, lower, upper, held)
    if len(free) < 2:
        report.update(rank=len(free), n_flat=0, singular_values_relative=[],
                      flat_directions=[],
                      note="fewer than two informative directions; no manifold to describe")
        return report

    block = jacobian[:, free]
    if not np.isfinite(block).all():
        # Cannot decompose it, and saying so beats raising out of a completed
        # fit -- the same LAPACK hazard `rise_score` carries.
        report.update(rank=0, n_flat=0, singular_values_relative=[],
                      flat_directions=[],
                      note="the free block is not finite; no decomposition possible")
        return report

    scale = norms[free]
    _u, sigma, vt = np.linalg.svd(block / scale, full_matrices=False)
    top = float(sigma[0]) if len(sigma) and sigma[0] > 0 else 0.0
    rel = (sigma / top) if top > 0 else np.zeros_like(sigma)
    flat = rel < flat_cut
    rank = int((~flat).sum())
    raw = np.linalg.svd(block, compute_uv=False)
    gap = float(rel[rank - 1] / rel[rank]) if 0 < rank < len(rel) and rel[rank] > 0 else float("inf")
    directions = [{names[free[i]]: round(float(w), 3) for i, w in enumerate(v) if abs(w) > 0.2}
                  for v in flat_basis(vt[np.where(flat)[0]], scale)]
    report.update(
        rank=rank,
        n_flat=int(flat.sum()),
        singular_values_relative=[float(v) for v in rel],
        singular_values_relative_unscaled=[float(v) for v in raw / raw[0]] if raw[0] > 0 else [],
        gap_ratio=gap,
        rank_robust=bool(gap >= RANK_GAP_MIN),
        n_numerically_null=int((rel < NUMERICALLY_NULL).sum()),
        # WHAT each flat direction is made of, which is the part a reader can
        # act on: "these three constants trade off against each other" is a
        # statement about the chemistry, where "the rank is 5" is not.
        flat_directions=directions,
    )
    return report


def flat_basis(flat_rows, scale):
    """A readable basis of the flat subspace, in parameter space, one row per direction.

    The flat singular vectors span the subspace but their ORIENTATION inside it is
    a rotation, not a fact (a near-degenerate pair mixes freely), and
    each one mapped back to parameter space (`v / scale`, since J D^-1 v = 0 means
    J (D^-1 v) = 0) can be dominated by the same small-norm column. Read one at a
    time, two directions then say the same thing. So the subspace is re-expressed
    in reduced form: pivot parameters are chosen by column-pivoted QR, and each
    direction carries a unit loading on its own pivot and zero on every other
    pivot -- distinct by construction, and as sparse as the subspace allows (a
    pure ridge `k1 + k_1` reads as exactly that). Each row is then scaled to a
    largest loading of one, as before.
    """
    flat_rows = np.atleast_2d(np.asarray(flat_rows, dtype=float))
    if flat_rows.size == 0:
        return []
    basis = flat_rows / np.asarray(scale, dtype=float)    # back to parameter space
    m = basis.shape[0]
    # Column-pivoted Householder QR of basis (m x p): the first m pivots are the
    # parameters with the largest independent loadings on the subspace.
    from scipy.linalg import qr
    _q, _r, pivots = qr(basis, mode="economic", pivoting=True)
    pivots = list(pivots[:m])
    reduced = np.linalg.solve(basis[:, pivots], basis)  # unit at its pivot, 0 at the others
    out = []
    for row in reduced:
        peak = float(np.max(np.abs(row)))
        out.append(row / peak if peak > 0 else row)
    return out


def _near_bounds(names, theta, lower, upper, held, fraction=NEAR_BOUND_FRACTION):
    """Every parameter within `fraction` of its box width of a bound, held or not."""
    out = []
    for j, (n, v, lo, hi) in enumerate(zip(names, theta, lower, upper)):
        v, lo, hi = float(v), float(lo), float(hi)
        width = hi - lo
        if not (np.isfinite(width) and width > 0):
            continue
        side, gap = ("lower", v - lo) if v - lo <= hi - v else ("upper", hi - v)
        if gap / width <= fraction:
            out.append({"parameter": n, "bound": side, "fraction": float(gap / width),
                        "held": bool(held[j])})
    return out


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
    # Same LAPACK hazard as `rise_score`, and the same resolution: a direction
    # cannot be reported from a matrix with a non-finite entry, and saying so
    # beats raising out of a completed fit. Callers already treat an empty list
    # as "no determined directions", which is the honest reading here.
    if not np.isfinite(jacobian).all():
        return []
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


# ------------------------------------------------- the curvature certificate

#: A direction whose exact curvature is below this fraction of its Gauss-Newton
#: curvature is flagged: the residual-curvature term the covariance drops is
#: eating the interval's basis. Below zero it is a saddle or a ridge, and no
#: interval exists there whatever the Jacobian says.
CURVATURE_AGREEMENT = 0.5


def curvature_certificate(hessian, jacobian, s2, names, *, unusable_extra=(), at_bounds=(),
                          flat_cut=FLAT_DIRECTION_CUT) -> dict:
    """Does the EXACT Hessian carry the curvature the Gauss-Newton one quotes?

    Every interval this tree reports is Laplace on ``J^T J``: the exact
    Hessian of ``0.5 sum r^2`` is ``J^T J + sum_i r_i grad^2 r_i``, and the
    covariance drops the second term. That is exact only where the residuals
    are small or the model is linear, and on these fits the residuals are
    model mismatch at R^2 ~ 0.94, not noise. Measured 2026-09-29: the shooting
    integrator is second-order differentiable through its implicit steps
    (forward-over-forward through `custom_root`, FD-checked to 1e-9), so the
    exact Hessian costs one such pass and this function reads it against the
    Gauss-Newton one direction by direction -- the half of the narrow-and-wrong
    question that no finite-step rise test sees, because it is about the CURVATURE the interval
    stands on, not about whether the residual rises.

    Per live singular direction ``v`` of the kept Jacobian columns (widest
    first, as `solution_geometry` orders them): ``ratio = v^T H v / v^T J^T J v``.
    One is a linear model; well below one says the quoted interval is too
    narrow; negative says the point is not a minimum along ``v``. The report
    also carries the smallest eigenvalue of the exact Hessian on the kept
    columns and which parameters lean on a flagged direction.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    names = list(names)
    unusable, held = _excluded_columns(jacobian, unusable_extra, at_bounds)
    excluded = unusable | held
    norms = np.linalg.norm(np.where(np.isfinite(jacobian), jacobian, 0.0), axis=0)
    keep = [j for j in range(jacobian.shape[1]) if not excluded[j] and norms[j] > 0.0]
    report = {"kept": [names[j] for j in keep], "agreement_cut": float(CURVATURE_AGREEMENT)}
    if len(keep) < 1 or not np.isfinite(hessian[np.ix_(keep, keep)]).all():
        report.update(ratios=[], min_eigenvalue=None, flagged=[], negative=[],
                      note="no finite curvature to certify")
        return report
    jk = jacobian[:, keep]
    hk = hessian[np.ix_(keep, keep)]
    gn = jk.T @ jk
    _u, sigma, vt = np.linalg.svd(jk, full_matrices=False)
    top = float(sigma[0]) if sigma[0] > 0 else 0.0
    ratios, flagged, negative = [], [], []
    for k in range(len(sigma)):
        v = vt[k]
        gn_curv = float(v @ gn @ v)
        ex_curv = float(v @ hk @ v)
        ratio = ex_curv / gn_curv if gn_curv > 0 else float("nan")
        live = top > 0 and sigma[k] / top >= flat_cut
        ratios.append({"direction": k, "singular_value_relative": float(sigma[k] / top) if top else 0.0,
                       "ratio_exact_over_gauss_newton": float(ratio), "live": bool(live),
                       "loadings": {names[keep[i]]: round(float(w), 3)
                                    for i, w in enumerate(v / np.max(np.abs(v))) if abs(w) > 0.2}})
        if live and np.isfinite(ratio) and ratio < CURVATURE_AGREEMENT:
            flagged.append(k)
        if live and np.isfinite(ratio) and ratio < 0.0:
            negative.append(k)
    eig = np.linalg.eigvalsh(0.5 * (hk + hk.T))
    leaning = sorted({names[keep[i]] for k in flagged
                      for i, w in enumerate(vt[k] / np.max(np.abs(vt[k]))) if abs(w) > 0.2})
    report.update(ratios=ratios, min_eigenvalue=float(eig.min()),
                  flagged=[int(k) for k in flagged], negative=[int(k) for k in negative],
                  parameters_on_flagged_directions=leaning,
                  note=("the exact Hessian agrees with Gauss-Newton on every live direction"
                        if not flagged else
                        f"{len(flagged)} live direction(s) carry less than {CURVATURE_AGREEMENT:g} "
                        "of the Gauss-Newton curvature; intervals leaning on them are too narrow"
                        + (f", and {len(negative)} of them are not minima" if negative else "")))
    return report
