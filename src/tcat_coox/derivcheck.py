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
    steps: tuple[float, float] = AUDIT_STEPS

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "jacobian_source": self.jacobian_source,
            "max_column_error": float(self.max_column_error),
            "fd_step_instability": float(self.fd_step_instability),
            "unverifiable_columns": [int(i) for i in self.unverifiable_columns],
            "disagreeing_columns": [int(i) for i in self.disagreeing_columns],
            "absent_columns": [int(i) for i in self.absent_columns],
            "steps": [float(h) for h in self.steps],
        }

    @property
    def jacobian_source(self) -> str:
        return {"verified": "ad-verified",
                "fd-fallback": "fd",
                "unverifiable": "none"}[self.verdict]


def _fd_jacobian(residual, x, h):
    x = np.asarray(x, dtype=float)
    r0 = np.asarray(residual(x))
    J = np.zeros((len(r0), len(x)))
    for j in range(len(x)):
        e = np.zeros(len(x)); e[j] = 1.0
        J[:, j] = (np.asarray(residual(x + h * e))
                   - np.asarray(residual(x - h * e))) / (2 * h)
    return J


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
    fd_fine = _fd_jacobian(residual, x_hat, h_fine)
    fd_coarse = _fd_jacobian(residual, x_hat, h_coarse)

    norm_fine = np.linalg.norm(fd_fine, axis=0)
    norm_ad = np.linalg.norm(j_ad, axis=0)
    biggest = max(float(norm_fine.max(initial=0.0)),
                  float(norm_ad.max(initial=0.0)), 1e-300)
    scale = np.maximum(np.maximum(norm_fine, norm_ad),
                       biggest * ABSENT_COLUMN_FRACTION)

    gap_fine = np.linalg.norm(j_ad - fd_fine, axis=0) / scale
    gap_coarse = np.linalg.norm(j_ad - fd_coarse, axis=0) / scale
    # Reported as a diagnostic only. It is the curvature of the objective over
    # the step, not evidence about the tangent, and it gates nothing.
    instability = (np.linalg.norm(fd_fine - fd_coarse, axis=0) / scale)

    absent = np.maximum(norm_fine, norm_ad) <= biggest * ABSENT_COLUMN_FRACTION
    agrees = gap_fine <= agree_tol
    converging = gap_fine <= CONVERGENCE_FACTOR * gap_coarse
    diverging = gap_fine > DIVERGENCE_FACTOR * gap_coarse

    live = ~absent
    certified = (agrees | converging) & live
    unverifiable = diverging & live & ~agrees
    disagreeing = live & ~certified & ~unverifiable

    max_error = float(gap_fine[live].max()) if live.any() else 0.0
    max_instability = float(instability[live].max()) if live.any() else 0.0
    columns = dict(unverifiable_columns=[int(i) for i in np.where(unverifiable)[0]],
                   disagreeing_columns=[int(i) for i in np.where(disagreeing)[0]],
                   absent_columns=[int(i) for i in np.where(absent)[0]],
                   steps=(h_fine, h_coarse))

    if live.any() and unverifiable.sum() == live.sum():
        # Nothing measurable anywhere: the objective's own noise exceeds the
        # signal at both steps, so neither derivative rule can be certified.
        return DerivativeAudit("unverifiable", j_ad, max_error,
                               max_instability, **columns)
    if disagreeing.any():
        return DerivativeAudit("fd-fallback", fd_fine, max_error,
                               max_instability, **columns)
    return DerivativeAudit("verified", j_ad, max_error, max_instability,
                           **columns)


def guarded_covariance(jacobian, s2, *, unusable_extra=(), at_bounds=(),
                       determined_half_width=DETERMINED_HALF_WIDTH_DECADES):
    """Laplace covariance restricted to the subspace the data determines.

    Returns ``(cov, stderr, undetermined_mask)``.

    A least-squares covariance is a pseudo-inverse, and a pseudo-inverse is
    silent about its own null space: it projects undetermined directions away
    and returns a variance of zero along them, so the parameter that is
    determined LEAST can be reported as the tightest. The guard therefore works
    in the singular basis. Each singular direction carries its own 95%
    half-width ``1.96 sqrt(s2)/sigma_i``; a direction whose half-width exceeds
    ``determined_half_width`` decades is not determined by this data, and any
    parameter with weight on it has unbounded marginal variance -- which is
    reported as ``inf``, never as a very large or a very small number.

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
