"""Mint-time derivative audit: no uncertainty product on an unverified Jacobian.

Why this module exists, in one measured sentence: on 2026-08-29 the axial
path's AD Jacobian was found to carry ~3e-2 absolute error at a saturated
optimum -- soft columns 270-660% wrong, the smallest singular value fabricated
40x too small, linearized half-widths wrong by two orders of magnitude -- and
nothing in the tree noticed, because the covariance recipe trusted whatever
Jacobian the optimiser happened to be holding. The failure was silent, and
silent failures need standing detection, not one-time fixes (the same argument
as fragile point 2 in this repo's CLAUDE.md, applied to derivatives).

`audit_jacobian` compares the AD Jacobian against central finite differences at
two step sizes, at the optimum, in the residual's own units. Three verdicts:

- ``verified``      -- FD is step-stable and agrees with AD; use AD.
- ``fd-fallback``   -- FD is step-stable and DISAGREES with AD; the covariance
                       is built on the FD Jacobian, and the report says so.
- ``unverifiable``  -- FD is not step-stable either (a rough or discontinuous
                       objective); nothing can certify a derivative here, and
                       every column is treated as an artifact (stderr = inf).

The verdict is global; per-column exceptions ride along as
``unverifiable_columns`` (columns whose FD is not step-stable while others
are), which downstream guards turn into infinite stderr rather than a number
nobody can defend.

Cost: 4p residual evaluations at the optimum -- seconds on a windowed problem,
a couple of minutes per run on a full-record axial fit. Both are cheap against
intervals that were wrong by two orders of magnitude without them.

`guarded_covariance` is the ONE implementation of the artifact-column guard
that previously existed as three near-identical copies (axial_fit.py twice,
simultaneous.py once) plus a missing fourth (fit.py had no guard at all, so a
collapsed pseudo-inverse there reported zero-width intervals as identifiable).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: FD step pair, in the parameter's own (log10) units. Absolute, not relative:
#: log10 constants sit near zero often enough that a relative rule degenerates.
AUDIT_STEPS = (0.01, 0.03)

#: A column whose two FD estimates differ by more than this is not measurable
#: by finite differences at these steps (curvature or roughness dominates).
FD_STABLE_TOL = 0.10

#: A stable FD column disagreeing with AD by more than this flips the verdict.
#: Post-rework agreement is ~1e-4; the historical defect was 0.25-6.6.
AGREE_TOL = 0.02

#: The artifact-column thresholds shared by every covariance in this package.
COLUMN_SCALE_LIMIT = 1e100
STDERR_COLLAPSE = 1e-8


@dataclass
class DerivativeAudit:
    """The audit's evidence, small enough to live inside every fit report."""

    verdict: str
    jacobian: np.ndarray
    max_column_error: float
    fd_step_instability: float
    unverifiable_columns: list[int] = field(default_factory=list)
    steps: tuple[float, float] = AUDIT_STEPS

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "jacobian_source": self.jacobian_source,
            "max_column_error": float(self.max_column_error),
            "fd_step_instability": float(self.fd_step_instability),
            "unverifiable_columns": [int(i) for i in self.unverifiable_columns],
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
                   fd_stable_tol=FD_STABLE_TOL,
                   agree_tol=AGREE_TOL) -> DerivativeAudit:
    """Audit an AD Jacobian against central finite differences at ``x_hat``.

    ``residual`` maps a parameter vector to the residual vector, in the SAME
    parameterisation and units the covariance will be built in -- hand it the
    optimiser's own residual closure, nothing re-derived.
    """
    j_ad = np.asarray(j_ad, dtype=float)
    h_fine, h_coarse = sorted(steps)
    fd_fine = _fd_jacobian(residual, x_hat, h_fine)
    fd_coarse = _fd_jacobian(residual, x_hat, h_coarse)

    norm_fine = np.linalg.norm(fd_fine, axis=0)
    tiny = max(float(norm_fine.max()), 1e-300) * 1e-12
    instability = (np.linalg.norm(fd_fine - fd_coarse, axis=0)
                   / np.maximum(norm_fine, tiny))
    stable = instability <= fd_stable_tol

    error = (np.linalg.norm(j_ad - fd_fine, axis=0)
             / np.maximum(norm_fine, tiny))
    unverifiable = [int(i) for i in np.where(~stable)[0]]

    if not stable.any():
        return DerivativeAudit("unverifiable", j_ad,
                               float(error.max()) if len(error) else 0.0,
                               float(instability.max()),
                               unverifiable, (h_fine, h_coarse))
    worst_stable_error = float(error[stable].max())
    if worst_stable_error <= agree_tol:
        return DerivativeAudit("verified", j_ad, worst_stable_error,
                               float(instability.max()),
                               unverifiable, (h_fine, h_coarse))
    return DerivativeAudit("fd-fallback", fd_fine, worst_stable_error,
                           float(instability.max()),
                           unverifiable, (h_fine, h_coarse))


def guarded_covariance(jacobian, s2, *, unusable_extra=()):
    """The shared Laplace covariance with the artifact-column guard.

    Returns ``(cov, stderr, artifact_mask)``. Guarded against, in order: a
    non-finite or absurdly scaled column (an integrator blow-up frozen into
    the Jacobian), a collapsed pseudo-inverse reporting zero width along a
    direction it actually knows nothing about, and any column the derivative
    audit could not certify. Guarded columns report ``stderr = inf`` -- an
    interval nobody can defend is reported as no interval, never as a number.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    column_scale = np.abs(jacobian).max(axis=0, initial=0.0)
    unusable = (~np.isfinite(jacobian).all(axis=0)) | \
        (column_scale > COLUMN_SCALE_LIMIT)
    for i in unusable_extra:
        unusable[int(i)] = True

    safe = np.where(unusable[None, :], 0.0, jacobian)
    cov = s2 * np.linalg.pinv(safe.T @ safe)
    stderr = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    artifact = unusable | (stderr < STDERR_COLLAPSE)
    stderr = stderr.copy()
    stderr[artifact] = np.inf
    return cov, stderr, artifact
