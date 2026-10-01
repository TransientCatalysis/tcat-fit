"""The likelihood-ratio threshold at the EFFECTIVE sample size, F-form.

Moved here from `tcat_coox.profile` on 2026-09-28, unchanged, because a tool
spoke (`tcat-reduce`) needs it and a tool may not import a campaign. The
campaign re-imports these three names, so its tests keep running on them.

Two facts every caller relies on. The noise level is ESTIMATED, so the cutoff is
the F-form ``1 + d F(d, n_eff - p) / (n_eff - p)``, not the known-sigma
Delta-chi2. And the sample size is the EFFECTIVE one, n / tau with tau the
integrated autocorrelation time of the residual: PRBS residuals are
autocorrelated (tau ~ 12 on the B29 CO2 channel), and counting every sample as
independent evidence makes the naive cutoff read 25-30 % too tight on a windowed
fit and approaches sqrt(tau) ~ 3.5 too tight on a CO2-dominated record.

`n_removed` generalises the profile's one-parameter cutoff to a REDUCTION that
removes d parameters at once: the F-form's numerator degrees of freedom. At
d = 1 it is the profile threshold exactly (tested).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def integrated_autocorrelation(residual) -> float:
    """Initial-positive-sequence estimate of the integrated autocorrelation
    time. 1.0 for white residuals; ~12 on the B29 CO2 channel."""
    residual = np.asarray(residual, dtype=float)
    centred = residual - residual.mean()
    denom = float(centred @ centred)
    if denom <= 0:
        return 1.0
    total = 1.0
    for lag in range(1, len(residual) // 2):
        c = float(centred[lag:] @ centred[:-lag]) / denom
        if c <= 0:
            break
        total += 2 * c
    return total


def effective_n(residual_segments) -> float:
    """Sum of n/tau over per-channel residual segments."""
    return float(sum(len(seg) / integrated_autocorrelation(seg)
                     for seg in residual_segments))


def f_form_threshold(n_eff: float, n_params: int, *, n_removed: int = 1,
                     level=0.95) -> float:
    """RSS(constrained)/RSS(hat) at the boundary, F-form.

    sigma is estimated, so the cutoff is 1 + d F(d, n_eff - p)/(n_eff - p), not
    the known-sigma Delta-chi2 form -- and n_eff, not n, or autocorrelated
    residuals count as evidence they never carried. ``n_params`` is the FULL
    model's parameter count; ``n_removed`` the constraint's dimension (one for
    a profile pin, d for a reduction that removes d parameters).
    """
    if n_removed < 1:
        raise ValueError(f"n_removed must be at least 1, got {n_removed}")
    dof = max(n_eff - n_params, 1.0)
    return 1.0 + n_removed * float(stats.f.ppf(level, n_removed, dof)) / dof
