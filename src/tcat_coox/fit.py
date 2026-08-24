"""Fit the five-step mechanism to a measured CO2 transient.

Follows the approach in `TransientCatalysis/examples`, with the same
justifications:

- **The measured CO and O2 traces drive the ODE directly.** Nothing is idealised
  to a square wave. In the reference notebook, idealising capped the fit at
  R^2 ~ 0.5, because the real valve switch is not a step and the bed's dispersion
  smears it further.
- **Only the CO2 channel is fitted**, related to the per-site rate by one shared,
  temperature-independent scale factor. That factor is sites-per-total-flow; it
  has not been measured for this catalyst, so it is estimated rather than
  assumed.
- **Parameters are fitted in log10 space.** They span decades, and a linear-space
  optimiser spends its whole budget on the largest one. This is also why the
  hub's `lh-two-site` registry entry insists an implementation declare
  `parameter_transform`.
- **The multistart seed is derived with `zlib.crc32`, never `hash()`.** Python
  salts string hashes per process, so `hash()` gives a different multistart --
  and a different local optimum -- on every run. The reference notebook hit
  exactly that: R^2 0.813 with one seed against 0.900 with another.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

from . import integrate as _int
from .mechanism import CONSTANT_NAMES

#: log10 bounds on each rate constant. Wide enough not to shape the answer,
#: narrow enough to keep the optimiser out of regions where the ODE is
#: unintegrable. Order matches CONSTANT_NAMES.
LOG10_BOUNDS = np.array([
    [-2.0, 8.0],   # k1   CO adsorption
    [-4.0, 8.0],   # k_1  CO desorption
    [-2.0, 8.0],   # k2   O2 adsorption
    [-4.0, 8.0],   # k_2  O2 desorption
    [-2.0, 8.0],   # k3   O2 dissociation
    [-6.0, 6.0],   # k_3  O recombination
    [-2.0, 9.0],   # k4   surface reaction
    [-2.0, 9.0],   # k5   CO2 desorption
])

#: log10 bounds on the site-count scale factor, sites per total molar flow.
#:
#: The observable is ``S * k5 * theta_CO2``, so S and k5 are degenerate: only
#: their product is determined by the data. Left free over many decades the
#: optimiser walks that degeneracy into a region where the ODE stops being
#: integrable, and every subsequent run fails at its initial point. S is not
#: really unknown, though -- it is catalyst mass times site density over molar
#: flow, and only the site density is uncertain. So it is bounded by physics.
#:
#: For this campaign the computed value is 10^-3.8 (see `physical_log10_scale`).
#: These bounds allow a hundredfold error in the site density either way, which
#: is far more than any plausible chemisorption uncertainty, and still keeps the
#: fit out of the degenerate region.
LOG10_SCALE_BOUNDS = (-6.0, -1.5)


def physical_log10_scale(catalyst_mass_g, site_density_umol_per_g, total_flow_sccm):
    """log10 of sites-per-molar-flow, from quantities the manifest records.

    This is what the fitted scale factor should come out near. A large
    disagreement is a real finding rather than a fit problem: the reference
    analysis on a different catalyst found a factor of 3.5 between the fitted
    site count and CO chemisorption, and left it unresolved.
    """
    n_sites = catalyst_mass_g * site_density_umol_per_g * 1e-6
    n_dot = total_flow_sccm / 22414.0 / 60.0
    if n_sites <= 0 or n_dot <= 0:
        raise ValueError("catalyst mass, site density, and flow must all be positive")
    return float(np.log10(n_sites / n_dot))

#: A confidence interval wider than this many decades means the datum did not
#: determine the constant. The reference analysis uses the same criterion.
IDENTIFIABLE_HALF_WIDTH_DECADES = 0.5


@dataclass
class Run:
    """One measured transient, resampled onto a uniform grid."""

    label: str
    temperature_K: float
    dt: float
    y_co: np.ndarray
    y_o2: np.ndarray
    y_co2: np.ndarray

    def __post_init__(self):
        n = len(self.y_co)
        if not (len(self.y_o2) == len(self.y_co2) == n):
            raise ValueError(f"{self.label}: channel lengths differ")
        if n < 16:
            raise ValueError(f"{self.label}: only {n} samples; too few to fit")


@dataclass
class FitResult:
    label: str
    temperature_K: float
    log10_k: np.ndarray
    log10_k_stderr: np.ndarray
    log10_scale: float
    r_squared: float
    n_points: int
    correlation: np.ndarray
    converged: bool
    message: str = ""
    identifiable: list[bool] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "temperature_K": self.temperature_K,
            "constants": list(CONSTANT_NAMES),
            "log10_k": [float(v) for v in self.log10_k],
            "log10_k_stderr": [float(v) for v in self.log10_k_stderr],
            "log10_scale": float(self.log10_scale),
            "r_squared": float(self.r_squared),
            "n_points": int(self.n_points),
            "identifiable": [bool(v) for v in self.identifiable],
            "converged": bool(self.converged),
            "message": self.message,
        }


def resample(t, values, dt):
    """Put an irregularly sampled channel on a uniform grid.

    Necessary because the integrator takes a fixed step, and honest because the
    source really is irregular: the MS cycle wanders between 277 and 359 ms
    against a 280 ms nominal. Linear interpolation, which is what the reference
    notebook uses.
    """
    t = np.asarray(t, dtype=float)
    values = np.asarray(values, dtype=float)
    grid = np.arange(t[0], t[-1], dt)
    return grid, np.interp(grid, t, values)


def _predict(log10_params, run):
    """CO2 mole fraction predicted for one run. Differentiable in JAX."""
    k = 10.0 ** log10_params[:8]
    scale = 10.0 ** log10_params[8]
    rate = _int.co2_production(k, run.y_co, run.y_o2, run.dt, _int.clean_surface())
    return scale * rate


def _residual(log10_params, run):
    return _predict(log10_params, run) - run.y_co2


def fit_run(run, *, seed_label=None, n_multistart=6, fix_log10_scale=None,
            x0=None, max_nfev=400):
    """Fit one run. Returns a FitResult.

    `fix_log10_scale` holds the scale factor at a value fitted elsewhere -- used
    to fit an anchor temperature first and then refit the others with the shared
    factor held, which is what makes the constants comparable across
    temperatures.
    """
    y_co = jnp.asarray(run.y_co)
    y_o2 = jnp.asarray(run.y_o2)
    prepared = Run(run.label, run.temperature_K, run.dt, y_co, y_o2,
                   jnp.asarray(run.y_co2))

    free_scale = fix_log10_scale is None
    lo = np.concatenate([LOG10_BOUNDS[:, 0], [LOG10_SCALE_BOUNDS[0]]])
    hi = np.concatenate([LOG10_BOUNDS[:, 1], [LOG10_SCALE_BOUNDS[1]]])

    def pack(free):
        if free_scale:
            return jnp.asarray(free)
        return jnp.concatenate([jnp.asarray(free), jnp.array([fix_log10_scale])])

    def residual_np(free):
        return np.asarray(_residual(pack(free), prepared))

    jac_fn = jax.jit(jax.jacfwd(lambda p: _residual(p, prepared)))

    def jac_np(free):
        full = np.asarray(jac_fn(pack(free)))
        return full if free_scale else full[:, :8]

    n_free = 9 if free_scale else 8
    bounds = (lo[:n_free], hi[:n_free])

    # crc32, not hash(): Python salts str hashes per process, so hash() would
    # give a different multistart -- and a different local optimum -- on every
    # run. Reproducibility of a fit is not negotiable.
    rng = np.random.default_rng(zlib.crc32((seed_label or run.label).encode()))

    starts = []
    if x0 is not None:
        starts.append(np.clip(np.asarray(x0, dtype=float)[:n_free], lo[:n_free], hi[:n_free]))
    while len(starts) < n_multistart:
        starts.append(rng.uniform(lo[:n_free], hi[:n_free]))

    best = None
    failures = []
    for i, start in enumerate(starts):
        try:
            sol = optimize.least_squares(
                residual_np, start, jac=jac_np, bounds=bounds,
                x_scale="jac", max_nfev=max_nfev,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            # Record why. A start that lands somewhere the ODE cannot be
            # integrated is normal and expected; a start that fails for a
            # different reason is a bug, and swallowing both identically lets
            # the second masquerade as the first.
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            continue
        if not np.isfinite(sol.cost):
            failures.append(f"start {i}: non-finite cost")
            continue
        if best is None or sol.cost < best.cost:
            best = sol

    if best is None:
        raise RuntimeError(
            f"{run.label}: all {len(starts)} multistarts failed:\n  "
            + "\n  ".join(failures)
        )

    resid = best.fun
    n, p = len(resid), len(best.x)
    dof = max(n - p, 1)
    s2 = float(resid @ resid) / dof

    # Laplace / delta-method covariance in log10 space, so intervals are
    # multiplicative on the constants themselves.
    jac = best.jac
    cov = s2 * np.linalg.pinv(jac.T @ jac)
    stderr = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))

    denom = np.outer(stderr, stderr)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)

    observed = np.asarray(run.y_co2)
    ss_res = float(resid @ resid)
    ss_tot = float(((observed - observed.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    log10_k = np.asarray(best.x[:8])
    k_stderr = np.asarray(stderr[:8])
    half_width = 1.96 * k_stderr
    log10_scale = float(best.x[8]) if free_scale else float(fix_log10_scale)

    return FitResult(
        label=run.label,
        temperature_K=run.temperature_K,
        log10_k=log10_k,
        log10_k_stderr=k_stderr,
        log10_scale=log10_scale,
        r_squared=r2,
        n_points=n,
        correlation=corr,
        converged=bool(best.success),
        message=str(best.message),
        identifiable=[bool(h < IDENTIFIABLE_HALF_WIDTH_DECADES) for h in half_width],
    )


def fit_campaign(runs, *, anchor_index=None, n_multistart=6, max_nfev=400):
    """Fit every run, sharing one site-count scale factor.

    The anchor run is fitted with the scale free; the others are then refitted
    with it held and warm-started from the nearest already-fitted temperature.
    Warm-starting matters: a cold multistart at every temperature produces
    constants that jump around for optimiser reasons rather than physical ones,
    and an Arrhenius plot through those is meaningless.
    """
    if not runs:
        raise ValueError("no runs to fit")
    if anchor_index is None:
        # The hottest run has the largest CO2 signal and the best-conditioned
        # fit, so it is where the shared scale factor is best determined.
        anchor_index = int(np.argmax([r.temperature_K for r in runs]))

    anchor = fit_run(runs[anchor_index], n_multistart=n_multistart, max_nfev=max_nfev)
    results = {anchor_index: anchor}

    order = sorted(range(len(runs)),
                   key=lambda i: abs(runs[i].temperature_K - runs[anchor_index].temperature_K))
    for i in order:
        if i == anchor_index:
            continue
        done = [j for j in results]
        nearest = min(done, key=lambda j: abs(runs[j].temperature_K - runs[i].temperature_K))
        warm = np.concatenate([results[nearest].log10_k, [anchor.log10_scale]])
        results[i] = fit_run(
            runs[i], x0=warm, fix_log10_scale=anchor.log10_scale,
            n_multistart=max(2, n_multistart // 2), max_nfev=max_nfev,
        )

    return [results[i] for i in range(len(runs))], anchor.log10_scale


def arrhenius(results, constant_index):
    """Weighted regression of ln k against 1/T for one constant.

    Weighted by 1/stderr^2, so a constant the data did not determine at one
    temperature does not drag the slope. Returns activation energy in kJ/mol
    with its standard error, or None if fewer than three temperatures carry a
    usable estimate.
    """
    R = 8.314
    rows = [(r.temperature_K, r.log10_k[constant_index], r.log10_k_stderr[constant_index])
            for r in results
            if np.isfinite(r.log10_k_stderr[constant_index])
            and r.log10_k_stderr[constant_index] > 0]
    if len(rows) < 3:
        return None

    T = np.array([r[0] for r in rows])
    ln_k = np.array([r[1] for r in rows]) * np.log(10.0)
    ln_sigma = np.array([r[2] for r in rows]) * np.log(10.0)

    x = 1.0 / T
    w = 1.0 / ln_sigma**2
    W = np.sum(w)
    xbar = np.sum(w * x) / W
    ybar = np.sum(w * ln_k) / W
    sxx = np.sum(w * (x - xbar) ** 2)
    if sxx <= 0:
        return None
    slope = np.sum(w * (x - xbar) * (ln_k - ybar)) / sxx
    intercept = ybar - slope * xbar

    resid = ln_k - (intercept + slope * x)
    dof = max(len(rows) - 2, 1)
    chi2 = float(np.sum(w * resid**2)) / dof
    slope_se = np.sqrt(chi2 / sxx)

    ea = -slope * R / 1000.0
    ea_se = slope_se * R / 1000.0
    t_crit = stats.t.ppf(0.975, dof)
    return {
        "constant": CONSTANT_NAMES[constant_index],
        "Ea_kJ_per_mol": float(ea),
        "Ea_stderr_kJ_per_mol": float(ea_se),
        "ln_A": float(intercept),
        "n_temperatures": len(rows),
        "nonzero_at_95": bool(abs(ea) > t_crit * ea_se),
    }
