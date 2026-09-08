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

from . import derivcheck as _derivcheck
from . import integrate as _int
from . import thermo as _thermo

#: Fallback log10 bounds for a rate constant whose specification declares none.
#: Wide enough not to shape the answer, narrow enough to keep the optimiser out
#: of regions where the ODE stops being integrable.
#: Fallback box for a constant whose specification declares no bounds. A
#: numerical guardrail only -- see the bounds note in the standard's
#: make_examples.py: binding at the optimum makes it an undeclared prior and
#: voids the interval in that direction. 1e14 clears kT/h (~1e13) and the
#: collision limit (~10^8.4 on the mole-fraction basis).
DEFAULT_LOG10_BOUNDS = (-8.0, 14.0)


def constant_bounds(mech):
    """Per-constant log10 bounds, from the specification where it gives them.

    Bounds belong to the mechanism, not to this module: they are part of what a
    hypothesis asserts, and a second implementation of the same specification
    should use the same ones or the two fits are not comparable.
    """
    declared = {p["name"]: p.get("bounds") for p in mech.document.get("free_parameters", [])}
    rows = []
    for name in mech.constant_names:
        bounds = declared.get(name) or DEFAULT_LOG10_BOUNDS
        rows.append([float(bounds[0]), float(bounds[1])])
    return np.array(rows)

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

#: The name the site-count scale factor answers to in a `pins` mapping.
SCALE_PIN_NAME = "log10_scale"

#: The failures a solve in this package is allowed to have. `least_squares`
#: raises `ValueError` out of its own SVD when the Jacobian carries a non-finite
#: entry, which is a property of the point it was handed, not a bug in the
#: caller.
SOLVE_FAILURES = (ValueError, FloatingPointError, np.linalg.LinAlgError)


def restart_at_winner(residual, x, jac, bounds, max_nfev, log=None):
    """Re-run `least_squares` from the winning multistart, or decline to.

    Every multistart loop here already tolerates a start that blows up, because
    a random start in a stiff box regularly does. The restart that follows was
    NOT guarded, and it is handed the one point most likely to sit against a
    cliff -- the best fit found. Measured 2026-08-31: the TST joint pulse fit
    reached a winner whose AD Jacobian holds a non-finite column, and the
    unguarded restart took the whole nine-minute run down inside scipy's SVD
    with a `ValueError` that named nothing.

    Declining costs the trust-region re-expansion (5-18% RSS, per the callers'
    own notes) on the runs that hit it, and the winner is still returned. That
    is strictly better than losing the fit, and the caller logs which happened
    so it is never silent.

    Returns the improved solution, or None if the restart failed or did not
    improve on the point it started from.
    """
    try:
        polish = optimize.least_squares(residual, np.asarray(x, dtype=float),
                                        jac=jac, bounds=bounds,
                                        x_scale="jac", max_nfev=max_nfev)
    except SOLVE_FAILURES as exc:
        if log is not None:
            log(f"winner restart declined: {type(exc).__name__}: {exc}")
        return None
    if not np.isfinite(polish.cost):
        if log is not None:
            log("winner restart declined: non-finite cost")
        return None
    return polish


def resolve_pins(mech, pins, *, scale_position=None):
    """Map a `pins` mapping onto parameter POSITIONS, refusing what cannot hold.

    Keys are constant names, `SCALE_PIN_NAME`, or integer positions. Names are
    what callers should write: a position means something only against one
    mechanism's constant ordering, and it is the ordering, not the names, that
    changes between two specifications of the same chemistry -- so an integer
    key is a silent mis-hold waiting for the next spec revision. Integers stay
    supported because the design loop already speaks them.

    A DERIVED constant is refused. It is computed from the free ones through
    detailed balance every time the residual is evaluated, so a hold on it
    would be overwritten rather than honoured -- and the failure would be
    invisible in the result, which would faithfully report the value that was
    never used.
    """
    positions = {}
    order = {name: i for i, name in enumerate(mech.constant_names)}
    for key, value in dict(pins or {}).items():
        if isinstance(key, (int, np.integer)):
            positions[int(key)] = float(value)
            continue
        if key == SCALE_PIN_NAME:
            if scale_position is None:
                raise KeyError(
                    f"{key!r} cannot be pinned here: this fit has no scale "
                    f"parameter (the bed supplies the coupling)")
            positions[int(scale_position)] = float(value)
            continue
        if key in getattr(mech, "derived_names", ()):
            raise KeyError(
                f"{key!r} is a derived constant, closed by detailed balance "
                f"from the free ones; holding it would have no effect on the "
                f"residual. Pin its parents instead.")
        if key not in order:
            raise KeyError(
                f"{key!r} is not a constant of {mech.spec_id}; it carries "
                f"{list(mech.constant_names)}")
        positions[order[key]] = float(value)
    return positions


#: How to score a residual at a point whose observation is a BOUND rather than a
#: measurement. Not a style choice: on this corpus 18.4% of the fitted channel is
#: censored, and the two treatments give materially different uncertainties.
CENSORING_TREATMENTS = ("ignore", "one_sided")


@dataclass
class Run:
    """One measured transient, resampled onto a uniform grid.

    `y` is (n_grid, n_gas) in the mechanism's own gas order, so a mechanism with
    different species needs no change here. `observed` is the measured trace of
    `observed_species` that the fit is scored against.

    `censored` marks points where `observed` is a bound rather than a
    measurement -- the source pipeline clamped them -- and `censoring_bound` is
    the value it clamped to. Carried on the run rather than looked up later
    because a residual function cannot ask a dataset document anything.
    """

    label: str
    temperature_K: float
    dt: float
    y: np.ndarray
    observed: np.ndarray
    observed_species: str = "CO2"
    censored: np.ndarray = None
    censoring_bound: float = None
    #: Absolute times of the INTEGRATOR grid rows; ``len == y.shape[0]``.
    grid_t: np.ndarray = None
    #: Absolute times of the OBSERVED samples; ``len == len(observed)``.
    #:
    #: These are the fitted channel's OWN stamps, not the integrator grid: the
    #: residual carries one entry per measurement and the model is interpolated
    #: down to it. Scoring on the integrator grid instead makes the objective a
    #: function of `dt` and shrinks every standard error by sqrt(oversampling).
    #: See `data.run_from` for the measurements.
    #:
    #: Defaults to `grid_t` when omitted, which is right for a SYNTHETIC run
    #: whose observed trace was generated on the grid, and is why the tests that
    #: build a `Run` positionally still mean what they meant.
    observed_t: np.ndarray = None

    def __post_init__(self):
        n_grid = np.asarray(self.y).shape[0]
        if self.grid_t is None:
            self.grid_t = np.arange(n_grid) * self.dt
        self.grid_t = np.asarray(self.grid_t, dtype=float)
        if len(self.grid_t) != n_grid:
            raise ValueError(
                f"{self.label}: {len(self.grid_t)} grid times for {n_grid} "
                "driving-signal rows")
        n = len(self.observed)
        if self.observed_t is None:
            # No stamps given: the observation is taken to sit on the integrator
            # grid, which is what a synthetic run means -- and then the lengths
            # must match, exactly as before this field existed.
            if n_grid != n:
                raise ValueError(
                    f"{self.label}: driving signal has {n_grid} rows "
                    f"but the observed trace has {n}; channel lengths differ. "
                    "Pass `observed_t` if the observation has its own stamps."
                )
            self.observed_t = self.grid_t
        self.observed_t = np.asarray(self.observed_t, dtype=float)
        if len(self.observed_t) != n:
            raise ValueError(
                f"{self.label}: {len(self.observed_t)} observed times for {n} "
                "observed values")
        if n < 16:
            raise ValueError(f"{self.label}: only {n} samples; too few to fit")
        if self.censored is not None:
            self.censored = np.asarray(self.censored, dtype=bool)
            if len(self.censored) != n:
                raise ValueError(
                    f"{self.label}: censoring mask has {len(self.censored)} entries "
                    f"but the observed trace has {n}"
                )
            if self.censored.any() and self.censoring_bound is None:
                raise ValueError(
                    f"{self.label}: {int(self.censored.sum())} points are marked "
                    "censored but no censoring_bound was given. A one-sided "
                    "residual needs the bound; without it the mask cannot be used "
                    "and silently ignoring it would be the bug this guards."
                )

    @property
    def scored_on_grid(self) -> bool:
        """True when the observed trace sits on the integrator grid itself.

        Synthetic runs generate the observation on the grid, so interpolating
        would be a no-op; real ones do not, and the residual must be taken at the
        measurement stamps.
        """
        return (self.observed_t is self.grid_t
                or (len(self.observed_t) == len(self.grid_t)
                    and np.array_equal(self.observed_t, self.grid_t)))

    @property
    def censored_fraction(self) -> float:
        if self.censored is None:
            return 0.0
        return float(self.censored.mean())


@dataclass
class FitResult:
    spec_id: str
    label: str
    temperature_K: float
    log10_k: np.ndarray
    log10_k_stderr: np.ndarray
    log10_scale: float
    r_squared: float
    n_points: int
    correlation: np.ndarray
    converged: bool
    #: Covariance over the parameters ACTUALLY FITTED, in the order
    #: `free_parameter_names` gives -- which includes the scale factor when it
    #: was free. Truncating it to the rate constants would drop the scale's
    #: correlation with them, and the scale is a fitted parameter like any other:
    #: a design computed without it would treat a jointly-determined quantity as
    #: known.
    covariance: np.ndarray = None
    log10_scale_stderr: float = float("nan")
    scale_was_free: bool = False
    #: Parameter positions held rather than fitted. A pinned parameter reports a
    #: value with zero uncertainty, which is what it is: an assumption, not a
    #: measurement.
    pinned_indices: list = field(default_factory=list)
    #: The same holds, by NAME and value. Positions are an internal convention
    #: and a reader of the artifact has no way to resolve them; the name is what
    #: makes the fit self-describing, which is what stands in for a hashed
    #: parameter until pins reach the tool interface.
    pinned: dict = field(default_factory=dict)
    #: Sum of squares of the PLAIN residual (predicted - observed). Comparable
    #: across censoring treatments, and what R^2 is computed from.
    residual_sum_of_squares: float = 0.0
    #: Sum of squares of the residual the optimiser actually minimised. Equal to
    #: the above under `censoring=ignore` and smaller under `one_sided`, where a
    #: prediction below the bound contributes nothing. Kept separate because a
    #: BIC formed from it is comparable across MECHANISMS at one treatment and
    #: NOT across treatments -- two different objectives are not two values of
    #: one objective.
    objective_sum_of_squares: float = 0.0
    censoring: str = "ignore"
    constant_names: tuple = ()
    message: str = ""
    identifiable: list[bool] = field(default_factory=list)
    #: Per parameter: does this one's variance lean on a direction the local
    #: quadratic cannot describe? The variance is still reported -- finite and
    #: ordered -- but a True here means it must not be quoted as an interval.
    #: See `derivcheck.beyond_linearization` for why the two are separate.
    #: Carries BOTH refusals -- a direction too wide for the quadratic to
    #: describe, and one whose claimed width the residual does not support.
    beyond_linearization: list = field(default_factory=list)

    #: Measured-over-predicted residual rise per live singular direction. 1 is
    #: an exact quadratic; below 1 the Jacobian overstates sensitivity and the
    #: interval is too tight, which is the failure no other field can show.
    direction_rises: list = field(default_factory=list)

    #: The local manifold at this solution: which parameters are free, the
    #: relative singular values, and what each flat direction is MADE OF. The
    #: single determination the design consumes as its prior, so the two cannot
    #: disagree about which directions the data does not resolve.
    geometry: dict = field(default_factory=dict)
    #: 95% half-width of every live singular direction, widest first, in
    #: decades. The evidence behind the mask above.
    direction_half_widths: list = field(default_factory=list)
    #: Which Jacobian the covariance was built on, and the evidence: the
    #: mint-time derivative audit (derivcheck.audit_jacobian).
    #: "ad-verified"  -- finite differences corroborated the AD tangents at the
    #:                   optimum, which is the expectation once the primal
    #:                   actually converges.
    #: "ad-residual-arbitrated" -- AD and FD disagreed and the RESIDUAL decided
    #:                   between them, because only the function can say which
    #:                   linearisation describes it. Promotes AD on decisive
    #:                   evidence only; a near-tie falls back below.
    #: "fd"           -- FD contradicted AD and the covariance uses FD (the
    #:                   audit's own verdict name for this is `fd-fallback`;
    #:                   the two spellings are the same state). Also what a
    #:                   near-tie returns, deliberately: a tie must change
    #:                   nothing, and giving it its own column rule measured a
    #:                   0.11-vs-24.7-decade swing between two calibrations of
    #:                   one run.
    #: "none"          -- neither could be certified and every stderr is infinite.
    jacobian_source: str = "unaudited"
    derivative_audit: dict = None
    #: Worst backward-Euler residual over the fitted trajectory at the optimum
    #: -- the integrator's convergence certificate.
    newton_residual_max: float = None
    #: How many multistarts the admissibility gate refused, of how many ran.
    #: Without these a reader cannot tell a fit where every start converged
    #: from one whose winner is merely the best of what survived -- the gate
    #: shaped the answer and left no trace in the artifact.
    multistart_total: int = 0
    multistart_refused: int = 0
    #: Closure-derived constants, one dict per derived slot (see
    #: thermo.derived_constants_report). Computed, not fitted -- and reported
    #: with BOTH uncertainty contributions, the fit's and the tables', because
    #: only one of them shrinks with more kinetic data.
    derived_constants: list = field(default_factory=list)

    @property
    def free_parameter_names(self) -> tuple:
        """Every parameter name, in covariance order.

        Full length even when parameters were pinned: the covariance is now
        full-size with zero rows for pins, so names and matrix stay aligned and
        a consumer can see WHICH were held rather than inferring it from a
        length mismatch.
        """
        names = tuple(f"log10_{n}" for n in self.constant_names)
        return names + ("log10_scale",)

    @property
    def free_point_estimate(self) -> np.ndarray:
        return np.asarray(list(self.log10_k) + [self.log10_scale])

    def as_dict(self) -> dict:
        return {
            "spec_id": self.spec_id,
            "label": self.label,
            "temperature_K": self.temperature_K,
            "constants": list(self.constant_names),
            "log10_k": [float(v) for v in self.log10_k],
            "log10_k_stderr": [float(v) for v in self.log10_k_stderr],
            "log10_scale": float(self.log10_scale),
            "log10_scale_stderr": float(self.log10_scale_stderr),
            "scale_was_free": bool(self.scale_was_free),
            "free_parameters": list(self.free_parameter_names),
            "pinned_indices": list(self.pinned_indices),
            "pinned": {str(k): float(v) for k, v in self.pinned.items()},
            "r_squared": float(self.r_squared),
            "n_points": int(self.n_points),
            "residual_sum_of_squares": float(self.residual_sum_of_squares),
            "objective_sum_of_squares": float(self.objective_sum_of_squares),
            "censoring": self.censoring,
            # The covariance, not just its diagonal. Design criteria are functions
            # of the whole matrix, and a fit that reported only standard errors
            # would silently hand every downstream design an independent-parameter
            # posterior that the data never supported.
            "covariance": [[float(v) for v in row] for row in self.covariance]
            if self.covariance is not None else None,
            "identifiable": [bool(v) for v in self.identifiable],
            "beyond_linearization": [bool(v) for v in self.beyond_linearization],
            "direction_rises": [float(v) for v in self.direction_rises],
            "geometry": dict(self.geometry),
            "direction_half_widths": [float(v) for v in self.direction_half_widths],
            "derived_constants": list(self.derived_constants),
            "converged": bool(self.converged),
            "jacobian_source": self.jacobian_source,
            "derivative_audit": self.derivative_audit,
            "newton_residual_max": (float(self.newton_residual_max)
                                    if self.newton_residual_max is not None
                                    else None),
            "multistart_total": int(self.multistart_total),
            "multistart_refused": int(self.multistart_refused),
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


def _make_residual(mech, run, censoring="ignore", solver=None):
    """Residual function for one mechanism and one run, differentiable in JAX.

    Two treatments of a censored point, and the difference is not cosmetic.

    `ignore` is what ordinary least squares does: the clamp value is treated as
    an exact observation. Every censored point then pulls the model toward the
    bound from one side only -- a clamped point can be "missed" from above but
    never from below -- so the pull does not average out, and the parameters the
    channel informs are biased toward it. This is the default because it is what
    the previous fits did, and changing a default silently would change every
    artifact id that depends on it.

    `one_sided` says what the datum actually asserts, and the statement is about
    the ESTIMATOR rather than about the concentration. The recorded value sits on
    a floor; what that tells you is that the calibrated estimate fell at or below
    the floor. The concentration itself is non-negative -- zero is its LOWER
    bound, not an upper one -- and the estimate can dip beneath it because the
    estimate is sensitivity x (counts - background) plus noise, not a
    concentration. So a model prediction at or below the floor is consistent with
    the observation and contributes nothing; only a prediction above it is a
    misfit. That is the censored-least-squares residual, and it removes the
    one-directional pull without inventing a value for the point.

    The `max(., 0)` is not differentiable at the bound, which is fine here:
    trust-region least squares needs a subgradient, and the kink is measure-zero
    in the parameters. Using a smooth surrogate would trade a real property for
    a cosmetic one.

    WHEN THIS IS A NO-OP, which is worth knowing before reaching for it. The
    one-sided residual differs from the plain one only where the model predicts
    BELOW the bound. For the PSU CO-oxidation data the bound is exactly zero and
    the irreversible mechanism's CO2 production is a rate constant times a
    non-negative coverage, so the prediction is never below it and the two
    treatments coincide exactly. The consequence is not a limitation of this code
    but a fact about the data: **a clamp at zero cannot be repaired by a better
    likelihood when the model cannot predict below zero.** Undoing it requires
    the pre-clamp value, which means the raw counts.

    It does bite in two cases that will arrive. A bound above zero -- an
    instrument detection limit rather than a background subtraction -- leaves room
    for the model to sit under it. And a mechanism whose net production can go
    negative, such as the reversible-closure variant where CO2 readsorption is
    free, can predict below zero at a bound of zero.
    """
    if censoring not in CENSORING_TREATMENTS:
        raise ValueError(
            f"censoring must be one of {CENSORING_TREATMENTS}, got {censoring!r}"
        )
    _integrate, production = _int.compile_integrator(
        mech, solver or _int.DEFAULT_SOLVER)
    n_k = mech.n_constants
    theta0 = _int.clean_surface(mech)
    y = jnp.asarray(run.y)
    observed = jnp.asarray(run.observed)

    # A closed reverse constant is computed at THIS RUN's temperature from the
    # gas tables and the other constants, inside the traced function -- so its
    # dependence on the fitted parameters flows through the Jacobian and the
    # covariance sees the coupling. Built once per run: the closure map is an
    # affine function of the log-constants whose coefficients depend only on
    # (mechanism, temperature).
    cmap = _thermo.closure_map(mech, run.temperature_K) if mech.derived_names else None

    use_mask = (censoring == "one_sided" and run.censored is not None
                and run.censored.any())
    if use_mask:
        mask = jnp.asarray(run.censored)
        bound = float(run.censoring_bound)

    # The model is integrated on the grid and READ AT THE MEASUREMENT TIMES.
    # Built once, outside `predict`, so the branch is a compile-time constant and
    # a synthetic run whose observation already sits on the grid pays nothing.
    if run.scored_on_grid:
        def _at_observed(rate):
            return rate
    else:
        grid_t = jnp.asarray(run.grid_t)
        obs_t = jnp.asarray(run.observed_t)

        def _at_observed(rate):
            return jnp.interp(obs_t, grid_t, rate)

    def _require_full_vector(log10_params):
        """JAX CLAMPS an out-of-range index instead of raising. Guard the slot.

        `log10_params[n_k]` is the scale. Hand this closure a vector of only
        `n_k` entries -- the constants without the scale, which is the natural
        mistake because every other API here takes exactly that -- and NumPy
        would raise IndexError while `jnp` silently returns element `n_k - 1`.
        The scale then reads the last RATE CONSTANT, the residual is computed
        for a different model, and nothing anywhere says so.

        It cost a full profile-likelihood run on 2026-09-04: every walk was
        minimising the wrong function, and the only symptom was the profiler's
        own `reference_moved` coming back at 100% -- a diagnostic that exists
        for an unrelated reason and happened to catch this.

        Costs nothing at run time: shapes are static under tracing, so this
        raises while the graph is being built, not per evaluation.
        """
        shape = getattr(log10_params, "shape", None)
        n = shape[0] if shape else len(log10_params)
        if n != n_k + 1:
            raise ValueError(
                f"this residual takes {n_k + 1} values -- {n_k} log10 rate "
                f"constants and then log10_scale -- but got {n}. A short vector "
                "does not raise under JAX: the scale slot would silently read "
                f"{'the last rate constant' if n == n_k else 'another element'}."
            )

    def predict(log10_params):
        _require_full_vector(log10_params)
        if cmap is not None:
            k = cmap.extend_log10(log10_params[:n_k])
        else:
            k = 10.0 ** log10_params[:n_k]
        scale = 10.0 ** log10_params[n_k]
        return _at_observed(
            scale * production(k, y, run.dt, theta0, run.observed_species))

    def residual(log10_params):
        _require_full_vector(log10_params)
        plain = predict(log10_params) - observed
        if not use_mask:
            return plain
        # A clamped datum says the calibrated ESTIMATE fell at or below the
        # floor. A prediction at or below the floor is consistent with that, so
        # there is nothing to penalise; only a prediction above it is a miss.
        # (This is the sign of d/dmu of -log P(estimate <= floor), which
        # increases with mu.)
        one_sided = jnp.maximum(predict(log10_params) - bound, 0.0)
        return jnp.where(mask, one_sided, plain)

    def newton_worst(log10_params):
        # The integrator's convergence certificate at one parameter vector.
        _require_full_vector(log10_params)
        if cmap is not None:
            k = cmap.extend_log10(log10_params[:n_k])
        else:
            k = 10.0 ** log10_params[:n_k]
        _traj, worst = _integrate(k, y, run.dt, theta0)
        return float(worst)

    return predict, residual, newton_worst


def fit_run(mech, run, *, seed_label=None, n_multistart=6, fix_log10_scale=None,
            x0=None, max_nfev=400, pins=None, censoring="ignore", solver=None):
    """Fit one mechanism to one run. Returns a FitResult.

    `fix_log10_scale` holds the scale factor at a value fitted elsewhere -- used
    to fit an anchor temperature first and then refit the others with the shared
    factor held, which is what makes the constants comparable across
    temperatures.

    `pins` holds a parameter at a stated log10 value, keyed by CONSTANT NAME
    (or `SCALE_PIN_NAME`, or a position -- see `resolve_pins`). It exists for
    two purposes that must not be confused. A refit can honour the same
    fix-and-design pins the design was computed under: designing on a pinned
    subspace and then refitting everything free measures a different quantity,
    and comparing the two would silently compare a conditional covariance
    against a marginal one. And a subset-selection result (see
    `estimability.select_subset`) is applied here, at fit time, rather than by
    narrowing a specification's bounds -- the bounds belong to the hypothesis,
    the held set belongs to this fit, and the artifact records which parameters
    were held so the conditionality travels with the numbers.

    NOTE for the tool integration: these fits are driven from pipeline and
    notebook scripts, not from the hashed CLI. A pin changes the fitted
    quantity, so when `tools.py` grows a pins parameter it must be HASHED like
    any other -- see fragile point 2. Until then the FitResult carries
    `pinned` by name and value, which keeps the provenance visible even though
    it is not yet in the artifact id.
    """
    _predict, residual_fn, newton_worst = _make_residual(
        mech, run, censoring, solver=solver)
    n_k = mech.n_constants

    free_scale = fix_log10_scale is None
    kb = constant_bounds(mech)
    lo = np.concatenate([kb[:, 0], [LOG10_SCALE_BOUNDS[0]]])
    hi = np.concatenate([kb[:, 1], [LOG10_SCALE_BOUNDS[1]]])

    pins = resolve_pins(mech, pins, scale_position=n_k)
    if not free_scale:
        pins[n_k] = float(fix_log10_scale)
    slot_names = list(mech.constant_names) + [SCALE_PIN_NAME]
    if any(i < 0 or i > n_k for i in pins):
        raise KeyError(f"pinned position outside 0..{n_k}: {sorted(pins)}")
    held = jnp.asarray([pins.get(i, 0.0) for i in range(n_k + 1)])
    free_positions = [i for i in range(n_k + 1) if i not in pins]

    def pack(free):
        return held.at[jnp.asarray(free_positions)].set(jnp.asarray(free))

    def residual_np(free):
        return np.asarray(residual_fn(pack(free)))

    jac_fn = jax.jit(jax.jacfwd(residual_fn))

    def jac_np(free):
        return np.asarray(jac_fn(pack(free)))[:, free_positions]

    n_free = len(free_positions)
    bounds = (lo[free_positions], hi[free_positions])

    # crc32, not hash(): Python salts str hashes per process, so hash() would
    # give a different multistart -- and a different local optimum -- on every
    # run. Reproducibility of a fit is not negotiable.
    #
    # The mechanism's id is part of the seed, so two mechanisms fitted to one run
    # explore different starts. Sharing them would couple the comparison to an
    # arbitrary common draw.
    seed_text = seed_label or f"{mech.spec_id}:{run.label}"
    rng = np.random.default_rng(zlib.crc32(seed_text.encode()))

    starts = []
    if x0 is not None:
        # One vector or a list of them: every deterministic start is tried
        # before any random one, and the best result across all of them wins.
        x0_list = [x0] if np.ndim(x0) == 1 else list(x0)
        for entry in x0_list:
            seed_vector = np.asarray(entry, dtype=float)
            if len(seed_vector) == n_k + 1:
                seed_vector = seed_vector[free_positions]
            starts.append(np.clip(seed_vector[:n_free], lo[free_positions],
                                  hi[free_positions]))
    while len(starts) < n_multistart:
        starts.append(rng.uniform(lo[free_positions], hi[free_positions]))

    best = None
    failures = []
    inadmissible = []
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
        # THE CONVERGENCE CERTIFICATE IS A GATE, NOT A FOOTNOTE.
        #
        # An unconverged trajectory is not a solution of the equations, and it
        # is FREE TO FIT THE DATA BETTER than any solution can -- so an
        # optimiser that is not told otherwise will hunt for one. Measured
        # 2026-09-04 on B29 at the reported per-temperature optima under the
        # 6x6 budget: worst residuals of 9.06 / 3.8e-2 / 1.33 / 8.45 at
        # 186-210 C against a 1e-6 threshold, and at 186 C the unconverged
        # point's RSS sat 11.8% BELOW the converged one at the same constants.
        # The certificate was computed and recorded at the winner and gated
        # nothing, which is how four of five published temperatures came to
        # rest on trajectories that do not solve the model.
        #
        # The axial/PSU chain has taken the minimum over ADMISSIBLE starts
        # since 2026-09-03 (`certificate_is_admissible`); this is the same rule
        # on the path that lacked it.
        certificate = float(newton_worst(pack(sol.x)))
        if not np.isfinite(certificate) or certificate > _int.NEWTON_ADMISSIBLE:
            failures.append(
                f"start {i}: inadmissible -- worst Newton residual "
                f"{certificate:.3g} exceeds {_int.NEWTON_ADMISSIBLE:g}, so the "
                "trajectory is not a solution of the model and its lower cost "
                "is not evidence about the constants")
            inadmissible.append((certificate, sol))
            continue
        if best is None or sol.cost < best.cost:
            best = sol

    if best is None:
        if inadmissible:
            # Named separately: "every start failed to integrate" and "every
            # start converged to a non-solution" need different fixes, and
            # reporting them identically sends the reader to the wrong one.
            worst = min(c for c, _s in inadmissible)
            raise RuntimeError(
                f"{mech.spec_id} on {run.label}: all {len(starts)} multistarts "
                f"reached INADMISSIBLE trajectories -- the best worst-residual "
                f"was {worst:.3g} against a {_int.NEWTON_ADMISSIBLE:g} "
                "threshold. The implicit solve is not converging at these "
                "constants; raise the solver's Newton budget rather than the "
                "tolerance.\n  " + "\n  ".join(failures))
        raise RuntimeError(
            f"{mech.spec_id} on {run.label}: all {len(starts)} multistarts failed:\n  "
            + "\n  ".join(failures)
        )

    resid = best.fun
    n, p_count = len(resid), len(best.x)
    dof = max(n - p_count, 1)
    s2 = float(resid @ resid) / dof

    # Laplace / delta-method covariance in log10 space, so intervals are
    # multiplicative on the constants themselves -- built on an AUDITED
    # Jacobian, never on whatever the optimiser happened to be holding. The
    # audit costs 4p residual evaluations; the alternative cost two orders of
    # magnitude on every soft interval, silently (measured 2026-08-29).
    audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x),
                                       np.asarray(best.jac))
    lo_f, hi_f = lo[free_positions], hi[free_positions]
    active = [i for i in range(p_count)
              if min(abs(best.x[i] - lo_f[i]), abs(hi_f[i] - best.x[i])) < 1e-3]
    refused_columns = list(audit.unusable_columns
                           if audit.verdict != "unverifiable" else range(p_count))
    cov, stderr, _undetermined = _derivcheck.guarded_covariance(
        audit.jacobian, s2, at_bounds=active,
        # `unusable_columns`, NOT `unverifiable_columns`. The two agree except on
        # `fd-fallback`, where the AD Jacobian has been DISCARDED: refusing a
        # column there because the tangent nobody is using could not be
        # certified over-refuses, and it silently skips the runaway columns that
        # ARE in the matrix being inverted. Measured 2026-09-02 on B29 186 C:
        # the shipped wiring left 4 of 9 constants with a finite interval where
        # this leaves 8, and its refusal set was decided by a ratio test that
        # degenerates when AD and FD are simply unrelated -- which is the
        # gradientless path's normal condition, not an edge case.
        unusable_extra=refused_columns)

    # WHETHER a variance may be quoted as an interval is a separate claim from
    # what the variance is, so it is carried separately rather than folded into
    # the number. Same exclusion set, passed from one variable, because a mask
    # indexed against a different free set than the variances it qualifies is
    # the defect it exists to prevent.
    beyond, direction_half_widths = _derivcheck.beyond_linearization(
        audit.jacobian, s2, at_bounds=active, unusable_extra=refused_columns)

    # AND THE OTHER HALF. `beyond_linearization` refuses a direction that is
    # null or enormous; nothing checked a SMALL half-width against the function
    # it approximates, and that is the one that reads as a good result and ships.
    # Measured 2026-09-04: two fits inside each other's 95% region, 7.7 decades
    # apart in k5, one reporting it unbounded and the other to 0.017 decades.
    # Two residual evaluations per direction, at the optimum only.
    unquadratic, direction_rises = _derivcheck.quadratic_validity(
        residual_np, best.x, audit.jacobian, s2, at_bounds=active,
        unusable_extra=refused_columns)
    beyond = beyond | unquadratic

    # THE MANIFOLD AT THIS SOLUTION, computed once and recorded so the design
    # consumes it rather than re-deriving it by a different rule. See
    # `derivcheck.solution_geometry` for the disagreement that motivated it.
    slot_names_free = [slot_names[i] for i in free_positions]
    geometry = _derivcheck.solution_geometry(
        audit.jacobian, s2, slot_names_free,
        unusable_extra=refused_columns, at_bounds=active)

    denom = np.outer(stderr, stderr)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)

    observed = np.asarray(run.observed)
    # R^2 is computed from the PLAIN residual, never from the objective the
    # optimiser happened to minimise. Under `censoring=one_sided` the objective
    # is zero wherever the model already sits below the bound, so an R^2 taken
    # from it is inflated by construction -- and, worse, it would not mean the
    # same thing as the R^2 of a fit run with a different treatment, which is
    # exactly the comparison anyone reading two fits wants to make. Goodness of
    # fit has to be one quantity; which residual was OPTIMISED is recorded
    # separately, in `objective_sum_of_squares`.
    plain = np.asarray(_predict(pack(best.x))) - observed
    ss_res = float(plain @ plain)
    ss_tot = float(((observed - observed.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    objective_ss = float(resid @ resid)

    # Scatter the fitted free values and their errors back into full-length
    # vectors, so a pinned fit reports the same shape as an unpinned one and a
    # pinned parameter reads as zero uncertainty rather than as missing.
    full_values = np.asarray(pack(best.x))
    full_stderr = np.zeros(n_k + 1)
    full_stderr[free_positions] = stderr
    full_cov = np.zeros((n_k + 1, n_k + 1))
    full_cov[np.ix_(free_positions, free_positions)] = cov
    # A pinned slot is not "beyond the linearisation" -- it was never estimated.
    full_beyond = np.zeros(n_k + 1, dtype=bool)
    full_beyond[free_positions] = beyond

    log10_k = full_values[:n_k]
    k_stderr = full_stderr[:n_k]
    half_width = 1.96 * k_stderr
    log10_scale = float(full_values[n_k])

    result = FitResult(
        spec_id=mech.spec_id,
        label=run.label,
        temperature_K=run.temperature_K,
        log10_k=log10_k,
        log10_k_stderr=k_stderr,
        log10_scale=log10_scale,
        r_squared=r2,
        n_points=n,
        correlation=corr,
        converged=bool(best.success),
        covariance=full_cov,
        log10_scale_stderr=float(full_stderr[n_k]),
        scale_was_free=bool(n_k not in pins),
        pinned_indices=sorted(pins),
        pinned={slot_names[i]: pins[i] for i in sorted(pins)},
        residual_sum_of_squares=ss_res,
        objective_sum_of_squares=objective_ss,
        censoring=censoring,
        constant_names=mech.constant_names,
        message=str(best.message),
        # A held parameter is never identifiable: its stderr is zero because it
        # was not estimated, and reading that zero as a tight interval reports
        # an assumption as a measurement -- which is precisely the claim the
        # M9 milestone is counted in.
        identifiable=[bool(h < IDENTIFIABLE_HALF_WIDTH_DECADES) and i not in pins
                      for i, h in enumerate(half_width)],
        jacobian_source=audit.jacobian_source,
        derivative_audit=audit.as_dict(),
        beyond_linearization=[bool(v) for v in full_beyond],
        direction_half_widths=direction_half_widths,
        direction_rises=direction_rises,
        geometry=geometry,
        newton_residual_max=newton_worst(pack(best.x)),
        multistart_total=len(starts),
        multistart_refused=len(inadmissible),
    )
    if mech.derived_names:
        result.derived_constants = _thermo.derived_constants_report(mech, result)
    return result


def fit_campaign(mech, runs, *, anchor_index=None, n_multistart=6, max_nfev=400,
                 censoring="ignore", seeds=None, solver=None):
    """Fit one mechanism to every run, sharing one site-count scale factor.

    The anchor run is fitted with the scale free; the others are then refitted
    with it held and warm-started from the nearest already-fitted temperature.
    Warm-starting matters: a cold multistart at every temperature produces
    constants that jump around for optimiser reasons rather than physical ones,
    and an Arrhenius plot through those is meaningless.

    `seeds` is one full-length start vector (constants + scale) per run, tried
    as an extra deterministic start everywhere. Its purpose is EMBEDDING: a
    mechanism that nests another can be started at the nested optimum, where it
    reproduces that optimum's residual exactly -- without it, a cold multistart
    routinely reports the richer mechanism fitting WORSE than the one it
    contains, which is an optimiser artifact a reader has no way to see.
    """
    if not runs:
        raise ValueError("no runs to fit")
    if seeds is not None and len(seeds) != len(runs):
        raise ValueError(f"{len(seeds)} seeds for {len(runs)} runs")
    if anchor_index is None:
        # The hottest run has the largest product signal and the best-conditioned
        # fit, so it is where the shared scale factor is best determined.
        anchor_index = int(np.argmax([r.temperature_K for r in runs]))

    anchor = fit_run(mech, runs[anchor_index],
                     x0=None if seeds is None else [seeds[anchor_index]],
                     n_multistart=n_multistart,
                     max_nfev=max_nfev, censoring=censoring, solver=solver)
    results = {anchor_index: anchor}

    order = sorted(range(len(runs)),
                   key=lambda i: abs(runs[i].temperature_K - runs[anchor_index].temperature_K))
    for i in order:
        if i == anchor_index:
            continue
        done = list(results)
        nearest = min(done, key=lambda j: abs(runs[j].temperature_K - runs[i].temperature_K))
        warm = np.concatenate([results[nearest].log10_k, [anchor.log10_scale]])
        x0 = [warm] if seeds is None else [warm, seeds[i]]
        results[i] = fit_run(
            mech, runs[i], x0=x0, fix_log10_scale=anchor.log10_scale,
            n_multistart=max(2, n_multistart // 2), max_nfev=max_nfev,
            censoring=censoring, solver=solver,
        )

    return [results[i] for i in range(len(runs))], anchor.log10_scale


def compare(results_by_spec):
    """Rank fitted mechanisms against each other on the same data.

    Comparison is the point of making mechanisms artifacts, so it is a first-class
    function rather than something each caller reimplements.

    Reported per mechanism: pooled R^2, total residual sum of squares, free
    parameter count, and both AIC and BIC. The information criteria matter here
    because a mechanism with more free constants will essentially always fit
    better, and reporting R^2 alone would make "add another reversible step" look
    like progress every time.
    """
    rows = []
    for spec_id, results in results_by_spec.items():
        if not results:
            continue
        n = sum(r.n_points for r in results)
        rss = sum(r.residual_sum_of_squares for r in results)
        n_params = len(results[0].log10_k) + 1
        pooled_r2 = float(np.mean([r.r_squared for r in results]))
        aic = n * np.log(max(rss, 1e-300) / n) + 2 * n_params
        bic = n * np.log(max(rss, 1e-300) / n) + n_params * np.log(n)
        rows.append({
            "spec_id": spec_id,
            "n_free_parameters": n_params,
            "mean_r_squared": pooled_r2,
            "n_points": n,
            "aic": float(aic),
            "bic": float(bic),
            "identifiable_at_anchor": int(sum(
                max(results, key=lambda r: r.temperature_K).identifiable
            )),
        })
    rows.sort(key=lambda row: row["bic"])
    for rank, row in enumerate(rows, start=1):
        row["rank_by_bic"] = rank
    return rows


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
    names = results[0].constant_names
    return {
        "constant": names[constant_index] if names else f"k{constant_index}",
        "Ea_kJ_per_mol": float(ea),
        "Ea_stderr_kJ_per_mol": float(ea_se),
        "ln_A": float(intercept),
        "n_temperatures": len(rows),
        "nonzero_at_95": bool(abs(ea) > t_crit * ea_se),
    }


#: Values `estimability` may take on a fit. Absence means `none`, which is the
#: behaviour every fit had before 2026-09-03 -- so nothing already minted
#: changes meaning. `magnitude-break` is Yao's prior-free cutoff on the
#: orthogonalisation ranking; the MSE subset criterion is deliberately NOT
#: offered here, because it needs an honest PRIOR and this campaign has one only
#: at 186 C (see `pipeline/offline_chain.py`), and taking nominals from the
#: fitted optimum makes its bias term identically zero.
ESTIMABILITY_RULES = ("none", "magnitude-break")


def rank_at(mech, run, at, *, censoring="ignore"):
    """Rank this run's constants by orthogonalised sensitivity, at its optimum.

    The ranking is taken on the AUDITED Jacobian, never the raw one. A ranking
    is an ordering of sensitivity columns, and a Jacobian that is wrong in its
    soft directions -- which is exactly where the tail of a ranking lives --
    would order the parameters by the derivative's error rather than by the
    data's information.

    Returns ``(audit, RankResult)``. The scale slot is included: whether the
    CO2 record can move the site count off what was weighed out is one of the
    questions worth asking, not a foregone conclusion.
    """
    from . import estimability as _es

    _predict, residual_fn, _newton = _make_residual(mech, run, censoring)
    # `at` is either a full parameter vector or anything carrying `log10_k` and
    # `log10_scale` -- a FitResult, or a report.json run block read back out of
    # the store. Taking the vector directly is what lets a notebook rank a fit
    # it loaded rather than one it holds in memory.
    if hasattr(at, "log10_k"):
        theta = np.concatenate([np.asarray(at.log10_k, dtype=float),
                                [float(at.log10_scale)]])
    elif isinstance(at, dict):
        theta = np.concatenate([np.asarray(at["log10_k"], dtype=float),
                                [float(at["log10_scale"])]])
    else:
        theta = np.asarray(at, dtype=float)
    if len(theta) != mech.n_constants + 1:
        raise ValueError(
            f"{run.label}: ranking needs {mech.n_constants + 1} values "
            f"(constants plus the scale), got {len(theta)}")
    residual_np = lambda v: np.asarray(residual_fn(jnp.asarray(v)))
    jac_fn = jax.jit(jax.jacfwd(residual_fn))
    audit = _derivcheck.audit_jacobian(residual_np, theta,
                                       np.asarray(jac_fn(jnp.asarray(theta))))
    names = list(mech.constant_names) + [SCALE_PIN_NAME]
    return audit, _es.rank_parameters(audit.jacobian, names)


def fit_run_estimable(mech, run, *, rule="magnitude-break", censoring="ignore",
                      log=None, x0=None, **kwargs):
    """Fit, ask what this run can actually estimate, then refit only that.

    Three steps, and the middle one is the point: fit everything, rank the
    constants on the audited Jacobian at that optimum, and cut the ranking where
    it falls off. The constants below the cut are HELD -- removed from the
    optimisation vector -- and refitted around.

    **What the held constants are held AT, and why it is not a prior.** They are
    held at the full fit's own values. That is not a Bayesian prior and is not
    claimed to be one; it is the standard estimability practice of holding a
    parameter the data cannot move at its current best guess. It is safe HERE
    precisely because the rule is `magnitude-break`, which reads only the
    ranking and needs no nominals -- the trap recorded in CLAUDE.md, where
    nominals taken from the optimum make the MSE criterion's bias term
    identically zero and answer k=1 every time, applies to `select_subset` and
    is why that rule is not offered.

    A held constant is reported with zero stderr and `identifiable=False`, so it
    can never be counted as an identification: that distinction is the one M9 is
    stated in.

    Returns ``(FitResult, decision)``.
    """
    from . import estimability as _es

    if rule not in ESTIMABILITY_RULES:
        raise ValueError(f"estimability rule must be one of {ESTIMABILITY_RULES}, "
                         f"got {rule!r}")
    say = log or (lambda _s: None)
    # `x0` seeds the FULL fit only. The refit is always started at whatever
    # optimum that reached -- passing a start for it would let the subspace fit
    # begin somewhere the full fit never was, and then a lower RSS would be the
    # optimiser talking rather than the subset.
    full = fit_run(mech, run, censoring=censoring, x0=x0, **kwargs)
    if rule == "none":
        return full, {"rule": "none"}

    audit, ranking = rank_at(mech, run, full, censoring=censoring)
    broken = _es.magnitude_break(ranking)
    k = broken["k_cutoff"]
    estimated = list(ranking.ranked_names[:k])
    names = list(mech.constant_names) + [SCALE_PIN_NAME]
    values = np.concatenate([np.asarray(full.log10_k, dtype=float),
                             [float(full.log10_scale)]])
    held = {n: float(values[names.index(n)]) for n in names if n not in estimated}
    say(f"{run.label}: ranking {ranking.ranked_names}; cut at k={k} "
        f"(gap {broken['k_gap']}, ratio {broken['gap_ratio']:.1f}x); "
        f"holding {sorted(held)}")

    # Started at the full fit's optimum: the held constants are already there,
    # so this is a refit in a subspace through the point the full fit reached,
    # never a cold search that could land somewhere unrelated and make the
    # subset look worse than it is.
    fix_scale = held.pop(SCALE_PIN_NAME, None)
    refit = fit_run(mech, run, censoring=censoring, pins=held,
                    fix_log10_scale=fix_scale, x0=[values], **kwargs)
    decision = {
        "rule": rule,
        "ranking": ranking.as_dict(),
        "magnitude_break": broken,
        "estimated": estimated,
        "held": sorted(set(names) - set(estimated)),
        "jacobian_source": audit.jacobian_source,
        "r_squared_full": float(full.r_squared),
        "r_squared_subset": float(refit.r_squared),
    }
    return refit, decision
