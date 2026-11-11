"""Fit the five-step mechanism to a measured CO2 transient.

Follows the approach in `TransientCatalysis/examples`, with the same
justifications:

- **The measured CO and O2 traces drive the ODE directly.** Nothing is idealised
  to a square wave. In the reference analysis, idealising capped the quality
  of the fit, because the real valve switch is not a step and the bed's dispersion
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
  and a different local optimum -- on every run. The reference analysis hit
  exactly that: a visibly different R^2 from one seed to another.
"""


from __future__ import annotations


import zlib


from dataclasses import dataclass, field


import jax


import jax.numpy as jnp


import numpy as np


from scipy import optimize, stats


from tcat_kinetics import integrate as _int
from tcat_kinetics import thermo as _thermo
from tcat_kinetics.data import (  # noqa: F401 -- re-exported: callers still reach these as fit.X
    CENSORING_TREATMENTS, DEFAULT_LOG10_BOUNDS, LOG10_SCALE_BOUNDS, SCALE_PIN_NAME, Run,
    _make_residual, constant_bounds, resample,
)
from . import derivcheck as _derivcheck
from . import parallel as _parallel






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
    # Exactly rounded, like the winner's it is compared against
    # (parallel.sum_of_squares); scipy's own is a BLAS dot product.
    polish.cost = 0.5 * _parallel.sum_of_squares(polish.fun)
    return polish


#: What each solver's stop code says about the fit. `least_squares`: 0 is the
#: budget, 1-4 its tolerances; trust-constr (the constrained polish): 0 is the
#: budget, 1-2 its tolerances.
_STOP_CODES = {
    "least_squares": {-1: "improper input", 0: "max_nfev reached", 1: "gtol", 2: "ftol",
                      3: "xtol", 4: "ftol and xtol"},
    "trust-constr": {0: "maxiter reached", 1: "gtol", 2: "xtol", 3: "callback"},
}


def stalled_at_start(sol, start) -> bool:
    """A descent that never left its start: one evaluation, or the start returned.

    On a flat region least_squares meets gtol at its first evaluation and reports
    success, so neither `converged` nor the certificate can tell this from an
    optimum (tcat-fit#29: a raw seeded draw won the anchor at a negative R^2)."""
    nfev = getattr(sol, "nfev", None)
    return (nfev is not None and nfev <= 1) or np.array_equal(np.asarray(sol.x), np.asarray(start))


#: A stalled start is FLAT when no Jacobian column reaches this fraction of the
#: residual norm. Measured on the tcat-fit#29 stalls: column norms 1e-13 and 1e-9
#: against residuals of order 0.1. A real fit always has a live column (the scale's
#: alone is of the order of the prediction), so a warm start that stops at once
#: because it sits AT an optimum is not flat.
FLAT_JACOBIAN_RTOL = 1e-6


def flat_at_start(sol, start) -> bool:
    """A start that stalled because the model is flat there, not because it is optimal.

    Stalling alone is the WRONG test: a seed at an optimum (an embedding warm start,
    a reversible parent seeded from its irreversible guess) meets gtol at its
    first evaluation too, and refusing it is a false positive that stopped a
    study's run of record (2026-11-02). Flatness is what tcat-fit#29's dead starts had
    and an optimum never has."""
    if not stalled_at_start(sol, start):
        return False
    jac = getattr(sol, "jac", None)
    if jac is None:
        return False
    jac = np.asarray(jac.toarray() if hasattr(jac, "toarray") else jac, dtype=float)
    if jac.size == 0 or not np.all(np.isfinite(jac)):
        return False
    scale = float(np.sqrt(_parallel.sum_of_squares(np.asarray(sol.fun, dtype=float))))
    return float(np.max(np.linalg.norm(jac, axis=0))) <= FLAT_JACOBIAN_RTOL * max(scale, np.finfo(float).tiny)


def prefer(candidate, incumbent) -> bool:
    """Whether `candidate` beats `incumbent` as the multistart winner.

    A start that moved always beats one that sat on a FLAT region, whatever their
    costs: that low cost is the model being flat at a random point, not evidence
    of an optimum. A start that stalled at an optimum is an ordinary candidate.
    Among equals, lower cost wins (the longstanding rule)."""
    if incumbent is None:
        return True
    if candidate.flat_at_start != incumbent.flat_at_start:
        return incumbent.flat_at_start
    return candidate.cost < incumbent.cost


def descent_record(sol, max_nfev, method="least_squares", **extra) -> dict:
    """How the descent that produced a reported optimum stopped.

    Without it a budget-terminated fit and a converged one are indistinguishable
    in an artifact (the 50-evaluation scoring descent of a
    reduction ladder once decided a verdict, and nothing recorded that it had run out).
    `budget_exhausted` is the status saying the solver stopped on its budget rather
    than on a tolerance; `stop` names which. Reporting only: nothing here is hashed.
    """
    status = getattr(sol, "status", None)
    status = int(status) if status is not None else None
    nfev = getattr(sol, "nfev", None)
    return {
        "method": method,
        "nfev": int(nfev) if nfev is not None else None,
        "max_nfev": int(max_nfev),
        "status": status,
        "stop": _STOP_CODES.get(method, {}).get(status, str(getattr(sol, "message", ""))),
        "budget_exhausted": status == 0,
        **extra,
    }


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
    #: How the winning descent stopped (`descent_record`): nfev, the solver's
    #: status and its meaning, and whether the budget ran out.
    descent: dict = field(default_factory=dict)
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
    #: scipy's first-order optimality (scaled gradient infinity norm) at the
    #: returned point. A reduction child that refits BELOW its parent's residual
    #: says the parent stopped short (seen at ratios well below one); this is the
    #: number that says so before a child has to.
    optimality: float = None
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
            "optimality": (float(self.optimality) if self.optimality is not None else None),
            "multistart_total": int(self.multistart_total),
            "multistart_refused": int(self.multistart_refused),
            "descent": dict(self.descent),
            "message": self.message,
        }


def _run_problem(mech, run, censoring, solver, held_values, free_positions):
    """One run's residual, Jacobian and certificate over the free parameters.

    Built from picklable inputs so a worker process can rebuild what the
    parent's closures hold (`parallel.map_units`); `fit_run` builds it the same
    way in-process.
    """
    from types import SimpleNamespace

    predict, residual_fn, newton_worst = _make_residual(mech, run, censoring, solver=solver)
    held = jnp.asarray(held_values)

    def pack(free):
        return held.at[jnp.asarray(free_positions)].set(jnp.asarray(free))

    def residual_np(free):
        return np.asarray(residual_fn(pack(free)))

    jac_fn = jax.jit(jax.jacfwd(residual_fn))

    def jac_np(free):
        return np.asarray(jac_fn(pack(free)))[:, free_positions]

    return SimpleNamespace(predict=predict, residual_fn=residual_fn, newton_worst=newton_worst,
                           pack=pack, residual_np=residual_np, jac_np=jac_np)


def _descend_start(problem, unit):
    """One multistart descent and its convergence certificate, as a unit.

    Never raises for an expected failure: ("error", why) is data the caller's
    reduction records, exactly as the serial loop recorded it.
    """
    start, bounds, max_nfev = unit
    try:
        sol = optimize.least_squares(problem.residual_np, start, jac=problem.jac_np,
                                     bounds=bounds, x_scale="jac", max_nfev=max_nfev)
        # Exactly rounded in the process that solved, before any comparison
        # (parallel.sum_of_squares): scipy's own is a BLAS dot product.
        sol.cost = 0.5 * _parallel.sum_of_squares(sol.fun)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return "error", f"{type(exc).__name__}: {exc}"
    certificate = (float(problem.newton_worst(problem.pack(sol.x)))
                   if np.isfinite(sol.cost) else float("nan"))
    return "ok", (sol, certificate)


def fit_run(mech, run, *, seed_label=None, n_multistart=6, fix_log10_scale=None,
            x0=None, max_nfev=400, pins=None, censoring="ignore", solver=None,
            guards=True, simultaneous_options=None):
    """Fit one mechanism to one run. Returns a FitResult.

    ``solver="collocation-simultaneous"`` routes the whole call to the
    simultaneous transcription (`simultaneous_differential`), which returns a
    FitResult of the same shape; `simultaneous_options` carries its hashed
    knobs (`element_s`, `ncp`, `window_s`, `nlp_backend`). Every other solver
    name is a marching integrator (`integrate.NEWTON_BUDGETS`).

    ``guards=False`` skips the post-fit machinery -- the derivative audit, the
    guarded covariance, the linearisation and rise checks, the geometry -- and
    returns a result whose intervals are ABSENT (stderr inf, nothing
    identifiable, `jacobian_source` "skipped", empty geometry) rather than
    unverified. For scoring a candidate by its residual only, where the winner
    is refitted with the guards on before anything reads its intervals.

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
    any other (anything affecting the output must be hashed). Until then the FitResult carries
    `pinned` by name and value, which keeps the provenance visible even though
    it is not yet in the artifact id.
    """
    # The simultaneous name is compared as a string on purpose: `simultaneous`
    # imports this module, so importing it here at the top would be circular,
    # and the name is `simultaneous.SOLVER_NAME`.
    if solver == "collocation-simultaneous":
        from . import simultaneous_differential as _sd

        return _sd.fit_run_simultaneous_differential(
            mech, run, seed_label=seed_label, n_multistart=n_multistart,
            fix_log10_scale=fix_log10_scale, x0=x0, max_nfev=max_nfev, pins=pins,
            censoring=censoring, guards=guards, **(simultaneous_options or {}))
    if simultaneous_options:
        raise ValueError(
            f"simultaneous_options {sorted(simultaneous_options)} were passed under the "
            f"marching solver {solver or _int.DEFAULT_SOLVER!r}, which would ignore them; a "
            "hashed knob must be READ")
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
    held_values = [pins.get(i, 0.0) for i in range(n_k + 1)]
    free_positions = [i for i in range(n_k + 1) if i not in pins]
    problem_args = (mech, run, censoring, solver, held_values, free_positions)
    problem = _run_problem(*problem_args)
    _predict, residual_fn, newton_worst = problem.predict, problem.residual_fn, problem.newton_worst
    pack, residual_np, jac_np = problem.pack, problem.residual_np, problem.jac_np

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
    n_stalled = 0
    n_flat = 0
    # The starts are independent descents: run concurrently (`parallel`), then
    # reduced here IN START ORDER, exactly as the serial loop did.
    outcomes = _parallel.map_units(
        _descend_start, [(start, bounds, max_nfev) for start in starts],
        setup=_run_problem, setup_args=problem_args, problem=problem)
    for i, (start, (kind, payload)) in enumerate(zip(starts, outcomes)):
        if kind == "error":
            # Record why. A start that lands somewhere the ODE cannot be
            # integrated is normal and expected; a start that fails for a
            # different reason is a bug, and swallowing both identically lets
            # the second masquerade as the first.
            failures.append(f"start {i}: {payload}")
            continue
        sol, certificate = payload
        # The cost a winner is chosen by: exactly rounded, so it does not depend
        # on which process evaluated it (parallel.sum_of_squares).
        sol.cost = 0.5 * _parallel.sum_of_squares(sol.fun)
        if not np.isfinite(sol.cost):
            failures.append(f"start {i}: non-finite cost")
            continue
        # THE CONVERGENCE CERTIFICATE IS A GATE, NOT A FOOTNOTE.
        #
        # An unconverged trajectory is not a solution of the equations, and it
        # is FREE TO FIT THE DATA BETTER than any solution can -- so an
        # optimiser that is not told otherwise will hunt for one. Measured
        # 2026-09-04 at the per-temperature optima of a real campaign under the
        # 6x6 budget: worst residuals orders of magnitude above the 1e-6
        # threshold, with an unconverged point's RSS sitting well BELOW the
        # converged one at the same constants.
        # The certificate was computed and recorded at the winner and gated
        # nothing, which is how most of the reported temperatures came to
        # rest on trajectories that do not solve the model.
        #
        # The axial chain has taken the minimum over ADMISSIBLE starts
        # since 2026-09-03 (`certificate_is_admissible`); this is the same rule
        # on the path that lacked it.
        if not np.isfinite(certificate) or certificate > _int.NEWTON_ADMISSIBLE:
            failures.append(
                f"start {i}: inadmissible -- worst Newton residual "
                f"{certificate:.3g} exceeds {_int.NEWTON_ADMISSIBLE:g}, so the "
                "trajectory is not a solution of the model and its lower cost "
                "is not evidence about the constants")
            inadmissible.append((certificate, sol))
            continue
        sol.stalled_at_start = stalled_at_start(sol, start)
        sol.flat_at_start = flat_at_start(sol, start)
        n_stalled += sol.stalled_at_start
        n_flat += sol.flat_at_start
        if prefer(sol, best):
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
    s2 = _parallel.sum_of_squares(resid) / dof

    # Laplace / delta-method covariance in log10 space, so intervals are
    # multiplicative on the constants themselves -- built on an AUDITED
    # Jacobian, never on whatever the optimiser happened to be holding. The
    # audit costs 4p residual evaluations; the alternative cost two orders of
    # magnitude on every soft interval, silently (measured 2026-08-29).
    if not guards:
        unguarded = _unguarded_result(mech, run, best, starts, inadmissible, pins, slot_names,
                                      pack, _predict, newton_worst, resid, n_k, free_positions,
                                      censoring)
        unguarded.descent = descent_record(best, max_nfev, stalled_at_start=bool(best.stalled_at_start),
                                           flat_at_start=bool(best.flat_at_start),
                                           multistart_stalled=int(n_stalled),
                                           multistart_flat=int(n_flat))
        return unguarded
    # The guards' evaluations go through the same pool as the descents.
    evaluate = _parallel.evaluator(_run_problem, problem_args, problem)
    audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x),
                                       np.asarray(best.jac), evaluate=evaluate)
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
        # ARE in the matrix being inverted. Measured 2026-09-02 on a real run:
        # the shipped wiring left under half the constants with a finite interval
        # where this leaves nearly all, and its refusal set was decided by a ratio test that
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
        unusable_extra=refused_columns, evaluate=evaluate)
    beyond = beyond | unquadratic

    # THE MANIFOLD AT THIS SOLUTION, computed once and recorded so the design
    # consumes it rather than re-deriving it by a different rule. See
    # `derivcheck.solution_geometry` for the disagreement that motivated it.
    slot_names_free = [slot_names[i] for i in free_positions]
    geometry = _derivcheck.solution_geometry(
        audit.jacobian, s2, slot_names_free,
        unusable_extra=refused_columns, at_bounds=active,
        theta=best.x, lower=lo_f, upper=hi_f)

    # THE CURVATURE THE INTERVAL STANDS ON. The integrator is second-order
    # differentiable through its implicit steps (forward-over-forward through
    # custom_root, measured 2026-09-29), so the exact Hessian of the objective
    # is one more pass, and derivcheck.curvature_certificate reads it against
    # the Gauss-Newton one the covariance is built from. Recorded, not gated:
    # the first re-run on real data measures it.
    curvature = _curvature_report(residual_fn, pack, best.x, audit.jacobian, s2,
                                  slot_names_free, refused_columns, active)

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
    ss_res = _parallel.sum_of_squares(plain)
    ss_tot = _parallel.sum_of_squares(observed - observed.mean())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    objective_ss = _parallel.sum_of_squares(resid)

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
        # an assumption as a measurement -- in precisely the flag a count of
        # identified constants is read from.
        identifiable=[bool(h < IDENTIFIABLE_HALF_WIDTH_DECADES) and i not in pins
                      for i, h in enumerate(half_width)],
        jacobian_source=audit.jacobian_source,
        derivative_audit={**audit.as_dict(), "curvature": curvature},
        beyond_linearization=[bool(v) for v in full_beyond],
        direction_half_widths=direction_half_widths,
        direction_rises=direction_rises,
        geometry=geometry,
        newton_residual_max=newton_worst(pack(best.x)),
        optimality=float(best.optimality),
        multistart_total=len(starts),
        multistart_refused=len(inadmissible),
        descent=descent_record(best, max_nfev, stalled_at_start=bool(best.stalled_at_start),
                                           flat_at_start=bool(best.flat_at_start),
                                           multistart_stalled=int(n_stalled),
                                           multistart_flat=int(n_flat)),
    )
    if mech.derived_names:
        result.derived_constants = _thermo.derived_constants_report(mech, result)
    return result


def _curvature_report(residual_fn, pack, x_free, jacobian, s2, names, unusable, at_bounds):
    """`derivcheck.curvature_certificate` on the exact Hessian of 0.5 sum r^2 over
    the FREE parameters. A Hessian that cannot be formed (a non-finite second
    derivative at a stiff corner) is reported as such rather than raised: the
    certificate is evidence about the intervals, not a gate on the fit."""
    def half_sse(free):
        r = residual_fn(pack(free))
        return 0.5 * jnp.sum(r * r)

    try:
        hessian = np.asarray(jax.jacfwd(jax.jacfwd(half_sse))(jnp.asarray(x_free, dtype=float)))
    except Exception as exc:  # noqa: BLE001 -- a report field, never a crash
        return {"kept": [], "ratios": [], "min_eigenvalue": None, "flagged": [], "negative": [],
                "note": f"the exact Hessian could not be formed: {type(exc).__name__}: {exc}"}
    return _derivcheck.curvature_certificate(hessian, jacobian, s2, names,
                                             unusable_extra=unusable, at_bounds=at_bounds)


def _unguarded_result(mech, run, best, starts, inadmissible, pins, slot_names, pack,
                      _predict, newton_worst, resid, n_k, free_positions, censoring):
    """A FitResult with the point estimate and residual only; every interval absent."""
    observed = np.asarray(run.observed)
    plain = np.asarray(_predict(pack(best.x))) - observed
    ss_res = _parallel.sum_of_squares(plain)
    ss_tot = _parallel.sum_of_squares(observed - observed.mean())
    full_values = np.asarray(pack(best.x))
    stderr = np.full(n_k + 1, np.inf)
    stderr[[i for i in range(n_k + 1) if i not in free_positions]] = 0.0
    return FitResult(
        spec_id=mech.spec_id, label=run.label, temperature_K=run.temperature_K,
        log10_k=full_values[:n_k], log10_k_stderr=stderr[:n_k],
        log10_scale=float(full_values[n_k]),
        r_squared=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        n_points=len(observed), correlation=np.zeros((len(free_positions),) * 2),
        converged=bool(best.success), covariance=np.full((n_k + 1, n_k + 1), np.nan),
        log10_scale_stderr=float(stderr[n_k]), scale_was_free=bool(n_k not in pins),
        pinned_indices=sorted(pins), pinned={slot_names[i]: pins[i] for i in sorted(pins)},
        residual_sum_of_squares=ss_res, objective_sum_of_squares=_parallel.sum_of_squares(resid),
        censoring=censoring, constant_names=mech.constant_names, message=str(best.message),
        identifiable=[False] * n_k, jacobian_source="skipped",
        derivative_audit={"verdict": "skipped"},
        beyond_linearization=[True] * (n_k + 1), direction_half_widths=[], direction_rises=[],
        geometry={"free": [], "refused_by_guard": [], "null_columns": [], "flat_directions": [],
                  "note": "guards skipped: a scoring fit, no intervals"},
        newton_residual_max=newton_worst(pack(best.x)),
        optimality=float(best.optimality),
        multistart_total=len(starts), multistart_refused=len(inadmissible),
    )


def refuse_unusable_anchor(mech, run, anchor) -> None:
    """Refuse a campaign whose anchor did not fit, before its scale is shared.

    The anchor's log10_scale is held on every other run and its constants seed
    their warm starts, so a dead anchor sets the whole campaign quietly
    (tcat-fit#29: a stalled anchor at a negative R^2 pinned its scale onto the
    other runs, which all reported `converged`). R^2 <= 0 is no better than the mean of the
    data, which no anchor can be allowed to be; a FLAT winner means every
    admissible start sat where the model does not respond. A winner that stalled
    at an optimum (a seeded anchor) is not refused: that was the false positive of
    2026-11-02."""
    why = []
    if anchor.descent.get("flat_at_start"):
        why.append(f"its winning start never moved (nfev {anchor.descent.get('nfev')}, "
                   f"stop {anchor.descent.get('stop')}) and the model is flat there: every "
                   "admissible start sat on a flat region")
    if not anchor.r_squared > 0:
        why.append(f"R^2 {anchor.r_squared:.4g} is no better than the data's mean")
    if why:
        raise RuntimeError(
            f"{mech.spec_id}: anchor run {run.label} is unusable -- " + "; ".join(why)
            + ". Its scale and constants would be propagated to every other run. Seed the "
            "anchor (`seeds`, a warm-start fit), raise multistart, or choose another anchor.")


def fit_campaign(mech, runs, *, anchor_index=None, n_multistart=6, max_nfev=400,
                 censoring="ignore", seeds=None, solver=None, guards=True,
                 simultaneous_options=None):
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
                     max_nfev=max_nfev, censoring=censoring, solver=solver, guards=guards,
                     simultaneous_options=simultaneous_options)
    refuse_unusable_anchor(mech, runs[anchor_index], anchor)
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
            censoring=censoring, solver=solver, guards=guards,
            simultaneous_options=simultaneous_options,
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
#: offered here, because it needs an honest PRIOR, which a campaign rarely has
#: at every temperature, and taking nominals from the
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
    ranking and needs no nominals -- a recorded trap, where
    nominals taken from the optimum make the MSE criterion's bias term
    identically zero and answer k=1 every time, applies to `select_subset` and
    is why that rule is not offered.

    A held constant is reported with zero stderr and `identifiable=False`, so it
    can never be counted as an identification: that distinction is the one a count of
    identified constants is stated in.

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


