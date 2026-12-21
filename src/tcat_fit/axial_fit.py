"""Fitting the axially dispersed bed: per-temperature campaigns and the joint fit.

This module is to `tcat_kinetics.axial` what `fit.py` and `joint.py` are to the
gradientless integrator, and it reuses their machinery wherever the machinery is
about the PARAMETERISATION or the guards rather than the reactor:

- `fit.FitResult` is the per-run result container, so the report and model writers
  work unchanged. The scale slot -- which the bed does not fit, because the record's
  measured site density supplies the coupling -- carries the bed-computed physical
  value with `scale_was_free=False`.
- `thermo_model.JointThermoModel` and `joint.JointFitResult` carry over for the
  joint fit: they map physical (log10A, Ea, dH, dS) parameters to rate-constant
  vectors and know nothing about any integrator. The joint model's scale is pinned.
- The guards are the gradientless path's: the integrator's certificate gates every
  start and the winner is the minimum over ADMISSIBLE starts; the audited Jacobian,
  the guarded covariance, the width refusal, the rise test and the solution geometry
  run at the optimum; an anchor run that did not fit is refused before it seeds the
  others.

What is genuinely different from the differential fitters, and why:

- **Channels are never resampled onto a shared grid.** The quadrupole timestamps
  each mass separately; the model is evaluated at each channel's own stamps
  (model -> data, `jnp.interp`), so no inter-mass alignment is invented.
- **The residual can carry several channels**, range-weighted, because under a bed
  the reactant outlet is a prediction rather than the forcing. Which channels are
  fitted is the hashed `channels` parameter.
- **The forward model is expensive** (seconds, not milliseconds), so multistart
  counts are small and deterministic starts do the work.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np

from tcat_kinetics import axial as _ax
from tcat_kinetics import data as _data
from tcat_kinetics import inlet as _inlet
from tcat_kinetics import integrate as _int
from tcat_kinetics.data import FIT_CHANNELS
from tcat_kinetics.thermo import closure_extend
from . import derivcheck as _derivcheck
from . import fit as _fit
from . import joint as _joint
from . import parallel as _parallel
from . import starts as _starts
from . import threshold as _threshold


def admissible(certificate) -> bool:
    """The rule every path gates on: a finite certificate at or below the threshold."""
    return bool(np.isfinite(certificate) and certificate <= _int.NEWTON_ADMISSIBLE)


def certificate_at(prepared, k) -> float:
    """The bed integrator's certificate at a full constant vector: the worst
    implicit-solve residual (fixed step) or 0/inf (error-controlled), from ONE
    integration that keeps only the outlet row."""
    import jax.numpy as jnp

    gated = getattr(prepared.outlet, "with_certificate", None)
    if gated is not None:
        _conc, worst = gated(jnp.asarray(k), prepared.inlet, prepared.theta0, prepared.c0)
    else:                                     # a hand-built Prepared in a test
        _gas, _theta, worst = prepared.integrate(jnp.asarray(k), prepared.inlet,
                                                 prepared.theta0, prepared.c0)
    return float(worst)



@dataclass
class AxialRun:
    """One run, as the axial reactor sees it: raw channels, bed, conditions."""

    label: str
    temperature_K: float
    bed: "_ax.Bed"
    #: {species: (stamps_s, mole_fraction)} -- raw, per-channel clocks.
    channels: dict
    #: {species: (mask, bound)} for channels that declare censoring.
    censored: dict
    #: Output of `data.axial_conditions`.
    conditions: dict
    tracer: str = "Ar"

    def __post_init__(self):
        if self.tracer not in self.channels:
            raise ValueError(
                f"{self.label} has no {self.tracer} channel; the inlet cannot be "
                "reconstructed without the co-fed tracer"
            )


def axial_run_from(mech, reactor: dict, document: dict, table: dict) -> AxialRun:
    """Build an AxialRun from a dataset artifact's document + table."""
    species = list(mech.gas)
    tracer = (reactor.get("inlet_reconstruction") or {}).get("tracer", "Ar")
    channels = _data.axial_channels(document, table, species + [tracer])
    censored = {}
    for name in species:
        if name not in channels:
            continue
        mask, bound = _data.axial_censoring(document, table, name)
        if mask is not None:
            censored[name] = (mask, bound)
    return AxialRun(
        label=document.get("dataset_id", "run"),
        temperature_K=_data.temperature_K(document),
        bed=_data.bed_from(document),
        channels=channels,
        censored=censored,
        conditions=_data.axial_conditions(document),
    )


@dataclass
class Prepared:
    """One run compiled against one reactor configuration and timestep."""

    run: AxialRun
    times: np.ndarray
    inlet: object                    # jnp (n_step, n_gas) concentrations at node 0
    outlet: object                   # outlet(k, inlet, theta0, c0, species)
    #: integrate(k, inlet, theta0, c0) -> (gas field, coverage field). Exposed
    #: because the fields are the reactor model's actual content -- a notebook
    #: showing the axial gradient needs them, not only the outlet trace.
    integrate: object
    theta0: object
    c0: object
    grid: "_ax.AxialGrid"
    #: The hashed `solver` value this run was prepared for. `fit_run_axial`
    #: dispatches on it: the marching solvers run scipy over `outlet`, the
    #: simultaneous transcription hands the whole problem to an NLP (in which
    #: case `integrate`/`outlet` here are the DEFAULT shooting integrator,
    #: kept for warm starts and display, never for the fit's own residual).
    solver: str = "backward-euler-damped"
    #: `axial.build_operators` output, stashed because the simultaneous
    #: transcription rebuilds the spatial operators from it rather than
    #: consuming the CN propagators.
    operators: dict | None = None
    #: Transcription knobs for the simultaneous solver (element_s, ncp),
    #: hashed by the tool layer only when passed. Empty for marching solvers.
    simultaneous_options: dict = field(default_factory=dict)
    #: (start_time, end_time) in the record's clock, s, or None for the whole
    #: record. Only stamps inside it are scored; `times` then begins
    #: `data.PULSE_BUFFER_S` before the start, from the bed `bed_start` names.
    score_window: tuple | None = None
    #: What the bed holds when the integration begins (`tcat_kinetics.axial.
    #: BED_STARTS`): the hashed `bed_start`, `clean` when the tool is given none.
    bed_start: str = "clean"


#: Axial integrator selection, by the tool's hashed `solver` parameter.
#:
#: `backward-euler-damped` is the default: Strang split, Crank-Nicolson transport,
#: node-local implicit surface solved by CONVERGED damped Newton (no in-loop
#: projection; smooth trust limiter; the worst per-step residual is carried out of
#: the scan as a certificate), derivatives by the implicit function theorem. It is
#: first order in the step, and its implicit solves have a measured non-solution
#: region an optimiser can find, which is why the certificate GATES every start.
#:
#: `kvaerno5-diffrax` integrates the SAME semi-discrete equations with an
#: error-controlled ESDIRK method (diffrax's Kvaerno5: L-stable, order 5, embedded
#: error estimate, PID step control), forward-mode derivatives. It is the solver for
#: numbers to quote: the fixed-step scheme's outlet error is a few percent of range
#: at millisecond steps and first order (tcat-kinetics tests/test_axial_golden.py),
#: while two tolerances of this one agree far more closely. Its certificate is 0 or
#: +inf; rejected steps are reported apart. The tolerance is the hashed `rtol`.
#: diffrax is optional (the `adaptive` extra of tcat-kinetics) and its absence is a
#: named refusal.
#:
#: `backward-euler-gated-20x20` (contract 0.16.0) is the default's scheme with the
#: node-local surface Newton solve stopped at convergence, at most 20 + 20, instead
#: of always running 6 + 6 (`tcat_kinetics.axial.SURFACE_STEPS`). The fixed budget
#: runs out where a surface species is driven towards zero: on the 2026-12-19 Pd
#: seven-temperature joint bed fit the three hottest runs stopped at certificates
#: ~1e6 at 0.75 ms, and this step certified all seven at the same points (worst
#: 8.5e-8) at about 3x the time per run. Not the default: the default is kept bit
#: for bit because every axial artifact so far is minted under it.
#:
#: `collocation-simultaneous` (EXPERIMENTAL; `simultaneous.py`) transcribes the
#: same equations into one NLP over states and constants, conservative bed only.
#:
#: Two names are RESERVED and refused: `linear-cn-damped` and `qss-gas-damped`
#: were measured envelopes (a linear CN step that disperses above Courant ~2, and a
#: quasi-steady gas that deletes the bed's holdup) with no use a fit should make of
#: them; their code is gone and the names stay so an artifact minted under them
#: is still explained (`solvers.json`).
ADAPTIVE_SOLVER = "kvaerno5-diffrax"
DEFAULT_SOLVER = "backward-euler-damped"
GATED_SOLVER = "backward-euler-gated-20x20"
#: Default `rtol` of the error-controlled bed when the tool is given none.
ADAPTIVE_DEFAULT_RTOL = 1e-8
REMOVED_SOLVERS = {
    "linear-cn-damped": "a linear Crank-Nicolson step that disperses above Courant ~2",
    "qss-gas-damped": "a quasi-steady gas, a measured null on transient data",
}


def _compile_adaptive(mech, bed, grid, operators, *, velocity=_ax.DEFAULT_VELOCITY,
                      rate_basis="per-catalyst-mass", rtol=ADAPTIVE_DEFAULT_RTOL):
    from tcat_kinetics import adaptive as _adaptive

    # `inlet_knots` stays unset: declaring the inlet table's breakpoints as diffrax
    # `jump_ts` was measured not to help inside a fitter (forcing a step at every
    # knot is the opposite of adaptivity), so the controller finds the kinks itself.
    return _adaptive.compile_kvaerno5_integrator(
        mech, bed, grid, operators, rtol=rtol, velocity=velocity, rate_basis=rate_basis)


#: The built-in solvers. Internal: a solver from outside this spoke is offered
#: through the `tcat_fit.axial_solvers` entry-point group and selected as
#: `plugin:<name>` (`solver_plugins`), which hashes its source into the artifact
#: id. Writing into this table instead mints under a bare name that says
#: nothing about the code behind it.
AXIAL_SOLVERS = {
    DEFAULT_SOLVER: _ax.compile_axial_integrator,
    GATED_SOLVER: functools.partial(_ax.compile_axial_integrator, surface_step=GATED_SOLVER),
    ADAPTIVE_SOLVER: _compile_adaptive,
}
#: The marching beds: the ones that implement every `bed_start`.
MARCHING_SOLVERS = (DEFAULT_SOLVER, GATED_SOLVER)


def prepare(mech, reactor: dict, run: AxialRun, dt: float,
            solver: str = "backward-euler-damped",
            simultaneous_options: dict | None = None,
            rtol: float | None = None,
            start_time: float | None = None,
            end_time: float | None = None,
            bed_start: str | None = None) -> Prepared:
    """Compile the integrator for one run and reconstruct its inlet.

    `bed_start` (the tool's hashed parameter; None means `clean`) names what the
    bed holds when the integration begins (`tcat_kinetics.axial.BED_STARTS`).
    `carrier` -- the run's DECLARED carrier stream (`carrier_mol_frac`, the injector
    shut) at every node over the equilibrium surface under it, the state a reactor
    that has run on its carrier starts a recording from -- is implemented by the
    built-in marching beds only (`MARCHING_SOLVERS`): the error-controlled bed, the simultaneous
    transcription and plugin solvers refuse it rather than start from a clean bed
    under a name that says otherwise. It is never read off the reconstructed inlet,
    whose first row carries trace CO from the tracer shift on measured runs.

    `start_time` / `end_time` (s, the record's clock) are the gradientless
    path's scoring window (`data.window`) carried to the bed: only stamps in
    the interval are scored, and the bed is integrated from a CLEAN bed
    `data.PULSE_BUFFER_S` before the start. The inlet is still reconstructed
    over the whole record and then cut, so the tracer shift sees the same
    signal with or without a window; the integrators march on row index, so a
    cut grid needs no other change. The simultaneous transcription windows by
    its own `window_s` and refuses these.

    The residence time used by the tracer shift is the EMPTY-BED time A*L/Q_T --
    the reference implementation's convention, reproduced exactly because the
    reconstructed inlet is an input to every fitted constant.

    `rtol` is the error-controlled solver's tolerance (the tool's hashed `rtol`);
    the marching solvers ignore it, since `dt` is their only resolution knob.
    For `kvaerno5-diffrax` `dt` still sets the OUTPUT grid the trace is
    interpolated from and the inlet table's spacing.
    """
    import jax.numpy as jnp

    from . import simultaneous as _sim
    from . import solver_plugins as _plugins

    # Resolve the solver FIRST, before anything is compiled: an unknown name
    # or an unsupported reactor configuration should fail naming the contract,
    # not an attribute of a half-built preparation.
    windowed = start_time is not None or end_time is not None
    if windowed and solver == _sim.SOLVER_NAME:
        raise ValueError(
            f"start_time/end_time are not implemented under {_sim.SOLVER_NAME}: the "
            "transcription windows the record by its own window_s and buffer "
            "(simultaneous.BUFFER_S); use a marching solver for a scored window")
    bed_start = _ax.DEFAULT_BED_START if bed_start is None else str(bed_start)
    if bed_start not in _ax.BED_STARTS:
        raise ValueError(
            f"bed_start {bed_start!r} is not implemented; this spoke implements "
            f"{list(_ax.BED_STARTS)} (default {_ax.DEFAULT_BED_START!r})")
    if bed_start != _ax.DEFAULT_BED_START and solver not in MARCHING_SOLVERS:
        raise ValueError(
            f"bed_start={bed_start!r} is implemented by the marching bed "
            f"({' and '.join(map(repr, MARCHING_SOLVERS))}) only; under {solver!r} the run would start from a "
            "clean bed, so it is refused rather than mislabelled")
    if solver in REMOVED_SOLVERS:
        raise ValueError(
            f"axial solver {solver!r} ({REMOVED_SOLVERS[solver]}) is reserved and no longer "
            f"implemented; use {DEFAULT_SOLVER!r} or {ADAPTIVE_SOLVER!r}")
    if solver == _sim.SOLVER_NAME:
        # The transcription refuses unsupported reactor settings up front.
        _sim.check_supported(mech, reactor)
        # The default shooting integrator supplies warm starts and display
        # trajectories; the fit itself never evaluates it.
        compiler = _ax.compile_axial_integrator
    elif solver in AXIAL_SOLVERS:
        compiler = AXIAL_SOLVERS[solver]
    elif _plugins.is_plugin(solver):
        # An installed package's solver (`solver_plugins`). The pinned spelling
        # carries its source digest, and that spelling is what the run records.
        plugin = _plugins.resolve(solver)
        solver = plugin.identity
        compiler = functools.partial(_plugins.compile_with, plugin)
    else:
        raise ValueError(
            f"axial solver {solver!r} is not implemented; this spoke implements "
            f"{sorted(AXIAL_SOLVERS) + [_sim.SOLVER_NAME]}, and installed packages may "
            f"add solvers as {_plugins.PREFIX}<name> (entry-point group "
            f"{_plugins.ENTRY_POINT_GROUP!r})"
        )

    # A specification that names no outlet closure gets the conservative one
    # (`axial.DEFAULT_OUTLET`); `psu` reproduces the reference's discretisation
    # and has to be asked for.
    grid = _ax.AxialGrid(
        n_nodes=int(reactor.get("nodes", 21)),
        convection=reactor.get("convection", "upwind2"),
        outlet=reactor.get("outlet", _ax.DEFAULT_OUTLET),
    )
    conditions = run.conditions
    total_flow = conditions["total_flow_m3_s"]
    injector_fracs = conditions["injector_mol_frac"]
    carrier_fracs = conditions["carrier_mol_frac"]
    injected = [name for name in mech.gas if name in injector_fracs]
    if len(injected) != 1:
        raise ValueError(
            f"{run.label}: expected exactly one mechanism gas in the injector "
            f"stream, found {injected}; the dilution correction is written for a "
            "single pulsed species"
        )
    injector_species = injected[0]

    # Mixed-feed fractions, for the (composition-frozen) dispersion coefficients.
    ratio_inj = conditions["injector_m3_s"] / total_flow
    ratio_car = conditions["carrier_m3_s"] / total_flow
    feed = {name: value * ratio_inj for name, value in injector_fracs.items()}
    feed.update({name: value * ratio_car for name, value in carrier_fracs.items()})
    for name in mech.gas:
        feed.setdefault(name, 0.0)

    operators = _ax.build_operators(
        mech, run.bed, grid,
        temperature_K=run.temperature_K,
        pressure_Pa=conditions["pressure_Pa"],
        feed_mol_frac=feed,
        total_flow_m3_s=total_flow,
        dt=dt,
        carrier=conditions.get("carrier", "He"),
        tracer=run.tracer,
        injector_fraction=float(injector_fracs[injector_species]),
        injector_species=injector_species,
        carrier_mol_frac=carrier_fracs,
    )
    keywords = {"rate_basis": reactor.get("rate_basis", "per-catalyst-mass"),
                "velocity": reactor.get("velocity", _ax.DEFAULT_VELOCITY)}
    if solver == ADAPTIVE_SOLVER:
        keywords["rtol"] = ADAPTIVE_DEFAULT_RTOL if rtol is None else float(rtol)
    if bed_start != _ax.DEFAULT_BED_START:
        keywords["bed_start"] = bed_start
    integrate, outlet = compiler(mech, run.bed, grid, operators, **keywords)

    stops = [stamps[-1] for name, (stamps, _v) in run.channels.items()]
    times = np.arange(0.0, min(stops) + dt, dt)

    tracer_stamps, tracer_values = run.channels[run.tracer]
    residence = run.bed.volume_m3 / total_flow
    reconstructed = _inlet.reconstruct(
        tracer_stamps, tracer_values, times,
        residence_time_s=residence,
        injector_fractions=injector_fracs,
        carrier_fractions=carrier_fracs,
        tracer=run.tracer,
        carrier_flow=conditions["carrier_m3_s"],
    )
    c_total = operators["concentration_total"]
    columns = [np.clip(reconstructed.get(name, np.zeros(len(times))), 0.0, None)
               * c_total for name in mech.gas]
    inlet = np.stack(columns, axis=1)

    score_window = None
    if windowed:
        t0 = float(times[0]) if start_time is None else float(start_time)
        t1 = float(times[-1]) if end_time is None else float(end_time)
        if t1 <= t0:
            raise ValueError(f"{run.label}: end_time {t1} s is not after start_time {t0} s")
        rows = (times >= t0 - _data.PULSE_BUFFER_S - 1e-9) & (times <= t1 + 1e-9)
        if rows.sum() < 2:
            raise ValueError(
                f"{run.label}: the window {t0}-{t1} s holds no integration step; the "
                f"record spans {times[0]:.2f}-{times[-1]:.2f} s")
        times, inlet = times[rows], inlet[rows]
        score_window = (t0, t1)

    theta0, c0 = _ax.clean_bed(mech, grid)
    return Prepared(run=run, times=times, inlet=jnp.asarray(inlet), outlet=outlet,
                    integrate=integrate, theta0=theta0, c0=c0, grid=grid,
                    solver=solver, operators=operators,
                    simultaneous_options=dict(simultaneous_options or {}),
                    score_window=score_window, bed_start=bed_start)


def _observations(prepared: Prepared, channel_names, censoring: str):
    """(stamps, values, weight, mask, bound) per fitted channel.

    Range weights, as the reference uses: the channels differ by an order of
    magnitude in absolute size, and an unweighted sum would fit CO and ignore CO2.
    Stamps beyond the integration window are dropped -- the model cannot be
    evaluated there -- and so are stamps outside `prepared.score_window`. The
    range weight is then the window's range, as on the gradientless path.
    """
    out = {}
    horizon = prepared.times[-1]
    for name in channel_names:
        if name not in prepared.run.channels:
            raise ValueError(
                f"{prepared.run.label} has no {name} channel to fit against; it "
                f"carries {sorted(prepared.run.channels)}"
            )
        stamps, values = prepared.run.channels[name]
        keep = stamps <= horizon
        if prepared.score_window is not None:
            t0, t1 = prepared.score_window
            keep &= (stamps >= t0 - 1e-9) & (stamps <= t1 + 1e-9)
            if not keep.any():
                raise ValueError(
                    f"{prepared.run.label}: the window {t0}-{t1} s holds no {name} stamp")
        stamps, values = stamps[keep], values[keep]
        weight = 1.0 / max(float(values.max() - values.min()), 1e-30)
        mask = bound = None
        if censoring == "one_sided" and name in prepared.run.censored:
            full_mask, bound = prepared.run.censored[name]
            mask = full_mask[keep]
        out[name] = (stamps, values, weight, mask, bound)
    return out


def scoring_summary(prepared: Prepared, k, names) -> dict:
    """What a fit on this run scored, read off ONE integration at `k`.

    The window, the stamps per channel, and n_eff = sum over channels of
    n / tau of the range-weighted residual (`threshold.effective_n`, the
    quantity tcat-reduce's F-form gate is computed at). Written into the bed's
    report so a gate on an axial fit is computed from the counts the fit used,
    not reconstructed from the record. `k` is the FULL constant vector
    (`per_run_constants` for a per-temperature fit).
    """
    import jax.numpy as jnp

    from . import threshold as _threshold

    observed = _observations(prepared, names, "ignore")
    traces = _outlet_traces(prepared, jnp.asarray(k), names)
    segments, stamps, taus = [], {}, {}
    for name in names:
        t, values, weight, _m, _b = observed[name]
        segment = weight * (np.interp(t, prepared.times, np.asarray(traces[name])) - values)
        segments.append(segment)
        stamps[name] = int(len(t))
        taus[name] = float(_threshold.integrated_autocorrelation(segment))
    return {
        "label": prepared.run.label,
        "temperature_K": prepared.run.temperature_K,
        "score_window_s": None if prepared.score_window is None else list(prepared.score_window),
        "integrated_from_s": float(prepared.times[0]),
        "stamps": stamps,
        "tau": taus,
        "n_eff": float(_threshold.effective_n(segments)),
    }


def per_run_constants(mech, run: AxialRun, log10_k) -> np.ndarray:
    """A per-temperature fit's reported log10 constants -> the k the bed integrates."""
    extend = closure_extend(mech, run.temperature_K, run.conditions["pressure_Pa"])
    log10_full = extend(np.asarray(log10_k)) if extend else np.asarray(log10_k)
    return 10.0 ** np.asarray(log10_full)


def _outlet_traces(prepared: Prepared, k, names) -> dict:
    """Outlet mole-fraction trace of every requested channel, from ONE integration.

    The compiled integrator exposes ``outlet.all`` (every species from one
    trajectory); scoring two channels through ``outlet`` twice paid for two
    trajectories. Falls back to the per-species call for an outlet that does not
    carry ``all`` (a hand-built ``Prepared`` in a test).
    """
    every = getattr(prepared.outlet, "all", None)
    if every is None:
        return {name: prepared.outlet(k, prepared.inlet, prepared.theta0,
                                      prepared.c0, name) for name in names}
    traces = every(k, prepared.inlet, prepared.theta0, prepared.c0)
    gas_index = {name: i for i, name in enumerate(prepared.operators["species"])}
    return {name: traces[:, gas_index[name]] for name in names}


def _traces_and_certificate(prepared: Prepared, k, names):
    """`_outlet_traces` and `certificate_at` from ONE integration, for the search.

    The step rejection below needs the certificate at every trial point; asking
    `certificate_at` and `_outlet_traces` separately would integrate twice per
    evaluation. The traces are the integrator's outlet concentrations over the
    total concentration, the arithmetic `outlet.all` does inside its own jit;
    `test_bed_step_rejection.py` holds the two bit-identical, which is what keeps
    every admissible evaluation, and so every fit that never meets a
    non-solution, exactly what it was before the rejection existed.
    """
    import jax.numpy as jnp

    gated = getattr(prepared.outlet, "with_certificate", None)
    if gated is None:                         # a hand-built Prepared in a test
        return _outlet_traces(prepared, k, names), certificate_at(prepared, k)
    conc, worst = gated(jnp.asarray(k), prepared.inlet, prepared.theta0, prepared.c0)
    traces = conc / prepared.operators["concentration_total"]
    gas_index = {name: i for i, name in enumerate(prepared.operators["species"])}
    return {name: traces[:, gas_index[name]] for name in names}, float(worst)


def _rejecting(residual_from_traces, traces_and_certificate, plain_np, rejected, start_point):
    """The search's residual: a trial point whose trajectory fails the certificate
    returns a NON-FINITE residual, which scipy's trust region treats as a failed
    step (it shrinks the radius and retries), so the search stays where the model
    can be solved.

    The gradientless joint fitter has done this since 2026-09-30
    (`joint._joint_problem`); the bed fitters gated only each start's ENDPOINT, and
    on 2026-12-19 the Pd seven-temperature joint bed fit walked from a start whose
    every run certified at 1e-8 into a region where the three hottest runs' surface
    solves had not converged (certificates ~1e6), because those trajectories fit
    about 3% better than any solution there (fragile 35). Every start was then
    refused at its endpoint after 3 h. The START is never refused -- a seed may
    itself be a non-solution, and the optimiser must be allowed to leave it; the
    endpoint gate still decides which starts count. The audits and the rise test
    keep the plain residual: they probe the model's own curvature at the optimum.
    """
    def residual_np(v):
        v = np.asarray(v, dtype=float)
        if start_point[0] is not None and np.array_equal(v, start_point[0]):
            return plain_np(v)
        traces, worst = traces_and_certificate(v)
        r = np.asarray(residual_from_traces(traces))
        if admissible(worst):
            return r
        rejected[0] += 1
        return np.full_like(r, np.nan)

    return residual_np




# --------------------------------------------------------------------------- #
# Per-temperature fits
# --------------------------------------------------------------------------- #

def fit_run_axial(mech, reactor, prepared: Prepared, *, mode="co-and-co2",
                  censoring="ignore", x0=None, n_multistart=3, max_nfev=150,
                  seed_label=None, pins=None):
    """Fit one run's outlet channels. Mirrors `fit.fit_run`; no scale factor.

    Returns a `fit.FitResult` whose scale slot is PINNED at the bed-computed
    physical value log10(N_sites / n_dot_total) -- informational, zero variance,
    `scale_was_free=False` -- so every downstream consumer of the differential
    result shape keeps working without learning about reactors.

    `pins` holds constants at stated log10 values, keyed by NAME (see
    `fit.resolve_pins`; the positional trap this avoids is the same one
    `free_vector_from_named` documents further down). A held constant is
    REMOVED from the optimisation vector rather than boxed in by near-degenerate
    bounds: an interval computed around a constrained optimum is not a
    statement about data, and a near-null column left in the factorisation
    drags the whole inverse with it (measured -- see derivcheck.py).

    Holding is a fit-time decision, not a specification change. Which
    parameters this experiment can support is the subject of
    `estimability.select_subset`; the specification keeps its published
    physical bounds either way, and the result records the held set by name so
    the conditionality travels with the numbers.

    Pins do NOT enter the multistart seed. The contract is determinism per
    seed label, and the random starts are drawn in the free subspace, so two
    fits with different held sets are different searches by construction.
    """
    import jax
    import jax.numpy as jnp
    from scipy import optimize

    from . import simultaneous as _sim

    if prepared.solver == _sim.SOLVER_NAME:
        return _sim.fit_run_simultaneous(
            mech, reactor, prepared, mode=mode, censoring=censoring, x0=x0,
            n_multistart=n_multistart, max_nfev=max_nfev, pins=pins,
            seed_label=seed_label, **prepared.simultaneous_options)

    run = prepared.run
    names = FIT_CHANNELS[mode]
    observed = _observations(prepared, names, censoring)
    n_k = mech.n_constants
    bounds = _fit.constant_bounds(mech)

    held_at = _fit.resolve_pins(mech, pins)
    if any(i < 0 or i >= n_k for i in held_at):
        raise KeyError(f"pinned position outside 0..{n_k - 1}: {sorted(held_at)}")
    free_positions = [i for i in range(n_k) if i not in held_at]
    if not free_positions:
        raise ValueError(
            f"every constant of {mech.spec_id} is pinned; there is nothing to fit")
    held_vector = jnp.asarray([held_at.get(i, 0.0) for i in range(n_k)])
    free_slots = jnp.asarray(free_positions)
    free_bounds = bounds[free_positions]
    n_free = len(free_positions)

    def pack(free):
        """Free vector -> full constant vector, pins in their own slots."""
        return held_vector.at[free_slots].set(jnp.asarray(free))

    extend = closure_extend(mech, run.temperature_K,
                            run.conditions["pressure_Pa"])

    stamp_arrays = {name: jnp.asarray(obs[0]) for name, obs in observed.items()}
    value_arrays = {name: jnp.asarray(obs[1]) for name, obs in observed.items()}
    times = jnp.asarray(prepared.times)

    def predict(log10_constants):
        log10_full = extend(log10_constants) if extend else log10_constants
        k = 10.0 ** log10_full
        return _outlet_traces(prepared, k, names)

    def from_traces(traces):
        parts = []
        for name in names:
            stamps, values, weight, mask, bound = observed[name]
            modelled = jnp.interp(stamp_arrays[name], times, traces[name])
            plain = modelled - value_arrays[name]
            if mask is not None and bound is not None:
                one_sided = jnp.maximum(modelled - bound, 0.0)
                plain = jnp.where(jnp.asarray(mask), one_sided, plain)
            parts.append(weight * plain)
        return jnp.concatenate(parts)

    def residual(log10_free):
        return from_traces(predict(pack(log10_free)))

    # NOT jitted as a whole, on purpose: the integration inside is already one
    # compiled call, and fusing the few residual-assembly ops around it moves the
    # result at roundoff (measured: jit(residual) != residual, ~3e-16 relative).
    # Bit-identity with the recorded goldens is worth more than the microseconds.
    residual_np = lambda v: np.asarray(residual(jnp.asarray(v)))
    jac = jax.jit(jax.jacfwd(residual))
    jac_np = lambda v: np.asarray(jac(jnp.asarray(v)))

    # Starts may be given full-length (the natural thing to write, and what a
    # warm start from an unpinned fit produces); they are cut down to the free
    # subspace here rather than at every call site.
    deterministic = [np.asarray(s, dtype=float)[free_positions]
                     if len(np.asarray(s)) == n_k else np.asarray(s, dtype=float)
                     for s in (x0 or [])]
    label = seed_label or f"{mech.spec_id}:{run.label}:{mode}"
    lower_f, upper_f = free_bounds[:, 0], free_bounds[:, 1]
    starts = _starts.draw(lower_f, upper_f, n_multistart, label, deterministic=deterministic)
    tally = _starts.Tally(tried=len(starts))

    def certify(free):
        """The integrator's certificate at a free vector: one integration."""
        log10_full = extend(pack(free)) if extend else pack(free)
        return certificate_at(prepared, 10.0 ** log10_full)

    def traces_and_certificate(free):
        packed = pack(jnp.asarray(free))
        k = 10.0 ** (extend(packed) if extend else packed)
        return _traces_and_certificate(prepared, k, names)

    rejected_trials, start_point = [0], [None]
    search_np = _rejecting(from_traces, traces_and_certificate, residual_np,
                           rejected_trials, start_point)

    # THE CERTIFICATE GATES EVERY START, as on the gradientless path: an
    # unconverged trajectory is free to fit the data better than any solution of
    # the model, and the bed's fixed-step scheme has a measured non-solution
    # region an optimiser finds. The winner is the minimum over ADMISSIBLE starts.
    best, failures = None, []
    for i, start in enumerate(starts):
        start_point[0] = np.asarray(start, dtype=float)
        try:
            sol = optimize.least_squares(
                search_np, np.asarray(start, dtype=float),
                jac=jac_np, bounds=(lower_f, upper_f),
                x_scale="jac", max_nfev=max_nfev)
        except _fit.SOLVE_FAILURES as exc:
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            tally.failed += 1
            continue
        sol.cost = 0.5 * _parallel.sum_of_squares(sol.fun)
        if not np.isfinite(sol.cost):
            failures.append(f"start {i}: non-finite cost")
            tally.failed += 1
            continue
        certificate = certify(sol.x)
        if not admissible(certificate):
            failures.append(f"start {i}: inadmissible (certificate {certificate:.3g})")
            tally.refused += 1
            continue
        sol.stalled_at_start = _fit.stalled_at_start(sol, start)
        sol.flat_at_start = _fit.flat_at_start(sol, start)
        if _fit.prefer(sol, best):
            best = sol
    if best is None:
        tally.reasons = failures
        raise _starts.refuse(f"{mech.spec_id} on {run.label} (bed)", tally)

    # Restart at the winner: least_squares' trust region shrinks on the way in
    # and an xtol stop at a shrunken radius is a stall, not a minimum. Kept only
    # when it is admissible AND no worse.
    declines = []
    start_point[0] = np.asarray(best.x, dtype=float)
    polish = _fit.restart_at_winner(
        search_np, best.x, jac_np, (lower_f, upper_f),
        max(max_nfev // 2, 50), log=declines.append)
    if polish is not None and polish.cost <= best.cost:
        if admissible(certify(polish.x)):
            polish.stalled_at_start, polish.flat_at_start = best.stalled_at_start, best.flat_at_start
            best = polish
        else:
            declines.append("winner restart reached an inadmissible trajectory; kept the winner")

    # Laplace covariance from the weighted residual's Jacobian, with the SAME
    # guards as the gradientless path: the audited Jacobian, the guarded
    # covariance, the width refusal, the rise test and the solution geometry.
    resid = best.fun
    dof = max(len(resid) - n_free, 1)
    s2 = _parallel.sum_of_squares(resid) / dof
    audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x),
                                       np.asarray(best.jac))
    active = _fit.at_bounds(best.x, lower_f, upper_f)
    # `unusable_columns`, NOT `unverifiable_columns`: on `fd-fallback` the AD
    # Jacobian is discarded, and the runaway columns of the FD one are the ones
    # in the matrix being inverted.
    refused_columns = list(audit.unusable_columns
                           if audit.verdict != "unverifiable" else range(n_free))
    cov_reduced, stderr_reduced, artifact_reduced = _derivcheck.guarded_covariance(
        audit.jacobian, s2, at_bounds=active, unusable_extra=refused_columns)
    if artifact_reduced.any():
        cov_reduced[artifact_reduced, :] = 0.0
        cov_reduced[:, artifact_reduced] = 0.0
    beyond_reduced, direction_half_widths = _derivcheck.beyond_linearization(
        audit.jacobian, s2, at_bounds=active, unusable_extra=refused_columns)
    unquadratic, direction_rises = _derivcheck.quadratic_validity(
        residual_np, best.x, audit.jacobian, s2, at_bounds=active,
        unusable_extra=refused_columns)
    beyond_reduced = beyond_reduced | unquadratic
    geometry = _derivcheck.solution_geometry(
        audit.jacobian, s2, [mech.constant_names[i] for i in free_positions],
        unusable_extra=refused_columns, at_bounds=active,
        theta=np.asarray(best.x), lower=lower_f, upper=upper_f)

    # Scatter back to full length, so a pinned fit reports the same shape as an
    # unpinned one: a held constant carries its value with zero uncertainty --
    # an assumption, stated as one -- rather than going missing.
    cov_free = np.zeros((n_k, n_k))
    cov_free[np.ix_(free_positions, free_positions)] = cov_reduced
    stderr_free = np.zeros(n_k)
    stderr_free[free_positions] = stderr_reduced
    artifact_columns = np.zeros(n_k, dtype=bool)
    artifact_columns[free_positions] = artifact_reduced
    beyond = np.zeros(n_k + 1, dtype=bool)
    beyond[free_positions] = beyond_reduced

    # Per-channel plain R2 -- never from the censored objective.
    traces = predict(pack(best.x))
    per_channel_r2, plain_parts = {}, []
    for name in names:
        stamps, values, weight, _m, _b = observed[name]
        modelled = np.interp(stamps, prepared.times, np.asarray(traces[name]))
        ss_res = _parallel.sum_of_squares(modelled - values)
        ss_tot = _parallel.sum_of_squares(values - values.mean())
        per_channel_r2[name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        plain_parts.append(weight * (modelled - values))
    plain = np.concatenate(plain_parts)

    # The integrator's certificate at the optimum, and (error-controlled solver)
    # its rejected steps, which are cost and are reported apart.
    packed = pack(best.x)
    k_best = 10.0 ** (extend(packed) if extend else packed)
    newton_worst = certificate_at(prepared, k_best)
    counter = getattr(prepared.outlet, "rejected_steps", None)
    rejected = (float(counter(jnp.asarray(k_best), prepared.inlet, prepared.theta0, prepared.c0))
                if counter is not None else None)

    # The bed-computed physical coupling, reported in the scale slot the result
    # shape reserves. Not fitted; its stderr is zero and says so.
    physical_scale = _data.physical_log10_scale(
        run.bed.catalyst_mass_kg * 1e3,
        run.bed.site_density_mol_per_kg * 1e3,     # mol/kg -> umol/g
        run.conditions["total_flow_m3_s"] / _data.SCCM_TO_M3_S)

    full_cov = np.zeros((n_k + 1, n_k + 1))
    full_cov[:n_k, :n_k] = cov_free
    half_width = 1.96 * stderr_free
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_vec = np.sqrt(np.clip(np.diag(cov_free), 1e-300, None))
        correlation = cov_free / np.outer(scale_vec, scale_vec)
    np.fill_diagonal(correlation, 1.0)

    pinned_names = {mech.constant_names[i]: held_at[i] for i in sorted(held_at)}
    observed_r2 = per_channel_r2.get(names[-1])
    return _fit.FitResult(
        spec_id=mech.spec_id,
        label=run.label,
        temperature_K=run.temperature_K,
        log10_k=np.asarray(pack(best.x), dtype=float),
        log10_k_stderr=stderr_free,
        log10_scale=physical_scale,
        log10_scale_stderr=0.0,
        scale_was_free=False,
        correlation=correlation,
        covariance=full_cov,
        constant_names=tuple(mech.constant_names),
        pinned_indices=sorted(held_at) + [n_k],
        pinned={**pinned_names, _fit.SCALE_PIN_NAME: physical_scale},
        # The LAST channel of the mode is the product the mode is named for
        # (`data.FIT_CHANNELS`); every channel's R2 is in `message` and the report.
        r_squared=observed_r2,
        n_points=len(resid),
        residual_sum_of_squares=_parallel.sum_of_squares(plain),
        objective_sum_of_squares=_parallel.sum_of_squares(resid),
        censoring=censoring,
        # A held constant is not identifiable, nor is one whose interval the rise
        # test or the width guard refused (`fit.identifiable_flags`).
        identifiable=_fit.identifiable_flags(half_width, beyond[:n_k], held_at),
        beyond_linearization=[bool(v) for v in beyond],
        direction_half_widths=direction_half_widths,
        direction_rises=direction_rises,
        geometry=geometry,
        jacobian_source=audit.jacobian_source,
        derivative_audit=audit.as_dict(),
        newton_residual_max=float(newton_worst),
        optimality=float(best.optimality),
        converged=bool(best.status > 0),
        multistart_total=len(starts),
        multistart_refused=tally.refused,
        starts={**tally.as_dict(), "rejected_trial_steps": int(rejected_trials[0])},
        scale_policy={"policy": "bed", "log10_scale": physical_scale,
                      "note": "computed from the record's bed (catalyst mass, site density) "
                              "and flows; the bed supplies the coupling, so it is not fitted"},
        solver=prepared.solver,
        channels=tuple(names),
        rejected_steps=rejected,
        descent=_fit.descent_record(best, max_nfev, stalled_at_start=bool(best.stalled_at_start),
                                    flat_at_start=bool(best.flat_at_start)),
        message=(f"per-channel R2: "
                 + ", ".join(f"{n}={v:.4f}" for n, v in per_channel_r2.items())
                 + (f"; {len(failures)} start(s) failed or refused" if failures else "")
                 + ("; " + "; ".join(declines) if declines else "")
                 + f"; {len(starts)} start(s) tried"
                 + ((f"; curvature unusable for "
                     + ",".join(np.asarray(mech.constant_names)[artifact_columns]))
                    if artifact_columns.any() else "")
                 + ("; pinned: " + ", ".join(f"{n}={v:.2f}"
                                             for n, v in pinned_names.items())
                    if pinned_names else "")),
    )


def fit_campaign_axial(mech, reactor, prepared_runs, *, mode="co-and-co2",
                       censoring="ignore", n_multistart=3, max_nfev=150,
                       seeds=None, pins=None, log=lambda s: None):
    """Every run, hottest-anchor + nearest-temperature warm-start chain.

    `fit.fit_campaign`'s ordering and its anchor refusal, minus its scale-sharing
    mechanics: the bed supplies the coupling at every temperature, so there is
    nothing to hold fixed and the runs are coupled only through the warm starts.

    `pins` applies the SAME held set at every temperature. Holding different
    constants at different temperatures would make the per-run results
    incomparable -- each would be conditional on a different assumption -- so
    there is one mapping, not one per run.
    """
    if not prepared_runs:
        raise ValueError("no runs to fit")
    anchor_index = int(np.argmax([p.run.temperature_K for p in prepared_runs]))
    log(f"anchor: {prepared_runs[anchor_index].run.label} (hottest)")
    anchor = fit_run_axial(
        mech, reactor, prepared_runs[anchor_index], mode=mode,
        censoring=censoring, n_multistart=n_multistart, max_nfev=max_nfev,
        x0=None if seeds is None else [seeds[anchor_index]], pins=pins)
    # An anchor that did not fit seeds every other run: refused here as on the
    # gradientless path (`fit.refuse_unusable_anchor`).
    _fit.refuse_unusable_anchor(mech, prepared_runs[anchor_index].run, anchor)
    results = {anchor_index: anchor}

    order = sorted(range(len(prepared_runs)),
                   key=lambda i: abs(prepared_runs[i].run.temperature_K
                                     - prepared_runs[anchor_index].run.temperature_K))
    for i in order:
        if i == anchor_index:
            continue
        done = list(results)
        nearest = min(done, key=lambda j: abs(prepared_runs[j].run.temperature_K
                                              - prepared_runs[i].run.temperature_K))
        x0 = [results[nearest].log10_k]
        if seeds is not None:
            x0.append(seeds[i])
        results[i] = fit_run_axial(
            mech, reactor, prepared_runs[i], mode=mode, censoring=censoring,
            n_multistart=max(2, n_multistart // 2), max_nfev=max_nfev, x0=x0,
            pins=pins)
        log(f"{results[i].label}: {results[i].message}")
    return [results[i] for i in range(len(prepared_runs))]


# --------------------------------------------------------------------------- #
# The joint thermodynamically-consistent fit
# --------------------------------------------------------------------------- #

def fit_joint_axial(model, prepared_runs, x0, *, mode="co-and-co2",
                    n_multistart=2, max_nfev=300, seed_label="joint-axial",
                    pins=None, log=lambda s: None):
    """`joint.fit_joint`'s shape with the bed as the forward model.

    `model` is a `thermo_model.JointThermoModel` built by `build_from_spec` over
    the SAME AxialRun list (only `temperature_K` is read from the runs). Starts
    follow `starts.draw` around `x0`; every start is gated on the certificate over
    every run; the guards run at the optimum as on the gradientless joint path.
    The model's scale parameter is pinned: the residual never reads it, and the
    optimiser never sees it -- reporting carries it at zero with a note rather
    than dropping the slot, so the parameter names stay aligned with the
    differential joint fit's.
    """
    import jax
    import jax.numpy as jnp
    from scipy import optimize

    names = FIT_CHANNELS[mode]
    observed = [_observations(p, names, "ignore") for p in prepared_runs]
    *_, iscale = model.slices()

    # Holds, by joint-parameter NAME (log10A_*, Ea_*, dH_*, dS_*). Same
    # discipline as the per-temperature path: a held parameter is REMOVED from
    # the optimisation vector, not boxed in, so its column never enters the
    # factorisation. With pins=None the free set is what it always was.
    order = {str(n): i for i, n in enumerate(model.names)}
    held_at = {}
    for key, value in dict(pins or {}).items():
        if key not in order:
            raise KeyError(f"{key!r} is not a parameter of this joint model; "
                           f"it carries {list(model.names)}")
        if order[key] == iscale:
            raise KeyError(f"{key!r} is pinned by construction here -- the bed "
                           f"supplies the coupling, so the residual never "
                           f"reads it")
        held_at[order[key]] = float(value)
    free = [i for i in range(model.n_params)
            if i != iscale and i not in held_at]
    if not free:
        raise ValueError("every joint parameter is pinned; nothing to fit")
    free_idx = jnp.asarray(free)
    n_free = len(free)
    # Zeros everywhere but the holds, so an unpinned fit is bit-identical to
    # what this function did before pins existed.
    base = np.zeros(model.n_params)
    for i, v in held_at.items():
        base[i] = v
    base_arr = jnp.asarray(base)

    def unpack(theta_free):
        return base_arr.at[free_idx].set(theta_free)

    stamp_arrays = [{n: jnp.asarray(obs[n][0]) for n in names} for obs in observed]
    value_arrays = [{n: jnp.asarray(obs[n][1]) for n in names} for obs in observed]
    times = [jnp.asarray(p.times) for p in prepared_runs]

    def run_constants(theta, i):
        return 10.0 ** model.log10_constants(
            theta, prepared_runs[i].run.temperature_K, model.gas_terms[i])

    def from_traces(per_run):
        parts = []
        for i, traces in enumerate(per_run):
            for name in names:
                modelled = jnp.interp(stamp_arrays[i][name], times[i], traces[name])
                weight = observed[i][name][2]
                parts.append(weight * (modelled - value_arrays[i][name]))
        return jnp.concatenate(parts)

    def residual(theta_free):
        theta = unpack(theta_free)
        return from_traces([_outlet_traces(prepared, run_constants(theta, i), names)
                            for i, prepared in enumerate(prepared_runs)])

    def traces_and_certificate(theta_free):
        """Every run's traces and the worst certificate over them, one integration
        per run. Stops integrating at the first run that fails: the point is
        rejected whatever the others say, and its residual is never read."""
        theta = unpack(jnp.asarray(theta_free))
        per_run, worst = [], 0.0
        for i, prepared in enumerate(prepared_runs):
            traces, c = _traces_and_certificate(prepared, run_constants(theta, i), names)
            per_run.append(traces)
            worst = c if not np.isfinite(c) else max(worst, c)
            if not admissible(worst):
                break
        if len(per_run) < len(prepared_runs):     # rejected: shape only matters
            return None, worst
        return per_run, worst

    residual_np = lambda v: np.asarray(residual(jnp.asarray(v)))   # eager: see fit_run_axial
    jac = jax.jit(jax.jacfwd(residual))
    jac_np = lambda v: np.asarray(jac(jnp.asarray(v)))

    def certify(theta_free):
        """The worst certificate over every run's trajectory at a free vector."""
        theta = unpack(jnp.asarray(theta_free))
        worst = 0.0
        for i, prepared in enumerate(prepared_runs):
            k = 10.0 ** model.log10_constants(theta, prepared.run.temperature_K,
                                              model.gas_terms[i])
            worst = max(worst, certificate_at(prepared, k))
        return worst

    rejected_trials, start_point = [0], [None]
    n_residual = sum(len(obs[n][0]) for obs in observed for n in names)

    def search_np(v):
        v = np.asarray(v, dtype=float)
        if start_point[0] is not None and np.array_equal(v, start_point[0]):
            return residual_np(v)
        per_run, worst = traces_and_certificate(v)
        if per_run is not None and admissible(worst):
            return np.asarray(from_traces(per_run))
        rejected_trials[0] += 1
        return np.full(n_residual, np.nan)

    lower, upper = model.lower[free], model.upper[free]
    starts = _starts.draw(lower, upper, n_multistart, seed_label,
                          deterministic=[np.asarray(x0, dtype=float)[free]],
                          half_width=_starts.joint_half_widths(np.asarray(model.names)[free]))
    tally = _starts.Tally(tried=len(starts),
                          half_width=_starts.joint_half_widths(np.asarray(model.names)[free]))

    # Every start is GATED on the certificate over every run, and the winner is
    # the minimum over admissible starts, as on every other path.
    best, start_costs, failures = None, [], []
    for i, start in enumerate(starts):
        start_point[0] = np.asarray(start, dtype=float)
        try:
            sol = optimize.least_squares(search_np, start, jac=jac_np,
                                         bounds=(lower, upper),
                                         x_scale="jac", max_nfev=max_nfev)
        except _fit.SOLVE_FAILURES as exc:
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            tally.failed += 1
            continue
        sol.cost = 0.5 * _parallel.sum_of_squares(sol.fun)
        start_costs.append(float(sol.cost))
        if not np.isfinite(sol.cost):
            failures.append(f"start {i}: non-finite cost")
            tally.failed += 1
            continue
        certificate = certify(sol.x)
        log(f"start {i}: cost {sol.cost:.6g}, nfev {sol.nfev}, certificate {certificate:.3g}, "
            f"rejected trial steps so far {rejected_trials[0]}")
        if not admissible(certificate):
            failures.append(f"start {i}: inadmissible (certificate {certificate:.3g})")
            tally.refused += 1
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        tally.reasons = failures
        raise _starts.refuse("the joint bed fit", tally)

    # Restart at the winner (trust-region re-expansion), kept only if admissible.
    n_restarts = 0
    start_point[0] = np.asarray(best.x, dtype=float)
    polish = _fit.restart_at_winner(search_np, best.x, jac_np,
                                    (lower, upper),
                                    max(max_nfev // 2, 50), log=log)
    if polish is not None and polish.cost <= best.cost:
        if admissible(certify(polish.x)):
            best, n_restarts = polish, 1
        else:
            log("winner restart reached an inadmissible trajectory; kept the winner")

    finite_columns = np.isfinite(np.asarray(best.jac)).all(axis=0)
    resid = best.fun
    dof = max(len(resid) - n_free, 1)
    s2 = _parallel.sum_of_squares(resid) / dof
    joint_audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x),
                                             np.asarray(best.jac))
    active_j = _fit.at_bounds(best.x, lower, upper)
    refused_columns = list(joint_audit.unusable_columns
                           if joint_audit.verdict != "unverifiable" else range(n_free))
    cov_free, _stderr_free, unusable_free = _derivcheck.guarded_covariance(
        joint_audit.jacobian, s2, at_bounds=active_j, unusable_extra=refused_columns)
    if unusable_free.any():
        cov_free[unusable_free, :] = 0.0
        cov_free[:, unusable_free] = 0.0
        for index in np.where(unusable_free)[0]:
            cov_free[index, index] = np.inf
    # The guards the gradientless joint path runs, run here too.
    beyond_free, direction_half_widths = _derivcheck.beyond_linearization(
        joint_audit.jacobian, s2, at_bounds=active_j, unusable_extra=refused_columns)
    unquadratic, direction_rises = _derivcheck.quadratic_validity(
        residual_np, np.asarray(best.x), joint_audit.jacobian, s2, at_bounds=active_j,
        unusable_extra=refused_columns)
    beyond_free = beyond_free | unquadratic
    geometry = _derivcheck.solution_geometry(
        joint_audit.jacobian, s2, [model.names[i] for i in free],
        unusable_extra=refused_columns, at_bounds=active_j,
        theta=np.asarray(best.x), lower=lower, upper=upper)

    theta = np.zeros(model.n_params)
    for i, v in held_at.items():
        theta[i] = v
    theta[free] = best.x
    covariance = np.zeros((model.n_params, model.n_params))
    covariance[np.ix_(free, free)] = cov_free
    beyond = np.zeros(model.n_params, dtype=bool)
    beyond[free] = beyond_free

    # Per-run, per-channel plain R2.
    per_run_r2 = []
    for i, prepared in enumerate(prepared_runs):
        k = 10.0 ** np.asarray(model.log10_constants(
            jnp.asarray(theta), prepared.run.temperature_K, model.gas_terms[i]))
        traces = _outlet_traces(prepared, jnp.asarray(k), names)
        entry = {"label": prepared.run.label,
                 "temperature_K": prepared.run.temperature_K}
        for name in names:
            stamps, values, _w, _m, _b = observed[i][name]
            modelled = np.interp(stamps, prepared.times, np.asarray(traces[name]))
            ss_res = _parallel.sum_of_squares(modelled - values)
            ss_tot = _parallel.sum_of_squares(values - values.mean())
            entry[name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        per_run_r2.append(entry)

    return _joint.JointFitResult(
        theta=theta,
        covariance=covariance,
        names=model.names,
        pinned={model.names[i]: float(v) for i, v in sorted(held_at.items())},
        per_run_r2=per_run_r2,
        rss=_parallel.sum_of_squares(resid),
        n_points=len(resid),
        converged=bool(best.status > 0),
        message=str(best.message) + (f"; {len(failures)} start(s) failed or refused"
                                     if failures else "")
                + ((f"; curvature unusable for "
                    + ",".join(np.asarray(model.names)[free][unusable_free]))
                   if unusable_free.any() else ""),
        n_starts_tried=len(starts),
        start_costs=start_costs,
        jacobian_was_finite=bool(finite_columns.all()),
        jacobian_source=joint_audit.jacobian_source,
        derivative_audit=joint_audit.as_dict(),
        beyond_linearization=[bool(v) for v in beyond],
        direction_rises=direction_rises,
        geometry=geometry,
        direction_half_widths=direction_half_widths,
        # The certificate at the reported optimum, over every run: the joint bed
        # fit computed none before, so its report could not say whether its
        # trajectories solved the model.
        newton_residual_max=certify(best.x),
        optimality=float(best.optimality),
        n_restarts=n_restarts,
        starts={**tally.as_dict(), "rejected_trial_steps": int(rejected_trials[0])},
        rejected_steps=int(rejected_trials[0]),
        descent=_fit.descent_record(best, max_nfev),
    )


def measure_tau_axial(model, result, prepared_runs, *, mode="co-and-co2"):
    """Integrated autocorrelation time of the joint bed fit's own residuals.

    `joint.measure_tau` with the bed as predictor and per-channel residuals on each
    channel's own stamps: the channels are stamped at different instants, so their
    autocorrelations are estimated separately rather than interleaved. The same
    estimator as every path (`threshold.median_tau`).
    """
    import jax.numpy as jnp

    names = FIT_CHANNELS[mode]
    residuals = []
    for i, prepared in enumerate(prepared_runs):
        k = 10.0 ** np.asarray(model.log10_constants(
            jnp.asarray(result.theta), prepared.run.temperature_K,
            model.gas_terms[i]))
        # The SCORED stamps (`_observations`), so a windowed fit's tau is read off
        # the residual it was fitted to, not off the whole record.
        observed = _observations(prepared, names, "ignore")
        traces = _outlet_traces(prepared, jnp.asarray(k), names)
        for name in names:
            stamps, values, _w, _m, _b = observed[name]
            residuals.append(np.interp(stamps, prepared.times, np.asarray(traces[name])) - values)
    return _threshold.median_tau(residuals)
