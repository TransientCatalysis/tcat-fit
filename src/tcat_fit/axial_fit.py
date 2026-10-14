"""Fitting the axially-dispersed bed: per-temperature campaigns and the joint fit.

This module is to `axial.py` what `fit.py` + `campaign.py` are to `integrate.py`,
and it deliberately reuses their machinery wherever the machinery is about the
PARAMETERISATION rather than the reactor:

- `fit.FitResult` is the per-run result container, so `_write_ensemble`,
  `_write_model`, `product` and `fit.arrhenius` work unchanged. The scale slot --
  which the axial model does not fit, because the bed's measured site density
  supplies the coupling -- is pinned at its bed-computed physical value with
  `scale_was_free=False`, which is a true statement rather than a placeholder.
- `campaign.JointThermoModel`, `build_from_spec`, `warm_start`, `default_start`
  and `JointFitResult` carry over verbatim for the joint fit: they map physical
  (log10A, Ea, dH, dS) parameters to rate-constant vectors and know nothing about
  any integrator. Only the residual and the autocorrelation measurement are
  axial-specific. The joint model's scale parameter is pinned here too.

What is genuinely different from the differential fitters, and why:

- **Channels are never resampled onto a shared grid.** The quadrupole timestamps
  each mass separately; the model is evaluated at each channel's own stamps
  (model -> data, `jnp.interp`), so no 57 ms alignment is invented.
- **The residual can carry several channels**, range-weighted as the reference
  implementation weights them, because under a bed the CO outlet is a prediction
  rather than the forcing. Which channels are fitted is an argument, not a
  constant: the irreversible A/B arm fits CO2 only (one variable changed against
  the differential baseline), the PSU arm and the joint fit CO and CO2.
- **The forward model is expensive** (seconds, not milliseconds), so multistart
  counts are small and deterministic starts do the work. Every effort knob is
  hashed by the tool layer exactly as for the differential path.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from tcat_kinetics import axial as _ax
from . import joint as _campaign
from tcat_kinetics import data as _data
from . import derivcheck as _derivcheck
from . import fit as _fit
from tcat_kinetics import inlet as _inlet
from tcat_kinetics import thermo as _thermo
from tcat_kinetics.data import FIT_CHANNELS  # noqa: F401 -- moved down 2026-09-08; re-exported for callers
from tcat_kinetics.thermo import (  # noqa: F401 -- the closure algebra is thermo's, not the fitter's;
    _make_mf_extend, _pp_closure_extend, closure_extend,  # re-exported because callers reached the helpers here
)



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
    #: `data.PULSE_BUFFER_S` before the start, from a clean bed (see `prepare`).
    score_window: tuple | None = None


#: Axial integrator selection, by the tool's hashed `solver` parameter.
#:
#: `backward-euler-damped` is the default and the recommendation: Strang split,
#: CN transport, node-local implicit surface solved by CONVERGED damped Newton
#: (no in-loop projection; smooth trust limiter; the worst per-step residual is
#: carried out of the scan as a certificate), IFT derivatives. The `-damped`
#: suffix replaced `-ift` on 2026-08-29 because the PRIMAL changed: the old
#: step returned the 4th projected Newton iterate, which is not a root of the
#: residual the IFT tangent linearises -- the audited consequence was an AD
#: Jacobian with ~3e-2 absolute error at saturated optima (soft columns
#: 270-660% wrong) and a micro-discontinuous primal (FD growing like 1/h).
#: Same rule as ever: fits under different step semantics are different
#: computations, so the hashed name moved. The other two solvers inherit the
#: same converged step and were renamed with it; they exist because they were
#: built and MEASURED, and their envelopes are stated:
#:
#: `linear-cn-damped` steps gas transport AND reaction together as one linear CN
#: solve (rates are affine in the gas at fixed coverages), removing the
#: expansion term's STABILITY bound -- but CN advection is dispersive above
#: Courant ~2, so its usable step is only ~2x the default's and the dense
#: per-step solve eats the difference on this problem (0.6-2% of range vs the
#: default at 21 nodes / <=5 ms; 30%+ once Courant exceeds ~4). Wins only where
#: fronts are smoother than the grid resolves.
#:
#: `qss-gas-damped` eliminates the gas entirely (the cqbax reduction with the
#: roles swapped). MEASURED VERDICT ON THIS DATA: too crude -- the bed's
#: 57-100 ms holdup reaches the record as a phase shift the reconstruction
#: itself uses, and deleting it costs 17% (CO) to 75% (CO2) of range,
#: dt-independent. Kept as an honest null and for genuinely slowly-forced
#: regimes; a fit made with it on PRBS data is fitting the wrong reactor.
#: `collocation-simultaneous` (in `simultaneous.py`, not here -- it is not a
#: marching scheme) transcribes the same semi-discrete equations into one NLP
#: over states AND constants: radau collocation in time on graded elements,
#: `axial.py`'s own spatial operators as constraint coefficients, pounce as
#: the solver, warm-started from a shooting trajectory. It implements ONLY the
#: conservative bed (convection='centred', outlet='convective') and refuses
#: everything else: reproducing PSU's discretisation is the marching solvers'
#: job. Envelope: measured in tests/test_simultaneous.py and the simultaneous
#: notebook's ledger.
#: `kvaerno5-diffrax` (added 2026-09-03, `adaptive.py`) integrates the SAME
#: semi-discrete equations with an error-controlled ESDIRK method (diffrax's
#: Kvaerno5: L-stable, order 5, embedded error estimate, PID step control) and
#: differentiates through it in forward mode. It exists because PSU's own solver
#: was error-controlled and ours was not: the fixed-step scheme's outlet error
#: at PSU's constants is 2.1% of range at 4 ms, 1.1% at 2 ms and 0.5% at 1 ms
#: (first order, measured against this solver), while two tolerances of this one
#: agree to 0.01%. MEASURED at 21 nodes / 186 C: forward 1.1 s against the Strang
#: scheme's 4.0 s at 1 ms; a 9-column jacfwd 3.3 s against 5.0 s; the derivative
#: audit verifies the tangent at rtol 1e-6 (the one column it cannot certify is
#: k_-5, a null direction at PSU's optimum with sensitivity norm 6e-8). Its
#: certificate slot carries the number of REJECTED steps, or +inf if the solve
#: did not finish. The tolerance is the tool's hashed `rtol`. diffrax is an
#: optional dependency (`pip install "tcat-campaign-coox[adaptive]"`): the
#: solver is registered but refuses with the install instruction when absent.
ADAPTIVE_SOLVER = "kvaerno5-diffrax"


# `inlet_knots` is accepted and deliberately NOT supplied. Declaring the inlet
# table's breakpoints as diffrax `jump_ts` was the standing proposal for closing
# the gap between this solver and the marching one inside a fitter; it does not
# work, and the measurement is kept here so it is not retried. On the 186 C
# one-pulse window, 21 nodes, dt 2 ms (jacfwd of the fit's own residual):
#
#     marching                        0.26 s
#     kvaerno5, no knots              7.56 s
#     kvaerno5, 3 switch-time knots   7.71 s
#     kvaerno5, all 4200 grid times   9.76 s
#
# Passing every grid row is actively WORSE, because forcing a step at each of
# 4200 knots is the opposite of adaptivity; passing only the three real valve
# switches changes nothing measurable. The ~29x cost against marching is
# intrinsic here -- implicit stages on a 21-node system with forward-mode
# tangents -- and tolerance barely moves it (8.3 s at rtol 1e-4, 9.8 s at 1e-6).
# So this solver stays the accuracy reference and the arbiter of the fixed-step
# scheme's non-solution attractor, not the fitter's default.
def _compile_adaptive(mech, bed, grid, operators, *, velocity="psu-variable",
                      rate_basis="per-catalyst-mass", rtol=1e-6, inlet_knots=None):
    from tcat_kinetics import adaptive as _adaptive

    try:                                             # diffrax is imported lazily inside
        return _adaptive.compile_kvaerno5_integrator(
            mech, bed, grid, operators, rtol=rtol, velocity=velocity,
            rate_basis=rate_basis, inlet_knots=inlet_knots)
    except ImportError as exc:
        raise ValueError(
            f"solver {ADAPTIVE_SOLVER!r} needs diffrax: "
            "pip install 'tcat-campaign-coox[adaptive]'") from exc


AXIAL_SOLVERS = {
    "backward-euler-damped": _ax.compile_axial_integrator,
    "linear-cn-damped": _ax.compile_axial_lincn_integrator,
    "qss-gas-damped": _ax.compile_axial_qss_integrator,
    ADAPTIVE_SOLVER: _compile_adaptive,
}


def prepare(mech, reactor: dict, run: AxialRun, dt: float,
            solver: str = "backward-euler-damped",
            simultaneous_options: dict | None = None,
            rtol: float | None = None,
            start_time: float | None = None,
            end_time: float | None = None) -> Prepared:
    """Compile the integrator for one run and reconstruct its inlet.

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

    # Resolve the solver FIRST, before anything is compiled: an unknown name
    # or an unsupported reactor configuration should fail naming the contract,
    # not an attribute of a half-built preparation.
    windowed = start_time is not None or end_time is not None
    if windowed and solver == _sim.SOLVER_NAME:
        raise ValueError(
            f"start_time/end_time are not implemented under {_sim.SOLVER_NAME}: the "
            "transcription windows the record by its own window_s and buffer "
            "(simultaneous.BUFFER_S); use a marching solver for a scored window")
    if solver == _sim.SOLVER_NAME:
        # The transcription refuses unsupported reactor settings up front.
        _sim.check_supported(mech, reactor)
        # The default shooting integrator supplies warm starts and display
        # trajectories; the fit itself never evaluates it.
        compiler = _ax.compile_axial_integrator
    elif solver in AXIAL_SOLVERS:
        compiler = AXIAL_SOLVERS[solver]
    else:
        raise ValueError(
            f"axial solver {solver!r} is not implemented; this spoke implements "
            f"{sorted(AXIAL_SOLVERS) + [_sim.SOLVER_NAME]}"
        )

    grid = _ax.AxialGrid(
        n_nodes=int(reactor.get("nodes", 21)),
        convection=reactor.get("convection", "upwind2"),
        outlet=reactor.get("outlet", "psu"),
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
    )
    keywords = {"rate_basis": reactor.get("rate_basis", "per-catalyst-mass")}
    if solver in ("backward-euler-damped", _sim.SOLVER_NAME, ADAPTIVE_SOLVER):
        # The Strang and adaptive integrators carry the velocity mode; the
        # linear-CN variant folds the expansion in as a lagged term, and
        # quasi-steady gas is frozen-velocity by construction.
        keywords["velocity"] = reactor.get("velocity", "psu-variable")
    if solver == ADAPTIVE_SOLVER:
        keywords["rtol"] = 1e-6 if rtol is None else float(rtol)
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
                    score_window=score_window)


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

    def residual(log10_free):
        traces = predict(pack(log10_free))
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
    starts = [np.asarray(s, dtype=float)[free_positions]
              if len(np.asarray(s)) == n_k else np.asarray(s, dtype=float)
              for s in (x0 or [])]
    label = seed_label or f"{mech.spec_id}:{run.label}:{mode}"
    rng = np.random.default_rng(zlib.crc32(label.encode()))
    centre = starts[0] if starts else 0.5 * (free_bounds[:, 0] + free_bounds[:, 1])
    while len(starts) < n_multistart:
        jitter = rng.uniform(-0.5, 0.5, size=n_free)
        starts.append(np.clip(np.asarray(centre) + jitter,
                              free_bounds[:, 0], free_bounds[:, 1]))
    starts = [np.clip(s, free_bounds[:, 0], free_bounds[:, 1]) for s in starts]

    best, failures = None, []
    for i, start in enumerate(starts):
        try:
            sol = optimize.least_squares(
                residual_np, np.asarray(start, dtype=float),
                jac=jac_np, bounds=(free_bounds[:, 0], free_bounds[:, 1]),
                x_scale="jac", max_nfev=max_nfev)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            continue
        if not np.isfinite(sol.cost):
            failures.append(f"start {i}: non-finite cost")
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError(
            f"every start failed for {run.label}:\n" + "\n".join(failures))

    # Restart at the winner: least_squares' trust region shrinks on the way in
    # and an xtol stop at a shrunken radius is a stall, not a minimum -- the
    # measured cost of skipping this was a base fit sitting 5-18% above points
    # a pinned re-optimisation found a fraction of a decade away (2026-08-29).
    declines = []
    polish = _fit.restart_at_winner(
        residual_np, best.x, jac_np,
        (free_bounds[:, 0], free_bounds[:, 1]),
        max(max_nfev // 2, 50), log=declines.append)
    if polish is not None and polish.cost <= best.cost:
        best = polish

    # Laplace covariance from the weighted residual's Jacobian; the weights are
    # part of the objective, so s2 is in weighted units and the covariance is of
    # the parameters, which carry no weight -- same recipe as fit.py: audited
    # Jacobian, shared artifact guard (see derivcheck.py for the measured
    # failures both defend against).
    resid = best.fun
    dof = max(len(resid) - n_free, 1)
    s2 = float(resid @ resid) / dof
    audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x),
                                       np.asarray(best.jac))
    active = [i for i in range(n_free)
              if min(abs(best.x[i] - free_bounds[i, 0]),
                     abs(free_bounds[i, 1] - best.x[i])) < 1e-3]
    cov_reduced, stderr_reduced, artifact_reduced = _derivcheck.guarded_covariance(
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
        unusable_extra=audit.unusable_columns
        if audit.verdict != "unverifiable" else range(n_free))
    if artifact_reduced.any():
        cov_reduced[artifact_reduced, :] = 0.0
        cov_reduced[:, artifact_reduced] = 0.0

    # Scatter back to full length, so a pinned fit reports the same shape as an
    # unpinned one: a held constant carries its value with zero uncertainty --
    # an assumption, stated as one -- rather than going missing.
    cov_free = np.zeros((n_k, n_k))
    cov_free[np.ix_(free_positions, free_positions)] = cov_reduced
    stderr_free = np.zeros(n_k)
    stderr_free[free_positions] = stderr_reduced
    artifact_columns = np.zeros(n_k, dtype=bool)
    artifact_columns[free_positions] = artifact_reduced

    # Per-channel plain R2 -- never from the censored objective.
    traces = predict(pack(best.x))
    per_channel_r2 = {}
    for name in names:
        stamps, values, _w, _m, _b = observed[name]
        modelled = np.interp(stamps, prepared.times, np.asarray(traces[name]))
        ss_res = float(((modelled - values) ** 2).sum())
        ss_tot = float(((values - values.mean()) ** 2).sum())
        per_channel_r2[name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # The integrator's convergence certificate at the optimum.
    packed = pack(best.x)
    log10_best_full = extend(packed) if extend else packed
    _gas, _theta, newton_worst = prepared.integrate(
        10.0 ** log10_best_full, prepared.inlet, prepared.theta0, prepared.c0)

    # The bed-computed physical coupling, reported in the scale slot the result
    # shape reserves. Not fitted; its stderr is zero and says so.
    physical_scale = _fit.physical_log10_scale(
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

    plain_parts = []
    for name in names:
        stamps, values, weight, _m, _b = observed[name]
        modelled = np.interp(stamps, prepared.times, np.asarray(traces[name]))
        plain_parts.append(weight * (modelled - values))
    plain = np.concatenate(plain_parts)

    pinned_names = {mech.constant_names[i]: held_at[i] for i in sorted(held_at)}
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
        r_squared=per_channel_r2.get("CO2", next(iter(per_channel_r2.values()))),
        n_points=len(resid),
        residual_sum_of_squares=float(plain @ plain),
        objective_sum_of_squares=float(resid @ resid),
        censoring=censoring,
        # A held constant is not identifiable: its stderr is zero because it
        # was never estimated. Reading that as a tight interval reports an
        # assumption as a measurement.
        identifiable=[bool(h < _fit.IDENTIFIABLE_HALF_WIDTH_DECADES)
                      and i not in held_at
                      for i, h in enumerate(half_width)],
        jacobian_source=audit.jacobian_source,
        derivative_audit=audit.as_dict(),
        newton_residual_max=float(newton_worst),
        converged=bool(best.status > 0),
        message=(f"per-channel R2: "
                 + ", ".join(f"{n}={v:.4f}" for n, v in per_channel_r2.items())
                 + (f"; {len(failures)} start(s) failed" if failures else "")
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

    `fit.fit_campaign`'s ordering, minus its scale-sharing mechanics: the bed
    supplies the coupling at every temperature, so there is nothing to hold
    fixed and the runs are coupled only through the warm starts.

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
    """`campaign.fit_joint`'s shape with the axial forward model.

    `model` is a `campaign.JointThermoModel` built by `campaign.build_from_spec`
    over the SAME AxialRun list (only `temperature_K` is read from the runs).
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

    def residual(theta_free):
        theta = unpack(theta_free)
        parts = []
        for i, prepared in enumerate(prepared_runs):
            k = 10.0 ** model.log10_constants(
                theta, prepared.run.temperature_K, model.gas_terms[i])
            traces = _outlet_traces(prepared, k, names)
            for name in names:
                modelled = jnp.interp(stamp_arrays[i][name], times[i], traces[name])
                weight = observed[i][name][2]
                parts.append(weight * (modelled - value_arrays[i][name]))
        return jnp.concatenate(parts)

    residual_np = lambda v: np.asarray(residual(jnp.asarray(v)))   # eager: see fit_run_axial
    jac = jax.jit(jax.jacfwd(residual))
    jac_np = lambda v: np.asarray(jac(jnp.asarray(v)))

    lower, upper = model.lower[free], model.upper[free]
    starts = [np.asarray(x0)[free]]
    rng = np.random.default_rng(zlib.crc32(seed_label.encode()))
    while len(starts) < n_multistart:
        starts.append(np.clip(
            starts[0] + rng.uniform(-0.25, 0.25, size=n_free) * (upper - lower),
            lower, upper))

    best, start_costs, failures = None, [], []
    for i, start in enumerate(starts):
        try:
            sol = optimize.least_squares(residual_np, start, jac=jac_np,
                                         bounds=(lower, upper),
                                         x_scale="jac", max_nfev=max_nfev)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            continue
        if not np.isfinite(sol.cost):
            failures.append(f"start {i}: non-finite cost")
            continue
        start_costs.append(float(sol.cost))
        log(f"start {i}: cost {sol.cost:.6g}, nfev {sol.nfev}")
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError("every joint start failed:\n" + "\n".join(failures))

    # Restart at the winner (trust-region re-expansion; measured 5-18% RSS
    # left on the table without it), then the audited covariance with the
    # shared artifact guard -- see derivcheck.py for the measured failures.
    polish = _fit.restart_at_winner(residual_np, best.x, jac_np,
                                    (lower, upper),
                                    max(max_nfev // 2, 50), log=log)
    if polish is not None and polish.cost <= best.cost:
        best = polish

    finite_columns = np.isfinite(np.asarray(best.jac)).all(axis=0)
    resid = best.fun
    dof = max(len(resid) - n_free, 1)
    s2 = float(resid @ resid) / dof
    joint_audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x),
                                             np.asarray(best.jac))
    active_j = [i for i in range(n_free)
                if min(abs(best.x[i] - lower[i]),
                       abs(upper[i] - best.x[i])) < 1e-3]
    cov_free, _stderr_free, unusable_free = _derivcheck.guarded_covariance(
        joint_audit.jacobian, s2, at_bounds=active_j,
        # `unusable_columns`, NOT `unverifiable_columns`. The two agree except on
        # `fd-fallback`, where the AD Jacobian has been DISCARDED: refusing a
        # column there because the tangent nobody is using could not be
        # certified over-refuses, and it silently skips the runaway columns that
        # ARE in the matrix being inverted. Measured 2026-09-02 on B29 186 C:
        # the shipped wiring left 4 of 9 constants with a finite interval where
        # this leaves 8, and its refusal set was decided by a ratio test that
        # degenerates when AD and FD are simply unrelated -- which is the
        # gradientless path's normal condition, not an edge case.
        unusable_extra=joint_audit.unusable_columns
        if joint_audit.verdict != "unverifiable" else range(n_free))
    if unusable_free.any():
        cov_free[unusable_free, :] = 0.0
        cov_free[:, unusable_free] = 0.0
        for index in np.where(unusable_free)[0]:
            cov_free[index, index] = np.inf

    theta = np.zeros(model.n_params)
    for i, v in held_at.items():
        theta[i] = v
    theta[free] = best.x
    covariance = np.zeros((model.n_params, model.n_params))
    covariance[np.ix_(free, free)] = cov_free

    # Per-run, per-channel plain R2.
    per_run_r2 = []
    import jax.numpy as jnp2
    for i, prepared in enumerate(prepared_runs):
        k = 10.0 ** np.asarray(model.log10_constants(
            jnp2.asarray(theta), prepared.run.temperature_K, model.gas_terms[i]))
        entry = {"label": prepared.run.label,
                 "temperature_K": prepared.run.temperature_K}
        for name in names:
            trace = np.asarray(prepared.outlet(jnp2.asarray(k), prepared.inlet,
                                               prepared.theta0, prepared.c0, name))
            stamps, values, _w, _m, _b = observed[i][name]
            modelled = np.interp(stamps, prepared.times, trace)
            ss_res = float(((modelled - values) ** 2).sum())
            ss_tot = float(((values - values.mean()) ** 2).sum())
            entry[name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        per_run_r2.append(entry)

    return _campaign.JointFitResult(
        theta=theta,
        covariance=covariance,
        names=model.names,
        per_run_r2=per_run_r2,
        rss=float(resid @ resid),
        n_points=len(resid),
        converged=bool(best.status > 0),
        message=best.message + (f"; {len(failures)} start(s) failed"
                                if failures else "")
                + ((f"; curvature unusable for "
                    + ",".join(np.asarray(model.names)[free][unusable_free]))
                   if unusable_free.any() else ""),
        n_starts_tried=len(starts),
        start_costs=start_costs,
        jacobian_was_finite=bool(finite_columns.all()),
        jacobian_source=joint_audit.jacobian_source,
        derivative_audit=joint_audit.as_dict(),
    )


def measure_tau_axial(model, result, prepared_runs, *, mode="co-and-co2"):
    """Integrated autocorrelation time of the joint fit's own residuals.

    `campaign.measure_tau` with the axial predictor and per-channel residuals on
    each channel's own stamps. The channels are measured 57 ms apart, so their
    autocorrelations are estimated separately rather than interleaved.
    """
    import jax.numpy as jnp

    names = FIT_CHANNELS[mode]
    taus = []
    for i, prepared in enumerate(prepared_runs):
        k = 10.0 ** np.asarray(model.log10_constants(
            jnp.asarray(result.theta), prepared.run.temperature_K,
            model.gas_terms[i]))
        # The SCORED stamps (`_observations`), so a windowed fit's tau is read off
        # the residual it was fitted to, not off the whole record.
        observed = _observations(prepared, names, "ignore")
        for name in names:
            trace = np.asarray(prepared.outlet(jnp.asarray(k), prepared.inlet,
                                               prepared.theta0, prepared.c0, name))
            stamps, values, _w, _m, _b = observed[name]
            modelled = np.interp(stamps, prepared.times, trace)
            residual = modelled - values
            if not np.isfinite(residual).all():
                continue
            centred = residual - residual.mean()
            denominator = float(centred @ centred)
            if denominator <= 0:
                continue
            total = 1.0
            for lag in range(1, len(residual) // 2):
                c = float(centred[lag:] @ centred[:-lag]) / denominator
                if c <= 0:
                    break
                total += 2 * c
            taus.append(total)
    return (float(np.median(taus)) if taus else 20.0), taus


# --------------------------------------------------------------------------- #
# Curvature at a point -- for re-deriving intervals without refitting
# --------------------------------------------------------------------------- #

def curvature_at(mech, reactor, prepared: Prepared, log10_free, *,
                 mode="co-and-co2", censoring="ignore"):
    """Laplace stderr of one run's constants at a given point, from scratch.

    Exists because an interval is a property of the OBJECTIVE at the optimum,
    not of the optimiser run that found it: when the derivative implementation
    improves (the unrolled-Newton tangent was unstable at stiff corners; the
    step now differentiates by the implicit function theorem), the committed
    optima stand and only this needs re-evaluating. Returns
    ``(stderr, covariance, jacobian_column_scale)`` over the free constants.
    """
    import jax
    import jax.numpy as jnp

    run = prepared.run
    names = FIT_CHANNELS[mode]
    observed = _observations(prepared, names, censoring)
    n_k = mech.n_constants

    extend = closure_extend(mech, run.temperature_K,
                            run.conditions["pressure_Pa"])

    times = jnp.asarray(prepared.times)

    def residual(log10_k):
        log10_full = extend(log10_k) if extend else log10_k
        k = 10.0 ** log10_full
        parts = []
        traces = _outlet_traces(prepared, k, names)
        for name in names:
            stamps, values, weight, mask, bound = observed[name]
            modelled = jnp.interp(jnp.asarray(stamps), times, traces[name])
            plain = modelled - jnp.asarray(values)
            if mask is not None and bound is not None:
                one_sided = jnp.maximum(modelled - bound, 0.0)
                plain = jnp.where(jnp.asarray(mask), one_sided, plain)
            parts.append(weight * plain)
        return jnp.concatenate(parts)

    point = jnp.asarray(log10_free, dtype=float)
    resid = np.asarray(residual(point))
    jacobian = np.asarray(jax.jacfwd(residual)(point))
    dof = max(len(resid) - n_k, 1)
    s2 = float(resid @ resid) / dof
    column_scale = np.abs(jacobian).max(axis=0)
    covariance = s2 * np.linalg.pinv(jacobian.T @ jacobian)
    stderr = np.sqrt(np.clip(np.diag(covariance), 0.0, np.inf))
    return stderr, covariance, column_scale


def joint_curvature_at(model, prepared_runs, theta, *, mode="co-and-co2"):
    """Laplace stderr of the joint physical parameters at a given point."""
    import jax
    import jax.numpy as jnp

    names = FIT_CHANNELS[mode]
    observed = [_observations(p, names, "ignore") for p in prepared_runs]
    *_, iscale = model.slices()
    free = [i for i in range(model.n_params) if i != iscale]
    free_idx = jnp.asarray(free)

    def residual(theta_free):
        full = jnp.zeros(model.n_params).at[free_idx].set(theta_free)
        parts = []
        for i, prepared in enumerate(prepared_runs):
            k = 10.0 ** model.log10_constants(
                full, prepared.run.temperature_K, model.gas_terms[i])
            traces = _outlet_traces(prepared, k, names)
            for name in names:
                stamps, values, weight, _m, _b = observed[i][name]
                modelled = jnp.interp(jnp.asarray(stamps),
                                      jnp.asarray(prepared.times), traces[name])
                parts.append(weight * (modelled - jnp.asarray(values)))
        return jnp.concatenate(parts)

    point = jnp.asarray(np.asarray(theta)[free], dtype=float)
    resid = np.asarray(residual(point))
    jacobian = np.asarray(jax.jacfwd(residual)(point))
    dof = max(len(resid) - len(free), 1)
    s2 = float(resid @ resid) / dof
    covariance_free = s2 * np.linalg.pinv(jacobian.T @ jacobian)
    stderr = np.zeros(model.n_params)
    stderr[free] = np.sqrt(np.clip(np.diag(covariance_free), 0.0, np.inf))
    return stderr, covariance_free, np.abs(jacobian).max(axis=0)


def free_vector_from_named(mech, named: dict) -> np.ndarray:
    """Free-constant vector in THIS mechanism's slot order, from values by name.

    Exists because the positional trap has now bitten three times in one day:
    PSU's vectors order (..., k4, k_4, k5, k_5) while a closure mechanism's
    slots end (k4, k5, k_5, k_4~closure), and a positionally-copied mapping
    silently hands the desorption constant a closure's 1e-22. Names cannot be
    mis-ordered. Raises on a missing or surplus name rather than defaulting.
    """
    missing = [n for n in mech.constant_names if n not in named]
    if missing:
        raise KeyError(f"missing constants for {mech.spec_id}: {missing}")
    surplus = [n for n in named
               if n not in mech.constant_names
               and not any(d.startswith(n) for d in mech.derived_names)]
    if surplus:
        raise KeyError(
            f"{surplus} are not free constants of {mech.spec_id} "
            f"({list(mech.constant_names)}; derived: {list(mech.derived_names)})")
    return np.asarray([float(named[n]) for n in mech.constant_names])
