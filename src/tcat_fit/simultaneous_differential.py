"""Simultaneous (collocation) transcription of the DIFFERENTIAL reactor fit.

The shooting path (`tcat_kinetics.integrate` inside `fit.fit_run`) marches the
coverage ODEs with a fixed-step backward Euler and hands residuals to
`scipy.optimize.least_squares`; every residual evaluation is an integration.
This module transcribes the SAME coverage ODEs -- built from the same step
dicts `integrate._compile_kinetic_part` reads, term for term -- into one NLP in
which every collocation value of every coverage and the rate constants are
solved together. There is no inner integration, and the algebra of a reduction
-- an equilibrium relation, a rational rate law -- is more constraint rows
rather than a different integrator.

THREE LAYERS, so that the solver is a choice and not the definition:

* `collocation.py` defines the transcription as data (`CollocationPlan`) and
  certifies any point in JAX (`ReferenceEvaluator`: rows, objective, sparse
  Jacobian, response Jacobian) from the kinetics library's own rate functions;
* this module holds the RATE EXPRESSIONS (`step_factors`, `denominator_expr`,
  `step_rate`, `equilibrium_row`: operator-only, `exp` injected, so one
  function serves discopt and Pyomo), the discopt/pounce lowering
  (`transcribe`, `add_objective`, `DiscoptBackend`), the warm start
  (`march`, `layout_fills`) and the fit driver;
* `simultaneous_pyomo.py` lowers the same rows to Pyomo for an Ipopt binary
  (`IpoptBackend`).

A backend takes and returns layout vectors; the certificate, the prediction,
the two-guards check (the backend's objective against the reference's at the
solution) and the covariance never read a backend's own evaluator.

WHAT HOLDS AT EVERY POINT. Closed constants are affine expressions of the free
ones; the vacancy is `1 - sum theta` (or `exp(z)` with `z` an algebraic, for a
lumped step); an equilibrated step's rate is an algebraic pinned by
its relation at every collocation point. The system is SQUARE in
the free trajectory variables, which the implicit-function covariance relies
on. Gas `y(t)` is data at the collocation points (the linear interpolant of the
run's grid), and the observable is `scale * production` at each measurement's
own stamp through per-element Lagrange blocks.

THE CERTIFICATE IS WRITTEN ON EVERY SOLVE, by the reference evaluator, and it
GATES the multistart (min over admissible starts; refusals
counted). A marching re-verification at the optimum is reported beside it.

WHAT WAS MEASURED (2026-09-29), because it decides the defaults:
on the 201-point synthetic run (1.1k variables) Ipopt with its sparse exact
Hessian and MUMPS reaches the shooting fit's basin floor in ~1 s from most
starts, where pounce's limited-memory interior point crawls (2000 iterations,
still 7% above the floor) and discopt's dense exact Hessian takes 125 s. But
the NLP is nonconvex and the interior point method is START-SENSITIVE: of six
moderate starts three converged in a second, one converged to a worse local
optimum, and two wandered for minutes to the iteration cap -- while the
shooting fit's trust region reached the good basin from all of them. The
multistart and the gate absorb that in a fit; they do not make it cheap. A
fit started 0.5 decades off recovers its constants within its intervals only
from data its own model generated: on an abrupt square wave the backward-Euler
observation differs from the collocation prediction by ~18% of the peak at
every front, and fitting that biases k_2 by half a decade.

Rules this file answers to: every knob hashed and READ; no print; a covariance
off the columns the guard kept, with an active bound an infinite interval; every
interval conditional; warm fills from a marching trajectory; `SOLVER_OPTIONS` a
constant of the name; vector lengths checked where a slot is read; decisions
leave a trace.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from tcat_kinetics import data as _data
from tcat_kinetics import integrate as _int
from tcat_kinetics import mechanism as _mech_mod
from tcat_kinetics import thermo as _thermo

from . import collocation as _col
from . import derivcheck as _derivcheck
from . import fit as _fit
from . import parallel as _parallel
from . import starts as _starts
from .simultaneous import (  # noqa: F401 -- shared by import, never copied
    DEFAULT_ELEMENT_S, DEFAULT_NCP, LN10, PIN_HALF_WIDTH, SOLVER_NAME, SOLVER_OPTIONS,
    _flat_offsets, _require_discopt, solve,
)

#: Geometric split of the FIRST element, as fractions of its width: the clean
#: surface relaxes onto its quasi-steady manifold on the adsorption timescale
#: (milliseconds at fitted constants), and one 0.15 s element cannot hold that
#: layer with a cubic. Copied from discopt-mkm's `transient_fit._BOUNDARY_LAYER`
#: (MIT; J. Kitchin), where it resolves the same relaxation after a step input.
BOUNDARY_LAYER = (0.02, 0.14)

#: Step of the fine backward-Euler march that fills the boundary-layer
#: sub-elements. Measured 2026-09-29 on the 201-point synthetic run: the fill
#: violation before any solve is 170-1230 from the 50 ms march alone and 0.5-4
#: with this, at mild and saturated constants respectively; the solve reaches
#: `optimal` either way, so this is cheap insurance rather than a load-bearing
#: fix. The buffered start of the axial module (`BUFFER_S`, `SETTLE_S`) is the
#: fallback if a real record ever kills pounce's restoration on the startup.
FINE_STARTUP_DT = 1e-4

#: Slack bounds on every coverage, deliberately outside [0, 1]: an active bound
#: at a solution invalidates the square-system covariance (the interior point
#: method's Jacobian no longer describes the constrained manifold), and the
#: dynamics keep the coverages physical without help.
THETA_BOUNDS = (-0.2, 1.2)

#: An equilibrated step's algebraic variable is its RATE (1/s), not an extent,
#: and in the boundary layer after a clean start it is LARGE: the S1-equilibrated
#: child (K1 y theta_v ~ 200, a CO-saturated surface) adsorbs 0.8 of a monolayer
#: in the fine march's first 0.1 ms, a rate of 8e3/s. A box of 1e3 put that fill
#: on an active bound and Ipopt reported the child locally infeasible (measured
#: 2026-09-29). The box exists only to keep the interior point method finite;
#: it must never be the binding constraint on a physical rate.
XI_BOUNDS = (-1e9, 1e9)

#: The worst constraint violation an accepted solve may carry. Rows are in
#: COVERAGE units (the collocation row is the polynomial's derivative in the
#: unit element coordinate minus `h * dtheta/dt`, continuity is a coverage
#: difference, the equilibrium row is `(K Pf - Pr)/(1 + K) <= 1`, the site row
#: is a coverage), the same units as the marching certificate, so the same
#: threshold means the same thing on both routes -- and `tcat-reduce`'s gate
#: (`score.py`) applies unchanged.
CERTIFICATE_ADMISSIBLE = _int.NEWTON_ADMISSIBLE

#: What `derivative_audit["verdict"]` and `FitResult.jacobian_source` say for
#: a fit whose Jacobian is the implicit-function tangent of the collocation
#: system. Not one of the marching audit's verdicts: finite differences of an
#: NLP optimum measure the solver's tolerance at 0.01-0.03 decade steps, the
#: 1/h artefact of differencing a tolerance, so the applicable audit is the two-guards
#: equality (`_check_two_guards`) and the IFT's own consistency at the solved
#: point. `tcat-reduce._load_evidence` accepts any value but None/"none".
JACOBIAN_SOURCE = "kkt-ift"


# ---------------------------------------------------------------- refusals


def check_supported(mech, censoring: str = "ignore") -> None:
    """Refuse, loudly, what this transcription does not implement.

    Each refusal is contract: a specification fitted under a silently different
    treatment would put an incomparable number under its id.
    """
    _mech_mod.require_no_quasi_steady(mech, f"the {SOLVER_NAME} transcription")
    if censoring != "ignore":
        raise ValueError(
            f"censoring={censoring!r} puts a kink (max(0, model - bound)) in a "
            f"smooth NLP; the {SOLVER_NAME} solver refuses it. Where the bound is "
            "zero and the model never goes below it, the one-sided treatment is "
            "identical to ignore; use the shooting solvers where it is not.")
    lumped = any(s["rate_sites"] < 0 for s in mech.steps)
    if mech.equilibrated_steps and lumped:
        # The same refusal `integrate.compile_integrator` makes, in its words.
        raise ValueError(
            f"{mech.spec_id} carries both an equilibrated step and a lumped step; the "
            "cleared-denominator DAE that combines them is a named follow-up. Lump "
            "after the last equilibration, or equilibrate before the lump.")
    for step in mech.steps:
        exponents = [step["sites_left"], step["sites_right"], step["rate_sites"],
                     *step["reactants"].values(), *step["products"].values()]
        for e in exponents:
            if float(e) != int(e):
                raise ValueError(
                    f"step {step.get('name', '?')!r} carries a non-integer exponent "
                    f"{e!r}; the transcription writes polynomial rows (integer site "
                    "counts and stoichiometries)")


# ------------------------------------------------------------- the elements


def element_boundaries_uniform(t0: float, tf: float, element_s: float, *,
                               boundary_layer=BOUNDARY_LAYER) -> np.ndarray:
    """Uniform elements of `element_s` on [t0, tf], the first split geometrically.

    The split resolves the clean-surface relaxation (see `BOUNDARY_LAYER`).
    Slivers narrower than 1e-9 of the span are dropped: a final element that
    thin would put its collocation points inside rounding of each other.
    """
    t0, tf = float(t0), float(tf)
    if not tf > t0:
        raise ValueError(f"degenerate element grid on [{t0}, {tf}]")
    edges = np.arange(t0, tf, float(element_s))
    if edges[-1] < tf:
        edges = np.append(edges, tf)
    width = edges[1] - edges[0]
    edges = np.concatenate([[edges[0]], edges[0] + width * np.asarray(boundary_layer, float),
                            edges[1:]])
    keep = np.concatenate([[True], np.diff(edges) > 1e-9 * (tf - t0)])
    out = edges[keep]
    if out[-1] != tf:
        out = np.append(out[:-1], tf)
    if len(out) < 2:
        raise ValueError(f"degenerate element grid on [{t0}, {tf}]")
    return out


# ------------------------------------------------------- rate expressions


def step_factors(step, theta, vac_pow, y_at, gas_index):
    """Mass-action products of ONE step WITHOUT their constants: ``(pf, pr)``.

    `pf` is `prod theta^stoich * theta_v^rate_sites * y[gas_reactant]` and
    `pr` the product side with `sites_right`, or None for an irreversible
    step -- exactly the factors `integrate._compile_kinetic_part.rates`
    multiplies by `k[forward_index]` / `k[reverse_index]`, and the ones
    `compile_dae_rhs.constraint` compares through `K`. `vac_pow(p)` is the
    vacancy to the power p: `theta_v ** p` on the mass-action path and
    `exp(p * z)` when the vacancy is carried as `z = ln theta_v`,
    so a NEGATIVE `rate_sites` never divides.

    Returned separately from the constants so a later reparameterisation
    (`eps_i r_i = K_i Pf - Pr`) composes from the same
    factors this transcription is validated on.
    """
    pf = None
    for idx, stoich in step["reactants"].items():
        term = theta[idx] ** int(stoich)
        pf = term if pf is None else pf * term
    if step["rate_sites"]:
        term = vac_pow(int(step["rate_sites"]))
        pf = term if pf is None else pf * term
    if step["gas_reactant"] is not None:
        term = y_at[gas_index[step["gas_reactant"]]]
        pf = term if pf is None else pf * term
    if pf is None:
        pf = 1.0
    if step["reverse_index"] is None and step["equilibrium_index"] is None:
        return pf, None
    pr = None
    for idx, stoich in step["products"].items():
        term = theta[idx] ** int(stoich)
        pr = term if pr is None else pr * term
    if step["sites_right"]:
        term = vac_pow(int(step["sites_right"]))
        pr = term if pr is None else pr * term
    if step["gas_product"] is not None:
        term = y_at[gas_index[step["gas_product"]]]
        pr = term if pr is None else pr * term
    if pr is None:
        pr = 1.0
    return pf, pr


def denominator_expr(step, k_lin, theta, vac_pow, y_at, gas_index):
    """`constant_term + sum k[slot] * factors`, mirroring `integrate._denominator_at`."""
    block = step["denominator"]
    if block is None:
        return None
    total = float(block["constant_term"])
    for term in block["terms"]:
        value = k_lin[term["slot"]]
        for idx, power in term.get("adsorbates", {}).items():
            value = value * theta[idx] ** int(power)
        if term.get("sites"):
            value = value * vac_pow(int(term["sites"]))
        if "gas" in term:
            name, power = term["gas"]
            value = value * y_at[gas_index[name]] ** int(power)
        total = total + value
    return total


def step_rate(step, k_lin, pf, pr, denom):
    """`k_f Pf - k_r Pr`, over one shared denominator when the step has one.

    Division by `1 + Q m >= 1` directly: it is smooth, never zero for
    non-negative coverages and positive Q, and it is what the marching path
    computes -- an auxiliary rate variable with a polynomial row would add a
    variable and a row per collocation point for a second route to the same
    number.
    """
    net = k_lin[step["forward_index"]] * pf
    if step["reverse_index"] is not None:
        net = net - k_lin[step["reverse_index"]] * pr
    if denom is not None:
        net = net / denom
    return net


def equilibrium_row(step, K, pf, pr):
    """`(K Pf - Pr) / (1 + K)`: zero on the quasi-equilibrium manifold.

    Normalised exactly as `compile_dae_rhs.constraint` normalises it, so the
    row is bounded by `max(Pf, Pr) <= 1` for every K and the certificate stays
    in coverage units.
    """
    return (K * pf - pr) / (1.0 + K)


# -------------------------------------------------------------- parameters


@dataclass
class ParameterBlock:
    """The NLP's parameter variables and every slot as an expression."""

    log10_k: object                 # Variable (n_k,)
    log10_scale: object             # Variable (1,)
    log10_slots: list               # n_slots log10 expressions (free + closed)
    k_lin: list                     # n_slots linear-space expressions
    scale_expr: object
    bounds: np.ndarray              # (n_k, 2) as boxed (pins applied)
    held_at: dict                   # position -> held log10 value
    scale_held: float | None


def parameter_block(model, mech, temperature_K: float, *, bounds=None, held_at=None,
                    fix_log10_scale=None) -> ParameterBlock:
    """Declare `log10_k` and `log10_scale`, expand the closed slots.

    A held constant (or a held scale) is BOXED to `PIN_HALF_WIDTH` about its
    value rather than deleted: an interior point method given lb == ub has no
    interior on that coordinate (the axial module's measurement). The closure
    map is read directly -- `thermo.closure_map` is already the affine
    `offsets + weights @ log10 k_free` on this basis, so nothing is probed.
    """
    import discopt.modeling as dm

    n_k = mech.n_constants
    bounds = np.array(_fit.constant_bounds(mech) if bounds is None else bounds, dtype=float)
    held_at = dict(held_at or {})
    for pos, value in held_at.items():
        lo = max(float(bounds[pos, 0]), value - PIN_HALF_WIDTH)
        hi = min(float(bounds[pos, 1]), value + PIN_HALF_WIDTH)
        if not lo < hi:
            raise ValueError(
                f"holding {mech.constant_names[pos]} at {value:g} puts it outside "
                f"its own bounds [{bounds[pos, 0]:g}, {bounds[pos, 1]:g}]")
        bounds[pos] = (lo, hi)
    log10_k = model.continuous("log10_k", shape=(n_k,),
                               lb=np.asarray(bounds[:, 0]), ub=np.asarray(bounds[:, 1]))
    s_lo, s_hi = _data.LOG10_SCALE_BOUNDS
    scale_held = None
    if fix_log10_scale is not None:
        scale_held = float(fix_log10_scale)
        s_lo, s_hi = scale_held - PIN_HALF_WIDTH, scale_held + PIN_HALF_WIDTH
    log10_scale = model.continuous("log10_scale", shape=(1,), lb=np.array([s_lo]),
                                   ub=np.array([s_hi]))

    log10_slots = [log10_k[j] for j in range(n_k)]
    if mech.derived_names:
        cmap = _thermo.closure_map(mech, temperature_K)
        if cmap is None or tuple(cmap.derived_names) != tuple(mech.derived_names):
            raise ValueError(
                f"{mech.spec_id}: the closure map derives {getattr(cmap, 'derived_names', ())} "
                f"but the mechanism declares {mech.derived_names}")
        for d in range(len(mech.derived_names)):
            expr = float(cmap.offsets[d])
            for j in range(n_k):
                w = float(cmap.weights[d, j])
                if w:
                    expr = expr + w * log10_k[j]
            log10_slots.append(expr)
    if len(log10_slots) != mech.n_slots:
        raise ValueError(f"{mech.spec_id}: {len(log10_slots)} slot expressions for "
                         f"{mech.n_slots} slots")
    k_lin = [dm.exp(LN10 * e) for e in log10_slots]
    scale_expr = dm.exp(LN10 * log10_scale[0])
    return ParameterBlock(log10_k=log10_k, log10_scale=log10_scale, log10_slots=log10_slots,
                          k_lin=k_lin, scale_expr=scale_expr, bounds=bounds,
                          held_at=held_at, scale_held=scale_held)


# ----------------------------------------------------------- transcription


@dataclass
class Transcription:
    """One run's collocation NLP, before or after solving."""

    model: object
    dae: object
    cs_name: str
    mech: object
    run: object
    k_lin: list
    scale_expr: object
    theta_states: dict            # adsorbate -> state name (without the cs prefix)
    xi_names: dict                # equilibrated step position -> algebraic name
    z_name: str | None            # ln-vacancy algebraic, lumped mechanisms only
    boundaries: np.ndarray
    ncp: int
    t_col: np.ndarray             # (nfe, ncp)
    responses: list = field(default_factory=list)   # [(meas_idx, expr)] after add_objective
    objective_scale: float = 1.0  # the NLP minimises SSE / objective_scale**2

    @property
    def lumped(self) -> bool:
        return self.z_name is not None

    def var_name(self, name: str) -> str:
        return f"{self.cs_name}_{name}"


def transcribe(mech, run, *, k_lin, scale_expr, model, boundaries, ncp=DEFAULT_NCP,
               initial_theta=None, cs_name="t") -> Transcription:
    """Build one run's collocation NLP: states, algebraics, dynamics.

    `k_lin` is the list of `mech.n_slots` linear-space constant EXPRESSIONS and
    `scale_expr` the scale; this function never creates a parameter variable,
    so the same transcription serves the per-temperature block, a shared joint
    parameterisation (per-run affine slot expressions in one theta) and a
    later reparameterised step. The objective is NOT built here: `add_objective`
    attaches it, so one transcription serves the fixed-k validation solve and
    the fit.
    """
    _require_discopt()
    from discopt.dae import ContinuousSet, DAEBuilder
    from discopt.modeling.core import Constant
    import discopt.modeling as dm

    if len(k_lin) != mech.n_slots:
        raise ValueError(f"{mech.spec_id}: {len(k_lin)} constant expressions for "
                         f"{mech.n_slots} slots")
    n_ads = len(mech.adsorbates)
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    boundaries = np.asarray(boundaries, dtype=float)
    cs = ContinuousSet(cs_name, (float(boundaries[0]), float(boundaries[-1])),
                       nfe=len(boundaries) - 1, ncp=int(ncp), scheme="radau",
                       element_boundaries=boundaries)
    dae = DAEBuilder(model, cs)

    # Branch on the equilibrated steps FIRST, before any slot read.
    eq_positions = tuple(mech.equilibrated_steps)
    lumped = any(s["rate_sites"] < 0 for s in mech.steps)
    if eq_positions:
        # The compile-time refusals (dependent cycle; a constraint flat on the
        # clean surface) live in one place; run them, discard the closures.
        _int.compile_dae_rhs(mech)

    if initial_theta is None:
        initial_theta = np.zeros(n_ads)
    initial_theta = np.asarray(initial_theta, dtype=float)
    theta_states = {a: f"theta_{a}" for a in mech.adsorbates}
    for a_idx, a in enumerate(mech.adsorbates):
        dae.add_state(theta_states[a], bounds=THETA_BOUNDS, initial=float(initial_theta[a_idx]))
    xi_names = {pos: f"xi_{mech.steps[pos]['step_number']}" for pos in eq_positions}
    for pos in eq_positions:
        dae.add_algebraic(xi_names[pos], bounds=XI_BOUNDS)
    z_name = None
    if lumped:
        z_name = "z_v"
        dae.add_algebraic(z_name, bounds=(_int.LOG_VACANCY_FLOOR, 0.0))

    # Gas at the collocation points, as data: the run's uniform grid, linearly
    # interpolated. The marching path sees the right-endpoint value over each
    # 50 ms step instead, so the two solve the identical forced problem only on
    # a constant feed -- which is why the constant-feed cross-check is exact and
    # the switching-feed comparison an envelope.
    tp = dae._element_points()
    t_col = tp[:, 1:]
    y_col = [Constant(np.interp(t_col.ravel(), run.grid_t, np.asarray(run.y)[:, i])
                      .reshape(t_col.shape)) for i in range(len(mech.gas))]

    def rhs(_t, states, algebraics, _controls):
        theta = [states[theta_states[a]] for a in mech.adsorbates]
        if lumped:
            z = algebraics[z_name]

            def vac_pow(p):
                return dm.exp(float(p) * z)
        else:
            theta_v = 1.0
            for expr in theta:
                theta_v = theta_v - expr

            def vac_pow(p):
                return theta_v ** int(p)

        rates = []
        for pos, step in enumerate(mech.steps):
            if pos in xi_names:
                rates.append(algebraics[xi_names[pos]])
                continue
            pf, pr = step_factors(step, theta, vac_pow, y_col, gas_index)
            denom = denominator_expr(step, k_lin, theta, vac_pow, y_col, gas_index)
            rates.append(step_rate(step, k_lin, pf, pr, denom))
        derivs = {}
        for a_idx, a in enumerate(mech.adsorbates):
            expr = None
            for j, step in enumerate(mech.steps):
                stoich = step["products"].get(a_idx, 0) - step["reactants"].get(a_idx, 0)
                if stoich == 0:
                    continue
                term = float(stoich) * rates[j]
                expr = term if expr is None else expr + term
            derivs[theta_states[a]] = expr if expr is not None else 0.0 * theta[a_idx]
        return derivs

    def alg(_t, states, algebraics, _controls):
        theta = [states[theta_states[a]] for a in mech.adsorbates]
        rows = {}
        if lumped:
            z = algebraics[z_name]
            total = dm.exp(z) - 1.0
            for expr in theta:
                total = total + expr
            rows[z_name] = total

            def vac_pow(p):
                return dm.exp(float(p) * z)
        else:
            theta_v = 1.0
            for expr in theta:
                theta_v = theta_v - expr

            def vac_pow(p):
                return theta_v ** int(p)

        for pos in eq_positions:
            step = mech.steps[pos]
            pf, pr = step_factors(step, theta, vac_pow, y_col, gas_index)
            rows[xi_names[pos]] = equilibrium_row(step, k_lin[step["equilibrium_index"]], pf, pr)
        return rows

    dae.set_ode(rhs)
    if eq_positions or lumped:
        dae.set_algebraic(alg)
    dae.discretize()
    return Transcription(model=model, dae=dae, cs_name=cs_name, mech=mech, run=run,
                         k_lin=list(k_lin), scale_expr=scale_expr,
                         theta_states=theta_states, xi_names=xi_names, z_name=z_name,
                         boundaries=boundaries, ncp=int(ncp), t_col=t_col)


# -------------------------------------------------------------- observable


def observation_blocks(tr: Transcription, stamps: np.ndarray):
    """Measurement stamps grouped by element, with Lagrange weight matrices.

    Returns ``(elem, meas_idx, W_state, W_alg)``: `W_state` is (ncp+1, n) through
    the element's node times (states), `W_alg` (ncp, n) through its collocation
    times (algebraics exist there only). Per ELEMENT rather than one dense
    matrix, because a dense interpolation couples every element in the
    objective's Hessian pattern and the solve time explodes at PRBS scale --
    discopt-mkm's `_interp_blocks`, and its reason.
    """
    from discopt.dae.polynomials import lagrange_basis

    dae = tr.dae
    tp = dae._element_points()
    by_elem: dict[int, list[int]] = {}
    for i, t in enumerate(np.asarray(stamps, dtype=float)):
        by_elem.setdefault(dae._locate_element(float(t)), []).append(i)
    blocks = []
    for e in sorted(by_elem):
        idx = np.asarray(by_elem[e], dtype=int)
        nodes = tp[e]
        w_state = np.empty((len(nodes), len(idx)))
        w_alg = np.empty((len(nodes) - 1, len(idx)))
        for j, i in enumerate(idx):
            t = float(stamps[i])
            for kk in range(len(nodes)):
                w_state[kk, j] = float(lagrange_basis(nodes, t, kk))
            for kk in range(len(nodes) - 1):
                w_alg[kk, j] = float(lagrange_basis(nodes[1:], t, kk))
        blocks.append((e, idx, w_state, w_alg))
    return blocks


def _rate_expressions_at(tr: Transcription, theta_b, aux_b, y_b, gas_index):
    """Every step's rate at a block of stamps, from interpolated values."""
    import discopt.modeling as dm

    mech = tr.mech
    if tr.lumped:
        z = aux_b[tr.z_name]

        def vac_pow(p):
            return dm.exp(float(p) * z)
    else:
        theta_v = 1.0
        for expr in theta_b:
            theta_v = theta_v - expr

        def vac_pow(p):
            return theta_v ** int(p)

    rates = []
    for pos, step in enumerate(mech.steps):
        if pos in tr.xi_names:
            rates.append(aux_b[tr.xi_names[pos]])
            continue
        pf, pr = step_factors(step, theta_b, vac_pow, y_b, gas_index)
        denom = denominator_expr(step, tr.k_lin, theta_b, vac_pow, y_b, gas_index)
        rates.append(step_rate(step, tr.k_lin, pf, pr, denom))
    return rates


def add_objective(tr: Transcription, *, stamps: np.ndarray, observed: np.ndarray,
                  objective_scale: float | None = None) -> list:
    """Attach the plain (unweighted) SSE of `scale * production` at the stamps.

    The observable is a RATE: every step's rate at the stamp from the
    interpolated coverages (states through the (ncp+1)-node polynomial,
    algebraic rates through the ncp-point one), summed with the species'
    stoichiometric coefficient exactly as `integrate.production` sums it.
    Unweighted, because that is what the differential path has always
    minimised (`cli._PATH_WEIGHTING`).

    Returns ``[(meas_idx, expr)]`` for the covariance.
    """
    import discopt.modeling as dm
    from discopt.modeling.core import Constant, MatMulExpression

    mech, run = tr.mech, tr.run
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    coeff = np.asarray(_int._production_coefficients(mech, run.observed_species))
    stamps = np.asarray(stamps, dtype=float)
    observed = np.asarray(observed, dtype=float)
    y = np.asarray(run.y)
    # ONE uniform factor on every residual, so the NLP's objective is O(1)
    # against its O(1) constraint rows. A mole-fraction residual is ~1e-4 and
    # its sum of squares ~1e-8: measured 2026-09-29 on the synthetic run, at
    # that scale the interior point method's objective signal sat inside its
    # own tolerance and the fit stalled at the iteration cap from 0.1 decades
    # off. A single factor moves no optimum and weights no point against
    # another, so the objective is still "unweighted"; the reported RSS is
    # the plain one, recomputed from the prediction.
    tr.objective_scale = (float(objective_scale) if objective_scale is not None
                          else (float(np.max(np.abs(observed))) or 1.0))
    responses = []
    terms = []
    for elem, idx, w_state, w_alg in observation_blocks(tr, stamps):
        ws, wa = Constant(w_state), Constant(w_alg)
        theta_b = [MatMulExpression(tr.dae.get_state(tr.theta_states[a])[elem:elem + 1, :], ws)
                   for a in mech.adsorbates]
        aux_b = {}
        for name in list(tr.xi_names.values()) + ([tr.z_name] if tr.lumped else []):
            aux_b[name] = MatMulExpression(tr.dae.get_state(name)[elem:elem + 1, :], wa)
        y_b = [Constant(np.interp(stamps[idx], run.grid_t, y[:, i]).reshape(1, -1))
               for i in range(len(mech.gas))]
        rates = _rate_expressions_at(tr, theta_b, aux_b, y_b, gas_index)
        prod = None
        for j in np.nonzero(coeff)[0]:
            term = float(coeff[j]) * rates[j]
            prod = term if prod is None else prod + term
        if prod is None:
            raise ValueError(f"{run.observed_species!r} is produced or consumed by no step "
                             f"of {mech.spec_id}; its rate is identically zero")
        resid = (tr.scale_expr * prod - Constant(observed[idx].reshape(1, -1))) \
            * (1.0 / tr.objective_scale)
        terms.append(dm.sum(resid ** 2))
        responses.append((idx, resid))
    tr.model.minimize(dm.sum(terms))
    tr.responses = responses
    return responses


def add_feasibility_objective(tr: Transcription, log10_k_var) -> None:
    """A constant objective for solving the transcription at PINNED constants."""
    tr.model.minimize(0.0 * log10_k_var[0])



# ------------------------------------------------------------- warm start


def _extend_log10(mech, temperature_K, log10_free):
    """Full slot vector (linear space) from the free log10 constants."""
    import jax.numpy as jnp

    log10_free = np.asarray(log10_free, dtype=float)
    if len(log10_free) != mech.n_constants:
        raise ValueError(f"{mech.spec_id}: {len(log10_free)} constants for "
                         f"{mech.n_constants} free slots")
    if mech.derived_names:
        return np.asarray(_thermo.closure_map(mech, temperature_K).extend_log10(
            jnp.asarray(log10_free)))
    return 10.0 ** log10_free


@dataclass
class March:
    """A marching trajectory at one parameter point, with what the fills need."""

    traj: np.ndarray                 # (n_grid, n_ads)
    worst: float                     # the marching certificate
    extents: np.ndarray | None       # (n_grid, n_eq) RATES of the equilibrated steps
    traj_fine: np.ndarray | None     # (n_fine, n_ads) over the first element
    t_fine: np.ndarray | None
    extents_fine: np.ndarray | None  # (n_fine, n_eq)
    production: np.ndarray           # (n_grid,) per-site production of the observed gas


def _recover_extents(mech, traj, y, k, dt):
    """The equilibrated steps' RATES from a backward-Euler trajectory.

    The marching integrator does not expose them, so they are RECOVERED: at a
    backward-Euler root every coverage row holds exactly, so
    `S_eq r_eq = (theta_n - theta_{n-1})/dt - rhs_kin(theta_n)` and the
    least-squares solve on a full-column-rank `S_eq` (the DAE compiler refuses
    anything else) is exact. No change to tcat-kinetics.
    """
    import jax
    import jax.numpy as jnp

    rhs_kin, _rates_kin, s_eq, _constraint = _int.compile_dae_rhs(mech)
    s_eq = np.asarray(s_eq)
    rhs_all = np.asarray(jax.vmap(lambda th, yy: rhs_kin(th, yy, k))(
        jnp.asarray(traj[1:]), jnp.asarray(y[1:])))
    dtheta = (traj[1:] - traj[:-1]) / dt
    r_eq = (dtheta - rhs_all) @ np.linalg.pinv(s_eq).T
    return np.vstack([np.zeros((1, s_eq.shape[1])), r_eq])


def march(mech, run, log10_free, *, solver=None, fine_startup_s: float | None = None) -> March:
    """The backward-Euler trajectory at `log10_free`, plus the fine startup."""
    import jax.numpy as jnp

    solver = solver or _int.BACKWARD_EULER_SOLVER
    integrate, production = _int.compile_integrator(mech, solver)
    k = jnp.asarray(_extend_log10(mech, run.temperature_K, log10_free))
    y = jnp.asarray(run.y)
    theta0 = _int.clean_surface(mech)
    traj, worst = integrate(k, y, run.dt, theta0)
    traj = np.asarray(traj)
    prod = np.asarray(production(k, y, run.dt, theta0, run.observed_species))
    extents = None
    if mech.equilibrated_steps:
        extents = _recover_extents(mech, traj, np.asarray(run.y), k, run.dt)
    traj_fine = t_fine = extents_fine = None
    if fine_startup_s is not None and fine_startup_s > 0:
        n_fine = int(round(float(fine_startup_s) / FINE_STARTUP_DT)) + 1
        y_fine = np.repeat(np.asarray(run.y)[1:2], n_fine, axis=0)
        tf_, _w = integrate(k, jnp.asarray(y_fine), FINE_STARTUP_DT, theta0)
        traj_fine = np.asarray(tf_)
        t_fine = float(run.grid_t[0]) + np.arange(n_fine) * FINE_STARTUP_DT
        if mech.equilibrated_steps:
            extents_fine = _recover_extents(mech, traj_fine, y_fine, k, FINE_STARTUP_DT)
    return March(traj=traj, worst=float(worst), extents=extents, traj_fine=traj_fine,
                 t_fine=t_fine, extents_fine=extents_fine, production=prod)


def initial_condition(mech, m: March) -> np.ndarray:
    """Where the transcription starts: the clean surface."""
    # Measured 2026-09-29 and REVERTED the same day: seeding an equilibrated
    # mechanism at the fine march's first point did not rescue the S1 child
    # (its failure was the extent box, see `XI_BOUNDS`) and it put a persistent
    # 3e-4 offset between a child and its clean-started parent in the limit
    # tests. Every mechanism starts clean, exactly as the marching path does;
    # the boundary-layer split of the first element and the fine fill carry the
    # jump onto the manifold. The function stays as the one place the initial
    # condition is decided.
    del m
    return np.zeros(len(mech.adsorbates))


def layout_fills(ref: _col.ReferenceEvaluator, m: March, log10_free, log10_scale: float) -> np.ndarray:
    """The warm start as a layout vector, from a marching trajectory."""
    plan, lay = ref.plan, ref.layout
    run = ref.run
    grid_t = np.asarray(run.grid_t, dtype=float)
    flat = plan.tp.ravel()
    col = plan.tp[:, 1:].ravel()

    def on(times, coarse, fine):
        vals = np.interp(times, grid_t, coarse)
        if fine is not None:
            inside = times <= m.t_fine[-1]
            vals[inside] = np.interp(times[inside], m.t_fine, fine)
        return vals

    theta = np.stack([on(flat, m.traj[:, a],
                         None if m.traj_fine is None else m.traj_fine[:, a]).reshape(plan.tp.shape)
                      for a in range(lay.n_ads)])
    # The initial-condition node carries the transcription's initial condition
    # (the projected one for an equilibrated mechanism), not the march's t0.
    theta[:, 0, 0] = np.asarray(ref.initial_theta, dtype=float)
    aux = []
    for q in range(len(ref.eq_positions)):
        aux.append(on(col, m.extents[:, q],
                      None if m.extents_fine is None else m.extents_fine[:, q])
                   .reshape(plan.tp[:, 1:].shape))
    if ref.lumped:
        th_col = np.stack([on(col, m.traj[:, a], None if m.traj_fine is None else m.traj_fine[:, a])
                           for a in range(lay.n_ads)])
        vac = np.maximum(1.0 - th_col.sum(axis=0), np.exp(_int.LOG_VACANCY_FLOOR))
        aux.append(np.log(vac).reshape(plan.tp[:, 1:].shape))
    aux = np.stack(aux) if aux else np.zeros((0, plan.nfe, plan.ncp))
    return lay.pack(theta, aux, log10_free, log10_scale)


# ---------------------------------------------------------------- backends
#
# A backend lowers ONE transcription (a `CollocationPlan` and a mechanism) to
# its NLP library and solves it. It takes and returns layout vectors, so the
# driver, the certificate, the prediction and the covariance never touch a
# backend's own variables. `nlp_backend` is HASHED through the tool: the two
# solve one system, but a nonconvex NLP has local optima, and which one an
# artifact reports must be readable from its id.

BACKENDS = ("ipopt", "pounce")

#: The default. Measured 2026-09-29 on the synthetic 201-point run (1.1k
#: variables): Ipopt with its sparse exact Hessian (MUMPS, `simultaneous_pyomo.
#: IPOPT_OPTIONS`) reached the shooting fit's basin floor in 0.7-0.9 s,
#: `optimal`, from every start tried (0 to 0.5 decades off), where pounce's
#: limited-memory interior point was still 7% above the floor after 2000
#: iterations (45 s) and discopt's dense exact Hessian took 125 s. Pounce stays
#: available under its name for the record and the comparison, never as a
#: silent fallback: an unavailable Ipopt binary REFUSES rather than re-routing,
#: because the two are different computations.
DEFAULT_BACKEND = "ipopt"


class DiscoptBackend:
    """discopt `DAEBuilder` + pounce, the axial module's route."""

    name = "pounce"

    def __init__(self, mech, run, plan: _col.CollocationPlan, ref: _col.ReferenceEvaluator, *,
                 bounds, held_at, fix_log10_scale, feasibility=False):
        import discopt.modeling as dm

        self.ref = ref
        self.model = dm.Model(f"{mech.spec_id}-{SOLVER_NAME}-differential")
        self.params = parameter_block(self.model, mech, run.temperature_K, bounds=bounds,
                                      held_at=held_at, fix_log10_scale=fix_log10_scale)
        self.tr = transcribe(mech, run, k_lin=self.params.k_lin, scale_expr=self.params.scale_expr,
                             model=self.model, boundaries=plan.boundaries, ncp=plan.ncp,
                             initial_theta=ref.initial_theta)
        if feasibility:
            add_feasibility_objective(self.tr, self.params.log10_k)
        else:
            add_objective(self.tr, stamps=plan.stamps, observed=plan.observed,
                          objective_scale=plan.objective_scale)

    def _to_fills(self, x: np.ndarray) -> dict:
        theta, aux, log10_k, log10_scale = self.ref.layout.unpack(x)
        tr = self.tr
        fills = {"log10_k": np.asarray(log10_k), "log10_scale": np.asarray([log10_scale])}
        for a_idx, a in enumerate(tr.mech.adsorbates):
            fills[tr.var_name(tr.theta_states[a])] = theta[a_idx]
        q = 0
        for pos in tr.mech.equilibrated_steps:
            fills[tr.var_name(tr.xi_names[pos])] = aux[q]
            q += 1
        if tr.lumped:
            fills[tr.var_name(tr.z_name)] = aux[q]
        return fills

    def _from_x(self, x: dict) -> np.ndarray:
        tr = self.tr
        theta = np.stack([np.asarray(x[tr.var_name(tr.theta_states[a])]) for a in tr.mech.adsorbates])
        aux = [np.asarray(x[tr.var_name(tr.xi_names[pos])]) for pos in tr.mech.equilibrated_steps]
        if tr.lumped:
            aux.append(np.asarray(x[tr.var_name(tr.z_name)]))
        aux = np.stack(aux) if aux else np.zeros((0, self.ref.plan.nfe, self.ref.plan.ncp))
        return self.ref.layout.pack(theta, aux, np.asarray(x["log10_k"]).reshape(-1),
                                    float(np.asarray(x["log10_scale"]).reshape(-1)[0]))

    def solve(self, x0: np.ndarray, *, max_iter: int):
        began = time.perf_counter()
        status, x, _violation = solve(self.tr, self._to_fills(x0),
                                      solver_options={"max_iter": int(max_iter)})
        return status, self._from_x(x), {"wall_s": time.perf_counter() - began, "status": status}

    def objective(self, x: np.ndarray) -> float:
        """The lowering's own objective at `x`, in the reference's units."""
        from discopt._relax.nlp_evaluator import NLPEvaluator

        fills = self._to_fills(x)
        x_flat = np.concatenate([np.asarray(fills[v.name], dtype=float).reshape(-1)
                                 for v in self.model._variables])
        return float(NLPEvaluator(self.model).evaluate_objective(x_flat))


class IpoptBackend:
    """Pyomo + Ipopt (`simultaneous_pyomo`)."""

    name = "ipopt"

    def __init__(self, mech, run, plan: _col.CollocationPlan, ref: _col.ReferenceEvaluator, *,
                 bounds, held_at, fix_log10_scale, feasibility=False, executable=None,
                 linear_solver=None):
        from . import simultaneous_pyomo as _pyo

        self.ref = ref
        self._pyo = _pyo
        self.executable = _pyo.ipopt_executable(executable)
        if self.executable is None:
            raise RuntimeError(
                f"nlp_backend={self.name!r} needs an Ipopt binary: pass ipopt_executable=, set "
                "TCAT_IPOPT, or put `ipopt` on PATH. It does not fall back to pounce, which "
                "is a different computation under a different hashed name.")
        self.options = {} if linear_solver is None else {"linear_solver": linear_solver}
        if feasibility:
            # A square solve at pinned constants is Newton's problem, not the
            # barrier's: ask for the rows to rounding, so a limit test compares
            # trajectories rather than solver tolerances.
            self.options.update({"tol": 1e-10, "constr_viol_tol": 1e-12})
        self.model, self.layout = _pyo.build_model(
            mech, plan, temperature_K=run.temperature_K, bounds=bounds, held_at=held_at,
            fix_log10_scale=fix_log10_scale, initial_theta=ref.initial_theta,
            feasibility=feasibility)

    def solve(self, x0: np.ndarray, *, max_iter: int):
        return self._pyo.solve(self.model, self.layout, x0, options=self.options,
                               executable=self.executable, max_iter=int(max_iter))

    def objective(self, x: np.ndarray) -> float:
        import pyomo.environ as pyo

        self._pyo.set_point(self.model, self.layout, x)
        return float(pyo.value(self.model.obj))


def make_backend(name: str, *args, **kwargs):
    if name == "ipopt":
        return IpoptBackend(*args, **kwargs)
    if name == "pounce":
        return DiscoptBackend(*args, **kwargs)
    raise ValueError(f"unknown nlp_backend {name!r}; expected one of {BACKENDS}")


# ------------------------------------------------------------ the transcript


@dataclass
class Prepared:
    """One run's discretisation, ready for any backend."""

    plan: _col.CollocationPlan
    ref: _col.ReferenceEvaluator
    boundaries: np.ndarray
    t0: float
    tf: float
    n_dropped: int
    fine_startup_s: float


def prepare(mech, run, *, element_s: float = DEFAULT_ELEMENT_S, ncp: int = DEFAULT_NCP,
            window_s: float | None = None, initial_theta=None) -> Prepared:
    """The plan and the reference evaluator for one run.

    The window is the run's grid span clipped to `window_s` (hashed whenever
    passed; fewer data is a different computation). Stamps inside the split
    first element are dropped and COUNTED: the polynomial there is the
    boundary layer, and a real record's first stamp can sit at t0.
    """
    grid_t = np.asarray(run.grid_t, dtype=float)
    t0 = float(grid_t[0])
    tf = float(grid_t[-1]) if window_s is None else min(float(grid_t[-1]), t0 + float(window_s))
    boundaries = element_boundaries_uniform(t0, tf, element_s)
    scoring_from = float(boundaries[len(BOUNDARY_LAYER)])
    stamps_all = np.asarray(run.observed_t, dtype=float)
    keep = (stamps_all >= scoring_from) & (stamps_all <= tf)
    n_dropped = int((~keep & (stamps_all <= tf)).sum())
    stamps = stamps_all[keep]
    observed = np.asarray(run.observed, dtype=float)[keep]
    if len(stamps) < 16:
        raise ValueError(f"{run.label}: only {len(stamps)} stamps inside the transcribed "
                         f"window [{scoring_from:.3f}, {tf:.3f}] s; too few to fit")
    plan = _col.make_plan(boundaries, ncp, grid_t=grid_t, y=run.y, stamps=stamps, observed=observed)
    ref = _col.ReferenceEvaluator(mech, plan, run.temperature_K, initial_theta=initial_theta,
                                  observed_species=run.observed_species, run=run)
    # The fine march covers the WHOLE first element (every boundary-layer
    # sub-element): stopping at the layer's end left the third sub-element
    # filled from the 50 ms march and the initial infeasibility at ~900
    # instead of ~4 (measured 2026-09-29).
    fine_startup_s = float(boundaries[len(BOUNDARY_LAYER) + 1] - boundaries[0])
    return Prepared(plan=plan, ref=ref, boundaries=boundaries, t0=t0, tf=tf,
                    n_dropped=n_dropped, fine_startup_s=fine_startup_s)


def march_gap(ref: _col.ReferenceEvaluator, x: np.ndarray, m: March) -> float:
    """max |theta_collocation(grid rows) - theta_march|: the re-verification."""
    plan = ref.plan
    theta, _aux, _k, _s = ref.unpack(x)
    grid_t = np.asarray(ref.run.grid_t, dtype=float)
    inside = (grid_t >= plan.boundaries[0]) & (grid_t <= plan.boundaries[-1])
    worst = 0.0
    for a in range(ref.layout.n_ads):
        vals = np.array([sum(_col.lagrange_basis(plan.tp[plan.locate(t)], t, k) * theta[a, plan.locate(t), k]
                             for k in range(plan.ncp + 1)) for t in grid_t[inside]])
        worst = max(worst, float(np.max(np.abs(vals - m.traj[inside, a]))))
    return worst


def _check_two_guards(ref: _col.ReferenceEvaluator, backend, x: np.ndarray) -> float:
    """The backend's own objective at the solution must equal the reference's.

    Two independent evaluations of one number: the NLP library's expression
    graph (what its solver minimised) and the kinetics library's rate function
    on the same interpolated point. A disagreement means the lowering does not
    say what the integrator says, and that is never noise (Working
    conventions). Returns the plain SSE.
    """
    theirs = backend.objective(x) * ref.plan.objective_scale ** 2
    r = ref.residual(x)
    ours = _parallel.sum_of_squares(r)
    if not np.isclose(theirs, ours, rtol=1e-9, atol=1e-30):
        raise RuntimeError(
            f"{ref.mech.spec_id} on {ref.run.label}: the {backend.name} lowering's objective "
            f"({theirs:.12g}) and the kinetics library's evaluation of the same point "
            f"({ours:.12g}) disagree; the rate expressions do not mirror the integrator")
    return ours


# ------------------------------------------------------------------ the fit


def fit_run_simultaneous_differential(mech, run, *, seed_label=None, n_multistart=6,
                                      fix_log10_scale=None, x0=None, max_nfev=400, pins=None,
                                      censoring="ignore", solver=None, guards=True,
                                      element_s: float = DEFAULT_ELEMENT_S, ncp: int = DEFAULT_NCP,
                                      window_s: float | None = None,
                                      nlp_backend: str = DEFAULT_BACKEND,
                                      ipopt_executable: str | None = None,
                                      linear_solver: str | None = None,
                                      held_scale=None,
                                      log=lambda s: None):
    """Fit one mechanism to one run by simultaneous transcription.

    The keyword surface of `fit.fit_run` plus the transcription's hashed knobs
    (`element_s`, `ncp`, `window_s`, `nlp_backend`), returning a `fit.FitResult`
    of the same shape, so `fit_campaign`, the tool's writers and `tcat-reduce`'s
    scoring consume it unchanged. `solver` names the MARCHING integrator used
    for warm starts and the re-verification (`integrate.BACKWARD_EULER_SOLVER` when
    None); the fit's own solver is `SOLVER_NAME`. `max_nfev` caps the NLP at
    ten iterations per residual evaluation of the shooting budget.
    """
    check_supported(mech, censoring)
    if nlp_backend not in BACKENDS:
        raise ValueError(f"unknown nlp_backend {nlp_backend!r}; expected one of {BACKENDS}")
    # backward Euler, whatever the fitting default: the fills are measured for its
    # trajectory and the warm-start march is not what is fitted
    solver = solver or _int.BACKWARD_EULER_SOLVER
    if solver not in _int.NEWTON_BUDGETS:
        raise ValueError(f"unknown marching solver {solver!r} for the warm start; expected "
                         f"one of {sorted(_int.NEWTON_BUDGETS)}")
    n_k = mech.n_constants
    kb = _fit.constant_bounds(mech)
    held_at = _fit.resolve_pins(mech, pins, scale_position=n_k)
    if n_k in held_at:
        if fix_log10_scale is not None and not np.isclose(held_at[n_k], fix_log10_scale):
            raise ValueError("the scale is pinned twice, at different values")
        fix_log10_scale = held_at.pop(n_k)
    free_k_idx = [j for j in range(n_k) if j not in held_at]
    scale_free = fix_log10_scale is None
    if not free_k_idx and not scale_free:
        raise ValueError("every parameter is held; there is nothing to fit")
    slot_names = list(mech.constant_names) + [_data.SCALE_PIN_NAME]

    prep = prepare(mech, run, element_s=element_s, ncp=ncp, window_s=window_s)
    plan, ref = prep.plan, prep.ref
    observed = plan.observed
    n_meas = len(plan.stamps)
    grid_t = np.asarray(run.grid_t, dtype=float)

    # Starts: `starts.draw`, the rule of every path. The scale's box is centred on
    # the record's physical value where it states one (`data.scale_box`).
    seed_text = seed_label or f"{mech.spec_id}:{run.label}:{SOLVER_NAME}"
    box = _data.scale_box(getattr(run, "physical_log10_scale", None))
    lo = np.concatenate([kb[:, 0], [box[0]]])
    hi = np.concatenate([kb[:, 1], [box[1]]])
    free_positions = list(free_k_idx) + ([n_k] if scale_free else [])

    def full_vector(free_values):
        full = np.empty(n_k + 1)
        for pos, value in held_at.items():
            full[pos] = value
        full[n_k] = fix_log10_scale if fix_log10_scale is not None else np.nan
        full[free_positions] = free_values
        return full

    deterministic = []
    if x0 is not None:
        x0_list = [x0] if np.ndim(x0) == 1 else list(x0)
        for entry in x0_list:
            vec = np.asarray(entry, dtype=float)
            if len(vec) == n_k:
                default_scale = fix_log10_scale if fix_log10_scale is not None \
                    else 0.5 * (box[0] + box[1])
                vec = np.concatenate([vec, [default_scale]])
            if len(vec) != n_k + 1:
                # A short vector must never read another slot (JAX clamps the index).
                raise ValueError(f"a start vector needs {n_k + 1} values ({n_k} constants "
                                 f"then log10_scale), got {len(vec)}")
            deterministic.append(vec[free_positions])
    starts = _starts.draw(lo[free_positions], hi[free_positions], n_multistart, seed_text,
                          deterministic=deterministic)
    tally = _starts.Tally(tried=len(starts))

    def build(log10_free, log10_scale, *, feasibility=False):
        m = march(mech, run, log10_free, solver=solver, fine_startup_s=prep.fine_startup_s)
        ref.initial_theta = initial_condition(mech, m)
        held = held_at if not feasibility else {j: float(log10_free[j]) for j in range(n_k)}
        fixed = fix_log10_scale if not feasibility else float(log10_scale)
        backend = make_backend(nlp_backend, mech, run, plan, ref, bounds=kb, held_at=held,
                               fix_log10_scale=fixed, feasibility=feasibility,
                               **({"executable": ipopt_executable, "linear_solver": linear_solver}
                                  if nlp_backend == "ipopt" else {}))
        return backend, m, layout_fills(ref, m, log10_free, log10_scale)

    best = None
    failures = []
    n_refused = 0
    for i, start in enumerate(starts):
        began = time.perf_counter()
        full = full_vector(start)
        log10_free, log10_scale = full[:n_k], float(full[n_k])
        try:
            backend, m, x_fill = build(log10_free, log10_scale)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            tally.failed += 1
            continue
        if not np.isfinite(m.traj).all():
            failures.append(f"start {i}: the marching warm start is not finite")
            tally.failed += 1
            continue
        start_pred = 10.0 ** log10_scale * np.interp(plan.stamps, grid_t, m.production)
        start_cost = _parallel.sum_of_squares(start_pred - observed)
        fill_violation = ref.violation(x_fill)
        try:
            status, x, info = backend.solve(x_fill, max_iter=10 * int(max_nfev))
        except Exception as exc:  # noqa: BLE001 - a start may fail, the fit may not
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            tally.failed += 1
            continue
        violation = ref.violation(x)
        # THE CERTIFICATE IS A GATE, computed by us on our rows. A budget-capped
        # or infeasible iterate is not a trajectory, and its lower cost is not
        # evidence about the constants. Counted.
        if not np.isfinite(violation) or violation > CERTIFICATE_ADMISSIBLE:
            n_refused += 1
            tally.refused += 1
            failures.append(f"start {i}: inadmissible -- constraint violation {violation:.3g} "
                            f"exceeds {CERTIFICATE_ADMISSIBLE:g} (solver status {status})")
            continue
        pred = ref.prediction(x)
        if not np.isfinite(pred).all():
            failures.append(f"start {i}: non-finite prediction")
            tally.failed += 1
            continue
        cost = _parallel.sum_of_squares(pred - observed)
        # An interior point method, unlike least_squares, can END worse than it
        # STARTED; the fills are the start's trajectory, so its cost is the
        # marching prediction's.
        if cost > start_cost * (1.0 + 1e-9):
            failures.append(f"start {i}: solver ended ABOVE its own warm start "
                            f"(cost {cost:.4g} > {start_cost:.4g}); unconverged -- raise --max-nfev")
            tally.failed += 1
            continue
        wall = time.perf_counter() - began
        log(f"start {i}: {nlp_backend} status {status}, cost {cost:.6g} (warm start "
            f"{start_cost:.6g}), fill violation {fill_violation:.2e} -> {violation:.2e}, {wall:.0f}s")
        if best is None or cost < best["cost"]:
            best = dict(cost=cost, x=x, backend=backend, march=m, start=i, wall=wall,
                        status=str(status), violation=violation, fill_violation=fill_violation,
                        solve_wall=info.get("wall_s"))
    if best is None:
        tally.reasons = failures
        raise _starts.refuse(f"{mech.spec_id} on {run.label} under {SOLVER_NAME}/{nlp_backend}",
                             tally)

    x = best["x"]
    _theta, _aux, log10_best, scale_best = ref.unpack(x)
    log10_best = np.asarray(log10_best, dtype=float)
    sse = _check_two_guards(ref, best["backend"], x)
    verify = march(mech, run, log10_best, solver=solver)
    gap = march_gap(ref, x, verify)
    ss_tot = _parallel.sum_of_squares(observed - observed.mean())
    r2 = 1.0 - sse / ss_tot if ss_tot > 0 else float("nan")
    full_values = np.concatenate([log10_best, [scale_best]])
    pins_out = dict(held_at)
    if fix_log10_scale is not None:
        pins_out[n_k] = float(fix_log10_scale)
    converged = best["status"] in ("optimal", "feasible")
    physical = getattr(run, "physical_log10_scale", None)
    scale_policy = ({"policy": "fitted", "physical_log10_scale": physical,
                     "bounds": [float(box[0]), float(box[1])]} if scale_free
                    else {"policy": "held", "physical_log10_scale": physical,
                          "held_at": float(fix_log10_scale)})
    audit = {
        "verdict": JACOBIAN_SOURCE,
        "nlp_backend": nlp_backend,
        "constraint_violation": float(best["violation"]),
        "fill_violation": float(best["fill_violation"]),
        "march_gap_max": float(gap),
        "march_certificate": float(verify.worst),
        "nlp_status": best["status"],
        "n_elements": int(plan.nfe),
        "ncp": int(ncp),
        "element_s": float(element_s),
        "window_s": None if window_s is None else float(window_s),
        "n_stamps_dropped": prep.n_dropped,
        "n_variables": int(ref.layout.size),
        "wall_s": float(best["wall"]),
        "solve_wall_s": best["solve_wall"],
        "marching_solver": solver,
    }
    message = (f"{SOLVER_NAME}/{nlp_backend}: {best['status']}, violation {best['violation']:.2e}, "
               f"{plan.nfe} elements, ncp={ncp}, {ref.layout.size} variables"
               + (f", window {prep.tf - prep.t0:.1f}s of {grid_t[-1] - prep.t0:.1f}s record"
                  if window_s else "")
               + (f", {prep.n_dropped} startup stamp(s) dropped" if prep.n_dropped else "")
               + f", march gap {gap:.2e}, best start {best['start']} in {best['wall']:.0f}s"
               + f"; {len(starts)} start(s) tried"
               + (f", {len(failures)} refused or failed" if failures else ""))

    if not guards:
        stderr = np.full(n_k + 1, np.inf)
        stderr[[p for p in range(n_k + 1) if p not in free_positions]] = 0.0
        return _fit.FitResult(
            spec_id=mech.spec_id, label=run.label, temperature_K=run.temperature_K,
            log10_k=log10_best, log10_k_stderr=stderr[:n_k], log10_scale=scale_best,
            r_squared=r2, n_points=n_meas, correlation=np.zeros((len(free_positions),) * 2),
            converged=converged, covariance=np.full((n_k + 1, n_k + 1), np.nan),
            log10_scale_stderr=float(stderr[n_k]), scale_was_free=scale_free,
            pinned_indices=sorted(pins_out),
            pinned={slot_names[p]: pins_out[p] for p in sorted(pins_out)},
            residual_sum_of_squares=sse, objective_sum_of_squares=sse, censoring=censoring,
            constant_names=mech.constant_names, message=message,
            identifiable=[False] * n_k, jacobian_source="skipped",
            derivative_audit={**audit, "verdict": "skipped"},
            beyond_linearization=[True] * (n_k + 1), direction_half_widths=[],
            direction_rises=[],
            geometry={"free": [], "refused_by_guard": [], "null_columns": [],
                      "flat_directions": [], "note": "guards skipped: a scoring fit, no intervals"},
            newton_residual_max=float(best["violation"]),
            multistart_total=len(starts), multistart_refused=n_refused,
            starts=tally.as_dict(), solver=SOLVER_NAME, scale_policy=scale_policy,
            channels=(run.observed_species,),
            observed_species=run.observed_species)

    residuals, jacobian = ref.response_jacobian(x, free_k_idx, scale_free)
    names = [mech.constant_names[j] for j in free_k_idx] + (["log10_scale"] if scale_free else [])
    p_count = jacobian.shape[1]
    dof = max(n_meas - p_count, 1)
    s2 = _parallel.sum_of_squares(residuals) / dof
    theta_free = full_values[free_positions]
    lo_f, hi_f = lo[free_positions], hi[free_positions]
    active = _fit.at_bounds(theta_free, lo_f, hi_f)
    column_scale = np.abs(np.where(np.isfinite(jacobian), jacobian, np.inf)).max(axis=0)
    unusable = [j for j in range(p_count)
                if not np.isfinite(jacobian[:, j]).all() or column_scale[j] > 1e100]
    if unusable:
        jacobian = np.where(np.isfinite(jacobian), jacobian, 0.0)
        jacobian[:, unusable] = 0.0

    def conditional_residual(theta_at):
        """The residual at displaced parameters: a fixed-parameter feasibility
        solve warm from the optimum's trajectory (two per live direction)."""
        full_at = full_vector(theta_at)
        # A displaced point outside the box is not a point the parameter can
        # visit: the shooting path integrates there, overflows, and reports an
        # infinite cost. Same answer here, without an exception.
        if (full_at < lo - 1e-12).any() or (full_at > hi + 1e-12).any():
            return np.full(n_meas, np.inf)
        backend_c, _m, _fill = build(full_at[:n_k], float(full_at[n_k]), feasibility=True)
        x_c = np.array(x, dtype=float)
        x_c[ref.layout.k_offset:ref.layout.k_offset + n_k] = full_at[:n_k]
        x_c[ref.layout.scale_offset] = full_at[n_k]
        _status_c, x_c, _info = backend_c.solve(x_c, max_iter=10 * int(max_nfev))
        if ref.violation(x_c) > CERTIFICATE_ADMISSIBLE:
            return np.full(n_meas, np.inf)
        return ref.residual(x_c)

    cov, stderr, _undetermined = _derivcheck.guarded_covariance(
        jacobian, s2, at_bounds=active, unusable_extra=unusable)
    beyond, direction_half_widths = _derivcheck.beyond_linearization(
        jacobian, s2, at_bounds=active, unusable_extra=unusable)
    unquadratic, direction_rises = _derivcheck.quadratic_validity(
        conditional_residual, theta_free, jacobian, s2, at_bounds=active, unusable_extra=unusable)
    beyond = np.asarray(beyond) | np.asarray(unquadratic)
    geometry = _derivcheck.solution_geometry(jacobian, s2, names, unusable_extra=unusable,
                                            at_bounds=active)
    denom = np.outer(stderr, stderr)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)

    full_stderr = np.zeros(n_k + 1)
    full_stderr[free_positions] = stderr
    full_cov = np.zeros((n_k + 1, n_k + 1))
    full_cov[np.ix_(free_positions, free_positions)] = np.where(np.isfinite(cov), cov, 0.0)
    full_beyond = np.zeros(n_k + 1, dtype=bool)
    full_beyond[free_positions] = beyond
    half_width = 1.96 * full_stderr[:n_k]
    at_bounds_full = {free_positions[j] for j in active}
    identifiable = _fit.identifiable_flags(half_width, full_beyond[:n_k],
                                           set(pins_out) | at_bounds_full)

    result = _fit.FitResult(
        spec_id=mech.spec_id, label=run.label, temperature_K=run.temperature_K,
        log10_k=log10_best, log10_k_stderr=full_stderr[:n_k], log10_scale=scale_best,
        r_squared=r2, n_points=n_meas, correlation=corr, converged=converged, covariance=full_cov,
        log10_scale_stderr=float(full_stderr[n_k]), scale_was_free=scale_free,
        pinned_indices=sorted(pins_out),
        pinned={slot_names[p]: pins_out[p] for p in sorted(pins_out)},
        residual_sum_of_squares=sse, objective_sum_of_squares=sse, censoring=censoring,
        constant_names=mech.constant_names, message=message,
        identifiable=identifiable, jacobian_source=JACOBIAN_SOURCE, derivative_audit=audit,
        beyond_linearization=[bool(v) for v in full_beyond],
        direction_half_widths=direction_half_widths, direction_rises=direction_rises,
        geometry=geometry, newton_residual_max=float(best["violation"]),
        multistart_total=len(starts), multistart_refused=n_refused,
        starts=tally.as_dict(), solver=SOLVER_NAME, scale_policy=scale_policy,
            channels=(run.observed_species,),
            observed_species=run.observed_species)
    if held_scale is not None and not scale_free:
        # the same propagation as the marching path (`fit.apply_held_scale_prior`):
        # the scale's IFT column, from the transcription with the scale free
        _r, with_scale = ref.response_jacobian(x, free_k_idx, True)
        marginal = _fit.marginal_over_held_scale(
            jacobian, with_scale[:, -1], s2, held_scale["variance"],
            unusable_extra=unusable, at_bounds=active)
        _fit.apply_held_scale_prior(result, held_scale, marginal, free_positions,
                                    set(pins_out) | at_bounds_full, full_beyond)
    if mech.derived_names:
        result.derived_constants = _thermo.derived_constants_report(mech, result)
    return result
