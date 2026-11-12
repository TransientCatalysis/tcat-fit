"""Simultaneous (collocation) transcription of the axially-dispersed bed.

The shooting path in `axial.py` marches the trajectory and hands residuals to
`scipy.optimize.least_squares`; this module transcribes the SAME semi-discrete
equations into one NLP in which the trajectory states and the rate constants
are solved together (discopt `DAEBuilder`, radau collocation in time, pounce as
the NLP solver). Why build a second bed at all, in two sentences: the shooting bed's
default configuration deliberately reproduces the reference model's non-conservative
outlet so that its constants can be compared, and a defensible-by-construction bed lets
reproduction and identifiability stop competing for one implementation -- while a simultaneous formulation is a
genuinely independent numerical path, not a reimplementation of the same
scheme.

**The spatial operators are `axial.py`'s own.** `transport_matrix` and
`gradient_matrix` are built by the shooting path from the specification's
`convection`/`outlet` choices and reused here as constraint coefficients, so a
disagreement between the two beds can only come from the TIME transcription
(Strang-split CN/BE there, radau collocation here) -- which is what makes the
matched-settings validation in tests/test_simultaneous.py sharp. Reusing
`transport.py` verbatim is also what keeps the specification's
`dispersion: edwards-richardson-fuller-wilke` tag honest (`mechanism.py`
refuses a spec naming a correlation set the implementation does not compute
from, and that refusal is correct).

**What has no referent here, and is deliberately absent.** The CN propagator
factorised once outside the optimiser, the Strang split, the Courant guard on
the explicit expansion correction, and the IFT-vs-unrolled tangent machinery
are all marching-scheme concepts; a simultaneous NLP has no inner integration
to hoist, no explicit sub-step to bound, and gets its parameter sensitivities
from the constraint Jacobian at the optimum (implicit function theorem on the
square collocation system -- `_covariance` below) rather than by
differentiating through a solver.

SIZING. Per finite element the transcription
carries ``(ncp + 1)`` points of every state: ``n_gas * (n_nodes - 1)`` gas
unknowns (node 0 is the Dirichlet inlet) plus ``n_ads * n_nodes`` coverages.
For a five-step mechanism with three gases and four adsorbates on an 11-node grid that is
``3*10 + 4*11 = 74`` states, ``4 * 74 = 296`` variables per element at
``ncp = 3``. Elements are GRADED: the conditioning window (steady inlet,
surface relaxing toward its periodic state) takes ~2 s elements, the measured
window takes `element_s` (default 0.15 s, about half a PRBS dwell). A horizon
of a minute or two is then a few hundred elements and of order 1e5 variables.
The window is the cost lever; solve times are measured, not argued --
see tests/test_simultaneous.py.

Solving goes through `discopt.mkm.transient._solve_feasibility`, not
`Model.solve`: the front door routes this (nonconvex) model into spatial
branch-and-bound, whose dense McCormick LP relaxation is hopeless at this
size, while `_solve_feasibility` dispatches the continuous NLP straight to
pounce and exists (with a paper trail, discopt#324) for exactly this use. Warm
starts matter at absolute scale -- discopt's default start clips everything to
[-10, 10] -- so every start integrates the SHOOTING bed at the candidate
constants and fills the collocation variables with that trajectory, the same
pattern as `discopt.mkm.transient_fit`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from tcat_kinetics import axial as _ax
from tcat_kinetics import data as _data
from tcat_kinetics import mechanism as _mech_mod
from . import fit as _fit
from . import parallel as _parallel
from . import starts as _starts

LN10 = float(np.log(10.0))

#: The hashed `solver` value this module implements. Fits under different
#: solver values are different computations by construction (the name is
#: hashed), and this one is not a marching scheme, so it does not live in
#: `axial_fit.AXIAL_SOLVERS` -- `axial_fit.prepare` special-cases it.
SOLVER_NAME = "collocation-simultaneous"

#: Transcription defaults. Both are hashed by the tool layer ONLY WHEN PASSED,
#: with these spellings canonicalised away -- same rule as `channels=co2`.
DEFAULT_ELEMENT_S = 0.15
DEFAULT_NCP = 3
#: Element width over the steady pre-measurement buffer (nothing to resolve
#: there). Not a tool parameter: it trades cost for nothing observable, and
#: the continuity constraints make it exact for the steady part regardless.
CONDITIONING_ELEMENT_S = 2.0


def _require_discopt():
    try:
        import discopt.modeling as dm  # noqa: F401
        from discopt.dae import ContinuousSet, DAEBuilder  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "the collocation-simultaneous solver needs discopt and pounce; "
            "install the [simultaneous] extra"
        ) from exc


def check_supported(mech, reactor: dict, censoring: str = "ignore") -> None:
    """Refuse, loudly, everything this transcription does not implement.

    The refusals are contract, not caution: a spec fitted under a silently
    different treatment would put an incomparable number under its id.
    """
    convection = reactor.get("convection", "upwind2")
    outlet = reactor.get("outlet", "psu")
    if convection != "centred" or outlet != "convective":
        raise ValueError(
            f"{mech.spec_id} asks for convection={convection!r}, outlet={outlet!r}; "
            f"the {SOLVER_NAME} solver implements only the conservative bed "
            "(convection='centred', outlet='convective'). Reproducing the "
            "reference model's discretisation is the shooting solvers' job."
        )
    if censoring != "ignore":
        raise ValueError(
            f"censoring={censoring!r} puts a kink (max(0, model - bound)) in a "
            f"smooth NLP; the {SOLVER_NAME} solver refuses it. Where the bound is "
            "zero and the model never goes below it, the one-sided treatment is "
            "identical to ignore; use the shooting solvers where it is not."
        )


#: Seconds of pre-measurement trajectory included in the transcription. THE
#: HYBRID, and it is load-bearing: the clean-bed startup contains relaxation
#: layers with tau ~ 0.1 ms (each node's surface snaps to quasi-steady as the
#: gas front reaches it) that no affordable element grid resolves -- fills
#: there sit far off the collocation manifold in rows scaled like h*k, and
#: pounce's restoration phase dies on the spot (measured, 2026-08-29:
#: constraint violation 23-548, zero iterations, at every grading tried). So
#: the SEQUENTIAL solver conditions the bed (that is forward integration
#: under a steady inlet -- its own home ground), and the transcription starts
#: at `first_stamp - BUFFER_S`, initial condition pinned from that forward
#: trajectory. The pinned state is computed at the START constants, not the
#: optimum's; the buffer of steady forcing is what makes that harmless -- the
#: surface forgets its initial condition on the adsorption timescale, orders
#: of magnitude shorter than the buffer -- and the sequential re-verification
#: at the optimum measures whatever residue survives.
BUFFER_S = 5.0

#: Earliest allowed transcription start, seconds after the record begins. The
#: clean-bed startup layers (gas fill in one ~57 ms transit; surface relaxation
#: in fractions of a millisecond at fitted constants) are DEAD by a fraction of
#: a second; by two seconds the forward state is smooth enough to pin an
#: initial condition on. Real records begin sampling almost immediately
#: (the first stamp comes within a second or two), so anchoring the start at
#: `first_stamp - BUFFER_S` alone would put t=0 -- and the layers -- inside
#: the transcription, which is the measured restoration death. Fitted stamps
#: earlier than the settled start are DROPPED and counted in the message.
SETTLE_S = 2.0


def element_boundaries(t_start: float, first_stamp: float, horizon: float, *,
                       element_s: float = DEFAULT_ELEMENT_S,
                       conditioning_element_s: float = CONDITIONING_ELEMENT_S
                       ) -> np.ndarray:
    """Graded element boundaries: coarse buffer, fine measured window.

    The boundary between coarse and fine is the last coarse point strictly
    before the first fitted measurement, so every measurement lands in a fine
    element.
    """
    t_start, horizon = float(t_start), float(horizon)
    split = max(t_start, min(float(first_stamp), horizon) - element_s)
    coarse = np.arange(t_start, split, conditioning_element_s)
    fine = np.arange(split, horizon, element_s)
    boundaries = np.concatenate([[t_start], coarse, fine, [horizon]])
    boundaries = np.unique(boundaries)
    if len(boundaries) < 2:
        raise ValueError(f"degenerate element grid on [{t_start}, {horizon}]")
    return boundaries


def element_boundaries_from_forcing(times: np.ndarray, inlet: np.ndarray,
                                    t_start: float, horizon: float, *,
                                    element_s: float = DEFAULT_ELEMENT_S,
                                    coarse_s: float = CONDITIONING_ELEMENT_S,
                                    threshold: float = 0.01) -> np.ndarray:
    """Fine elements where the FORCING moves, coarse where it is steady.

    The rest of the hybrid: the forward problem's own inlet decides the grid.
    A bin of width `element_s` is ACTIVE when any species' inlet moves more
    than `threshold` of that species' range over the transcribed window; quiet
    stretches (the pre-PRBS conditioning, however long this record's happens
    to be) take `coarse_s` elements, which radau holds exactly on a steady
    segment. This is what keeps the variable count set by the INFORMATION in
    the window rather than by its duration.
    """
    t_start, horizon = float(t_start), float(horizon)
    edges = np.arange(t_start, horizon, element_s)
    if edges[-1] < horizon:
        edges = np.append(edges, horizon)
    inlet = np.asarray(inlet, dtype=float)
    keep = (times >= t_start) & (times <= horizon)
    spans = np.maximum(inlet[keep].max(axis=0) - inlet[keep].min(axis=0), 1e-30)
    active = np.zeros(len(edges) - 1, dtype=bool)
    for i in range(len(edges) - 1):
        window = (times >= edges[i]) & (times <= edges[i + 1])
        if not window.any():
            continue
        move = inlet[window].max(axis=0) - inlet[window].min(axis=0)
        active[i] = bool((move / spans > threshold).any())
    # Pad one element each side so an edge never lands mid-front.
    padded = active.copy()
    padded[:-1] |= active[1:]
    padded[1:] |= active[:-1]

    boundaries = [t_start]
    i = 0
    while i < len(padded):
        if padded[i]:
            boundaries.append(float(edges[i + 1]))
            i += 1
        else:
            j = i
            while j < len(padded) and not padded[j]:
                j += 1
            quiet_end = float(edges[j]) if j < len(padded) else horizon
            coarse = np.arange(boundaries[-1] + coarse_s, quiet_end, coarse_s)
            boundaries.extend(float(v) for v in coarse)
            boundaries.append(quiet_end)
            i = j
    boundaries.append(horizon)
    out = np.unique(np.asarray(boundaries, dtype=float))
    if len(out) < 2:
        raise ValueError(f"degenerate element grid on [{t_start}, {horizon}]")
    return out


def _to_activity_factor(mech, operators: dict) -> float:
    """Concentration -> activity, mirroring `compile_axial_integrator` exactly."""
    basis = mech.activity_basis
    if basis == "mole_fraction":
        return 1.0 / operators["concentration_total"]
    if basis == "partial_pressure":
        return mech.gas_constant * operators["temperature_K"]
    if basis == "concentration":
        return 1.0
    raise ValueError(
        f"activity_basis {basis!r} is not implemented by the axial reactor; "
        "implemented bases are mole_fraction, partial_pressure, concentration"
    )


def _step_rates(mech, k_lin, theta_node, activity_node):
    """Rate of progress of every step at ONE node, as discopt expressions.

    Mirrors `integrate.compile_rhs.rates` term for term: the vacancy is the
    remainder, so the site balance holds by construction and the transcription
    needs no algebraic variable for it (DAEBuilder could carry one; the
    elimination is what keeps the collocation system square in the free
    trajectory variables, which the covariance below relies on).
    """
    # Reads the slots directly (never through `compile_rhs`), so it carries the
    # refusal itself: an equilibrated step's rate is a multiplier, not an
    # expression, and this transcription has no algebraic variable for it.
    _mech_mod.require_kinetic_steps(mech, "the simultaneous transcription (_step_rates)")
    _mech_mod.require_mass_action_rates(mech, "the simultaneous transcription (_step_rates)")
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    theta_v = 1.0
    for expr in theta_node:
        theta_v = theta_v - expr
    out = []
    for step in mech.steps:
        fwd = k_lin[step["forward_index"]]
        for idx, stoich in step["reactants"].items():
            fwd = fwd * theta_node[idx] ** stoich
        if step["sites_left"]:
            fwd = fwd * theta_v ** step["sites_left"]
        if step["gas_reactant"] is not None:
            fwd = fwd * activity_node[gas_index[step["gas_reactant"]]]
        if step["reverse_index"] is None:
            out.append(fwd)
            continue
        rev = k_lin[step["reverse_index"]]
        for idx, stoich in step["products"].items():
            rev = rev * theta_node[idx] ** stoich
        if step["sites_right"]:
            rev = rev * theta_v ** step["sites_right"]
        if step["gas_product"] is not None:
            rev = rev * activity_node[gas_index[step["gas_product"]]]
        out.append(fwd - rev)
    return out


@dataclass
class Transcription:
    """One run's collocation NLP, before or after solving."""

    model: object                 # dm.Model
    dae: object                   # DAEBuilder
    log10_k: object               # the (n_k,) parameter Variable
    gas_states: dict              # {species: state name}
    theta_states: dict            # {adsorbate: state name}
    n_unknown_nodes: int
    n_nodes: int
    c_total: float
    boundaries: np.ndarray


def affine_closure(mech, operators: dict):
    """(offsets, weights) with ``log10 k_full = offsets + weights @ log10 k_free``.

    A thermodynamically closed constant is a function of the free ones, and the
    question for a simultaneous transcription is how to carry that function.
    Three options were available and only one leaves the system square: add the
    derived constant as a variable with an equality constraint (square, but the
    covariance route below then has to learn about a parameter-block constraint);
    solve the closure outside and pass it as data (WRONG -- it would freeze at
    the starting constants while the NLP moves the free ones, so the closure
    would hold at no iterate including the last); or SUBSTITUTE it, which is
    what this does. The derived constant becomes an algebraic expression in the
    existing variables, so the closure holds identically at every iterate rather
    than only at convergence, no variable or constraint is added, and
    `_covariance`'s implicit-function argument on the square collocation system
    is untouched.

    Substitution is available because the map is AFFINE in log10 space -- see
    `axial_fit.closure_extend`. Rather than re-derive the algebra here, which is
    how two copies of a closure silently diverge, the coefficients are READ OFF
    the shipped map: evaluate it at zero for the offsets and at each unit vector
    for the columns. Affinity is then verified at a random interior point, so a
    future non-affine closure fails loudly here instead of being silently
    linearised.
    """
    if not mech.derived_names:
        return None

    import jax.numpy as jnp

    from . import axial_fit as _af

    # P = c_total * R * T; the transcription is handed the concentration rather
    # than the pressure, and the closure's mole-fraction conversion needs the
    # pressure. Same ideal-gas relation the activity helpers above use.
    temperature_K = float(operators["temperature_K"])
    pressure_Pa = float(operators["concentration_total"]) * mech.gas_constant * temperature_K
    extend = _af.closure_extend(mech, temperature_K, pressure_Pa)
    if extend is None:
        return None

    n_free = mech.n_constants
    zero = jnp.zeros(n_free)
    offsets = np.asarray(extend(zero), dtype=float)
    weights = np.empty((mech.n_slots, n_free), dtype=float)
    for j in range(n_free):
        weights[:, j] = np.asarray(extend(zero.at[j].set(1.0)), dtype=float) - offsets

    # The free block must come back as the identity: a closure that rewrites a
    # FITTED constant is not a closure, and would silently re-map every bound.
    if not (np.allclose(offsets[:n_free], 0.0, atol=1e-9)
            and np.allclose(weights[:n_free], np.eye(n_free), atol=1e-9)):
        raise ValueError(
            f"{mech.spec_id}: the closure map does not leave the free constants "
            "alone; the simultaneous transcription cannot substitute it"
        )

    rng = np.random.default_rng(0)
    probe = rng.uniform(-3.0, 3.0, size=n_free)
    got = np.asarray(extend(jnp.asarray(probe)), dtype=float)
    want = offsets + weights @ probe
    if not np.allclose(got, want, rtol=0, atol=1e-8):
        raise ValueError(
            f"{mech.spec_id}: the closure map is not affine in log10 space "
            f"(worst deviation {np.max(np.abs(got - want)):.3e} decades at a "
            "probe point), so it cannot be substituted into the transcription; "
            "express it as an explicit NLP constraint instead"
        )
    return offsets, weights


def transcribe(mech, bed, grid, operators: dict, *, times: np.ndarray,
               inlet: np.ndarray, velocity: str, rate_basis: str,
               boundaries: np.ndarray, ncp: int = DEFAULT_NCP,
               bounds: np.ndarray | None = None,
               initial_gas: np.ndarray | None = None,
               initial_theta: np.ndarray | None = None) -> Transcription:
    """Build the collocation NLP for one run: states, dynamics, parameters.

    `inlet` is the reconstructed (n_step, n_gas) CONCENTRATION array on the
    `times` grid, exactly as `axial_fit.prepare` builds it -- the
    reconstruction must be bit-identical between the two beds for any
    comparison between them to mean anything. The objective is NOT built here:
    `add_objective` attaches it, so the same transcription serves both the
    fixed-k validation solve and the fit.
    """
    _require_discopt()
    import discopt.modeling as dm
    from discopt.dae import ContinuousSet, DAEBuilder
    from discopt.modeling.core import Constant

    if velocity not in _ax.VELOCITY_MODES:
        raise ValueError(
            f"velocity mode {velocity!r} is not implemented; this spoke "
            f"implements {list(_ax.VELOCITY_MODES)}"
        )
    if rate_basis not in _ax.RATE_BASES:
        raise ValueError(
            f"rate_basis {rate_basis!r} is not implemented; this spoke "
            f"implements {list(_ax.RATE_BASES)}"
        )

    species = list(mech.gas)
    n_gas = len(species)
    n_ads = len(mech.adsorbates)
    n_nodes = grid.n_nodes
    n_unk = n_nodes - 1

    # The shooting path's own spatial operators, reused as coefficients.
    us0 = operators["superficial_velocity"]
    transport = [
        _ax.transport_matrix(float(d), us0, grid, bed.length_m, bed.void_fraction)
        for d in operators["dispersion"]
    ]
    G = np.asarray(_ax.gradient_matrix(grid, bed.length_m))

    site_density = bed.site_density_mol_per_kg
    surface_divisor = site_density if rate_basis == "per-catalyst-mass" else 1.0
    coupling = bed.bulk_density_kg_per_m3 / bed.void_fraction
    if rate_basis == "per-site":
        coupling = coupling * site_density
    c_total = operators["concentration_total"]
    activity_factor = _to_activity_factor(mech, operators)
    inert_feed = operators["inert_feed_fraction"]
    f_inj = operators["injector_fraction"]
    stream_weight = np.asarray([
        (1.0 / f_inj) if name == operators["injector_species"] else 1.0
        for name in species
    ])

    # Net gas stoichiometry, derived from the mechanism as the shooting path
    # derives it -- a second CO2-producing route needs no change here either.
    nu = np.zeros((len(mech.steps), n_gas))
    gas_index = {name: i for i, name in enumerate(species)}
    for j, step in enumerate(mech.steps):
        if step["gas_product"] is not None:
            nu[j, gas_index[step["gas_product"]]] += 1.0
        if step["gas_reactant"] is not None:
            nu[j, gas_index[step["gas_reactant"]]] -= 1.0

    model = dm.Model(f"{mech.spec_id}-{SOLVER_NAME}")
    cs = ContinuousSet("t", (float(boundaries[0]), float(boundaries[-1])),
                       nfe=len(boundaries) - 1, ncp=ncp, scheme="radau",
                       element_boundaries=np.asarray(boundaries, dtype=float))
    dae = DAEBuilder(model, cs)

    n_k = mech.n_constants
    if bounds is None:
        bounds = _fit.constant_bounds(mech)
    log10_k = model.continuous("log10_k", shape=(n_k,),
                               lb=np.asarray(bounds[:, 0], dtype=float),
                               ub=np.asarray(bounds[:, 1], dtype=float))
    k_lin = [dm.exp(LN10 * log10_k[j]) for j in range(n_k)]
    # Thermodynamically closed constants occupy slots AFTER the free ones and are
    # substituted as expressions in the same variables, so `k_lin` is indexable by
    # `step["reverse_index"]` exactly as the shooting solvers' constant vector is.
    closure = affine_closure(mech, operators)
    if closure is not None:
        offsets, weights = closure
        for slot in range(n_k, mech.n_slots):
            expr = float(offsets[slot])
            for j in range(n_k):
                w = float(weights[slot, j])
                if w:
                    expr = expr + w * log10_k[j]
            k_lin.append(dm.exp(LN10 * expr))

    if initial_gas is None:
        initial_gas = np.zeros((n_unk, n_gas))
    if initial_theta is None:
        initial_theta = np.zeros((n_nodes, n_ads))
    gas_states = {s: f"C_{s}" for s in species}
    theta_states = {a: f"theta_{a}" for a in mech.adsorbates}
    for i, s in enumerate(species):
        # Gas concentrations, mol/m3, nodes 1..n-1. Loose non-negativity: a
        # hard 0 lower bound would sit active exactly where the CO2 signal is
        # clamped, and an active bound both distorts the physics (the model may
        # legitimately pass through ~0) and quietly invalidates the square-
        # system covariance below.
        dae.add_state(gas_states[s], n_components=n_unk,
                      bounds=(-0.05 * c_total, 2.0 * c_total),
                      initial=np.asarray(initial_gas[:, i], dtype=float))
    for a_idx, a in enumerate(mech.adsorbates):
        # Coverages at every node, including node 0 (the inlet carries
        # catalyst even though its gas is prescribed). Bounds are slack for
        # the same reason as the gas: the dynamics keep them physical.
        dae.add_state(theta_states[a], n_components=n_nodes,
                      bounds=(-0.2, 1.2),
                      initial=np.asarray(initial_theta[:, a_idx], dtype=float))

    # Inlet forcing at the collocation times, as data. A callable BC would be
    # handed a Constant tensor under collocation and a numpy callable breaks
    # on it; precomputing is both safe and honest -- the inlet IS data.
    tp = dae._element_points()          # (nfe, ncp+1)
    t_col = tp[:, 1:]                   # collocation points only
    inlet_c = {}
    for i, s in enumerate(species):
        values = np.interp(t_col.ravel(), times, np.asarray(inlet[:, i]))
        inlet_c[s] = Constant(values.reshape(t_col.shape))

    def rhs(_t, states, _algebraics, _controls):
        gas = {s: states[gas_states[s]] for s in species}       # list per comp
        theta = {a: states[theta_states[a]] for a in mech.adsorbates}

        # Full gas field by node: node 0 is the inlet data.
        def gas_at(node, s):
            return inlet_c[s] if node == 0 else gas[s][node - 1]

        # Rates at every node, computed once and reused by both balances.
        rates_by_node = []
        for node in range(n_nodes):
            theta_node = [theta[a][node] for a in mech.adsorbates]
            activity_node = [gas_at(node, s) * activity_factor for s in species]
            rates_by_node.append(_step_rates(mech, k_lin, theta_node, activity_node))

        # The expansion correction, exactly as `axial.expansion` writes it --
        # here it is just more constraint content, with no stability bound to
        # guard (the transcription is fully implicit).
        drift_expand = None
        if velocity == "psu-variable":
            non_inert = []
            for node in range(n_nodes):
                total = None
                for i, s in enumerate(species):
                    term = stream_weight[i] * gas_at(node, s)
                    total = term if total is None else total + term
                non_inert.append(total)
            inert_local = [c_total - non_inert[node] for node in range(n_nodes)]
            u_local = [us0 * c_total * inert_feed / inert_local[node]
                       for node in range(n_nodes)]

            def row_dot(row, values):
                out = None
                for j in np.nonzero(row)[0]:
                    term = float(row[j]) * values[j]
                    out = term if out is None else out + term
                return 0.0 if out is None else out

            drift_expand = {}
            for i, s in enumerate(species):
                per_row = []
                for row in range(n_unk):
                    node = row + 1
                    grad_c = row_dot(G[row], [gas_at(j, s) for j in range(n_nodes)])
                    grad_total = row_dot(G[row], non_inert)
                    drift = -(u_local[node] - us0) / bed.void_fraction * grad_c
                    expand = (-(gas_at(node, s) / bed.void_fraction)
                              * (u_local[node] / inert_local[node] * grad_total))
                    per_row.append(drift + expand)
                drift_expand[s] = per_row

        derivs = {}
        for i, s in enumerate(species):
            A, b = transport[i]
            rows = []
            for row in range(n_unk):
                node = row + 1
                expr = None
                for j in np.nonzero(A[row])[0]:
                    term = float(A[row, j]) * gas[s][j]
                    expr = term if expr is None else expr + term
                if b[row]:
                    term = float(b[row]) * inlet_c[s]
                    expr = term if expr is None else expr + term
                source = None
                for step_j in np.nonzero(nu[:, i])[0]:
                    term = float(nu[step_j, i]) * rates_by_node[node][step_j]
                    source = term if source is None else source + term
                if source is not None:
                    expr = (coupling * source if expr is None
                            else expr + coupling * source)
                if drift_expand is not None:
                    expr = expr + drift_expand[s][row]
                rows.append(expr if expr is not None else 0.0 * gas[s][row])
            derivs[gas_states[s]] = rows

        for a_idx, a in enumerate(mech.adsorbates):
            rows = []
            for node in range(n_nodes):
                expr = None
                for j, step in enumerate(mech.steps):
                    stoich = (step["products"].get(a_idx, 0)
                              - step["reactants"].get(a_idx, 0))
                    if stoich == 0:
                        continue
                    term = float(stoich) * rates_by_node[node][j]
                    expr = term if expr is None else expr + term
                if expr is None:
                    rows.append(0.0 * theta[a][node])
                else:
                    rows.append(expr / surface_divisor
                                if surface_divisor != 1.0 else expr)
            derivs[theta_states[a]] = rows

        return derivs

    dae.set_ode(rhs)
    dae.discretize()

    return Transcription(model=model, dae=dae, log10_k=log10_k,
                         gas_states=gas_states, theta_states=theta_states,
                         n_unknown_nodes=n_unk, n_nodes=n_nodes,
                         c_total=c_total, boundaries=np.asarray(boundaries))


def add_objective(tr: Transcription, observed: dict) -> dict:
    """Attach the weighted least-squares objective for the fitted channels.

    `observed` is `axial_fit._observations` output: {name: (stamps, values,
    weight, mask, bound)}. Residuals are built at each measurement's own stamp
    via the element's collocation polynomial (exact to the collocation order),
    in MOLE FRACTION -- the same quantity, weights and stamps as the shooting
    objective, so the two optima are comparable by subtraction.

    Returns {name: list of (stamp, expression)} for reuse by the covariance.
    """
    outlet_component = tr.n_unknown_nodes - 1
    responses = {}
    terms = []
    for name, (stamps, values, weight, _mask, _bound) in observed.items():
        entries = []
        for stamp, value in zip(stamps, values):
            expr = tr.dae.state_at(tr.gas_states[name], float(stamp),
                                   component=outlet_component)
            resid = (weight / tr.c_total) * (expr - float(value) * tr.c_total)
            terms.append(resid ** 2)
            entries.append((float(stamp), expr))
        responses[name] = entries
    total = terms[0]
    for term in terms[1:]:
        total = total + term
    tr.model.minimize(total)
    return responses


def add_feasibility_objective(tr: Transcription) -> None:
    """A constant objective, for solving the transcription at PINNED constants.

    The validation ladder compares trajectories at fixed k, where the NLP is a
    square feasibility system -- but the model layer requires an objective, so
    give it one that moves nothing.
    """
    tr.model.minimize(0.0 * tr.log10_k[0])


def forward_trajectory(prepared, log10_free: np.ndarray, extend=None):
    """(gas, theta) fields from the SHOOTING integrator at the candidate k.

    This is the sequential half of the hybrid: it conditions the bed from the
    clean state (the startup layers are its home ground), supplies the pinned
    initial condition at the transcription start, and fills every collocation
    variable -- discopt's default start clips everything to [-10, 10], which
    for a 74-state bed trajectory is not a basin anyone wants.
    """
    import jax.numpy as jnp

    log10_full = extend(jnp.asarray(log10_free)) if extend else jnp.asarray(log10_free)
    k = 10.0 ** np.asarray(log10_full)
    gas, theta, _worst = prepared.integrate(jnp.asarray(k), prepared.inlet,
                                    prepared.theta0, prepared.c0)
    return (np.nan_to_num(np.asarray(gas)),       # (n_t, n_unk, n_gas)
            np.nan_to_num(np.asarray(theta)))     # (n_t, n_nodes, n_ads)


def fills_from_trajectory(tr: Transcription, times: np.ndarray,
                          gas: np.ndarray, theta: np.ndarray,
                          log10_free: np.ndarray) -> dict:
    """Collocation-grid fills from a forward trajectory, keyed by var name."""
    tp = tr.dae._element_points()                 # (nfe, ncp+1)
    flat = tp.ravel()
    times = np.asarray(times)

    fills = {"log10_k": np.asarray(log10_free, dtype=float)}
    for i, s in enumerate(tr.gas_states):
        cols = np.stack([np.interp(flat, times, gas[:, node, i])
                         for node in range(tr.n_unknown_nodes)], axis=-1)
        fills[f"t_{tr.gas_states[s]}"] = cols.reshape(*tp.shape, tr.n_unknown_nodes)
    for a_idx, a in enumerate(tr.theta_states):
        cols = np.stack([np.interp(flat, times, theta[:, node, a_idx])
                         for node in range(tr.n_nodes)], axis=-1)
        fills[f"t_{tr.theta_states[a]}"] = cols.reshape(*tp.shape, tr.n_nodes)
    return fills


#: Solver constants of the collocation-simultaneous treatment. Not hashed
#: individually -- like the shooting integrator's fixed Newton count, they are
#: part of what the hashed solver NAME means, and changing one is a new name
#: or a new tool_version. `hessian_approximation` is LOAD-BEARING, not a
#: preference: the exact Lagrangian Hessian of this transcription carries ~3M
#: nonzeros of k-state cross terms, costs ~10 s per evaluation, and pounce's
#: restoration phase died at iteration zero under it every time it was tried
#: (2026-08-29); under L-BFGS the same solve iterates normally.
SOLVER_OPTIONS = {
    "hessian_approximation": "limited-memory",
    "tol": 1e-6,
    # Every solve here starts from a marching trajectory that already sits on
    # the collocation manifold, so tell the interior point method to BELIEVE
    # the warm start: the default barrier (mu_init ~ 0.1) measurably yanked
    # the iterate off an excellent start toward the central path, and a
    # 1000-iteration cap caught it many times WORSE than where it began
    # (2026-08-29).
    "warm_start_init_point": "yes",
    "mu_init": 1e-6,
}
# History depth deliberately left at pounce's default: the deeper history-25
# configuration was measured ~4x slower per iteration AND still >1e-5
# infeasible at a 1000-iteration cap on a real measured window, where the
# default-history probe became feasible within a few hundred iterations.
# (Changed 2026-08-29, BEFORE any artifact ever minted under this solver
# name, which is what made the change legal: the options are constants of the name.)


#: The worst constraint violation a returned point may carry and still be read as
#: a trajectory: this solver's certificate threshold. Calibrated against the
#: comparison's own reference: the MARCHING trajectory (the warm start) satisfies
#: this transcription to ~3.5e-3, so 1e-4 is still well inside it.
VIOLATION_ADMISSIBLE = 1e-4


def max_violation(tr: "Transcription", x: dict) -> float:
    """The worst constraint violation of a returned point, read off the model's
    own rows: this solver's certificate, the analogue of the marching schemes'
    worst Newton residual."""
    from discopt._relax.nlp_evaluator import NLPEvaluator
    from discopt.mkm.transient import _max_constraint_violation

    x_flat = np.concatenate([
        np.asarray(x[v.name], dtype=float).reshape(-1) for v in tr.model._variables])
    return float(_max_constraint_violation(NLPEvaluator(tr.model), x_flat))


def solve(tr: Transcription, fills: dict, *, solver_options: dict | None = None):
    """Solve the NLP through the direct pounce dispatch. Returns (status, x, violation).

    `Model.solve` is bypassed deliberately: it routes a nonconvex model into
    spatial branch-and-bound, whose dense McCormick relaxation is unbuildable
    at this size. `_solve_feasibility` (discopt.mkm.transient) is the
    documented direct path (discopt#324) and reclassifies pounce's
    stalled-at-machine-precision status honestly.

    The violation is computed for EVERY returned point, whatever the status, and
    returned with it. It used to be written to a module global on the rejected
    branch only, so an accepted winner reported None -- or the value another
    start, or another temperature, had left behind.
    """
    from discopt.mkm.transient import _solve_feasibility

    options = {**SOLVER_OPTIONS, **(solver_options or {})}
    result = _solve_feasibility(tr.model, nlp_solver="pounce",
                                solver_options=options, fills=fills)
    violation = max_violation(tr, result.x)
    if result.status not in ("optimal", "feasible"):
        # A budget-capped run still returns its best iterate, exactly as scipy's
        # max_nfev does on the shooting path -- but only a FEASIBLE iterate is a
        # trajectory at all.
        if violation < VIOLATION_ADMISSIBLE:
            return f"feasible-at-budget({result.status})", result.x, violation
        return f"{result.status}(violation={violation:.3e})", result.x, violation
    return result.status, result.x, violation


def state_values_at(tr: Transcription, x: dict, name: str,
                    stamps: np.ndarray, component: int) -> np.ndarray:
    """Numeric collocation-polynomial evaluation of one solved state.

    The numeric twin of `DAEBuilder.state_at`, for reading the solution out at
    the measurement stamps without building expressions.
    """
    from discopt.dae.polynomials import lagrange_basis

    dae = tr.dae
    var = np.asarray(x[f"t_{name}"])              # (nfe, ncp+1, n_comp)
    tp = dae._element_points()
    out = np.empty(len(stamps))
    for i, stamp in enumerate(np.asarray(stamps, dtype=float)):
        elem = dae._locate_element(float(stamp))
        nodes = tp[elem]
        value = 0.0
        for kk in range(dae._cs.ncp + 1):
            value += float(lagrange_basis(nodes, float(stamp), kk)) \
                * var[elem, kk, component]
        out[i] = value
    return out


def _flat_offsets(model) -> dict:
    """Flat-vector offset of every variable, in the evaluator's order."""
    offsets, off = {}, 0
    for v in model._variables:
        offsets[v.name] = off
        off += v.size
    return offsets


def covariance_from_kkt(tr: Transcription, x: dict, observed: dict,
                        n_k: int, free_idx=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton covariance of log10_k via the implicit function theorem.

    The trajectory states are constrained, not marginal: with the initial
    conditions bound-fixed, the collocation system ``g(x_traj, k) = 0`` is
    square in the free trajectory variables, so one sparse LU gives
    ``dx/dk = -(dg/dx)^{-1} dg/dk`` and the response Jacobian
    ``dr/dk = (dr/dx) dx/dk`` (the responses never touch k explicitly). Then
    ``cov = s^2 pinv(J^T J)`` on the WEIGHTED residuals -- the same estimator,
    in the same units, as the shooting path's Laplace covariance, so the two
    beds' intervals are comparable. And the same conditionality caveat
    applies verbatim: this conditions on everything the
    shooting fit conditions on.

    Returns (residuals, jacobian, covariance) over the free constants.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from discopt._relax.nlp_evaluator import NLPEvaluator
    from discopt.dae.polynomials import lagrange_basis

    model = tr.model
    offsets = _flat_offsets(model)
    x_parts = [np.asarray(x[v.name], dtype=float).reshape(-1)
               for v in model._variables]
    x_flat = np.concatenate(x_parts)
    n = len(x_flat)

    k_off = offsets["log10_k"]
    # `free_idx` selects the constants that are genuinely free. A HELD constant
    # stays in the NLP's variable set -- it is boxed to a hair's width rather
    # than deleted, because an interior point method given lb == ub has no
    # interior on that coordinate -- so without this slice the covariance would
    # be read off columns that cannot move, and report a held value as an
    # identification. That is the covariance-off-refused-columns defect in its original form, and it is
    # the reason this solver refused pins rather than the constraint being hard.
    free = np.arange(n_k) if free_idx is None else np.asarray(sorted(free_idx), dtype=int)
    param_idx = k_off + free
    lb = np.concatenate([np.broadcast_to(np.asarray(v.lb, float), v.shape).reshape(-1)
                         for v in model._variables])
    ub = np.concatenate([np.broadcast_to(np.asarray(v.ub, float), v.shape).reshape(-1)
                         for v in model._variables])
    is_param = np.zeros(n, dtype=bool)
    is_param[param_idx] = True
    free_idx = np.where(~is_param & (lb != ub))[0]

    evaluator = NLPEvaluator(model)
    if evaluator.n_constraints != len(free_idx):
        raise RuntimeError(
            f"collocation system is not square in the free trajectory "
            f"variables ({evaluator.n_constraints} constraints, "
            f"{len(free_idx)} free): the IFT covariance does not apply. "
            "Did something add a constraint besides the transcription?"
        )
    if evaluator.has_sparse_structure():
        rows, cols = evaluator.jacobian_structure()
        vals = evaluator.evaluate_jacobian_values(x_flat)
        Gm = sp.csr_matrix((vals, (rows, cols)),
                           shape=(evaluator.n_constraints, n))
    else:  # pragma: no cover - the evaluator is sparse for these models
        Gm = sp.csr_matrix(np.asarray(evaluator.evaluate_jacobian(x_flat)))
    S = -spla.splu(Gm[:, free_idx].tocsc()).solve(
        np.asarray(Gm[:, param_idx].todense()))          # (n_free, n_k)

    # dr/dx is analytically sparse: each residual reads ncp+1 collocation
    # values of one state component through fixed Lagrange coefficients.
    dae = tr.dae
    tp = dae._element_points()
    ncp1 = dae._cs.ncp + 1
    outlet_component = tr.n_unknown_nodes - 1

    resid_rows, dr_cols, dr_vals, resid_values = [], [], [], []
    row = 0
    for name, (stamps, values, weight, _m, _b) in observed.items():
        state = f"t_{tr.gas_states[name]}"
        var_off = offsets[state]
        var = np.asarray(x[state])
        n_comp = var.shape[-1]
        modelled = state_values_at(tr, x, tr.gas_states[name], stamps,
                                   outlet_component)
        for stamp, value, model_c in zip(stamps, values, modelled):
            elem = dae._locate_element(float(stamp))
            nodes = tp[elem]
            for kk in range(ncp1):
                flat = var_off + (elem * ncp1 + kk) * n_comp + outlet_component
                resid_rows.append(row)
                dr_cols.append(flat)
                dr_vals.append((weight / tr.c_total)
                               * float(lagrange_basis(nodes, float(stamp), kk)))
            resid_values.append(weight * (model_c / tr.c_total - value))
            row += 1
    n_meas = row
    dr_dx = sp.csr_matrix((dr_vals, (resid_rows, dr_cols)), shape=(n_meas, n))
    residuals = np.asarray(resid_values)

    jacobian = np.asarray(dr_dx[:, free_idx] @ S)        # (n_meas, n_k)
    dof = max(n_meas - n_k, 1)
    s2 = _parallel.sum_of_squares(residuals) / dof
    # The shooting path's curvature-artifact guard, verbatim (axial_fit.py):
    # unusable columns report an INFINITE stderr rather than a collapsed one.
    column_scale = np.abs(jacobian).max(axis=0)
    unusable = (~np.isfinite(jacobian).all(axis=0)) | (column_scale > 1e100)
    if unusable.any():
        jacobian = np.where(np.isfinite(jacobian), jacobian, 0.0)
        jacobian[:, unusable] = 0.0
    cov = s2 * np.linalg.pinv(jacobian.T @ jacobian)
    stderr_probe = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    artifact_columns = unusable | (stderr_probe < 1e-8)
    if artifact_columns.any():
        cov[artifact_columns, :] = 0.0
        cov[:, artifact_columns] = 0.0
        for index in np.where(artifact_columns)[0]:
            cov[index, index] = np.inf
    return residuals, jacobian, cov


#: How tightly a held constant is boxed. Not zero width: pounce is an interior
#: point method and coincident bounds leave it no interior on that coordinate
#: (measured in the matched-settings test, which has near-pinned since it was
#: written). Small enough that the constant cannot move meaningfully, wide
#: enough that the barrier stays defined.
PIN_HALF_WIDTH = 1e-6


def fit_run_simultaneous(mech, reactor, prepared, *, mode="co-and-co2",
                         censoring="ignore", x0=None, n_multistart=2,
                         max_nfev=150, seed_label=None, pins=None,
                         element_s: float = DEFAULT_ELEMENT_S,
                         ncp: int = DEFAULT_NCP,
                         window_s: float | None = None,
                         log=lambda s: None):
    """Fit one run by simultaneous transcription. Returns a `fit.FitResult`.

    Mirrors `axial_fit.fit_run_axial`'s contract exactly -- same observations,
    same weights, same result shape, scale slot pinned at the bed-computed
    physical value -- so `fit_campaign_axial`, `tools._write_ensemble`,
    `_write_model` and `product` all work unchanged. `max_nfev` caps the NLP
    solver's iterations (the closest analogue of the shooting path's
    function-evaluation budget).
    """
    from . import axial_fit as _af

    run = prepared.run
    check_supported(mech, reactor, censoring)
    names = _af.FIT_CHANNELS[mode]
    observed = _af._observations(prepared, names, censoring)
    n_k = mech.n_constants
    bounds = _fit.constant_bounds(mech)

    # Held constants: boxed to PIN_HALF_WIDTH about their stated value, and
    # removed from the covariance's parameter block. Resolved through the same
    # `fit.resolve_pins` the shooting path uses, so a name means the same thing
    # on both routes and a derived constant is refused the same way -- a hold on
    # a thermodynamically closed constant would be overwritten by the closure at
    # every iterate rather than honoured.
    held_at = _fit.resolve_pins(mech, pins)
    for pos, value in held_at.items():
        lo = max(float(bounds[pos, 0]), value - PIN_HALF_WIDTH)
        hi = min(float(bounds[pos, 1]), value + PIN_HALF_WIDTH)
        if not lo < hi:
            raise ValueError(
                f"holding {mech.constant_names[pos]} at {value:g} puts it outside "
                f"its own bounds [{bounds[pos,0]:g}, {bounds[pos,1]:g}]")
        bounds[pos] = (lo, hi)
    free_idx = [j for j in range(n_k) if j not in held_at]
    if not free_idx:
        raise ValueError("every constant is held; there is nothing to fit")

    # THE WINDOW IS THE COST LEVER: variables scale with
    # the transcribed horizon, so a full 260 s record is ~400k of them where a
    # 70 s window is ~20k. `window_s` truncates the FITTED record -- fewer
    # data, said so in the message, hashed whenever passed -- rather than
    # coarsening the elements, which would silently change what the fitted
    # window resolves.
    horizon = float(prepared.times[-1])
    if window_s is not None:
        horizon = min(float(window_s), horizon)
        clipped = {}
        for name, (stamps, values, weight, mask, bound) in observed.items():
            keep = stamps <= horizon
            clipped[name] = (stamps[keep], values[keep], weight,
                             None if mask is None else mask[keep], bound)
        observed = clipped

    first_stamp = min(obs[0][0] for obs in observed.values())
    t_start = max(float(prepared.times[0]) + SETTLE_S,
                  float(first_stamp) - BUFFER_S)
    # Stamps before the settled start cannot be scored -- the transcription
    # does not exist there. Drop and COUNT them; on a real record this is the
    # first few measurements of each channel.
    n_dropped = 0
    clipped = {}
    scoring_from = t_start + element_s
    for name, (stamps, values, weight, mask, bound) in observed.items():
        keep = stamps >= scoring_from
        n_dropped += int((~keep).sum())
        clipped[name] = (stamps[keep], values[keep], weight,
                         None if mask is None else mask[keep], bound)
    observed = clipped
    boundaries = element_boundaries_from_forcing(
        prepared.times, np.asarray(prepared.inlet), t_start, horizon,
        element_s=element_s)
    i_start = int(np.searchsorted(prepared.times, t_start))

    grid = prepared.grid
    operators = prepared.operators
    if operators is None:
        raise RuntimeError(
            "prepared.operators is missing; axial_fit.prepare stashes it for "
            "the simultaneous path"
        )

    label = seed_label or f"{mech.spec_id}:{run.label}:{mode}:{SOLVER_NAME}"
    starts = _starts.draw(bounds[:, 0], bounds[:, 1], n_multistart, label,
                          deterministic=[np.asarray(v, dtype=float) for v in (x0 or [])])
    tally = _starts.Tally(tried=len(starts))

    velocity = reactor.get("velocity", _ax.DEFAULT_VELOCITY)
    rate_basis = reactor.get("rate_basis", "per-catalyst-mass")

    best = None   # (cost, x_dict, tr, observed_responses, start_index, wall)
    failures = []
    for i, start in enumerate(starts):
        began = time.perf_counter()
        gas, theta = forward_trajectory(prepared, start)
        tr = transcribe(mech, prepared.run.bed, grid, operators,
                        times=prepared.times, inlet=np.asarray(prepared.inlet),
                        velocity=velocity, rate_basis=rate_basis,
                        boundaries=boundaries, ncp=ncp, bounds=bounds,
                        initial_gas=gas[i_start], initial_theta=theta[i_start])
        add_objective(tr, observed)
        fills = fills_from_trajectory(tr, prepared.times, gas, theta, start)
        try:
            # An L-BFGS interior-point iteration is far cheaper than a shooting
            # residual evaluation (one KKT solve vs a full trajectory), so the
            # shared max_nfev budget buys ten iterations per nfev here.
            status, x, violation = solve(tr, fills,
                                         solver_options={"max_iter": 10 * int(max_nfev)})
        except Exception as exc:  # noqa: BLE001 - a start may fail, the fit may not
            failures.append(f"start {i}: {type(exc).__name__}: {exc}")
            tally.failed += 1
            continue
        # THE CERTIFICATE GATES the start, whatever the solver's status says.
        if not (np.isfinite(violation) and violation < VIOLATION_ADMISSIBLE):
            failures.append(f"start {i}: solver status {status}, violation {violation:.3g}")
            tally.refused += 1
            continue
        parts = []
        for name, (stamps, values, weight, _m, _b) in observed.items():
            modelled = state_values_at(tr, x, tr.gas_states[name], stamps,
                                       tr.n_unknown_nodes - 1) / tr.c_total
            parts.append(weight * (modelled - values))
        if not all(np.isfinite(part).all() for part in parts):
            failures.append(f"start {i}: non-finite prediction")
            tally.failed += 1
            continue
        cost = _parallel.sum_of_squares(np.concatenate(parts))
        # An interior-point method, unlike least_squares, can END worse than
        # it STARTED; a budget-capped iterate must beat its own warm start or
        # it is not a fit at all. The fills are the start's trajectory, so
        # its cost is the marching prediction's.
        start_parts = []
        for name, (stamps, values, weight, _m, _b) in observed.items():
            column = list(tr.gas_states).index(name)
            modelled = np.interp(stamps, prepared.times,
                                 gas[:, -1, column]) / tr.c_total
            start_parts.append(weight * (modelled - values))
        start_cost = _parallel.sum_of_squares(np.concatenate(start_parts))
        if cost > start_cost:
            failures.append(
                f"start {i}: solver ended ABOVE its own warm start "
                f"(cost {cost:.4g} > {start_cost:.4g}); unconverged -- "
                "raise --max-nfev")
            tally.failed += 1
            continue
        wall = time.perf_counter() - began
        log(f"start {i}: status {status}, cost {cost:.6g} "
            f"(warm start {start_cost:.6g}), violation {violation:.3g}, {wall:.0f}s")
        if best is None or cost < best[0]:
            best = (cost, x, tr, i, wall, status, violation)
    if best is None:
        tally.reasons = failures
        raise _starts.refuse(f"{run.label} under {SOLVER_NAME}", tally)

    cost, x, tr, best_start, wall, best_status, best_violation = best
    log10_best = np.asarray(x["log10_k"], dtype=float).reshape(-1)

    residuals, jacobian, cov_free = covariance_from_kkt(tr, x, observed, n_k,
                                                        free_idx=free_idx)
    stderr_reduced = np.sqrt(np.clip(np.diag(cov_free), 0.0, np.inf))
    # A held constant reports zero variance, which is what every other path in
    # this package means by a pinned slot: informational, not an identification.
    stderr_free = np.zeros(n_k)
    stderr_free[np.asarray(free_idx, dtype=int)] = stderr_reduced

    per_channel_r2 = {}
    plain_parts = []
    for name, (stamps, values, weight, _m, _b) in observed.items():
        modelled = state_values_at(tr, x, tr.gas_states[name], stamps,
                                   tr.n_unknown_nodes - 1) / tr.c_total
        ss_res = _parallel.sum_of_squares(modelled - values)
        ss_tot = _parallel.sum_of_squares(values - values.mean())
        per_channel_r2[name] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        plain_parts.append(weight * (modelled - values))
    plain = np.concatenate(plain_parts)

    physical_scale = _data.physical_log10_scale(
        run.bed.catalyst_mass_kg * 1e3,
        run.bed.site_density_mol_per_kg * 1e3,
        run.conditions["total_flow_m3_s"] / _data.SCCM_TO_M3_S)

    full_cov = np.zeros((n_k + 1, n_k + 1))
    full_cov[:n_k, :n_k] = np.where(np.isfinite(cov_free), cov_free, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale_vec = np.sqrt(np.clip(np.diag(np.where(np.isfinite(cov_free),
                                                     cov_free, 0.0)),
                                    1e-300, None))
        correlation = np.where(np.isfinite(cov_free), cov_free, 0.0) \
            / np.outer(scale_vec, scale_vec)
    np.fill_diagonal(correlation, 1.0)

    # A constant the optimiser drove ONTO a bound during the solve is not the
    # same object as one we deliberately held, and in the output they look
    # identical: both report a narrow interval. One is a measurement, the other
    # is an active constraint. Flagged here rather than left to the reader,
    # because the narrow one is the flattering one.
    at_bounds = [free_idx[j] for j in _fit.at_bounds(log10_best[free_idx], bounds[free_idx, 0],
                                                     bounds[free_idx, 1])]
    for j in at_bounds:
        stderr_free[j] = np.inf

    held_positions = sorted(held_at)
    # The KKT covariance carries no rise test, so `beyond_linearization` here is
    # the width refusal alone: a constant at a bound or with an unusable column.
    # A held slot carries zero variance and is never identifiable.
    beyond = [bool(not np.isfinite(stderr_free[j])) for j in range(n_k)] + [False]
    identifiable = _fit.identifiable_flags(1.96 * stderr_free, beyond[:n_k], held_at)

    unusable = ~np.isfinite(stderr_free)
    return _fit.FitResult(
        spec_id=mech.spec_id,
        label=run.label,
        temperature_K=run.temperature_K,
        log10_k=log10_best,
        log10_k_stderr=stderr_free,
        log10_scale=physical_scale,
        log10_scale_stderr=0.0,
        scale_was_free=False,
        correlation=correlation,
        covariance=full_cov,
        constant_names=tuple(mech.constant_names),
        pinned_indices=[n_k] + held_positions,
        r_squared=per_channel_r2[names[-1]],
        n_points=len(residuals),
        residual_sum_of_squares=_parallel.sum_of_squares(plain),
        objective_sum_of_squares=_parallel.sum_of_squares(residuals),
        censoring=censoring,
        identifiable=identifiable,
        beyond_linearization=beyond,
        converged=best_status in ("optimal", "feasible"),
        # The certificate slot, filled with this solver's own measure of "did it
        # actually solve the equations" -- the WINNER's, computed on its own point.
        newton_residual_max=float(best_violation),
        multistart_total=len(starts),
        multistart_refused=tally.refused,
        starts=tally.as_dict(),
        scale_policy={"policy": "bed", "log10_scale": physical_scale},
        solver=SOLVER_NAME,
        channels=tuple(names),
        message=(f"per-channel R2: "
                 + ", ".join(f"{n}={v:.4f}" for n, v in per_channel_r2.items())
                 + f"; {SOLVER_NAME}: {best_status}, {len(tr.boundaries) - 1} elements, "
                 + (f"window {horizon:.1f}s of {prepared.times[-1]:.1f}s record, "
                    if window_s is not None else "")
                 + (f"{n_dropped} pre-settle stamp(s) dropped, "
                    if n_dropped else "")
                 + f"ncp={ncp}, best start {best_start} in {wall:.0f}s"
                 + (f"; {len(failures)} start(s) failed" if failures else "")
                 + f"; {len(starts)} start(s) tried"
                 + ((f"; curvature unusable for "
                     + ",".join(np.asarray(mech.constant_names)[unusable]))
                    if unusable.any() else "")),
    )
