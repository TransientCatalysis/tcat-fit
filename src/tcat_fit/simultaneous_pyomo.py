"""The differential-reactor transcription lowered to Pyomo, solved by Ipopt.

The second backend of the simultaneous fit. `collocation.CollocationPlan`
says WHAT is discretised and `collocation.ReferenceEvaluator` certifies the
answer; this module only writes the same rows as Pyomo expressions -- the
identical discretised system the discopt lowering writes, with the same rate
builders (`simultaneous_differential.step_factors` and friends, `exp`
injected) -- and hands them to Ipopt through Pyomo's executable interface (an
`.nl` file; no cyipopt). A second solver on one transcription is what makes a
solver's behaviour separable from the formulation's: Ipopt's sparse exact
Hessian (MA27/MA57/MUMPS) against pounce's limited-memory one.

Every collocation row is written EXPLICITLY (no pyomo.dae transformation):
pyomo.dae rounds time points to six decimals in absolute units and merges the
startup refinement (measured 2026-09-24), and an explicit row set is what
guarantees the two backends solve one system to the digit.

Pyomo is BSD-3 (IP-DILIGENCE); the Ipopt binary is EPL, and the HSL linear
solvers it may carry are not open-licence -- this is a COMPARISON backend and
a validation oracle, not a delivery dependency, and the `ipopt_executable`
argument (or `TCAT_IPOPT`) names the binary explicitly rather than trusting
whatever is on PATH.
"""

from __future__ import annotations

import os
import time

import numpy as np

from . import collocation as _col
from .simultaneous_differential import (
    LN10, THETA_BOUNDS, XI_BOUNDS, denominator_expr, equilibrium_row, step_factors, step_rate,
)
from tcat_kinetics import integrate as _int

#: Ipopt options for this backend -- a constant of the solver name on this
#: reactor treatment, chosen by measurement (2026-09-29, the 201-point
#: synthetic run, 1.1k variables, starts 0, 0.05, 0.2 and 0.5 decades off the
#: truth). `hessian_approximation` stays at Ipopt's default (exact, sparse):
#: that is the point of running it. The linear solver is MUMPS, the open one,
#: and it is also the robust one here: `optimal` in 0.7-0.9 s from every start
#: where MA27 hit its iteration cap from two of the four. The barrier is
#: Ipopt's default monotone strategy from `mu_init` 0.1 with NO warm-start
#: override: the axial module's `mu_init = 1e-6` (measured right for a fill
#: that already sits on the collocation manifold) is wrong here, where the
#: fill's constants are the start's and only the trajectory is consistent --
#: from the TRUE constants it took 78 s to diverge. The fill is still the
#: initial point; what the IPM is told is not to believe it is optimal.
#: `constr_viol_tol` is tightened so an `optimal` status implies the
#: certificate this module gates on (`CERTIFICATE_ADMISSIBLE`).
IPOPT_OPTIONS = {
    "tol": 1e-6,
    "constr_viol_tol": 1e-8,
    "linear_solver": "mumps",
    "print_level": 0,
}


def ipopt_executable(explicit: str | None = None) -> str | None:
    """The Ipopt binary to run: the argument, then `TCAT_IPOPT`, then PATH."""
    import shutil

    if explicit:
        return explicit
    env = os.environ.get("TCAT_IPOPT")
    if env:
        return env
    return shutil.which("ipopt")


def build_model(mech, plan: _col.CollocationPlan, *, temperature_K: float, bounds,
                held_at=None, fix_log10_scale=None, initial_theta=None,
                feasibility: bool = False):
    """The Pyomo model of one run: variables, the rows of `ReferenceEvaluator`,
    the (scaled) SSE objective. Returns ``(model, layout)``."""
    import pyomo.environ as pyo
    from tcat_kinetics import thermo as _thermo
    from tcat_kinetics import data as _data

    n_ads = len(mech.adsorbates)
    n_k = mech.n_constants
    eq_positions = list(mech.equilibrated_steps)
    lumped = any(s["rate_sites"] < 0 for s in mech.steps)
    if eq_positions and lumped:
        raise ValueError(f"{mech.spec_id} carries both an equilibrated step and a lumped step")
    n_aux = len(eq_positions) + (1 if lumped else 0)
    layout = _col.Layout(n_ads=n_ads, n_aux=n_aux, n_k=n_k, nfe=plan.nfe, ncp=plan.ncp)
    gas_index = {name: i for i, name in enumerate(mech.gas)}
    bounds = np.array(bounds, dtype=float)
    held_at = dict(held_at or {})
    # A held parameter is FIXED here, not boxed. The discopt lowering boxes it
    # to `PIN_HALF_WIDTH` because pounce needs an interior on every coordinate;
    # Ipopt's barrier on a 2e-6-wide box dominated the step instead -- every
    # pinned start measured 2026-09-29 ended in restoration failure or the
    # iteration cap -- and Pyomo removes a fixed Var from the NLP entirely.
    s_lo, s_hi = _data.LOG10_SCALE_BOUNDS
    initial_theta = np.zeros(n_ads) if initial_theta is None else np.asarray(initial_theta, float)

    m = pyo.ConcreteModel(f"{mech.spec_id}-collocation-simultaneous-ipopt")
    m.E = pyo.RangeSet(0, plan.nfe - 1)
    m.K = pyo.RangeSet(0, plan.ncp)          # node index within an element
    m.J = pyo.RangeSet(1, plan.ncp)          # collocation points
    m.A = pyo.RangeSet(0, n_ads - 1)
    m.theta = pyo.Var(m.A, m.E, m.K, bounds=THETA_BOUNDS, initialize=0.0)
    if n_aux:
        m.Q = pyo.RangeSet(0, n_aux - 1)
        m.aux = pyo.Var(m.Q, m.E, m.J, initialize=0.0)
        for q in range(n_aux):
            lo, hi = (XI_BOUNDS if q < len(eq_positions) else (_int.LOG_VACANCY_FLOOR, 0.0))
            for e in range(plan.nfe):
                for j in range(1, plan.ncp + 1):
                    m.aux[q, e, j].setlb(lo)
                    m.aux[q, e, j].setub(hi)
    m.P = pyo.RangeSet(0, n_k - 1)
    m.log10_k = pyo.Var(m.P, initialize=0.0)
    for j in range(n_k):
        m.log10_k[j].setlb(float(bounds[j, 0]))
        m.log10_k[j].setub(float(bounds[j, 1]))
    m.log10_scale = pyo.Var(bounds=(float(s_lo), float(s_hi)), initialize=0.5 * (s_lo + s_hi))
    for pos, value in held_at.items():
        m.log10_k[pos].fix(float(value))
    if fix_log10_scale is not None:
        m.log10_scale.fix(float(fix_log10_scale))

    log10_slots = [m.log10_k[j] for j in range(n_k)]
    if mech.derived_names:
        cmap = _thermo.closure_map(mech, temperature_K)
        for d in range(len(mech.derived_names)):
            expr = float(cmap.offsets[d])
            for j in range(n_k):
                w = float(cmap.weights[d, j])
                if w:
                    expr = expr + w * m.log10_k[j]
            log10_slots.append(expr)
    k_lin = [pyo.exp(LN10 * e) for e in log10_slots]
    scale_expr = pyo.exp(LN10 * m.log10_scale)

    def point_rates(theta, aux, y_at):
        if lumped:
            z = aux[len(eq_positions)]

            def vac_pow(p):
                return pyo.exp(float(p) * z)
        else:
            theta_v = 1.0 - sum(theta)

            def vac_pow(p):
                return theta_v ** int(p)
        rates = []
        for pos, step in enumerate(mech.steps):
            if pos in eq_positions:
                rates.append(aux[eq_positions.index(pos)])
                continue
            pf, pr = step_factors(step, theta, vac_pow, y_at, gas_index)
            denom = denominator_expr(step, k_lin, theta, vac_pow, y_at, gas_index)
            rates.append(step_rate(step, k_lin, pf, pr, denom))
        return rates, vac_pow

    stoich = np.zeros((n_ads, len(mech.steps)))
    for j, step in enumerate(mech.steps):
        for idx, s in step["reactants"].items():
            stoich[idx, j] -= s
        for idx, s in step["products"].items():
            stoich[idx, j] += s

    a_mat = plan.A
    y_nodes = plan.y_nodes

    def colloc_rule(m, a, e, j):
        theta = [m.theta[b, e, j] for b in range(n_ads)]
        aux = [m.aux[q, e, j] for q in range(n_aux)] if n_aux else []
        y_at = [float(y_nodes[e, j, g]) for g in range(len(mech.gas))]
        rates, _ = point_rates(theta, aux, y_at)
        f = sum(float(stoich[a, s]) * rates[s] for s in np.nonzero(stoich[a])[0])
        lhs = sum(float(a_mat[j - 1, k]) * m.theta[a, e, k] for k in range(plan.ncp + 1))
        return lhs == float(plan.h[e]) * f

    m.colloc = pyo.Constraint(m.A, m.E, m.J, rule=colloc_rule)

    if n_aux:
        def alg_rule(m, q, e, j):
            theta = [m.theta[b, e, j] for b in range(n_ads)]
            aux = [m.aux[qq, e, j] for qq in range(n_aux)]
            y_at = [float(y_nodes[e, j, g]) for g in range(len(mech.gas))]
            _rates, vac_pow = point_rates(theta, aux, y_at)
            if q < len(eq_positions):
                step = mech.steps[eq_positions[q]]
                pf, pr = step_factors(step, theta, vac_pow, y_at, gas_index)
                return equilibrium_row(step, k_lin[step["equilibrium_index"]], pf, pr) == 0.0
            return pyo.exp(aux[q]) + sum(theta) - 1.0 == 0.0

        m.alg = pyo.Constraint(m.Q, m.E, m.J, rule=alg_rule)

    def cont_rule(m, a, e):
        if e == plan.nfe - 1:
            return pyo.Constraint.Skip
        return m.theta[a, e + 1, 0] == m.theta[a, e, plan.ncp]

    m.continuity = pyo.Constraint(m.A, m.E, rule=cont_rule)
    for a in range(n_ads):
        m.theta[a, 0, 0].fix(float(initial_theta[a]))

    if feasibility:
        # A square solve at PINNED constants: the caller's `held_at` covers
        # every constant and `fix_log10_scale` the scale, all fixed above; the
        # objective only has to exist, and it must not read a fixed Var alone
        # (Pyomo would then have no free variable in it).
        m.obj = pyo.Objective(expr=0.0 * m.theta[0, 0, 1])
        return m, layout

    coeff = np.asarray(_int._production_coefficients(mech, "CO2"))
    terms = []
    for i in range(len(plan.stamps)):
        e = int(plan.elem_of_stamp[i])
        theta_b = [sum(float(plan.w_state[i, k]) * m.theta[a, e, k] for k in range(plan.ncp + 1))
                   for a in range(n_ads)]
        aux_b = [sum(float(plan.w_alg[i, k]) * m.aux[q, e, k + 1] for k in range(plan.ncp))
                 for q in range(n_aux)] if n_aux else []
        y_at = [float(plan.y_stamps[i, g]) for g in range(len(mech.gas))]
        rates, _ = point_rates(theta_b, aux_b, y_at)
        prod = sum(float(coeff[s]) * rates[s] for s in np.nonzero(coeff)[0])
        terms.append(((scale_expr * prod - float(plan.observed[i])) / plan.objective_scale) ** 2)
    m.obj = pyo.Objective(expr=sum(terms), sense=pyo.minimize)
    return m, layout


def set_point(m, layout: _col.Layout, x: np.ndarray) -> None:
    """Initialise every Var from a flat layout vector."""
    theta, aux, log10_k, log10_scale = layout.unpack(x)
    for a in range(layout.n_ads):
        for e in range(layout.nfe):
            for k in range(layout.ncp + 1):
                var = m.theta[a, e, k]
                # A FIXED Var keeps whatever value it holds: writing the fill
                # into the initial-condition node would silently move the
                # initial condition to the fill's (measured: an equilibrated
                # child solved from theta(0) = 0 while the reference rows said
                # its projected initial condition, violation 0.82).
                if not var.fixed:
                    var.set_value(float(theta[a, e, k]), skip_validation=True)
    for q in range(layout.n_aux):
        for e in range(layout.nfe):
            for j in range(1, layout.ncp + 1):
                m.aux[q, e, j].set_value(float(aux[q, e, j - 1]), skip_validation=True)
    for j in range(layout.n_k):
        if not m.log10_k[j].fixed:
            m.log10_k[j].set_value(float(log10_k[j]), skip_validation=True)
    if not m.log10_scale.fixed:
        m.log10_scale.set_value(float(log10_scale), skip_validation=True)


def get_point(m, layout: _col.Layout) -> np.ndarray:
    import pyomo.environ as pyo

    theta = np.zeros((layout.n_ads, layout.nfe, layout.ncp + 1))
    for a in range(layout.n_ads):
        for e in range(layout.nfe):
            for k in range(layout.ncp + 1):
                theta[a, e, k] = pyo.value(m.theta[a, e, k])
    aux = np.zeros((layout.n_aux, layout.nfe, layout.ncp))
    for q in range(layout.n_aux):
        for e in range(layout.nfe):
            for j in range(1, layout.ncp + 1):
                aux[q, e, j - 1] = pyo.value(m.aux[q, e, j])
    log10_k = np.array([pyo.value(m.log10_k[j]) for j in range(layout.n_k)])
    return layout.pack(theta, aux, log10_k, pyo.value(m.log10_scale))


def solve(m, layout: _col.Layout, x0: np.ndarray, *, options=None, executable=None,
          max_iter: int = 3000, tee: bool = False):
    """Solve from `x0`; returns ``(status, x, info)``."""
    import pyomo.environ as pyo

    exe = ipopt_executable(executable)
    if exe is None:
        raise RuntimeError("no Ipopt binary: pass executable= or set TCAT_IPOPT")
    set_point(m, layout, x0)
    opt = pyo.SolverFactory("ipopt", executable=exe)
    for key, value in {**IPOPT_OPTIONS, **(options or {}), "max_iter": int(max_iter)}.items():
        opt.options[key] = value
    began = time.perf_counter()
    result = opt.solve(m, tee=tee, load_solutions=False)
    wall = time.perf_counter() - began
    status = str(result.solver.termination_condition)
    try:
        m.solutions.load_from(result)
    except Exception:  # noqa: BLE001 -- a failed solve may still leave the last iterate
        pass
    info = {"wall_s": wall, "status": status,
            "iterations": getattr(result.solver, "iterations", None)}
    return status, get_point(m, layout), info
