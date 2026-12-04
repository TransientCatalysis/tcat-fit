"""The collocation transcription of the differential reactor, as DATA and as JAX.

Solver-agnostic on purpose. A simultaneous fit is one NLP, and more than one
NLP solver can take it -- discopt/pounce (`simultaneous_differential`) and
Pyomo/Ipopt (`simultaneous_pyomo`) both do -- so everything that DEFINES the
transcription lives here, in numpy, and everything that CERTIFIES a solution
is evaluated here, in JAX, from the kinetics library's own rate functions:

* `radau_collocation(ncp)` -- the differentiation matrix and continuity
  weights (checked against discopt's `collocation_matrix` in the tests);
* `CollocationPlan` -- element boundaries, node times, the per-element Lagrange
  weights at the measurement stamps, the gas data at every node;
* `ReferenceEvaluator` -- the transcribed rows and the objective as one JAX
  function of the flat variable vector, with a sparse Jacobian assembled from
  per-element blocks. Its `violation`, `objective` and `jacobian` are what the
  fit reports, WHATEVER solver produced the point: the certificate is computed
  by us, on our equations, never read off the solver's own evaluator ("the
  checksum is the authority, not the server").

The variable LAYOUT is this module's: every adsorbate's (nfe, ncp+1) block,
then every algebraic's (nfe, ncp) block, then `log10_k` (n_k), then
`log10_scale` (1). A backend maps its own variables onto it (`Layout`).

The rows, in coverage units (the equilibrated row's normalisation and the log vacancy):

    sum_k A[j,k] theta[e,k,a] - h_e * f_a(theta[e,j,:], aux[e,j-1,:], y[e,j-1,:], k) = 0
    (K Pf - Pr) / (1 + K) = 0                    per equilibrated step, per point
    exp(z) + sum_a theta - 1 = 0                 lumped mechanisms, per point
    theta[e+1,0,a] - theta[e,ncp,a] = 0          continuity
    theta[0,0,a] - theta0[a] = 0                 the initial condition

The initial-condition row is carried explicitly here (a backend may impose it
by equal bounds instead); `free_mask` says which variables a backend holds
fixed, and the square-system check counts rows against free variables.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

import numpy as np

from tcat_kinetics import integrate as _int

LN10 = float(np.log(10.0))

# Radau IIA nodes on [0, 1], the last at 1 (discopt's `_RADAU_ROOTS`, same
# digits; kept here so the plan needs no discopt to exist).
_RADAU_ROOTS = {
    1: np.array([1.0]),
    2: np.array([1.0 / 3.0, 1.0]),
    3: np.array([(4.0 - np.sqrt(6.0)) / 10.0, (4.0 + np.sqrt(6.0)) / 10.0, 1.0]),
    4: np.array([0.0885879595127044, 0.4094668644407356, 0.7876594617608471, 1.0]),
    5: np.array([0.0571041961145182, 0.2768430136381240, 0.5835904323689170,
                 0.8602401356562195, 1.0]),
}


def lagrange_basis(nodes, t: float, j: int) -> float:
    """L_j(t) through `nodes`."""
    out = 1.0
    for k in range(len(nodes)):
        if k != j:
            out *= (t - nodes[k]) / (nodes[j] - nodes[k])
    return out


def _lagrange_deriv(nodes, t: float, j: int) -> float:
    n = len(nodes)
    denom = 1.0
    for k in range(n):
        if k != j:
            denom *= nodes[j] - nodes[k]
    total = 0.0
    for m in range(n):
        if m == j:
            continue
        prod = 1.0
        for k in range(n):
            if k != j and k != m:
                prod *= t - nodes[k]
        total += prod
    return total / denom


def radau_collocation(ncp: int):
    """``(A, w, nodes)``: A[j, k] = L_k'(tau_j) over the node set [0, tau_1..tau_ncp];
    w[k] = L_k(1); nodes the full set. Same convention as discopt's DAEBuilder."""
    if ncp not in _RADAU_ROOTS:
        raise ValueError(f"Radau roots only available for ncp=1..5, got {ncp}")
    cp = _RADAU_ROOTS[ncp]
    nodes = np.concatenate([[0.0], cp])
    a = np.zeros((ncp, ncp + 1))
    for i in range(ncp):
        for j in range(ncp + 1):
            a[i, j] = _lagrange_deriv(nodes, cp[i], j)
    w = np.array([lagrange_basis(nodes, 1.0, j) for j in range(ncp + 1)])
    return a, w, nodes


@dataclass
class CollocationPlan:
    """Everything about the discretisation that is not a variable."""

    boundaries: np.ndarray          # (nfe+1,)
    ncp: int
    A: np.ndarray                   # (ncp, ncp+1)
    nodes: np.ndarray               # (ncp+1,) unit element coordinates
    tp: np.ndarray                  # (nfe, ncp+1) node times
    h: np.ndarray                   # (nfe,) element widths
    y_nodes: np.ndarray             # (nfe, ncp+1, n_gas) gas at every node (col 0 unused)
    stamps: np.ndarray              # (n_meas,)
    observed: np.ndarray            # (n_meas,)
    y_stamps: np.ndarray            # (n_meas, n_gas)
    elem_of_stamp: np.ndarray       # (n_meas,)
    w_state: np.ndarray             # (n_meas, ncp+1) Lagrange weights at the stamp
    w_alg: np.ndarray               # (n_meas, ncp)
    objective_scale: float

    @property
    def nfe(self) -> int:
        return len(self.boundaries) - 1

    def locate(self, t: float) -> int:
        idx = int(np.searchsorted(self.boundaries, float(t), side="right") - 1)
        return max(0, min(idx, self.nfe - 1))

    def blocks(self):
        """Stamps grouped by element: ``[(elem, idx)]``."""
        by_elem: dict[int, list[int]] = {}
        for i, e in enumerate(self.elem_of_stamp):
            by_elem.setdefault(int(e), []).append(i)
        return [(e, np.asarray(idx, dtype=int)) for e, idx in sorted(by_elem.items())]


def make_plan(boundaries, ncp: int, *, grid_t, y, stamps, observed,
              objective_scale: float | None = None) -> CollocationPlan:
    boundaries = np.asarray(boundaries, dtype=float)
    a, _w, nodes = radau_collocation(int(ncp))
    h = np.diff(boundaries)
    tp = boundaries[:-1, None] + h[:, None] * nodes[None, :]
    grid_t = np.asarray(grid_t, dtype=float)
    y = np.asarray(y, dtype=float)
    y_nodes = np.stack([np.interp(tp.ravel(), grid_t, y[:, g]).reshape(tp.shape)
                        for g in range(y.shape[1])], axis=-1)
    stamps = np.asarray(stamps, dtype=float)
    observed = np.asarray(observed, dtype=float)
    y_stamps = np.column_stack([np.interp(stamps, grid_t, y[:, g]) for g in range(y.shape[1])])
    plan = CollocationPlan(boundaries=boundaries, ncp=int(ncp), A=a, nodes=nodes, tp=tp, h=h,
                           y_nodes=y_nodes, stamps=stamps, observed=observed, y_stamps=y_stamps,
                           elem_of_stamp=np.zeros(len(stamps), dtype=int),
                           w_state=np.zeros((len(stamps), ncp + 1)),
                           w_alg=np.zeros((len(stamps), ncp)),
                           objective_scale=1.0)
    for i, t in enumerate(stamps):
        e = plan.locate(t)
        plan.elem_of_stamp[i] = e
        local = tp[e]
        for k in range(ncp + 1):
            plan.w_state[i, k] = lagrange_basis(local, t, k)
        for k in range(ncp):
            plan.w_alg[i, k] = lagrange_basis(local[1:], t, k)
    plan.objective_scale = float(objective_scale) if objective_scale is not None \
        else (float(np.max(np.abs(observed))) or 1.0)
    return plan


# -------------------------------------------------------------- the layout


@dataclass
class Layout:
    """Where each block sits in the flat vector."""

    n_ads: int
    n_aux: int
    n_k: int
    nfe: int
    ncp: int

    @property
    def state_size(self) -> int:
        return self.nfe * (self.ncp + 1)

    @property
    def aux_size(self) -> int:
        return self.nfe * self.ncp

    def theta_offset(self, a: int) -> int:
        return a * self.state_size

    def aux_offset(self, q: int) -> int:
        return self.n_ads * self.state_size + q * self.aux_size

    @property
    def k_offset(self) -> int:
        return self.n_ads * self.state_size + self.n_aux * self.aux_size

    @property
    def scale_offset(self) -> int:
        return self.k_offset + self.n_k

    @property
    def size(self) -> int:
        return self.scale_offset + 1

    def pack(self, theta, aux, log10_k, log10_scale) -> np.ndarray:
        """theta (n_ads, nfe, ncp+1), aux (n_aux, nfe, ncp) -> flat."""
        parts = [np.asarray(theta[a], dtype=float).reshape(-1) for a in range(self.n_ads)]
        parts += [np.asarray(aux[q], dtype=float).reshape(-1) for q in range(self.n_aux)]
        parts += [np.asarray(log10_k, dtype=float).reshape(-1), np.asarray([float(log10_scale)])]
        return np.concatenate(parts)

    def unpack(self, x):
        x = np.asarray(x, dtype=float)
        theta = np.stack([x[self.theta_offset(a):self.theta_offset(a) + self.state_size]
                          .reshape(self.nfe, self.ncp + 1) for a in range(self.n_ads)])
        aux = np.stack([x[self.aux_offset(q):self.aux_offset(q) + self.aux_size]
                        .reshape(self.nfe, self.ncp) for q in range(self.n_aux)]) \
            if self.n_aux else np.zeros((0, self.nfe, self.ncp))
        log10_k = x[self.k_offset:self.k_offset + self.n_k]
        return theta, aux, log10_k, float(x[self.scale_offset])


# ------------------------------------------------------ the JAX evaluator


class ReferenceEvaluator:
    """The transcription's rows and objective in JAX, over the flat vector.

    Built from the kinetics library's own rate builders (`compile_rhs`,
    `compile_rational_rhs`, `compile_dae_rhs`), so its verdicts are about the
    model the specification names. Per-element residual blocks are vmapped;
    the Jacobian is assembled sparse from per-element dense blocks -- no
    reverse pass over the whole flat vector.
    """

    def __init__(self, mech, plan: CollocationPlan, temperature_K: float, *,
                 initial_theta=None, observed_species: str = "CO2", run=None):
        import jax
        import jax.numpy as jnp

        from tcat_kinetics import thermo as _thermo

        self.mech = mech
        self.plan = plan
        self.run = run
        self.temperature_K = float(temperature_K)
        from tcat_kinetics.mechanism import require_no_quasi_steady

        require_no_quasi_steady(mech, "the collocation transcription")
        n_ads = len(mech.adsorbates)
        eq_positions = list(mech.equilibrated_steps)
        lumped = any(s["rate_sites"] < 0 for s in mech.steps)
        if eq_positions and lumped:
            raise ValueError(f"{mech.spec_id} carries both an equilibrated step and a lumped "
                             "step; the transcription refuses the combination")
        self.eq_positions = eq_positions
        self.lumped = lumped
        n_aux = len(eq_positions) + (1 if lumped else 0)
        self.layout = Layout(n_ads=n_ads, n_aux=n_aux, n_k=mech.n_constants,
                             nfe=plan.nfe, ncp=plan.ncp)
        self.initial_theta = np.zeros(n_ads) if initial_theta is None \
            else np.asarray(initial_theta, dtype=float)
        gas_index = {name: i for i, name in enumerate(mech.gas)}
        coeff = jnp.asarray(_int._production_coefficients(mech, observed_species))
        cmap = _thermo.closure_map(mech, temperature_K) if mech.derived_names else None

        def k_full(log10_k):
            if cmap is None:
                return 10.0 ** log10_k
            return cmap.extend_log10(log10_k)

        # The per-point pieces, straight from the kinetics library.
        if eq_positions:
            rhs_kin, rates_kin, s_eq, constraint = _int.compile_dae_rhs(mech)
            kinetic_positions = [i for i in range(len(mech.steps)) if i not in eq_positions]
            order = np.argsort(kinetic_positions + eq_positions)
            n_eq = len(eq_positions)

            def rates(theta, aux, y, k):
                return jnp.concatenate([rates_kin(theta, y, k), aux[:n_eq]])[order]

            def dtheta(theta, aux, y, k):
                return rhs_kin(theta, y, k) + s_eq @ aux[:n_eq]

            def alg_rows(theta, aux, y, k):
                return constraint(theta, y, k)
        elif lumped:
            _d, _r, dtheta_at = _int.compile_rational_rhs(mech)

            def rates(theta, aux, y, k):
                theta_v = jnp.exp(aux[0])
                return _rational_rates(mech, gas_index, theta, theta_v, y, k)

            def dtheta(theta, aux, y, k):
                return dtheta_at(theta, jnp.exp(aux[0]), y, k)

            def alg_rows(theta, aux, y, k):
                return jnp.asarray([jnp.exp(aux[0]) + jnp.sum(theta) - 1.0])
        else:
            dtheta_plain, rates_plain = _int.compile_rhs(mech)

            def rates(theta, aux, y, k):
                return rates_plain(theta, y, k)

            def dtheta(theta, aux, y, k):
                return dtheta_plain(theta, y, k)

            def alg_rows(theta, aux, y, k):
                return jnp.zeros(0)

        self._rates = rates
        self._k_full = k_full
        a_mat = jnp.asarray(plan.A)
        ncp = plan.ncp
        y_nodes = jnp.asarray(plan.y_nodes)
        h = jnp.asarray(plan.h)

        def element_rows(theta_e, aux_e, y_e, h_e, k):
            """theta_e (n_ads, ncp+1), aux_e (n_aux, ncp), y_e (ncp+1, n_gas)."""
            lhs = theta_e @ a_mat.T                                  # (n_ads, ncp)
            f = jax.vmap(lambda j: dtheta(theta_e[:, j + 1], aux_e[:, j], y_e[j + 1], k))(
                jnp.arange(ncp))                                     # (ncp, n_ads)
            colloc = (lhs - h_e * f.T).reshape(-1)                  # adsorbate-major
            alg = jax.vmap(lambda j: alg_rows(theta_e[:, j + 1], aux_e[:, j], y_e[j + 1], k))(
                jnp.arange(ncp))                                     # (ncp, n_alg)
            return jnp.concatenate([colloc, alg.T.reshape(-1)])

        self._element_rows = element_rows
        self._element_rows_vmapped = jax.jit(jax.vmap(element_rows, in_axes=(0, 0, 0, 0, None)))
        self._element_jac = jax.jit(jax.vmap(
            jax.jacfwd(element_rows, argnums=(0, 1, 4)), in_axes=(0, 0, 0, 0, None)))
        self._y_nodes = y_nodes
        self._h = h
        self._coeff = coeff

        def prod_at(theta, aux, y, k):
            return coeff @ rates(theta, aux, y, k)

        self._prod_at = prod_at
        self._prod_vmapped = jax.jit(jax.vmap(prod_at, in_axes=(0, 0, 0, None)))
        self._prod_jac = jax.jit(jax.vmap(jax.jacfwd(prod_at, argnums=(0, 1, 3)),
                                          in_axes=(0, 0, 0, None)))
        self.n_rows_element = n_ads * ncp + (len(eq_positions) + (1 if lumped else 0)) * ncp

    # ---- reading a point

    def unpack(self, x):
        return self.layout.unpack(x)

    def theta_at_stamps(self, x):
        theta, aux, _k, _s = self.unpack(x)
        plan = self.plan
        e = plan.elem_of_stamp
        th = np.einsum("ik,aik->ia", plan.w_state, theta[:, e, :])          # (n_meas, n_ads)
        au = np.einsum("ik,qik->iq", plan.w_alg, aux[:, e, :]) if aux.shape[0] \
            else np.zeros((len(e), 0))
        return th, au

    def prediction(self, x) -> np.ndarray:
        """`scale * production` at the stamps."""
        import jax.numpy as jnp

        theta, aux, log10_k, log10_scale = self.unpack(x)
        th, au = self.theta_at_stamps(x)
        k = jnp.asarray(self._k_full(jnp.asarray(log10_k)))
        prod = np.asarray(self._prod_vmapped(jnp.asarray(th), jnp.asarray(au),
                                             jnp.asarray(self.plan.y_stamps), k))
        return 10.0 ** log10_scale * prod

    def residual(self, x) -> np.ndarray:
        return self.prediction(x) - self.plan.observed

    def objective(self, x) -> float:
        r = self.residual(x) / self.plan.objective_scale
        return math.fsum(r * r)               # exactly rounded: never a BLAS reduction

    def rows(self, x) -> np.ndarray:
        """Every transcribed row at `x`: element blocks, continuity, initial."""
        import jax.numpy as jnp

        theta, aux, log10_k, _s = self.unpack(x)
        k = jnp.asarray(self._k_full(jnp.asarray(log10_k)))
        blocks = np.asarray(self._element_rows_vmapped(
            jnp.asarray(np.transpose(theta, (1, 0, 2))), jnp.asarray(np.transpose(aux, (1, 0, 2))),
            self._y_nodes, self._h, k))                              # (nfe, rows_per_element)
        continuity = (theta[:, 1:, 0] - theta[:, :-1, self.plan.ncp]).reshape(-1)
        initial = theta[:, 0, 0] - self.initial_theta
        return np.concatenate([blocks.reshape(-1), continuity, initial])

    def violation(self, x) -> float:
        return float(np.max(np.abs(self.rows(x))))

    def jacobian(self, x):
        """Sparse (n_rows, layout.size) Jacobian of `rows`, assembled per element."""
        import jax.numpy as jnp
        import scipy.sparse as sp

        lay = self.layout
        theta, aux, log10_k, _s = self.unpack(x)
        k = jnp.asarray(self._k_full(jnp.asarray(log10_k)))
        j_theta, j_aux, j_k = self._element_jac(
            jnp.asarray(np.transpose(theta, (1, 0, 2))), jnp.asarray(np.transpose(aux, (1, 0, 2))),
            self._y_nodes, self._h, k)
        j_theta = np.asarray(j_theta)    # (nfe, rows_e, n_ads, ncp+1)
        j_aux = np.asarray(j_aux)        # (nfe, rows_e, n_aux, ncp)
        j_k = np.asarray(j_k)            # (nfe, rows_e, n_slots)
        # d(rows)/d(log10_k): through the slots, chain rule over the closure.
        d_kfull = np.asarray(jnp.asarray(self._slot_weights(log10_k)))   # (n_slots, n_k)
        j_log10k = (j_k * np.asarray(k)[None, None, :] * LN10) @ d_kfull  # (nfe, rows_e, n_k)

        nfe, rows_e = j_theta.shape[0], j_theta.shape[1]
        n_state, ncp1 = lay.state_size, lay.ncp + 1
        rows_list, cols_list, vals_list = [], [], []
        row_base = (np.arange(nfe) * rows_e)[:, None, None, None]
        # theta entries
        r_idx = np.broadcast_to(row_base + np.arange(rows_e)[None, :, None, None], j_theta.shape)
        c_idx = (np.arange(lay.n_ads)[None, None, :, None] * n_state
                 + np.arange(nfe)[:, None, None, None] * ncp1
                 + np.arange(ncp1)[None, None, None, :])
        c_idx = np.broadcast_to(c_idx, j_theta.shape)
        rows_list.append(r_idx.reshape(-1)); cols_list.append(c_idx.reshape(-1))
        vals_list.append(j_theta.reshape(-1))
        if lay.n_aux:
            r_idx = np.broadcast_to(row_base + np.arange(rows_e)[None, :, None, None], j_aux.shape)
            c_idx = (lay.aux_offset(0) + np.arange(lay.n_aux)[None, None, :, None] * lay.aux_size
                     + np.arange(nfe)[:, None, None, None] * lay.ncp
                     + np.arange(lay.ncp)[None, None, None, :])
            c_idx = np.broadcast_to(c_idx, j_aux.shape)
            rows_list.append(r_idx.reshape(-1)); cols_list.append(c_idx.reshape(-1))
            vals_list.append(j_aux.reshape(-1))
        r_idx = np.broadcast_to((np.arange(nfe) * rows_e)[:, None, None]
                                + np.arange(rows_e)[None, :, None], j_log10k.shape)
        c_idx = np.broadcast_to(lay.k_offset + np.arange(lay.n_k)[None, None, :], j_log10k.shape)
        rows_list.append(r_idx.reshape(-1)); cols_list.append(c_idx.reshape(-1))
        vals_list.append(j_log10k.reshape(-1))
        n_elem_rows = nfe * rows_e
        # continuity: theta[a, e+1, 0] - theta[a, e, ncp]
        cont_rows = []
        cont_cols = []
        cont_vals = []
        row = n_elem_rows
        for a in range(lay.n_ads):
            for e in range(nfe - 1):
                cont_rows += [row, row]
                cont_cols += [lay.theta_offset(a) + (e + 1) * ncp1, lay.theta_offset(a) + e * ncp1 + lay.ncp]
                cont_vals += [1.0, -1.0]
                row += 1
        for a in range(lay.n_ads):
            cont_rows.append(row); cont_cols.append(lay.theta_offset(a)); cont_vals.append(1.0)
            row += 1
        rows_all = np.concatenate(rows_list + [np.asarray(cont_rows, dtype=int)])
        cols_all = np.concatenate(cols_list + [np.asarray(cont_cols, dtype=int)])
        vals_all = np.concatenate(vals_list + [np.asarray(cont_vals, dtype=float)])
        return sp.csr_matrix((vals_all, (rows_all, cols_all)), shape=(row, lay.size))

    def _slot_weights(self, log10_k):
        """d(log10 k_slots)/d(log10 k_free): identity over the free rows, the
        closure map's weights over the derived ones."""
        from tcat_kinetics import thermo as _thermo

        n_k = self.layout.n_k
        w = np.eye(self.mech.n_slots, n_k)
        if self.mech.derived_names:
            cmap = _thermo.closure_map(self.mech, self.temperature_K)
            w[n_k:, :] = np.asarray(cmap.weights)
        return w

    def response_jacobian(self, x, free_k_idx, scale_free: bool):
        """(residuals, J over [log10_k[free]..., log10_scale?]) by the implicit
        function theorem on the square system `rows(x) = 0`."""
        import jax.numpy as jnp
        import scipy.sparse.linalg as spla

        lay = self.layout
        theta, aux, log10_k, log10_scale = self.unpack(x)
        g = self.jacobian(x)
        free_k_idx = np.asarray(sorted(free_k_idx), dtype=int)
        traj_idx = np.arange(lay.k_offset)
        k_cols = lay.k_offset + free_k_idx
        if g.shape[0] != len(traj_idx):
            raise RuntimeError(
                f"the transcription is not square: {g.shape[0]} rows for "
                f"{len(traj_idx)} trajectory variables")
        sens = -spla.splu(g[:, traj_idx].tocsc()).solve(np.asarray(g[:, k_cols].todense()))

        th, au = self.theta_at_stamps(x)
        k = jnp.asarray(self._k_full(jnp.asarray(log10_k)))
        scale = 10.0 ** log10_scale
        d_theta, d_aux, d_k = self._prod_jac(jnp.asarray(th), jnp.asarray(au),
                                             jnp.asarray(self.plan.y_stamps), k)
        d_theta, d_aux, d_k = np.asarray(d_theta), np.asarray(d_aux), np.asarray(d_k)
        prod = np.asarray(self._prod_vmapped(jnp.asarray(th), jnp.asarray(au),
                                             jnp.asarray(self.plan.y_stamps), k))
        n_meas = len(self.plan.stamps)
        # dr/dx over the trajectory block, sparse by construction: each stamp
        # reads ncp+1 node values per adsorbate (ncp per algebraic).
        import scipy.sparse as sp

        e = self.plan.elem_of_stamp
        rows_i, cols_i, vals_i = [], [], []
        ncp1 = lay.ncp + 1
        for a in range(lay.n_ads):
            for kk in range(ncp1):
                rows_i.append(np.arange(n_meas))
                cols_i.append(lay.theta_offset(a) + e * ncp1 + kk)
                vals_i.append(scale * self.plan.w_state[:, kk] * d_theta[:, a])
        for q in range(lay.n_aux):
            for kk in range(lay.ncp):
                rows_i.append(np.arange(n_meas))
                cols_i.append(lay.aux_offset(q) + e * lay.ncp + kk)
                vals_i.append(scale * self.plan.w_alg[:, kk] * d_aux[:, q])
        dr_dx = sp.csr_matrix((np.concatenate(vals_i), (np.concatenate(rows_i), np.concatenate(cols_i))),
                              shape=(n_meas, lay.size))
        implicit = np.asarray(dr_dx[:, traj_idx] @ sens)
        dprod_dlog10 = (d_k * np.asarray(k)[None, :] * LN10) @ self._slot_weights(log10_k)
        jac = implicit + scale * dprod_dlog10[:, free_k_idx]
        if scale_free:
            jac = np.column_stack([jac, LN10 * scale * prod])
        residuals = scale * prod - self.plan.observed
        return residuals, jac


def _rational_rates(mech, gas_index, theta, theta_v, y, k):
    """Per-step rates with the vacancy SUPPLIED (`compile_rational_rhs.rates_at`,
    which that function builds but does not return)."""
    import jax.numpy as jnp

    out = []
    for step in mech.steps:
        fwd = k[step["forward_index"]]
        for idx, stoich in step["reactants"].items():
            fwd = fwd * theta[idx] ** stoich
        fwd = fwd * theta_v ** step["rate_sites"]
        if step["gas_reactant"] is not None:
            fwd = fwd * y[gas_index[step["gas_reactant"]]]
        if step["reverse_index"] is None:
            out.append(fwd)
            continue
        rev = k[step["reverse_index"]]
        for idx, stoich in step["products"].items():
            rev = rev * theta[idx] ** stoich
        rev = rev * theta_v ** step["sites_right"]
        if step["gas_product"] is not None:
            rev = rev * y[gas_index[step["gas_product"]]]
        out.append(fwd - rev)
    return jnp.stack(out)
