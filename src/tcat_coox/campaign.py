"""Multi-temperature fitting with thermodynamics as the parameterisation.

The per-temperature scheme fits each run's rate constants independently, and
two measured failures follow from that (2026-08-25, this campaign): the fitted
constants hop between ridge basins across temperature, so an Arrhenius
regression through them is unusable -- and the equilibrium constants they imply
translate into adsorption thermochemistry with POSITIVE entropies, which is
impossible. Neither is a property of the data; both are properties of giving
the optimiser 41 loosely coupled parameters where the physics has ~19.

This module fits the whole campaign JOINTLY under the physical structure:

  - forward constants follow Arrhenius:  log10 k_f(T) = log10A - Ea/(RT ln10)
  - every reverse constant follows detailed balance from fitted adsorption
    thermochemistry:  dG_ads,a(T) = dH_a - T dS_a  per adsorbate, relative to
    a declared GAS PARENT (CO* from CO, O* from 1/2 O2, ...), with dS bounded
    NON-POSITIVE because adsorption always loses entropy.

With per-adsorbate parents the gas tables cancel out of every pure adsorption
step and enter only where a step interconverts species with different parents
-- for CO oxidation, exactly once, as the overall reaction dG(T). So the fitted
quantities are directly the adsorption enthalpies and entropies, anchored to
gas thermochemistry, and temperature dependence is a fitted property with an
interval rather than a regression through basin-hopping point estimates.

Design lives here too, because under this parameterisation TEMPERATURE is a
design variable: dH and dS are resolved by the slope of dG against T, so where
in T the next run goes matters more than its waveform -- a question the
per-temperature scheme could not even pose, since it had no model of a rate
constant at an unvisited temperature.

STATUS: prototype, in-process. Fits here do not mint store artifacts; promoting
this parameterisation into a `tcat-fit` model-spec variant (free_parameters in
(log10A, Ea, dH, dS) with physical bounds) is a specification change on the
September meeting agenda, deliberately cheap because mechanisms are data.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from . import derivcheck as _derivcheck
from . import integrate as _int
from . import thermo, waveform
from .fit import LOG10_SCALE_BOUNDS

LN10 = float(np.log(10.0))
LOG10_PR = float(np.log10(thermo.AMBIENT_PRESSURE_PA / thermo.STANDARD_PRESSURE_PA))

#: Default physical bounds. Entropy of adsorption is NON-POSITIVE by physics,
#: not by preference: a molecule leaving the gas phase loses translational
#: entropy, always. A fit that runs into dS = 0 is reporting a problem.
DEFAULT_BOUNDS = {
    "log10A": (-2.0, 12.0),
    "Ea_kJ": (0.0, 250.0),
    "dH_kJ": (-300.0, 50.0),
    "dS_J": (-250.0, 0.0),
}


def _validate_parents(mech, gas_parents):
    """Every adsorbate needs a parent whose elements balance its composition.

    The parent choice is chemistry, not bookkeeping -- it defines what dH_ads
    MEANS -- so a wrong one must fail loudly, by element, not shift a fitted
    number by a formation enthalpy silently.
    """
    gas_comp = {g["name"]: g.get("composition") for g in
                mech.document["mechanism"]["gas"]}
    known_gas = set(gas_comp)
    # Specifications may omit gas compositions (the schema allows it); a gas
    # NAME is still known from its formula, so fall back to parsing simple
    # formulas rather than skipping the element check entirely -- skipping it
    # once turned this function into a no-op that passed a CO2 parent for O*.
    _FORMULA = {"CO": {"C": 1, "O": 1}, "O2": {"O": 2}, "CO2": {"C": 1, "O": 2},
                "H2": {"H": 2}, "H2O": {"H": 2, "O": 1}, "N2": {"N": 2}}
    for ads in mech.document["mechanism"]["adsorbates"]:
        name = ads["name"]
        if name not in gas_parents:
            raise ValueError(f"no gas parent declared for adsorbate {name!r}")
        need = dict(ads.get("composition") or {})
        checkable = bool(need)
        for gas, stoich in gas_parents[name].items():
            if gas not in known_gas:
                raise ValueError(
                    f"gas parent {gas!r} of {name!r} is not a gas species of "
                    f"this mechanism ({sorted(known_gas)})"
                )
            comp = gas_comp.get(gas) or _FORMULA.get(gas)
            if comp is None:
                checkable = False
                continue
            for element, count in comp.items():
                need[element] = need.get(element, 0) - stoich * count
        if not checkable:
            continue
        wrong = {e: c for e, c in need.items() if abs(c) > 1e-9}
        if wrong:
            raise ValueError(
                f"gas parent of {name!r} does not balance its composition; "
                f"leftover elements {wrong}. dH_ads relative to that parent "
                "would be meaningless."
            )


@dataclass(frozen=True)
class JointThermoModel:
    """One mechanism, one campaign, one physically structured parameter vector.

    theta = [log10A per step | Ea (kJ/mol) per step | dH_ads (kJ/mol) per
    adsorbate | dS_ads (J/mol/K) per adsorbate | log10_scale].
    """

    mech: object
    runs: tuple
    gas_parents: dict
    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    ads_stoich: np.ndarray          # (n_steps, n_ads) net adsorbate stoichiometry
    gas_terms: np.ndarray           # (n_runs, n_steps) parent-frame gas dG at T_r
    delta_nu: np.ndarray            # (n_steps,) gas mole change per step
    fwd_slot: np.ndarray
    rev_slot: np.ndarray

    @property
    def n_steps(self):
        return len(self.mech.steps)

    @property
    def n_ads(self):
        return len(self.mech.adsorbates)

    @property
    def n_params(self):
        return 2 * self.n_steps + 2 * self.n_ads + 1

    def slices(self):
        s, a = self.n_steps, self.n_ads
        return (slice(0, s), slice(s, 2 * s),
                slice(2 * s, 2 * s + a), slice(2 * s + a, 2 * s + 2 * a),
                2 * s + 2 * a)

    def log10_constants(self, theta, temperature_K, gas_term):
        """The full slot vector at one temperature. JAX-traceable in theta."""
        import jax.numpy as jnp

        ia, ie, ih, is_, _ = self.slices()
        rt_ln10 = self.mech.gas_constant * temperature_K * LN10
        log10_kf = theta[ia] - theta[ie] * 1000.0 / rt_ln10
        dg_step = (jnp.asarray(self.ads_stoich)
                   @ (theta[ih] * 1000.0 - temperature_K * theta[is_])
                   + jnp.asarray(gas_term))
        log10_K = -dg_step / rt_ln10 - jnp.asarray(self.delta_nu) * LOG10_PR
        out = jnp.zeros(self.mech.n_slots)
        out = out.at[jnp.asarray(self.fwd_slot)].set(log10_kf)
        out = out.at[jnp.asarray(self.rev_slot)].set(log10_kf - log10_K)
        return out


def spec_thermodynamics(mech) -> dict | None:
    """The specification's thermodynamics block, or None for per-temperature.

    The parameterisation is a property of the HYPOTHESIS, so it rides in the
    model-spec: a spec carrying `parameterisation: arrhenius-detailed-balance`
    asks for the joint fit; a spec without the block keeps today's
    per-temperature meaning. Refuses a mismatched gas-data source rather than
    computing from different tables under the spec's id.
    """
    block = mech.document.get("thermodynamics")
    if not block:
        return None
    if block.get("gas_data_source") != thermo.SOURCE_TAG:
        raise ValueError(
            f"{mech.spec_id} names gas_data_source "
            f"{block.get('gas_data_source')!r} but this implementation computes "
            f"from {thermo.SOURCE_TAG!r}; refusing to put a different "
            "computation under the specification's id."
        )
    return block


def build_from_spec(mech, runs) -> JointThermoModel:
    """A JointThermoModel whose parents, pressure and BOUNDS come from the spec.

    Declared free_parameters override the defaults by name (log10A_k1, Ea_k1,
    dH_CO*, dS_CO*, ...), because bounds are part of what a hypothesis asserts
    -- two implementations of one specification must search the same box or
    their fits are not comparable. Names the spec does not declare keep the
    physical defaults.
    """
    block = spec_thermodynamics(mech)
    if block is None:
        raise ValueError(f"{mech.spec_id} has no thermodynamics block; it asks "
                         "for the per-temperature treatment")
    pressure = float(block.get("pressure_Pa", thermo.AMBIENT_PRESSURE_PA))
    if abs(pressure - thermo.AMBIENT_PRESSURE_PA) > 1e-3 * thermo.AMBIENT_PRESSURE_PA:
        # Threading a non-ambient pressure through is a small change; doing it
        # silently wrong is not. Refuse until it is implemented.
        raise ValueError(
            f"{mech.spec_id} declares pressure_Pa={pressure}; this "
            f"implementation supports ambient ({thermo.AMBIENT_PRESSURE_PA}) only"
        )
    model = build(mech, runs, block["gas_parents"])
    declared = {p["name"]: p.get("bounds")
                for p in mech.document.get("free_parameters", [])}
    lower, upper = model.lower.copy(), model.upper.copy()
    for j, name in enumerate(model.names):
        bounds = declared.get(name)
        if bounds:
            lower[j], upper[j] = float(bounds[0]), float(bounds[1])
    return JointThermoModel(
        mech=model.mech, runs=model.runs, gas_parents=model.gas_parents,
        names=model.names, lower=lower, upper=upper,
        ads_stoich=model.ads_stoich, gas_terms=model.gas_terms,
        delta_nu=model.delta_nu, fwd_slot=model.fwd_slot,
        rev_slot=model.rev_slot,
    )


def build(mech, runs, gas_parents) -> JointThermoModel:
    """Assemble the joint model for one mechanism over one campaign.

    Requires every step reversible with a fitted or derived slot -- detailed
    balance needs somewhere to put each reverse constant, which is why this is
    built on the fully-reversible specification rather than the irreversible
    one.
    """
    _validate_parents(mech, gas_parents)
    for step in mech.steps:
        if step["reverse_index"] is None:
            raise ValueError(
                f"step {step['name']!r} is irreversible; detailed balance has "
                "no slot for its reverse constant. Use the fully-reversible "
                "specification -- reversibility here is a constraint, not a "
                "freedom, so it costs no parameters."
            )

    n_ads = len(mech.adsorbates)
    parent_matrix = np.zeros((n_ads, len(mech.gas)))
    gas_index = {g: i for i, g in enumerate(mech.gas)}
    for a, ads in enumerate(mech.adsorbates):
        for gas, stoich in gas_parents[ads].items():
            parent_matrix[a, gas_index[gas]] = stoich

    ads_rows, delta_nu, effective_gas = [], [], []
    for step in mech.steps:
        row = thermo._adsorbate_row(step, n_ads)
        gas_stoich, dnu = thermo._step_gas_terms(step)
        nu_gas = np.zeros(len(mech.gas))
        for gas, nu in gas_stoich.items():
            nu_gas[gas_index[gas]] = nu
        ads_rows.append(row)
        delta_nu.append(dnu)
        # Parent frame: each adsorbate carries its parent's G(T), so the gas
        # term of a step is its own gas stoichiometry PLUS what its adsorbates
        # bring in. For pure adsorption steps this cancels to zero; for CO
        # oxidation it survives exactly once, as the overall reaction dG(T).
        effective_gas.append(nu_gas + row @ parent_matrix)

    effective_gas = np.vstack(effective_gas)
    gas_terms = np.zeros((len(runs), len(mech.steps)))
    for r, run in enumerate(runs):
        g = np.array([thermo.gas_gibbs(name, run.temperature_K)
                      for name in mech.gas])
        gas_terms[r] = effective_gas @ g

    names = ([f"log10A_{mech.constant_names[s['forward_index']]}" for s in mech.steps]
             + [f"Ea_{mech.constant_names[s['forward_index']]}" for s in mech.steps]
             + [f"dH_{a}" for a in mech.adsorbates]
             + [f"dS_{a}" for a in mech.adsorbates]
             + ["log10_scale"])
    n_steps = len(mech.steps)
    lower = np.concatenate([
        np.full(n_steps, DEFAULT_BOUNDS["log10A"][0]),
        np.full(n_steps, DEFAULT_BOUNDS["Ea_kJ"][0]),
        np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][0]),
        np.full(n_ads, DEFAULT_BOUNDS["dS_J"][0]),
        [LOG10_SCALE_BOUNDS[0]]])
    upper = np.concatenate([
        np.full(n_steps, DEFAULT_BOUNDS["log10A"][1]),
        np.full(n_steps, DEFAULT_BOUNDS["Ea_kJ"][1]),
        np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][1]),
        np.full(n_ads, DEFAULT_BOUNDS["dS_J"][1]),
        [LOG10_SCALE_BOUNDS[1]]])

    return JointThermoModel(
        mech=mech, runs=tuple(runs), gas_parents=dict(gas_parents),
        names=tuple(names), lower=lower, upper=upper,
        ads_stoich=np.vstack(ads_rows), gas_terms=gas_terms,
        delta_nu=np.asarray(delta_nu),
        fwd_slot=np.asarray([s["forward_index"] for s in mech.steps]),
        rev_slot=np.asarray([s["reverse_index"] for s in mech.steps]),
    )


def warm_start(model, fitted_log10k: dict, temperature_K: float, *,
               ea_kJ: float = 60.0, assumed_dS=None, fallback_dG_J=-10e3,
               log10_scale: float = -3.5) -> np.ndarray:
    """A start anchored in ONE per-temperature fit's basin.

    An Arrhenius regression THROUGH the per-temperature constants is the wrong
    start and fails in a measured way: those constants hop between ridge basins
    across temperature, the implied Ea clip at the bounds, and least_squares
    terminates at nfev=1 on a corner where the scaled gradient vanishes.
    Instead: match each forward constant's fitted value at `temperature_K`
    under a moderate Ea, and solve the fitted equilibrium constants into
    parent-frame adsorbate dG's, split into (dH, dS) by an assumed physical
    entropy. Adsorbates no fitted constant determines get `fallback_dG_J`.

    When MORE equilibrium constants are supplied than adsorbates (a fully
    reversible anchor), the ladder is overdetermined and the least-squares
    solve projects thermodynamically INCONSISTENT constants onto the
    consistent manifold -- the right thing for a start, and worth knowing:
    the start then reproduces none of the K's exactly, by design.
    """
    mech = model.mech
    rt_ln10 = mech.gas_constant * temperature_K * LN10
    ia, ie, ih, is_, iscale = model.slices()

    theta = np.zeros(model.n_params)
    theta[iscale] = log10_scale
    theta[ie] = ea_kJ
    log10A = theta[ia]
    for s, step in enumerate(mech.steps):
        fwd = mech.constant_names[step["forward_index"]]
        log10A[s] = fitted_log10k[fwd] + ea_kJ * 1000.0 / rt_ln10

    # Parent-frame adsorbate dG's from whichever equilibrium constants the
    # per-temperature fit actually determined, by least squares over the
    # adsorbate ladder.
    rows, rhs = [], []
    g_gas = {name: thermo.gas_gibbs(name, temperature_K) for name in mech.gas}
    run_index = int(np.argmin([abs(r.temperature_K - temperature_K)
                               for r in model.runs]))
    for s, step in enumerate(mech.steps):
        fwd = mech.constant_names[step["forward_index"]]
        rev_idx = step["reverse_index"]
        rev = (mech.constant_names[rev_idx]
               if rev_idx is not None and rev_idx < mech.n_constants else None)
        if fwd not in fitted_log10k or rev not in fitted_log10k:
            continue
        log10_K = fitted_log10k[fwd] - fitted_log10k[rev]
        rows.append(model.ads_stoich[s])
        rhs.append(-rt_ln10 * (log10_K + model.delta_nu[s] * LOG10_PR)
                   - model.gas_terms[run_index][s])
    dg = np.full(model.n_ads, fallback_dG_J)
    if rows:
        a = np.vstack(rows)
        solution, *_ = np.linalg.lstsq(a, np.asarray(rhs), rcond=None)
        projector = np.linalg.pinv(a) @ a
        for j in range(model.n_ads):
            unit = np.zeros(model.n_ads)
            unit[j] = 1.0
            # Only adopt the least-squares value where the fitted equilibrium
            # constants actually determine this adsorbate; a minimum-norm
            # number for an undetermined one would be an invented start.
            if np.linalg.norm(unit - projector @ unit) < 1e-9:
                dg[j] = solution[j]

    assumed = assumed_dS or {}
    dh_block, ds_block = theta[ih], theta[is_]
    for j, ads in enumerate(mech.adsorbates):
        ds = float(assumed.get(ads, -100.0))
        ds_block[j] = ds
        dh_block[j] = (dg[j] + temperature_K * ds) / 1000.0

    # Interior by a SMALL margin -- enough to be off a corner where the scaled
    # gradient vanishes, small enough not to move the anchor. An earlier margin
    # of five units silently shifted the fastest forward constants by decades.
    margin = np.minimum(0.5, 0.02 * (model.upper - model.lower))
    return np.clip(theta, model.lower + margin, model.upper - margin)


def default_start(model, *, log10_scale: float = -3.5) -> np.ndarray:
    """A deterministic neutral start when no per-temperature anchor exists.

    Moderate Ea, literature-shaped adsorption entropies, enthalpies at the
    physically plausible middle -- interior to every bound by a small margin.
    Deliberately boring: the multistart jitter explores around it.
    """
    ia, ie, ih, is_, iscale = model.slices()
    theta = np.zeros(model.n_params)
    theta[ia] = 6.0
    theta[ie] = 60.0
    theta[ih] = -100.0
    theta[is_] = -120.0
    theta[iscale] = log10_scale
    margin = np.minimum(0.5, 0.02 * (model.upper - model.lower))
    return np.clip(theta, model.lower + margin, model.upper - margin)


def measure_tau(model, result) -> tuple[float, list[float]]:
    """Integrated autocorrelation time of the fit's own residuals.

    Least squares counts every sample as independent evidence; the residual
    visibly is not. Honest intervals are sqrt(tau) wider, and tau is MEASURED
    per campaign rather than asserted, because it is a property of the data.
    Runs whose re-integration is non-finite are excluded rather than allowed
    to poison the median with a NaN.
    """
    _integrate, production = _int.compile_integrator(model.mech)
    clean = _int.clean_surface(model.mech)
    _, _, _, _, iscale = model.slices()
    taus = []
    for i, run in enumerate(model.runs):
        k = 10.0 ** np.asarray(model.log10_constants(
            result.theta, run.temperature_K, model.gas_terms[i]))
        pred = 10.0 ** result.theta[iscale] * np.asarray(
            production(k, run.y, run.dt, clean, "CO2"))
        if not np.isfinite(pred).all():
            continue
        residual = pred - np.asarray(run.observed)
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


@dataclass
class JointFitResult:
    theta: np.ndarray
    covariance: np.ndarray
    names: tuple
    per_run_r2: list
    rss: float
    n_points: int
    converged: bool
    message: str
    n_starts_tried: int = 0
    start_costs: list = field(default_factory=list)
    #: False when the Jacobian at the optimum had non-finite columns that were
    #: zeroed (their curvature is unknown, not zero). A caller choosing among
    #: attempts should prefer one where this is True over a marginally lower
    #: RSS -- a zeroed TARGET direction cannot be designed for.
    jacobian_was_finite: bool = True
    #: The mint-time derivative audit (derivcheck.audit_jacobian) on the
    #: Jacobian the covariance was built from.
    jacobian_source: str = "unaudited"
    derivative_audit: dict = None

    def stderr(self, tau: float = 1.0) -> np.ndarray:
        """Marginal errors, inflated by the residual autocorrelation time.

        Least squares counts every 50 ms sample as independent evidence;
        measured on this campaign the residual decorrelates over ~20 samples,
        so honest errors are sqrt(tau) wider. Callers pass the tau they
        measured, because it is a property of the data, not of this module.
        """
        return np.sqrt(np.clip(np.diag(self.covariance), 0, np.inf) * tau)


def fit_joint(model, x0, *, n_multistart=2, max_nfev=600,
              seed_label="joint-thermo") -> JointFitResult:
    """Fit the campaign jointly. Multistart around x0, crc32-seeded."""
    import jax
    import jax.numpy as jnp
    from scipy import optimize

    _integrate, production = _int.compile_integrator(model.mech)
    clean = _int.clean_surface(model.mech)
    ys = [jnp.asarray(r.y) for r in model.runs]
    obs = [jnp.asarray(r.observed) for r in model.runs]
    _, _, _, _, iscale = model.slices()

    def residual(theta):
        parts = []
        scale = 10.0 ** theta[iscale]
        for i, run in enumerate(model.runs):
            k = 10.0 ** model.log10_constants(theta, run.temperature_K,
                                              model.gas_terms[i])
            parts.append(scale * production(k, ys[i], run.dt, clean, "CO2")
                         - obs[i])
        return jnp.concatenate(parts)

    residual_np = lambda v: np.asarray(residual(jnp.asarray(v)))
    jac = jax.jit(jax.jacfwd(residual))
    jac_np = lambda v: np.asarray(jac(jnp.asarray(v)))

    rng = np.random.default_rng(zlib.crc32(seed_label.encode()))
    scale_jitter = 0.05 * (model.upper - model.lower)
    starts = [np.asarray(x0, dtype=float)]
    while len(starts) < n_multistart:
        starts.append(np.clip(starts[0] + rng.normal(0, 1, model.n_params)
                              * scale_jitter, model.lower, model.upper))

    best, costs = None, []
    for start in starts:
        try:
            sol = optimize.least_squares(residual_np, start, jac=jac_np,
                                         bounds=(model.lower, model.upper),
                                         x_scale="jac", max_nfev=max_nfev)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            costs.append(float("nan"))
            continue
        costs.append(float(sol.cost))
        if np.isfinite(sol.cost) and (best is None or sol.cost < best.cost):
            best = sol
    if best is None:
        raise RuntimeError(f"all {len(starts)} joint-fit starts failed")

    # Restart at the winner (trust-region re-expansion; the same measured
    # 5-18% under-convergence as the axial fitters), then the audited
    # covariance through the shared guard -- see derivcheck.py.
    polish = optimize.least_squares(residual_np, np.asarray(best.x),
                                    jac=jac_np,
                                    bounds=(model.lower, model.upper),
                                    x_scale="jac",
                                    max_nfev=max(max_nfev // 2, 50))
    if np.isfinite(polish.cost) and polish.cost <= best.cost:
        best = polish

    resid = best.fun
    n = len(resid)
    s2 = float(resid @ resid) / max(n - model.n_params, 1)
    jac = np.asarray(best.jac)
    jac_finite = bool(np.isfinite(jac).all())
    audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x), jac)
    active = [i for i in range(len(best.x))
              if min(abs(best.x[i] - model.lower[free][i]),
                     abs(model.upper[free][i] - best.x[i])) < 1e-3]
    cov, _stderr, artifact = _derivcheck.guarded_covariance(
        audit.jacobian, s2, at_bounds=active,
        unusable_extra=audit.unverifiable_columns
        if audit.verdict != "unverifiable" else range(jac.shape[1]))
    if artifact.any():
        cov[artifact, :] = 0.0
        cov[:, artifact] = 0.0
        for index in np.where(artifact)[0]:
            cov[index, index] = np.inf

    per_run_r2, pos = [], 0
    for run in model.runs:
        m = len(run.observed)
        r, o = resid[pos:pos + m], np.asarray(run.observed)
        pos += m
        per_run_r2.append(1.0 - float(r @ r) / float(((o - o.mean()) ** 2).sum()))

    return JointFitResult(
        theta=best.x, covariance=cov, names=model.names,
        per_run_r2=per_run_r2, rss=float(resid @ resid), n_points=n,
        converged=bool(best.success), message=str(best.message),
        n_starts_tried=len(starts), start_costs=costs,
        jacobian_was_finite=jac_finite,
        jacobian_source=audit.jacobian_source,
        derivative_audit=audit.as_dict(),
    )


# ------------------------------------------------------------------- design


def prbs_candidate(*, temperature_C, register_length, bit_period_s,
                   high_mol_frac, low_mol_frac=0.002, feed_o2=0.19, seed=1):
    n_bits = 2 ** register_length - 1
    return {
        "temperature_C": float(temperature_C),
        "parameters": {
            "waveform": {"form": "lfsr", "register_length": register_length,
                         "taps": waveform.default_taps(register_length),
                         "seed": seed, "n_bits": n_bits,
                         "bit_period_s": float(bit_period_s)},
            "low_mol_frac": float(low_mol_frac),
            "high_mol_frac": float(high_mol_frac),
            "species": "CO",
        },
        "base_conditions": {"temperature_K": float(temperature_C) + 273.15,
                            "feed_mol_frac": {"O2": feed_o2}},
    }


def score_candidates(model, result, candidates, *, targets, tau, dt=0.1):
    """Bayesian-augmented Ds scoring of candidates INCLUDING their temperature.

    `targets` are indices into model.names -- the physically meaningful block
    the design should shrink. Both the prior and the candidate information are
    deflated by tau, so predicted posterior intervals sit on the same honest
    scale as the fit's reported errors. Local design at the current estimate:
    valid nearby, which is the standing argument for running the loop
    sequentially rather than designing once.
    """
    import jax
    import jax.numpy as jnp

    _integrate, production = _int.compile_integrator(model.mech)
    clean = _int.clean_surface(model.mech)
    _, _, _, _, iscale = model.slices()

    sigma2_eff = (result.rss / max(result.n_points - model.n_params, 1)) * tau
    f_prior = np.linalg.pinv(result.covariance * tau)
    v_prior = np.linalg.pinv(f_prior)

    targets = _designable_targets(v_prior, targets, model.names)
    ds_prior = _logdet(v_prior[np.ix_(targets, targets)])

    theta_star = jnp.asarray(result.theta)
    scored = []
    for cand in candidates:
        t_K = cand["base_conditions"]["temperature_K"]
        gas = np.array([thermo.gas_gibbs(name, t_K) for name in model.mech.gas])
        # Recompute the parent-frame gas term at the CANDIDATE's temperature.
        gas_term = _effective_gas(model) @ gas
        y = jnp.asarray(waveform.synthesize(model.mech, cand["parameters"],
                                            cand["base_conditions"], dt))

        def predict(theta):
            k = 10.0 ** model.log10_constants(theta, t_K, gas_term)
            return 10.0 ** theta[iscale] * production(k, y, dt, clean, "CO2")

        pred = np.asarray(predict(theta_star))
        jac = np.asarray(jax.jacfwd(predict)(theta_star))
        if not (np.isfinite(pred).all() and np.isfinite(jac).all()):
            # A candidate the model cannot integrate at (an extrapolated
            # temperature blowing up a stiff mode) carries no usable
            # information -- score it as such rather than letting one NaN
            # poison the greedy accumulation for every candidate after it.
            scored.append({"candidate": cand, "ds_gain_per_target": 0.0,
                           "posterior_sd": np.sqrt(np.clip(np.diag(v_prior), 0, np.inf)),
                           "information": np.zeros_like(f_prior),
                           "dir_ratio": float("nan"),
                           "note": "model not integrable at this candidate"})
            continue
        f_cand = jac.T @ jac / sigma2_eff
        v_post = np.linalg.pinv(f_prior + f_cand)
        scored.append({
            "candidate": cand,
            "ds_gain_per_target": float(np.exp(
                (ds_prior - _logdet(v_post[np.ix_(targets, targets)]))
                / len(targets))),
            "posterior_sd": np.sqrt(np.clip(np.diag(v_post), 0, np.inf)),
            "information": f_cand,
            "dir_ratio": float(np.max(np.abs(pred - pred[-1]))
                               / np.sqrt(sigma2_eff)),
        })
    scored.sort(key=lambda s: -s["ds_gain_per_target"])
    return scored, np.sqrt(np.clip(np.diag(v_prior), 0, np.inf)), ds_prior


def predicted_divergence(competitors, candidates, *, dt=0.1,
                         species=("CO2", "CO")):
    """Predicted separation between two fitted posteriors, per candidate.

    `competitors` is two (model, result, sigma2_eff, tau) tuples. For each
    candidate, each competitor predicts each listed gas channel as
    outlet = feed + scale * net production -- exactly how the CO2 channel is
    fitted, extended to the dosed species. The score per channel is
    sum((y_A - y_B)^2) / (sigma2 * tau), an expected total z^2 at the
    effective sample count: how loudly the run's OUTCOME would contradict one
    of the two hypotheses. Parameter-precision criteria cannot ask this --
    they see one posterior at a time -- and no CO2-only criterion can see a
    zero-O2 candidate at all, because with no oxygen both hypotheses predict
    an identically zero CO2 trace. The discriminating signal of a CO-only
    dose lives in the CO outlet.

    Predicting the outlet of the DOSED species is legitimate for a designed
    run in a way it is not for the archive: a designed run logs its valve
    schedule, so the feed is known and the outlet is a real observable,
    where B29's unlogged schedule forced the measured CO to serve as forcing.
    """
    if len(competitors) != 2:
        raise ValueError(f"discrimination compares exactly 2 posteriors, "
                         f"got {len(competitors)}")
    import jax.numpy as jnp

    sigma2 = max(c[2] for c in competitors)
    tau = max(c[3] for c in competitors)
    compiled = []
    for model, result, _s2, _tau in competitors:
        _integrate, production = _int.compile_integrator(model.mech)
        compiled.append((model, result, production,
                         _int.clean_surface(model.mech)))

    scored = []
    for cand in candidates:
        t_K = cand["base_conditions"]["temperature_K"]
        predictions = {sp: [] for sp in species}
        feasible = True
        for model, result, production, clean in compiled:
            gas = np.array([thermo.gas_gibbs(name, t_K)
                            for name in model.mech.gas])
            gas_term = _effective_gas(model) @ gas
            y = jnp.asarray(waveform.synthesize(
                model.mech, cand["parameters"], cand["base_conditions"], dt))
            theta = jnp.asarray(result.theta)
            _, _, _, _, iscale = model.slices()
            k = 10.0 ** model.log10_constants(theta, t_K, gas_term)
            scale = 10.0 ** float(result.theta[iscale])
            gas_index = {n: i for i, n in enumerate(model.mech.gas)}
            for sp in species:
                if sp not in gas_index:
                    feasible = False
                    continue
                pred = (np.asarray(y[:, gas_index[sp]])
                        + scale * np.asarray(
                            production(k, y, dt, clean, sp)))
                if not np.isfinite(pred).all():
                    feasible = False
                predictions[sp].append(pred)
        if not feasible:
            scored.append({"candidate": cand, "z2_total": 0.0,
                           "z2_by_channel": {},
                           "note": "a competitor cannot predict this candidate"})
            continue
        z2 = {sp: float(((p[0] - p[1]) ** 2).sum() / (sigma2 * tau))
              for sp, p in predictions.items()}
        scored.append({"candidate": cand,
                       "z2_total": float(sum(z2.values())),
                       "z2_by_channel": z2})
    scored.sort(key=lambda s: -s["z2_total"])
    return scored


def greedy_campaign(result, scored, *, targets, tau, n_runs=3):
    """Pick experiments one at a time, each against the accumulated posterior.

    Reuses the information matrices `score_candidates` already computed, so
    the sequence costs nothing extra. Greedy, not optimal -- and candidates
    may repeat, which is itself informative: replication at an extreme
    temperature IS the classic design for a slope.
    """
    f_run = np.linalg.pinv(result.covariance * tau)
    v0 = np.linalg.pinv(f_run)
    targets = _designable_targets(v0, targets, result.names)
    ds0 = _logdet(v0[np.ix_(targets, targets)])
    chosen = []
    for _ in range(n_runs):
        best, best_ds = None, np.inf
        for s in scored:
            ds = _logdet(np.linalg.pinv(f_run + s["information"])
                         [np.ix_(targets, targets)])
            # Strict comparison against inf never admits a NaN, so a candidate
            # whose information is poisoned cannot be chosen -- but if EVERY
            # candidate is, say so instead of crashing on best[None].
            if np.isfinite(ds) and ds < best_ds:
                best_ds, best = ds, s
        if best is None:
            # Carry the diagnosis in the error: this fired three times from a
            # kernel whose state could not be reproduced outside it, and each
            # round trip cost a full notebook execution.
            info_finite = sum(bool(np.isfinite(s["information"]).all())
                              for s in scored)
            raise RuntimeError(
                "no candidate yields a finite posterior on the target block. "
                f"Diagnostics: f_run finite={bool(np.isfinite(f_run).all())}, "
                f"targets={targets}, "
                f"target block v0 diag={np.diag(v0)[targets].tolist()}, "
                f"candidates={len(scored)} of which finite information="
                f"{info_finite}, tau={tau!r}"
            )
        f_run = f_run + best["information"]
        chosen.append({**best,
                       "cumulative_gain_per_target":
                           float(np.exp((ds0 - best_ds) / len(targets)))})
    final_sd = np.sqrt(np.clip(np.diag(np.linalg.pinv(f_run)), 0, np.inf))
    return chosen, final_sd


def _designable_targets(v_prior, targets, names):
    """Targets a LOCAL design can actually act on.

    A target whose prior variance is exactly zero is not "perfectly known" --
    it is a direction the fit's Jacobian had no curvature for (typically a
    parameter pinned at a bound whose non-finite column was zeroed, with a
    warning, by fit_joint). Its row makes the target block singular, which
    turns EVERY candidate's Ds into +inf and reads as "no candidate works" --
    a failure two steps removed from its cause. A local design cannot help
    such a direction, so it is dropped, visibly, and designing continues on
    the rest.
    """
    kept = [t for t in targets if np.isfinite(v_prior[t, t])
            and v_prior[t, t] > 1e-30]
    dropped = [t for t in targets if t not in kept]
    if dropped:
        import warnings

        warnings.warn(
            "dropped design targets with zero local curvature (cannot be "
            f"designed for from this estimate): {[names[t] for t in dropped]}",
            stacklevel=3)
    if not kept:
        raise ValueError(
            "every requested target has zero prior curvature at this "
            "estimate; there is nothing a local design can improve"
        )
    return kept


def _effective_gas(model):
    gas_index = {g: i for i, g in enumerate(model.mech.gas)}
    parent_matrix = np.zeros((model.n_ads, len(model.mech.gas)))
    for a, ads in enumerate(model.mech.adsorbates):
        for gas, stoich in model.gas_parents[ads].items():
            parent_matrix[a, gas_index[gas]] = stoich
    rows = []
    for s, step in enumerate(model.mech.steps):
        gas_stoich, _ = thermo._step_gas_terms(step)
        nu = np.zeros(len(model.mech.gas))
        for gas, coefficient in gas_stoich.items():
            nu[gas_index[gas]] = coefficient
        rows.append(nu + model.ads_stoich[s] @ parent_matrix)
    return np.vstack(rows)


def _logdet(matrix):
    """log-determinant of a covariance block that is PSD only up to roundoff.

    slogdet is the wrong tool here, and the failure was observed rather than
    imagined: pinv of an ACCUMULATED information matrix (greedy round two)
    returns a block with one eigenvalue at -1e-30, slogdet's sign goes
    negative, and a perfectly usable ranking becomes +inf for every candidate
    -- an environment-dependent failure, since whether roundoff lands at
    +1e-30 or -1e-30 depends on the BLAS. Symmetrise, take eigenvalues, and
    clip at a floor RELATIVE to the largest: directions below roundoff are
    scored at the floor, which cannot change a ranking that any real
    information would win.
    """
    sym = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(sym)
    top = float(eigenvalues[-1])
    if not np.isfinite(top) or top <= 0.0:
        return float("inf")
    floor = top * 1e-12
    return float(np.sum(np.log(np.clip(eigenvalues, floor, None))))
