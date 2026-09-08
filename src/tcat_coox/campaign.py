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
from . import fit as _fit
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

#: The two joint (multi-temperature, detailed-balance) parameterisations a
#: model-spec's `thermodynamics` block may declare. Anything that reads a fit
#: report to decide "is this a joint posterior?" tests membership here rather
#: than equality with one name: the report writers used to stamp the DEFAULT
#: name whatever the spec said, which labelled every TST fit as Arrhenius in
#: its own artifact (found 2026-09-07 auditing notebook 3).
JOINT_PARAMETERISATIONS = ("arrhenius-detailed-balance", "tst-detailed-balance")

#: Bounds for the TST parameterisation's activation parameters.
#:
#: These are the point of that parameterisation and they should be argued about
#: rather than inherited. The reparameterisation on its own does NOT decorrelate
#: the (intercept, slope) pair -- dS# and dH# are still the intercept and slope
#: of log k against 1/T, so over this campaign's 34 K span that block stays
#: nearly singular and the barriers stay weakly determined. What it buys is that
#: the prior becomes STATABLE: a box on dS# is a physical claim, where a box on
#: log10A was 14 decades of nothing.
#:
#: `dH_act_kJ`: a barrier is non-negative, and 250 clears anything relevant here.
#:
#: `dS_act_J_adsorption`: capped at ZERO because a transition state formed from a
#: free gas molecule cannot be more disordered than the gas -- the constraint the
#: Arrhenius form could not express, and the one the 2026-08-31 pulse fit
#: violated by parking log10A_k2 on its numerical ceiling at an implied
#: dS# = +72 J/mol/K. The floor is roughly a diatomic's whole translational plus
#: rotational entropy: losing more than that is not an adsorption step.
#:
#: `dS_act_J_surface`: a surface transition state differs modestly from its
#: reactant state. The upper edge stays at zero so the prefactor cannot exceed
#: kT/h, which keeps this parameterisation strictly inside the ceiling the
#: project's bounds work already argued for; a LOOSE transition state (mobile
#: desorption) genuinely justifies a positive dS#, and a specification that
#: wants one declares it per parameter rather than getting it by default.
ACTIVATION_BOUNDS = {
    "dH_act_kJ": (0.0, 250.0),
    "dS_act_J_adsorption": (-200.0, 0.0),
    "dS_act_J_surface": (-120.0, 0.0),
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
    #: Which coordinates the forward constants are fitted in. The default
    #: fits (log10A, Ea) per step. `tst-detailed-balance` instead ANCHORS the
    #: prefactor at its transition-state value and fits (dH#, dS#) -- see
    #: `prefactor_log10` and the module note on why that is a different
    #: hypothesis rather than a different solver setting.
    parameterisation: str = "arrhenius-detailed-balance"
    #: (n_runs, n_steps) log10 of the anchored prefactor, for the TST
    #: parameterisation only. Per run because both anchors are
    #: temperature-dependent -- kT/h as T, the collision limit as T^-1/2 --
    #: which is exactly the content an Arrhenius prefactor cannot carry.
    prefactor_log10: np.ndarray = None
    #: Per step: the gas species whose impingement sets the anchor, or None for
    #: a surface step anchored at kT/h. Recorded because the classification
    #: (does the FORWARD side consume a gas molecule?) is a modelling statement
    #: -- desorption is a surface step, re-adsorption is not.
    anchor_species: tuple = ()
    #: The conditions the anchors were computed at, carried so `anchors_at` can
    #: reproduce them at a new temperature. Without these a spec that declared
    #: its own site area would get the module default back at design time, and
    #: the designed prefactor would not be the fitted one.
    anchor_pressure_Pa: float = None
    anchor_site_area_m2: float = None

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

    def anchors_at(self, temperature_K, *, pressure_Pa=None, site_area_m2=None):
        """Per-step log10 prefactor anchors at ANY temperature.

        Recomputed rather than interpolated: both anchors are exact functions of
        temperature, so there is nothing to approximate, and a design question
        at an unvisited temperature needs the right one.
        """
        if self.parameterisation != "tst-detailed-balance":
            raise ValueError(
                f"{self.parameterisation!r} fits prefactors rather than "
                f"anchoring them; there are no anchors to report")
        pressure = (self.anchor_pressure_Pa if pressure_Pa is None
                    else pressure_Pa)
        area = (self.anchor_site_area_m2 if site_area_m2 is None
                else site_area_m2)
        return np.array([
            thermo.eyring_prefactor_log10(temperature_K) if species is None
            else thermo.collision_prefactor_log10(
                species, temperature_K, pressure_Pa=pressure, site_area_m2=area)
            for species in self.anchor_species])

    def log10_constants(self, theta, temperature_K, gas_term,
                        prefactor_log10=None):
        """The full slot vector at one temperature. JAX-traceable in theta.

        Under `tst-detailed-balance` the first block is the activation ENTROPY
        rather than a prefactor, and `prefactor_log10` supplies the anchor for
        this temperature (defaulting to the row matching `temperature_K`). The
        reverse constants are unchanged in either parameterisation: detailed
        balance against the fitted adsorbate thermochemistry.
        """
        import jax.numpy as jnp

        ia, ie, ih, is_, _ = self.slices()
        rt_ln10 = self.mech.gas_constant * temperature_K * LN10
        if self.parameterisation == "tst-detailed-balance":
            if prefactor_log10 is None:
                # COMPUTED at this temperature, never borrowed from the nearest
                # run. Under this parameterisation temperature is a design
                # variable -- the whole point of the joint model is asking about
                # an UNVISITED temperature -- and both anchors move with it
                # (kT/h as T, impingement as T^-1/2). Reusing a stored row
                # would quietly design against the wrong prefactor.
                prefactor_log10 = self.anchors_at(temperature_K)
            # dS# enters as exp(dS#/R), i.e. dS#/(R ln10) in decades; dH# is
            # the barrier. dS# = 0 is textbook transition-state theory.
            log10_kf = (jnp.asarray(prefactor_log10)
                        + theta[ia] / (self.mech.gas_constant * LN10)
                        - theta[ie] * 1000.0 / rt_ln10)
        else:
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
    parameterisation = block["parameterisation"]
    model = build(mech, runs, block["gas_parents"],
                  parameterisation=parameterisation,
                  pressure_Pa=pressure,
                  site_area_m2=float(block.get("site_area_m2",
                                               thermo.SITE_AREA_M2)))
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
        parameterisation=model.parameterisation,
        prefactor_log10=model.prefactor_log10,
        anchor_species=model.anchor_species,
        anchor_pressure_Pa=model.anchor_pressure_Pa,
        anchor_site_area_m2=model.anchor_site_area_m2,
    )


def build(mech, runs, gas_parents, *,
          parameterisation="arrhenius-detailed-balance",
          pressure_Pa=thermo.AMBIENT_PRESSURE_PA,
          site_area_m2=thermo.SITE_AREA_M2) -> JointThermoModel:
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

    n_steps = len(mech.steps)
    forwards = [mech.constant_names[s["forward_index"]] for s in mech.steps]

    # Which anchor each forward step gets, under the TST parameterisation. The
    # test is whether the FORWARD side consumes a gas molecule: adsorption is
    # collision-limited, everything else -- including DESORPTION, whose product
    # is a gas -- is a surface process at kT/h. Reading it off `gas_reactant` is
    # the same rule the mole-fraction/partial-pressure conversion already uses.
    anchor_species = tuple(step["gas_reactant"] for step in mech.steps)

    if parameterisation == "tst-detailed-balance":
        names = ([f"dSact_{n}" for n in forwards]
                 + [f"dHact_{n}" for n in forwards]
                 + [f"dH_{a}" for a in mech.adsorbates]
                 + [f"dS_{a}" for a in mech.adsorbates]
                 + ["log10_scale"])
        ds_lower = np.array([
            ACTIVATION_BOUNDS["dS_act_J_adsorption" if s is not None
                              else "dS_act_J_surface"][0]
            for s in anchor_species])
        ds_upper = np.array([
            ACTIVATION_BOUNDS["dS_act_J_adsorption" if s is not None
                              else "dS_act_J_surface"][1]
            for s in anchor_species])
        lower = np.concatenate([
            ds_lower, np.full(n_steps, ACTIVATION_BOUNDS["dH_act_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][0]),
            [LOG10_SCALE_BOUNDS[0]]])
        upper = np.concatenate([
            ds_upper, np.full(n_steps, ACTIVATION_BOUNDS["dH_act_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][1]),
            [LOG10_SCALE_BOUNDS[1]]])
        prefactor = np.zeros((len(runs), n_steps))
        for r, run in enumerate(runs):
            for s, species in enumerate(anchor_species):
                prefactor[r, s] = (
                    thermo.eyring_prefactor_log10(run.temperature_K)
                    if species is None else
                    thermo.collision_prefactor_log10(
                        species, run.temperature_K, pressure_Pa=pressure_Pa,
                        site_area_m2=site_area_m2))
    else:
        names = ([f"log10A_{n}" for n in forwards]
                 + [f"Ea_{n}" for n in forwards]
                 + [f"dH_{a}" for a in mech.adsorbates]
                 + [f"dS_{a}" for a in mech.adsorbates]
                 + ["log10_scale"])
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
        prefactor = None
        anchor_species = ()

    return JointThermoModel(
        mech=mech, runs=tuple(runs), gas_parents=dict(gas_parents),
        names=tuple(names), lower=lower, upper=upper,
        ads_stoich=np.vstack(ads_rows), gas_terms=gas_terms,
        delta_nu=np.asarray(delta_nu),
        fwd_slot=np.asarray([s["forward_index"] for s in mech.steps]),
        rev_slot=np.asarray([s["reverse_index"] for s in mech.steps]),
        parameterisation=parameterisation,
        prefactor_log10=prefactor,
        anchor_species=anchor_species,
        anchor_pressure_Pa=float(pressure_Pa),
        anchor_site_area_m2=float(site_area_m2),
    )


def warm_start_for(model, fitted_log10k: dict, temperature_K: float, **kwargs):
    """The warm start THIS model's parameterisation needs.

    `warm_start` and `warm_start_tst` fill the same slots with different
    quantities: the forward block is (log10A, Ea) under Arrhenius and
    (dS#, dH#) under TST. Handing a TST model the Arrhenius start writes
    prefactors of order 10 into a dS# block bounded at [-120, 0], every one of
    which clips to the bound -- so `least_squares` begins at a corner where the
    scaled gradient vanishes and terminates almost immediately. That is the
    failure `warm_start`'s own docstring describes, arrived at from the other
    direction.

    Both call sites in `tools.py` called `warm_start` unconditionally until
    2026-09-03, so every TST fit the tool minted was seeded from a corner and
    recovered, if at all, only through the random multistarts. Measured: the
    five-step LH TST fit came back at mean R2 0.925 with four starts while the
    four-step Eley-Rideal one reached 0.085, and eight starts took the latter to
    0.929 -- an eleven-fold spread in residual that was the START, not the
    mechanism. Routing through this function is what makes the deterministic
    start deterministic again.
    """
    if model.parameterisation == "tst-detailed-balance":
        return warm_start_tst(model, fitted_log10k, temperature_K,
                              **{k: v for k, v in kwargs.items()
                                 if k in ("barrier_fraction", "log10_scale")})
    return warm_start(model, fitted_log10k, temperature_K, **kwargs)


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


def natural_scales(model, temperature_K: float) -> np.ndarray:
    """Per-parameter step that moves a rate constant by ONE DECADE.

    The joint parameter vector is not in one unit -- decades, kJ/mol and
    J/mol/K sit side by side -- and three tools downstream assume it is:

    * `estimability.rank_parameters` compares column norms, and its own
      docstring names this case as the one needing `scales`;
    * `derivcheck.audit_jacobian` probes with an ABSOLUTE finite-difference step
      documented as being in the parameter's own log10 units, so 0.01 applied to
      an entropy in J/mol/K is a 5e-4-decade nudge, far below the integrator's
      noise -- measured, that made every column of a joint fit "unverifiable"
      and suppressed every interval;
    * `derivcheck.determined_directions` takes an SVD across the parameters and
      labels the result in decades, which is meaningless if they are not
      commensurate.

    Scaling by this vector makes them commensurate on a physical basis rather
    than an arbitrary one: one unit of scaled parameter is one decade of rate
    constant at `temperature_K`, for every parameter. Prior widths would also
    work but are a convention; this is a measurement.
    """
    ia, ie, ih, is_, iscale = model.slices()
    r_ln10 = model.mech.gas_constant * LN10           # J/mol/K per decade
    rt_ln10_kJ = r_ln10 * temperature_K / 1000.0      # kJ/mol per decade
    scales = np.ones(model.n_params)
    if model.parameterisation == "tst-detailed-balance":
        scales[ia] = r_ln10          # dS# (J/mol/K)
    else:
        scales[ia] = 1.0             # log10A (decades)
    scales[ie] = rt_ln10_kJ          # Ea or dH# (kJ/mol)
    scales[ih] = rt_ln10_kJ          # dH_ads (kJ/mol)
    scales[is_] = r_ln10             # dS_ads (J/mol/K)
    scales[iscale] = 1.0             # log10_scale (decades)
    return scales


def warm_start_tst(model, fitted_log10k: dict, temperature_K: float, *,
                   barrier_fraction: float = 0.5,
                   log10_scale: float = -3.5) -> np.ndarray:
    """`warm_start` for the TST parameterisation, matching the same anchor.

    The adsorbate ladder is reused verbatim from `warm_start` (via an Arrhenius
    twin of this model) so the two starts cannot drift apart; only the forward
    block is computed here.

    **The barrier cannot be one number for every step, and that is physics
    rather than convenience.** With ``dS# <= 0`` and ``dH# >= 0`` the rate is
    capped at its anchor, so matching a fitted constant leaves each step a HEAD
    ROOM of ``(log10 A_anchor - log10 k) * R T ln10`` for its barrier -- and on
    this campaign that spans 3 kJ/mol for CO adsorption (which the fit puts a
    third of a decade below the collision limit) to 80 kJ/mol for the surface
    reaction. A single global barrier would be capped by the tightest step and
    hand every other step a barrier of nearly zero. So each step takes
    `barrier_fraction` of its own head room, and the entropy takes the rest:

        dH#_s  = fraction * head_room_s
        dS#_s  = (log10 k_s - A_s + dH#_s/(R T ln10)) * R ln10   <= 0

    A step whose fitted constant EXCEEDS its anchor has negative head room --
    the data wants it faster than transition-state theory allows -- and that is
    raised rather than clipped, because it is exactly the finding the
    parameterisation exists to surface.
    """
    if model.parameterisation != "tst-detailed-balance":
        raise ValueError(
            f"this model is parameterised {model.parameterisation!r}; use "
            f"warm_start for it")
    ia, ie, ih, is_, iscale = model.slices()
    mech = model.mech
    rt_ln10 = mech.gas_constant * temperature_K * LN10
    r_ln10 = mech.gas_constant * LN10

    twin = build(mech, model.runs, model.gas_parents,
                 parameterisation="arrhenius-detailed-balance")
    borrowed = warm_start(twin, fitted_log10k, temperature_K,
                          log10_scale=log10_scale)

    index = int(np.argmin([abs(r.temperature_K - temperature_K)
                           for r in model.runs]))
    anchors = np.asarray(model.prefactor_log10)[index]
    forwards = [mech.constant_names[s["forward_index"]] for s in mech.steps]
    missing = [n for n in forwards if n not in fitted_log10k]
    if missing:
        raise KeyError(f"the anchor carries no {missing}")

    theta = np.zeros(model.n_params)
    theta[ih] = borrowed[ih]
    theta[is_] = borrowed[is_]
    theta[iscale] = log10_scale

    head_room = np.array([(anchors[s] - float(fitted_log10k[n])) * rt_ln10 / 1000.0
                          for s, n in enumerate(forwards)])
    over = {n: float(head_room[s]) for s, n in enumerate(forwards)
            if head_room[s] < 0.0}
    if over:
        raise ValueError(
            f"these steps are fitted FASTER than their transition-state anchor, "
            f"so no non-negative barrier with dS# <= 0 reproduces them: {over} "
            f"(kJ/mol of head room). That is a finding about the mechanism, not "
            f"a start to be clipped into range.")
    barrier = float(barrier_fraction) * head_room
    theta[ie] = barrier
    theta[ia] = np.array(
        [(float(fitted_log10k[n]) - anchors[s] + barrier[s] * 1000.0 / rt_ln10)
         * r_ln10 for s, n in enumerate(forwards)])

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


def at_observed(run, rate):
    """Read a grid-borne prediction at the run's measurement stamps.

    The fitted channel keeps its own stamps (see `fit.Run.observed_t`); the
    integrator produces a value per step. Everything that forms a residual has
    to cross that boundary in one place rather than each doing its own thing.
    Identity for a synthetic run whose observation already sits on the grid.
    """
    if run.scored_on_grid:
        return rate
    import jax.numpy as _jnp
    if isinstance(rate, np.ndarray):
        return np.interp(run.observed_t, run.grid_t, rate)
    return _jnp.interp(_jnp.asarray(run.observed_t),
                       _jnp.asarray(run.grid_t), rate)


def rank_joint(model, result):
    """Rank the JOINT fit's parameters by orthogonalised sensitivity.

    The per-temperature ranking answers "what can this run estimate", and it
    gives a different answer at every temperature -- which is a real result
    about the experiment, not noise, but it leaves no single set of constants to
    report. The joint fit has ONE parameter vector for the whole campaign, so
    the question has one answer, and every run's residual contributes to it.

    Ranked on the AUDITED Jacobian at the optimum, for the reason `fit.rank_at`
    gives: a ranking is an ordering of sensitivity columns, so a Jacobian wrong
    in its soft directions would order the parameters by the derivative's error.

    No `censoring` argument, deliberately: the joint residual has no censoring
    branch, so accepting one would be a knob wired to nothing.

    Returns ``(audit, RankResult)``.
    """
    import jax
    import jax.numpy as jnp

    from . import estimability as _es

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
            parts.append(at_observed(
                run, scale * production(k, ys[i], run.dt, clean, "CO2")) - obs[i])
        return jnp.concatenate(parts)

    theta = np.asarray(result.theta, dtype=float)
    residual_np = lambda v: np.asarray(residual(jnp.asarray(v)))
    jac_fn = jax.jit(jax.jacfwd(residual))
    audit = _derivcheck.audit_jacobian(residual_np, theta,
                                       np.asarray(jac_fn(jnp.asarray(theta))))
    return audit, _es.rank_parameters(audit.jacobian, list(model.names))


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
        pred = at_observed(run, 10.0 ** result.theta[iscale] * np.asarray(
            production(k, run.y, run.dt, clean, "CO2")))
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
    #: Per parameter: does its variance lean on a direction the local quadratic
    #: cannot describe? The variance is still reported; this says whether it may
    #: be quoted as an interval. Two claims, kept apart on purpose.
    beyond_linearization: list = field(default_factory=list)
    direction_rises: list = field(default_factory=list)
    #: See fit.FitResult.geometry -- the design consumes this rather than
    #: re-deriving which directions the data does not resolve.
    geometry: dict = field(default_factory=dict)
    #: 95% half-width of every live singular direction, widest first, in decades.
    direction_half_widths: list = field(default_factory=list)
    #: Parameters HELD at a value rather than estimated, name -> value. Their
    #: covariance rows are zero, which is why they must be reported as held and
    #: never read as "determined to zero uncertainty".
    pinned: dict = field(default_factory=dict)

    def stderr(self, tau: float = 1.0) -> np.ndarray:
        """Marginal errors, inflated by the residual autocorrelation time.

        Least squares counts every 50 ms sample as independent evidence;
        measured on this campaign the residual decorrelates over ~20 samples,
        so honest errors are sqrt(tau) wider. Callers pass the tau they
        measured, because it is a property of the data, not of this module.
        """
        return np.sqrt(np.clip(np.diag(self.covariance), 0, np.inf) * tau)


def fit_joint(model, x0, *, n_multistart=2, max_nfev=600,
              seed_label="joint-thermo", pins=None) -> JointFitResult:
    """Fit the campaign jointly. Multistart around x0, crc32-seeded.

    `pins` maps parameter NAME to a held value, and holding is implemented by
    REMOVAL from the optimisation vector rather than by narrowing its bounds --
    the same rule the per-temperature fitter follows. A pinched bound would
    leave the parameter in the factorisation with a near-null column, which
    drags the whole inverse; removing it is the only way the covariance of the
    rest is the covariance of the rest.

    A held parameter comes back with zero stderr and is never counted as
    identifiable, because a value that was assumed is not a value that was
    measured.
    """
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
            parts.append(at_observed(
                run, scale * production(k, ys[i], run.dt, clean, "CO2")) - obs[i])
        return jnp.concatenate(parts)

    held = dict(pins or {})
    unknown = sorted(set(held) - set(model.names))
    if unknown:
        raise KeyError(f"cannot pin {unknown}: this model has {list(model.names)}")
    full0 = np.asarray(x0, dtype=float).copy()
    for name, value in held.items():
        full0[model.names.index(name)] = float(value)
    free_positions = [i for i, n in enumerate(model.names) if n not in held]
    held_vec = jnp.asarray(full0)
    free_idx = jnp.asarray(free_positions)

    def pack(free):
        return held_vec.at[free_idx].set(jnp.asarray(free))

    full_residual = residual
    residual = lambda free: full_residual(pack(free))

    residual_np = lambda v: np.asarray(residual(jnp.asarray(v)))
    jac = jax.jit(jax.jacfwd(residual))
    jac_np = lambda v: np.asarray(jac(jnp.asarray(v)))

    lower, upper = model.lower[free_positions], model.upper[free_positions]
    n_free = len(free_positions)
    rng = np.random.default_rng(zlib.crc32(seed_label.encode()))
    scale_jitter = 0.05 * (upper - lower)
    starts = [full0[free_positions]]
    while len(starts) < n_multistart:
        starts.append(np.clip(starts[0] + rng.normal(0, 1, n_free)
                              * scale_jitter, lower, upper))

    best, costs = None, []
    for start in starts:
        try:
            sol = optimize.least_squares(residual_np, start, jac=jac_np,
                                         bounds=(lower, upper),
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
    declines = []
    polish = _fit.restart_at_winner(residual_np, best.x, jac_np,
                                    (lower, upper),
                                    max(max_nfev // 2, 50),
                                    log=declines.append)
    if polish is not None and polish.cost <= best.cost:
        best = polish

    resid = best.fun
    n = len(resid)
    s2 = float(resid @ resid) / max(n - n_free, 1)
    jac = np.asarray(best.jac)
    jac_finite = bool(np.isfinite(jac).all())
    audit = _derivcheck.audit_jacobian(residual_np, np.asarray(best.x), jac)
    # `fit_joint` optimises the FULL parameter vector -- there is no free-set
    # indirection here, unlike `axial_fit.fit_joint_axial`, and an earlier edit
    # copied that function's `[free]` subscript across. It was a NameError
    # sitting in a branch nothing had executed since: every joint fit in the
    # project since this covariance block was added has gone through the axial
    # fitter, so the first call that reached it was the differential twin, weeks
    # later.
    active = [i for i in range(len(best.x))
              if min(abs(best.x[i] - lower[i]),
                     abs(upper[i] - best.x[i])) < 1e-3]
    # `unusable_columns`, not `unverifiable_columns`: on `fd-fallback` the
    # Jacobian in use IS the finite-difference one, so a column whose own
    # secants disagree between the two steps has to go too (derivcheck rule 23).
    # Free to correct here, unlike in the other fitters: this branch has raised
    # a NameError since it was written, so no artifact has ever been minted
    # through it and there is nothing to re-hash.
    refused_columns = list(audit.unusable_columns
                           if audit.verdict != "unverifiable" else range(jac.shape[1]))
    cov_free, _stderr, artifact = _derivcheck.guarded_covariance(
        audit.jacobian, s2, at_bounds=active, unusable_extra=refused_columns)
    # Separate claim, same exclusion set: see derivcheck.beyond_linearization.
    beyond_free, direction_half_widths = _derivcheck.beyond_linearization(
        audit.jacobian, s2, at_bounds=active, unusable_extra=refused_columns)
    # And the narrow-and-wrong half, which the width guard structurally cannot
    # see -- see derivcheck.quadratic_validity and CLAUDE.md fragile 43.
    unquadratic, direction_rises = _derivcheck.quadratic_validity(
        residual_np, np.asarray(best.x), audit.jacobian, s2, at_bounds=active,
        unusable_extra=refused_columns)
    beyond_free = beyond_free | unquadratic

    # The joint manifold, same single determination -- see
    # `derivcheck.solution_geometry`. Named against the FREE positions, because
    # a geometry indexed against a different set than the covariance it
    # describes is the defect it exists to prevent.
    geometry = _derivcheck.solution_geometry(
        audit.jacobian, s2, [model.names[i] for i in free_positions],
        unusable_extra=refused_columns, at_bounds=active)
    if artifact.any():
        cov_free[artifact, :] = 0.0
        cov_free[:, artifact] = 0.0
        for index in np.where(artifact)[0]:
            cov_free[index, index] = np.inf
    # Scatter back to full length so a pinned fit reports the same SHAPE as an
    # unpinned one and a held parameter reads as zero uncertainty rather than
    # as missing -- which is what lets the two be compared row by row.
    cov = np.zeros((model.n_params, model.n_params))
    cov[np.ix_(free_positions, free_positions)] = cov_free
    beyond = np.zeros(model.n_params, dtype=bool)
    beyond[free_positions] = beyond_free
    theta_full = np.asarray(pack(best.x))

    per_run_r2, pos = [], 0
    for run in model.runs:
        m = len(run.observed)
        r, o = resid[pos:pos + m], np.asarray(run.observed)
        pos += m
        per_run_r2.append(1.0 - float(r @ r) / float(((o - o.mean()) ** 2).sum()))

    return JointFitResult(
        theta=theta_full, covariance=cov, names=model.names,
        pinned={n: float(v) for n, v in sorted(held.items())},
        per_run_r2=per_run_r2, rss=float(resid @ resid), n_points=n,
        converged=bool(best.success),
        message="; ".join([str(best.message)] + declines),
        n_starts_tried=len(starts), start_costs=costs,
        jacobian_was_finite=jac_finite,
        jacobian_source=audit.jacobian_source,
        derivative_audit=audit.as_dict(),
        beyond_linearization=[bool(v) for v in beyond],
        direction_rises=direction_rises,
        geometry=geometry,
        direction_half_widths=direction_half_widths,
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


class DesignBudgetExceeded(RuntimeError):
    """Scoring cost more wall clock than the caller allowed.

    Raised, never used to truncate. A budget that stopped early and committed
    whatever it had would make the artifact depend on how fast the machine was
    -- two runs of the same command producing different content under one id,
    which is the property content addressing exists to rule out. So the budget
    decides whether an artifact is committed AT ALL, and the id keeps meaning
    what it says.
    """


def _scatter_diag(values, free, n):
    """Reduced-space per-parameter numbers, back in full-space order.

    A held parameter reads `inf`, not zero: the design did not shrink it and
    saying so as "no uncertainty" is the one reading that must not be available.
    """
    out = np.full(n, np.inf)
    out[np.asarray(free, dtype=int)] = values
    return out


def score_candidates(model, result, candidates, *, targets, tau, dt=0.1,
                     budget_s=None, log=None):
    """Bayesian-augmented Ds scoring of candidates INCLUDING their temperature.

    `targets` are indices into model.names -- the physically meaningful block
    the design should shrink. Both the prior and the candidate information are
    deflated by tau, so predicted posterior intervals sit on the same honest
    scale as the fit's reported errors. Local design at the current estimate:
    valid nearby, which is the standing argument for running the loop
    sequentially rather than designing once.
    """
    import time

    import jax
    import jax.numpy as jnp

    _integrate, production = _int.compile_integrator(model.mech)
    clean = _int.clean_surface(model.mech)
    _, _, _, _, iscale = model.slices()

    say = log or (lambda _s: None)
    sigma2_eff = (result.rss / max(result.n_points - model.n_params, 1)) * tau

    # LEAVE OUT, THEN INVERT -- the published order, and the opposite of what
    # this did until 2026-09-03.
    #
    # Eghtesadi & McAuley compare three treatments of a non-invertible Fisher
    # information matrix in sequential MBDoE: leave the offending parameters out
    # and design on a reduced, full-rank FIM (LO); pseudo-invert the full FIM
    # (PI); or an ad-hoc optimisation-free rule. Their measured conclusion is
    # that a reduced FIM with full rank "leads to more reliable model
    # predictions for a variety of cases than the alternative approach using the
    # pseudoinverse of the FIM" (AIChE J. 2016, 10.1002/aic.15096; the three-way
    # comparison is IECR 2018, 10.1021/acs.iecr.8b03047).
    #
    # This took the PI route and paid for it twice. `fit_joint` writes `inf` on
    # the covariance diagonal for a parameter the guard refused -- an honest
    # statement that the data does not bound it -- and `np.linalg.pinv` on such
    # a matrix does not raise: LAPACK's SVD fails to converge and SPINS.
    # Measured on the TST joint fit, where 14 of 19 parameters have unbounded
    # prior variance: one 19x19 pinv ran over five minutes without returning,
    # and the design burned 2h15m of a notebook execution before it was killed.
    # A hang is the worst failure shape available, because it reads as progress.
    #
    # WHAT IT COSTS, since it is not free: holding the left-out parameters makes
    # every estimate here BIASED by however wrong those held values are. Kim &
    # Lee (Comput. Chem. Eng. 2022, 10.1016/j.compchemeng.2022.107667) put the
    # criterion on the mean squared error of exactly this biased estimator
    # rather than on variance alone, warning that it "can be negatively affected
    # by erroneous initial guesses". Ds here is still a variance criterion, so
    # the bias is CARRIED rather than optimised against -- `held` is returned so
    # a caller can name the values it rests on. The MSE form is the documented
    # next step and the subset half already exists in `estimability.py` (Yao et
    # al. 2003; Wu, McAuley & Harris, IECR 2011, 10.1021/ie202352f).
    # AND A CAUTION THE OPTIMISM DESERVES. Transtrum et al. (PLoS Comput. Biol.
    # 12(12) 2016, e1005227) show that on SLOPPY models -- which this one
    # demonstrably is, with 14 of 19 parameters unbounded at the joint optimum --
    # designing complementary experiments can "inadvertently make details that
    # were omitted from the model become relevant". Parameters then become
    # estimable while the model acquires systematic error and ends up LESS
    # predictive than it was in the sloppy regime. So a successful design here
    # is not self-evidently progress: it is a hypothesis that the model survives
    # the experiment it asked for, and the discrimination criterion beside this
    # one is the check on that rather than an alternative to it.
    cov = np.asarray(result.covariance, dtype=float) * tau
    box = np.asarray(model.upper) - np.asarray(model.lower)
    diag = np.diag(cov)
    # WHAT GETS LEFT OUT, and what deliberately does NOT.
    #
    # Only what makes the matrix non-invertible: a non-finite prior variance, or
    # a numerically zero one (a parameter pinned at a bound, whose column the
    # fit zeroed). That is the LO rule as published, and no more.
    #
    # A merely WIDE prior stays in. A first version of this excluded any
    # parameter whose prior 95% interval was wider than its own admissible box,
    # which sounds prudent and is backwards: a badly determined parameter is
    # precisely what a design exists to improve, and excluding it leaves the
    # criterion nothing to do. On the TST joint fit that rule reduced the
    # designable set to `log10_scale` alone. The incoherence it was written to
    # prevent -- gains of 1e9, and six of eight predicted intervals WIDENING as
    # data was added -- came from pseudo-inverting a singular matrix, not from
    # wide priors: with f_prior positive definite on the reduced set and f_cand
    # positive semi-definite, v_post <= v_prior holds by construction, so a
    # widening interval is now unrepresentable rather than merely unlikely.
    # THE FREE SET COMES FROM THE FIT, not from a second opinion formed here.
    #
    # Until 2026-09-07 this re-derived it from covariance invertibility while
    # the fit derived it from orthogonalisation, and the two disagreed on the
    # same optimum and the same Jacobian: the fit called dSact_k4 / dSact_k5 /
    # dS_CO2* unrankable, this called dSact_k2 / dSact_k4 / dHact_k4
    # non-invertible -- one name in common out of six, with dS_CO2* named
    # unrankable by the fit and used as a Ds TARGET here. The design was
    # optimising to shrink a direction the fit already knew was absent.
    #
    # `solution_geometry` is now that single determination, recorded in the fit
    # artifact. Consuming it makes the disagreement unrepresentable rather than
    # unlikely. The invertibility test survives as a NECESSARY extra condition,
    # because a covariance carrying `inf` cannot be inverted whatever the
    # geometry says -- and inverting one is what hung this function for 2h15m.
    invertible = (np.isfinite(cov).all(axis=0) & np.isfinite(diag)
                  & (diag > 1e-30))
    recorded = getattr(result, "geometry", None) or {}
    if recorded.get("free"):
        by_name = {n: i for i, n in enumerate(model.names)}
        from_fit = np.zeros(len(model.names), dtype=bool)
        for name in recorded["free"]:
            if name in by_name:
                from_fit[by_name[name]] = True
        estimable = invertible & from_fit
        dropped = [model.names[i] for i in np.where(invertible & ~from_fit)[0]]
        if dropped:
            say(f"  the fit's geometry excludes {dropped} that the covariance "
                "alone would have kept; deferring to the fit")
    else:
        # A fit minted before geometry was recorded. Fall back, and SAY so --
        # silently reverting to the second opinion is how the two drifted.
        say("  no geometry recorded on this fit; falling back to covariance "
            "invertibility, which is the pre-2026-09-07 rule and may disagree "
            "with the fit's own estimability reading")
        estimable = invertible
    free = np.where(estimable)[0]
    wide = [model.names[i] for i in free
            if diag[i] > (box[i] / (2 * 1.96)) ** 2]
    held = [model.names[i] for i in np.where(~estimable)[0]]
    if len(free) == 0:
        raise ValueError(
            "no parameter's prior variance is both finite and inside its own "
            "admissible range at this estimate; nothing a local design can "
            "improve")
    if held:
        import warnings

        warnings.warn(
            f"designing on a reduced parameter set: holding {held} at their "
            "current values, because the data does not bound them inside their "
            "own range. Estimates of the rest are biased by however wrong those "
            "held values are (Kim & Lee 2022).", stacklevel=3)
    say(f"  leaving out {len(held)} of {len(cov)} parameters; designing on "
        f"{[model.names[i] for i in free]}")
    if wide:
        say(f"  of those, {len(wide)} start wider than their own admissible "
            f"range and are the ones with most to gain: {wide}")

    position = {int(j): i for i, j in enumerate(free)}
    targets = [t for t in targets if estimable[t]]
    if not targets:
        raise ValueError(
            "every requested design target was left out as unestimable; the "
            f"reduced set is {[model.names[i] for i in free]}")
    red = [position[t] for t in targets]
    # The prior is the fit's own curvature PLUS each parameter's box; see
    # `box_information` for why a determinant ratio needs the second term.
    f_data = np.linalg.pinv(cov[np.ix_(free, free)])
    f_box = box_information(model.lower, model.upper, free)
    f_prior = f_data + f_box
    v_prior = np.linalg.pinv(f_prior)
    ds_prior = _logdet(v_prior[np.ix_(red, red)])
    capped = [model.names[j] for i, j in enumerate(free)
              if np.linalg.pinv(f_data)[i, i] > 1.0 / f_box[i, i]]
    if capped:
        say(f"  {len(capped)} parameter(s) start wider than their own "
            f"admissible range, so the box is what bounds them rather than "
            f"the data: {capped}")

    theta_star = jnp.asarray(result.theta)
    scored = []
    started = time.monotonic()
    for index, cand in enumerate(candidates):
        if budget_s is not None and time.monotonic() - started > budget_s:
            raise DesignBudgetExceeded(
                f"scored {index} of {len(candidates)} candidates in "
                f"{time.monotonic() - started:.0f} s, over the {budget_s:.0f} s "
                "budget. Scoring one candidate means a forward-mode Jacobian "
                "over every parameter through a full trajectory, so cost scales "
                "with the candidate's duration, 1/dt, and the stiffness of the "
                "constants the posterior implies at that candidate's "
                "TEMPERATURE -- an extrapolated temperature on a barrierless "
                "step is the expensive case. Raise --param design_budget_s, cut "
                "--param n_candidates, or coarsen --param dt.")
        t_K = cand["base_conditions"]["temperature_K"]
        gas = np.array([thermo.gas_gibbs(name, t_K) for name in model.mech.gas])
        # Recompute the parent-frame gas term at the CANDIDATE's temperature.
        gas_term = _effective_gas(model) @ gas
        y = jnp.asarray(waveform.synthesize(model.mech, cand["parameters"],
                                            cand["base_conditions"], dt))

        def predict(theta):
            k = 10.0 ** model.log10_constants(theta, t_K, gas_term)
            return 10.0 ** theta[iscale] * production(k, y, dt, clean, "CO2")

        began = time.monotonic()
        pred = np.asarray(predict(theta_star))
        jac = np.asarray(jax.jacfwd(predict)(theta_star))
        say(f"  candidate {index + 1}/{len(candidates)} "
            f"({t_K - 273.15:.0f} C, {len(y)} steps) "
            f"scored in {time.monotonic() - began:.1f} s")
        if not (np.isfinite(pred).all() and np.isfinite(jac).all()):
            # A candidate the model cannot integrate at (an extrapolated
            # temperature blowing up a stiff mode) carries no usable
            # information -- score it as such rather than letting one NaN
            # poison the greedy accumulation for every candidate after it.
            scored.append({"candidate": cand, "ds_gain_per_target": 0.0,
                           "posterior_sd": _scatter_diag(
                               np.sqrt(np.clip(np.diag(v_prior), 0, np.inf)),
                               free, len(cov)),
                           "information": np.zeros_like(f_prior),
                           "dir_ratio": float("nan"),
                           "note": "model not integrable at this candidate"})
            continue
        # The candidate's information is taken on the SAME reduced set, so the
        # sum is full rank and the inverse is an inverse rather than a pinv of a
        # singular matrix.
        jac_red = jac[:, free]
        f_cand = jac_red.T @ jac_red / sigma2_eff
        v_post = np.linalg.pinv(f_prior + f_cand)
        scored.append({
            "candidate": cand,
            "ds_gain_per_target": float(np.exp(
                (ds_prior - _logdet(v_post[np.ix_(red, red)])) / len(red))),
            "posterior_sd": _scatter_diag(
                np.sqrt(np.clip(np.diag(v_post), 0, np.inf)), free, len(cov)),
            "information": f_cand,
            "dir_ratio": float(np.max(np.abs(pred - pred[-1]))
                               / np.sqrt(sigma2_eff)),
        })
    scored.sort(key=lambda s: -s["ds_gain_per_target"])
    return (scored,
            _scatter_diag(np.sqrt(np.clip(np.diag(v_prior), 0, np.inf)),
                          free, len(cov)),
            {"ds_prior": ds_prior, "free": [int(i) for i in free],
             "held": held, "wide": wide, "f_prior": f_prior,
             "box_capped": capped})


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


def greedy_campaign(result, scored, *, targets, tau, n_runs=3, free=None,
                    f_prior=None):
    """Sequential Ds over the reduced set.

    `f_prior` is `score_candidates`'s own prior matrix, passed through rather
    than rebuilt. Rebuilding it here is how the pseudo-inverse defect came to
    live in both functions at once and had to be fixed twice; the box prior
    would divide the same way, and two functions disagreeing about the prior
    would make the greedy campaign's gains incomparable with the ranking's.
    """
    """Pick experiments one at a time, each against the accumulated posterior.

    Reuses the information matrices `score_candidates` already computed, so
    the sequence costs nothing extra. Greedy, not optimal -- and candidates
    may repeat, which is itself informative: replication at an extreme
    temperature IS the classic design for a slope.

    `free` is the reduced parameter set `score_candidates` designed on, and it
    must be passed: the information matrices in `scored` are on THAT set, and
    the prior has to be reduced the same way or the two do not conform. Leaving
    it out was the second home of the same defect -- this function pseudo-
    inverted the FULL covariance, which for a fit with any parameter on a bound
    contains `inf`, and LAPACK's SVD then spins rather than raising. Fixing it
    in `score_candidates` alone moved the hang here rather than removing it.
    """
    cov = np.asarray(result.covariance, dtype=float) * tau
    if free is None:
        diag = np.diag(cov)
        free = np.where(np.isfinite(cov).all(axis=0) & np.isfinite(diag)
                        & (diag > 1e-30))[0]
    free = np.asarray(free, dtype=int)
    position = {int(j): i for i, j in enumerate(free)}
    full_targets = [t for t in targets if t in position]
    dropped = [t for t in targets if t not in position]
    if dropped:
        # Named, and a warning rather than a failure: a target whose prior
        # curvature is zero or non-finite is one no local design can act on,
        # but the others still can be. Naming it is the whole point -- the
        # symptom without it is every candidate scoring +inf and greedy
        # reporting "no candidate works", two steps from the cause.
        import warnings

        warnings.warn(
            "dropped design targets with zero or non-finite prior curvature "
            f"(nothing a local design can improve): "
            f"{[result.names[t] for t in dropped]}", stacklevel=2)
    if not full_targets:
        raise ValueError(
            "every requested target has zero prior curvature at this estimate; "
            "there is nothing a local design can improve. The reduced set is "
            f"{[result.names[i] for i in free]}")
    targets = [position[t] for t in full_targets]
    f_run = (np.asarray(f_prior, dtype=float) if f_prior is not None
             else np.linalg.pinv(cov[np.ix_(free, free)]))
    if f_run.shape != (len(free), len(free)):
        raise ValueError(
            f"f_prior is {f_run.shape} on a reduced set of {len(free)}; pass "
            "the matrix score_candidates returned, on its own free set")
    v0 = np.linalg.pinv(f_run)
    ds0 = _logdet(v0[np.ix_(targets, targets)])
    chosen = []
    for _ in range(n_runs):
        best, best_ds = None, np.inf
        for s in scored:
            # `information` may be full-space (a caller scoring by hand, and the
            # regression tests) or already reduced (from `score_candidates`).
            # Accept both rather than making the reduction an implicit contract
            # between two functions -- that coupling is what put the same
            # pseudo-inverse defect in both of them.
            info = np.asarray(s["information"])
            if info.shape[0] != len(free):
                info = info[np.ix_(free, free)]
            ds = _logdet(np.linalg.pinv(f_run + info)[np.ix_(targets, targets)])
            # Strict comparison against inf never admits a NaN, so a candidate
            # whose information is poisoned cannot be chosen -- but if EVERY
            # candidate is, say so instead of crashing on best[None].
            if np.isfinite(ds) and ds < best_ds:
                best_ds, best = ds, s
        if best is None:
            # Carry the diagnosis in the error: this fired three times from a
            # kernel whose state could not be reproduced outside it, and each
            # round trip cost a full notebook execution.
            info_finite = sum(bool(np.isfinite(np.asarray(s["information"])).all())
                              for s in scored)
            raise RuntimeError(
                "no candidate yields a finite posterior on the target block. "
                f"Diagnostics: f_run finite={bool(np.isfinite(f_run).all())}, "
                f"targets={targets}, "
                f"target block v0 diag={np.diag(v0)[targets].tolist()}, "
                f"candidates={len(scored)} of which finite information="
                f"{info_finite}, tau={tau!r}"
            )
        best_info = np.asarray(best["information"])
        if best_info.shape[0] != len(free):
            best_info = best_info[np.ix_(free, free)]
        f_run = f_run + best_info
        chosen.append({**best,
                       "cumulative_gain_per_target":
                           float(np.exp((ds0 - best_ds) / len(targets)))})
    final_sd = _scatter_diag(
        np.sqrt(np.clip(np.diag(np.linalg.pinv(f_run)), 0, np.inf)),
        free, len(cov))
    return chosen, final_sd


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


#: Coverage of the box a Gaussian prior is matched to. 1.96 sigma each side, so
#: the prior's 95% interval IS the admissible range -- the parameter is asserted
#: to lie in its own published bounds, and nothing narrower is claimed.
BOX_PRIOR_Z = 1.96


def box_information(lower, upper, free):
    """Prior information from each parameter's own admissible range.

    WHY A LOCAL DESIGN NEEDS ONE. Ds is a ratio of determinants, so it is only a
    number about information if the prior it divides by is PROPER. On a sloppy
    model most of the prior's directions are near-null, and the ratio then
    measures the distance from unbounded rather than anything the candidate did.
    Measured on the TST joint fit 2026-09-04, with the prior taken from the fit's
    covariance alone: a reported gain of 4.7e7 per target, and predicted 95%
    intervals of 1.3e6 kJ/mol on dH_CO2* shrinking to 5.7e3 -- both figures
    outside the parameter's whole admissible range, so neither is an interval.
    The ranking was still usable and the magnitudes were not, which is a bad
    state for a table someone reads.

    WHY THE BOX IS THE RIGHT PRIOR AND NOT AN INVENTED ONE. The bounds are
    already in the specification and already published physical ceilings
    (`ACTIVATION_BOUNDS`, `DEFAULT_BOUNDS`); the fit is refused outside them. So
    a parameter is ALREADY asserted to lie in its box before any datum is seen,
    and a design that ignores that is claiming credit for information the
    project had at the start. This is the standard Bayesian information matrix
    of the MBDoE literature -- F_data + Sigma_prior^-1 (Chaloner & Verdinelli,
    Stat. Sci. 10(3) 1995, 10.1214/ss/1177009939; Franceschini & Macchietto,
    Chem. Eng. Sci. 63(19) 2008, 10.1016/j.ces.2007.11.034 sec. 3) -- with a
    maximum-entropy Gaussian matched to the bounds rather than a sigma anyone
    chose. It is also what keeps Eghtesadi & McAuley's leave-out honest: LO
    removes only what cannot be inverted, and the box bounds what remains.

    The consequence to expect, and it is the point rather than a disappointment:
    a target the data has not located inside its own box cannot show a large
    gain any more. That reads as the design failing and is the design reporting
    honestly.
    """
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    variance = (width[free] / (2 * BOX_PRIOR_Z)) ** 2
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError(
            "a design target's admissible range is zero-width or non-finite, "
            "so no proper prior can be formed from it; give the specification "
            "real bounds")
    return np.diag(1.0 / variance)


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
