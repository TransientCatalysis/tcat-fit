"""Joint multi-temperature fitting on the thermodynamic parameterisation: warm starts, tau, the fit itself and its audited covariance.

Split out of tcat_coox/campaign.py on 2026-09-08; that module's docstring is kept below for the record.

---

Multi-temperature fitting with thermodynamics as the parameterisation.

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

import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from tcat_kinetics import integrate as _int
from tcat_kinetics import mechanism as _mech_mod
from tcat_kinetics import thermo, waveform
from tcat_kinetics.data import LOG10_SCALE_BOUNDS
from tcat_kinetics.thermo_model import (  # noqa: F401 -- model-level constants, one definition
    ACTIVATION_BOUNDS, DEFAULT_BOUNDS, JOINT_PARAMETERISATIONS, LN10, LOG10_PR,
)
from tcat_kinetics.thermo_model import (  # noqa: F401 -- re-exported for callers that imported them from campaign
    JointThermoModel, _effective_gas, _validate_parents, at_observed, build, build_from_spec,
    spec_thermodynamics,
)
from . import derivcheck as _derivcheck
from . import fit as _fit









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
                                 if k in ("barrier_fraction", "log10_scale", "unseen")})
    # `unseen` is the TST start's cap; the Arrhenius start has no such argument, and
    # passing kwargs through unfiltered crashed every anchored Arrhenius fit (tcat-fit#13).
    return warm_start(model, fitted_log10k, temperature_K,
                      **{k: v for k, v in kwargs.items()
                         if k in ("ea_kJ", "assumed_dS", "fallback_dG_J", "log10_scale")})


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
    kinetic = [mech.steps[i] for i in model.kinetic_positions] if model.kinetic_positions else mech.steps
    for s, step in enumerate(kinetic):
        fwd = mech.constant_names[step["forward_index"]]
        if fwd in fitted_log10k:
            log10A[s] = fitted_log10k[fwd] + ea_kJ * 1000.0 / rt_ln10
        else:
            log10A[s] = 6.0

    # Parent-frame adsorbate dG's from whichever equilibrium constants the
    # per-temperature fit actually determined, by least squares over the
    # adsorbate ladder.
    rows, rhs = [], []
    g_gas = {name: thermo.gas_gibbs(name, temperature_K) for name in mech.gas}
    run_index = int(np.argmin([abs(r.temperature_K - temperature_K)
                               for r in model.runs]))
    for s, step in enumerate(mech.steps):
        if step["equilibrium_index"] is not None:
            # an equilibrated step's fitted K is its own ladder rung
            K_name = mech.constant_names[step["equilibrium_index"]] \
                if step["equilibrium_index"] < mech.n_constants else None
            if K_name not in fitted_log10k:
                continue
            log10_K = fitted_log10k[K_name]
        else:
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


_PHYSICAL_STEP = re.compile(r"^(log10A|Ea|dSact|dHact)_(k\d+'?)$")


def warm_start_from_parent(model, parent_model, theta_parent, *, lineage=None) -> np.ndarray:
    """A REDUCED joint model's start at its parent's joint optimum: the embedding point.

    Every physical parameter the child shares with the parent is copied by name,
    through `extensions.parameter_lineage` where the reduction renumbered a step
    (`k5` of the child was `k6` of the parent). An equilibrated step needs nothing:
    its K comes from the thermochemistry the two models share. A Briggs-Haldane
    constant is a RATIO of parent rate constants, so its (dH_Q, dS_Q) come from
    evaluating that ratio at every run temperature under the parent's optimum and
    regressing log10 Q against 1/T -- exact for a pure Arrhenius ratio, and within
    the gas tables' curvature otherwise. At this point the child reproduces the
    parent's residual in the limit, which is what lets a refit measure what the
    limit COSTS rather than where a cold multistart happened to land (the same
    rule as `tcat_reduce.network.Rewrite.warm_start`, in the other parameter space).
    """
    mech = model.mech
    if getattr(model, "inner", None) is not None or getattr(parent_model, "inner", None) is not None:
        # A child in energy-landscape coordinates (a quasi-steady species): both
        # models share the parent's step STRUCTURE, so the parent's point is
        # carried into structure coordinates and decomposed along the child's own
        # coordinates plus the directions its limits removed -- exact, the
        # embedding point (thermo_model.JointThermoModel.from_structure).
        theta = model.from_structure(parent_model.to_structure(theta_parent))
        return _clip_embedding(model, theta)
    lineage = dict(lineage if lineage is not None else
                   (mech.document.get("extensions") or {}).get("parameter_lineage") or {})
    parent_value = dict(zip(parent_model.names, np.asarray(theta_parent, dtype=float)))
    theta = default_start(model)
    matched = []
    for j, name in enumerate(model.names):
        m = _PHYSICAL_STEP.match(name)
        if m and m.group(2) in lineage and lineage[m.group(2)].get("kind") == "same":
            source = f"{m.group(1)}_{lineage[m.group(2)]['of'][0]}"
        else:
            source = name
        if source in parent_value:
            theta[j] = parent_value[source]
            matched.append(name)

    if model.q_names:
        # The parent's full slot vector at each run temperature, by name.
        p_names = tuple(parent_model.mech.constant_names) + tuple(parent_model.mech.derived_names)
        rt = mech.gas_constant * LN10
        iqh, iqs = model.q_slices()
        for q_index, q in enumerate(model.q_names):
            rule = lineage.get(q)
            if not rule or rule.get("kind") != "ratio":
                continue
            of = rule["of"]
            inv_t, log10_q = [], []
            for r, run in enumerate(parent_model.runs):
                k = np.asarray(parent_model.log10_constants(
                    np.asarray(theta_parent), run.temperature_K, parent_model.gas_terms[r]))
                by_name = dict(zip(p_names, k))
                if not all(o in by_name for o in of):
                    break
                inv_t.append(1.0 / run.temperature_K)
                log10_q.append(by_name[of[0]] - by_name[of[1]])
            if len(inv_t) < 2:
                continue
            # log10 Q = a - b/T  ->  dS_Q = a R ln10, dH_Q = b R ln10 (J/mol -> kJ/mol)
            b, a = np.polyfit(inv_t, log10_q, 1)
            theta[iqh.start + q_index] = -b * rt / 1000.0
            theta[iqs.start + q_index] = a * rt
            matched.append(q)
    return _clip_embedding(model, theta)


def _clip_embedding(model, theta):
    """Clip an EMBEDDING point to the box, and no further.

    The other warm starts pull a start 2% of the range inside every bound, which
    suits a start assembled from per-temperature estimates. An embedding point
    must not move: the child at it IS the parent in the limit, and moving a
    parameter sitting on its bound (the joint parent's scale at -1.5, CO2*'s
    pair at +50 / -250) is a different model. Measured 2026-09-29: the inward
    margin put the joint vanish(CO2*) child 1.25% above its parent where the
    limit is flat to 1e-13, and the gate rejected it. scipy only needs a
    FEASIBLE start (on the bound is feasible; TRF steps inside by 1e-10)."""
    return np.clip(np.asarray(theta, dtype=float), model.lower, model.upper)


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


#: How far below its transition-state anchor an UNSEEN constant is seeded when
#: the anchor fit left it above the anchor (decades). Its value is flat in the
#: fit either way; half a decade keeps the seed interior to dS# <= 0.
UNSEEN_ANCHOR_MARGIN = 0.5


def warm_start_tst(model, fitted_log10k: dict, temperature_K: float, *,
                   barrier_fraction: float = 0.5,
                   log10_scale: float = -3.5, unseen=()) -> np.ndarray:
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
    kinetic = [mech.steps[i] for i in model.kinetic_positions] if model.kinetic_positions else mech.steps
    forwards = [mech.constant_names[s["forward_index"]] for s in kinetic]
    missing = [n for n in forwards if n not in fitted_log10k]
    if missing:
        raise KeyError(f"the anchor carries no {missing}")

    theta = np.zeros(model.n_params)
    theta[ih] = borrowed[ih]
    theta[is_] = borrowed[is_]
    theta[iscale] = log10_scale

    # A constant the anchor fit could NOT see (its column refused by the guard, or
    # not identifiable -- `cli._unmeasured`) carries no information about its value, so where it sits above its anchor
    # it is seeded just below it rather than refused. Measured 2026-09-30: the
    # 186 C per-temperature fit left k5 (CO2 desorption) on its box ceiling at
    # 10^13.0, 0.02 decades above kT/h. A constant the data DID see above its
    # anchor is still refused below -- that is the finding this function exists
    # to surface.
    fitted_log10k = dict(fitted_log10k)
    for s_pos, n in enumerate(forwards):
        if n in unseen and n in fitted_log10k and float(fitted_log10k[n]) > anchors[s_pos] - UNSEEN_ANCHOR_MARGIN:
            fitted_log10k[n] = float(anchors[s_pos] - UNSEEN_ANCHOR_MARGIN)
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

    integrate, production = model.integrator()
    clean = _int.clean_surface(model.mech)
    ys = [jnp.asarray(r.y) for r in model.runs]
    obs = [jnp.asarray(r.observed) for r in model.runs]
    _, _, _, _, iscale = model.slices()

    def certificate(theta):
        worst = 0.0
        for i, run in enumerate(model.runs):
            k = 10.0 ** model.log10_constants(theta, run.temperature_K, model.gas_terms[i])
            _traj, w = integrate(k, ys[i], run.dt, clean)
            worst = max(worst, float(w))
        return worst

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
    _integrate, production = model.integrator()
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
    #: The integrator's convergence certificate at the optimum: the worst
    #: backward-Euler residual over EVERY run's trajectory. Until 2026-09-29 the
    #: joint path carried none, so a joint child could be accepted on a
    #: trajectory that solved nothing (fragile 47 on this path).
    newton_residual_max: float = None
    #: scipy's first-order optimality at the returned point (the scaled
    #: gradient's infinity norm), and how many winner restarts it took to stop
    #: improving. A child ratio below one means its parent stopped short of its
    #: own floor; this is the number that says whether a fit did.
    optimality: float = None
    n_restarts: int = 0
    #: Trial points the optimiser was refused because their trajectory was not a
    #: solution of the model (step rejection, fit_joint).
    rejected_steps: int = 0
    #: Linear constraints (the model's `constraint_names`) holding with equality at
    #: the optimum: the covariance is conditioned on them, as a parameter at its bound.
    active_constraints: list = field(default_factory=list)
    #: How the descent that produced the reported optimum stopped
    #: (`fit.descent_record`): the winning start's least_squares, its trust-constr
    #: polish, or the last restart that improved it (`restart_round`).
    descent: dict = field(default_factory=dict)

    def stderr(self, tau: float = 1.0) -> np.ndarray:
        """Marginal errors, inflated by the residual autocorrelation time.

        Least squares counts every 50 ms sample as independent evidence;
        measured on this campaign the residual decorrelates over ~20 samples,
        so honest errors are sqrt(tau) wider. Callers pass the tau they
        measured, because it is a property of the data, not of this module.
        """
        return np.sqrt(np.clip(np.diag(self.covariance), 0, np.inf) * tau)


#: Winner restarts, and the relative cost gain below which they stop. Three
#: rounds at half the budget each; the loop ends early when a round gains
#: less than the tolerance or declines.
RESTART_ROUNDS = 3
RESTART_STOP_RTOL = 1e-4


#: A linear constraint whose slack at the optimum is below this (in its own units,
#: kJ/mol for a reverse barrier) is ACTIVE: held with equality.
CONSTRAINT_ACTIVE_TOL = 1e-3

#: A trust-region optimum within this of a linear constraint (kJ/mol) is polished
#: under trust-constr, which then puts it ON the constraint when that is optimal.
CONSTRAINT_POLISH_SLACK = 1.0


def _project_feasible(x0, lower, upper, A, b):
    """The nearest point to x0 (in box-scaled distance) satisfying A x >= b inside the box."""
    from scipy.optimize import minimize

    w = np.maximum(np.asarray(upper) - np.asarray(lower), 1e-12)
    if np.all(A @ x0 >= b - 1e-12):
        return np.asarray(x0, dtype=float)
    res = minimize(lambda x: float(np.sum(((x - x0) / w) ** 2)), np.clip(x0, lower, upper),
                   jac=lambda x: 2.0 * (x - x0) / w ** 2, method="SLSQP",
                   bounds=list(zip(lower, upper)),
                   constraints=[{"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A}],
                   options={"ftol": 1e-14, "maxiter": 500})
    x = np.clip(res.x, lower, upper)
    if not np.all(A @ x >= b - 1e-8):
        raise ValueError("no point inside the parameter box satisfies the model's linear constraints "
                         f"(worst violation {float(np.min(A @ x - b)):.3g})")
    return x


def _constrained_least_squares(residual_np, jac_np, x0, lower, upper, A, b, max_nfev):
    """Least squares under box bounds and linear inequalities A x >= b: scipy's
    trust-constr on 0.5 |r|^2 in box-scaled coordinates, with the Gauss-Newton
    Hessian (the constraints are linear, so they add no curvature). A trial point
    whose residual is not finite -- a non-solution, under step rejection -- reads
    as a very large cost, so its step is refused. Returns what `least_squares`
    would: x, fun, jac, cost, optimality, success, message."""
    from types import SimpleNamespace
    from scipy.optimize import Bounds, LinearConstraint, minimize

    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    w = np.maximum(upper - lower, 1e-12)
    to_x = lambda z: lower + w * z
    cache = {}

    def evaluate(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            r = residual_np(to_x(z))
            cache[key] = r
        return cache[key]

    # The objective is normalised to 1 at the start and the interior-point barrier
    # starts small. Measured 2026-09-30: with 0.5 |r|^2 ~ 5e-5 against trust-constr's
    # default initial barrier of 0.1, the solver minimised the BARRIER, walked every
    # parameter to the centre of its box, and reported R2 -1 as converged.
    z0 = np.clip((np.asarray(x0, dtype=float) - lower) / w, 0.0, 1.0)
    r0 = residual_np(to_x(z0))
    norm = max(0.5 * float(r0 @ r0), 1e-300) if np.isfinite(r0).all() else 1.0

    def fun(z):
        r = evaluate(z)
        return 0.5 * float(r @ r) / norm if np.isfinite(r).all() else 1e30

    def grad(z):
        r = evaluate(z)
        if not np.isfinite(r).all():
            return np.zeros_like(z)
        return (np.asarray(jac_np(to_x(z))).T @ r) * w / norm

    def hess(z):
        Jz = np.asarray(jac_np(to_x(z))) * w
        return Jz.T @ Jz / norm

    res = minimize(fun, z0, jac=grad, hess=hess, method="trust-constr",
                   bounds=Bounds(np.zeros_like(z0), np.ones_like(z0)),
                   constraints=[LinearConstraint(A * w, b - A @ lower, np.inf)],
                   options={"maxiter": int(max_nfev), "gtol": 1e-10, "xtol": 1e-12, "verbose": 0,
                            "initial_barrier_parameter": 1e-8, "initial_tr_radius": 0.05})
    x = np.clip(to_x(res.x), lower, upper)
    r = residual_np(x)
    return SimpleNamespace(x=x, fun=r, jac=np.asarray(jac_np(x)), cost=0.5 * _fit._parallel.sum_of_squares(r),
                           optimality=float(res.optimality), success=res.status in (1, 2),
                           message=f"trust-constr: {res.message}", status=res.status,
                           nfev=int(getattr(res, "nfev", 0) or 0))


def _condition_on(cov, A):
    """A Gaussian covariance conditioned on A theta being held fixed: the linear-
    constraint form of a parameter at its bound. Only the finite block is touched,
    and a constraint row that reaches a non-finite entry is left out."""
    cov = np.array(cov, dtype=float)
    finite = np.isfinite(np.diag(cov)) & np.isfinite(cov).all(axis=1)
    rows = [a for a in A if np.all(a[~finite] == 0.0) and np.any(a[finite] != 0.0)]
    if not rows:
        return cov
    Af = np.vstack(rows)[:, finite]
    S = cov[np.ix_(finite, finite)]
    K = S @ Af.T @ np.linalg.pinv(Af @ S @ Af.T)
    cov[np.ix_(finite, finite)] = S - K @ Af @ S
    return cov


def _joint_problem(model, full0, free_positions):
    """The joint residual over the free parameters, its Jacobian, the certificate
    and the linear constraints, built from picklable inputs so a worker can
    rebuild what `fit_joint`'s closures hold (`parallel.map_units`)."""
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace

    integrate, production = model.integrator()
    clean = _int.clean_surface(model.mech)
    ys = [jnp.asarray(r.y) for r in model.runs]
    obs = [jnp.asarray(r.observed) for r in model.runs]
    _, _, _, _, iscale = model.slices()

    def certificate(theta):
        worst = 0.0
        for i, run in enumerate(model.runs):
            k = 10.0 ** model.log10_constants(theta, run.temperature_K, model.gas_terms[i])
            _traj, w = integrate(k, ys[i], run.dt, clean)
            worst = max(worst, float(w))
        return worst

    def full_residual(theta):
        parts = []
        scale = 10.0 ** theta[iscale]
        for i, run in enumerate(model.runs):
            k = 10.0 ** model.log10_constants(theta, run.temperature_K,
                                              model.gas_terms[i])
            parts.append(at_observed(
                run, scale * production(k, ys[i], run.dt, clean, "CO2")) - obs[i])
        return jnp.concatenate(parts)

    # The residual AND the certificate from ONE integration per run. Until
    # 2026-10-17 `residual_np` integrated every run for the residual and again
    # through `integrate` for the certificate: half of every evaluation
    # (WALLTIME-FLOOR-2026-10-16.md). `production(..., with_certificate=True)` is
    # proven bit-identical to both calls on every compile path
    # (tcat-kinetics tests/test_production_certificate.py), so the same
    # arithmetic as `full_residual` + `certificate`, in the same order.
    def full_residual_and_certificate(theta):
        parts = []
        worst = 0.0
        scale = 10.0 ** theta[iscale]
        for i, run in enumerate(model.runs):
            k = 10.0 ** model.log10_constants(theta, run.temperature_K,
                                              model.gas_terms[i])
            trace, w = production(k, ys[i], run.dt, clean, "CO2", with_certificate=True)
            parts.append(at_observed(run, scale * trace) - obs[i])
            worst = max(worst, float(w))
        return jnp.concatenate(parts), worst

    n_residual = int(sum(o.shape[0] for o in obs))
    obs_dtype = np.result_type(*[np.asarray(o).dtype for o in obs])
    held_vec = jnp.asarray(full0)
    free_idx = jnp.asarray(free_positions)

    def pack(free):
        return held_vec.at[free_idx].set(jnp.asarray(free))

    residual = lambda free: full_residual(pack(free))
    jac = jax.jit(jax.jacfwd(residual))
    jac_np = lambda v: np.asarray(jac(jnp.asarray(v)))
    rejected = [0]
    start_point = [None]

    # STEP REJECTION on non-solutions. A trust-region step does not know whether
    # the model can be solved where it lands, and where it cannot the residual is
    # not a residual of the model. Measured 2026-09-30: the joint saturated-surface
    # child walked from a certificate of 3e-11 to one of 7e11, at a point where no
    # integrator and no Newton budget finds a solution (SDIRK2 and backward Euler,
    # 20x20 to 60x120) -- the optimiser's doing, not the chemistry's. A trial point
    # whose trajectory fails the certificate returns a NON-FINITE residual, which
    # scipy's trust-region method already treats as a failed step (it shrinks the
    # radius and retries); a large finite stand-in was tried first and broke its
    # scaling. The search stays where the model is solvable; admissible points
    # are untouched.
    # The START is never refused -- an embedding point may itself be a
    # non-solution, and the optimiser must be allowed to leave it; the minimum
    # is still taken over admissible ENDPOINTS only.
    feasible = [None]                                  # set below when the model carries constraints

    def residual_np(v):
        v = np.asarray(v)
        at_start = start_point[0] is not None and np.array_equal(v, start_point[0])
        if not at_start and feasible[0] is not None and not feasible[0](v):
            rejected[0] += 1                           # outside the linear constraints: a failed step
            return np.full(n_residual, np.nan, dtype=obs_dtype)   # never integrated: its value was discarded
        r, c = full_residual_and_certificate(pack(jnp.asarray(v)))
        r = np.asarray(r)
        if at_start or (np.isfinite(c) and c <= _int.NEWTON_ADMISSIBLE):
            return r
        rejected[0] += 1
        return np.full_like(r, np.nan)

    # LINEAR CONSTRAINTS (the model's reverse barriers, 2026-09-30): restricted to
    # the free parameters, a held one moving to the right-hand side; every start is
    # projected onto the feasible set, and the fit runs under trust-constr.
    constraints = None
    if getattr(model, "constraint_A", None) is not None and len(model.constraint_A):
        A_full, b_full = np.asarray(model.constraint_A, dtype=float), np.asarray(model.constraint_b, dtype=float)
        held_positions = [i for i in range(model.n_params) if i not in free_positions]
        A_c = A_full[:, free_positions]
        b_c = b_full - (A_full[:, held_positions] @ np.asarray(full0)[held_positions] if held_positions else 0.0)
        constraints = (A_c, b_c)
        feasible[0] = lambda v: bool(np.all(A_c @ v >= b_c - 1e-9))

    return SimpleNamespace(certificate=certificate, pack=pack, residual=residual,
                           residual_np=residual_np, jac_np=jac_np, rejected=rejected,
                           start_point=start_point, feasible=feasible, constraints=constraints)


def _descend_joint_start(problem, unit):
    """One joint multistart descent (and its constrained polish) as a unit:
    ("ok", (sol, method, certificate), rejected) or ("error", why, rejected),
    where `rejected` counts the steps this descent alone refused."""
    from scipy import optimize

    start, lower, upper, max_nfev = unit
    before = problem.rejected[0]
    problem.start_point[0] = np.asarray(start, dtype=float)
    constraints = problem.constraints
    try:
        # The trust-region fit, with an infeasible trial point refused like a
        # non-solution: interior optima are unchanged. Only when a constraint
        # ends near its bound is the point polished under trust-constr --
        # which from a FLAT start stops at once (R2 -1, measured 2026-09-30),
        # so it is never the first solver.
        sol = optimize.least_squares(problem.residual_np, start, jac=problem.jac_np,
                                     bounds=(lower, upper),
                                     x_scale="jac", max_nfev=max_nfev)
        # Exactly rounded in the process that solved, before any comparison
        # (parallel.sum_of_squares): scipy's own is a BLAS dot product.
        sol.cost = 0.5 * _fit._parallel.sum_of_squares(sol.fun)
        method = "least_squares"
        if constraints is not None and np.isfinite(sol.cost) and \
                np.min(constraints[0] @ sol.x - constraints[1]) < CONSTRAINT_POLISH_SLACK:
            polished = _constrained_least_squares(problem.residual_np, problem.jac_np, sol.x,
                                                  lower, upper, *constraints, max_nfev)
            if np.isfinite(polished.cost) and polished.cost <= sol.cost:
                sol, method = polished, "trust-constr"
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return "error", f"{type(exc).__name__}: {exc}", problem.rejected[0] - before
    cert = (problem.certificate(problem.pack(sol.x)) if np.isfinite(sol.cost) else float("nan"))
    return "ok", (sol, method, cert), problem.rejected[0] - before


def fit_joint(model, x0, *, n_multistart=2, max_nfev=600,
              seed_label="joint-thermo", pins=None, guards=True) -> JointFitResult:
    """Fit the campaign jointly. Multistart around x0, crc32-seeded.

    `descend_joint(...)` followed by `.guard()`, in one call. The split exists
    for the tool's start FAMILIES: `cli._fit_joint` descends each family and
    guards only the one it keeps, where it used to guard both and discard the
    loser's audit, covariance, rise test and geometry (measured 2026-10-16 on
    notebook 03's joint TST fit: one guard pass is ~85 s of 1462 s, and the
    losing family's was one of four). The jitter probe's descents stay guarded,
    because the guards' OUTPUTS -- rank, held set, verdicts -- are what it
    compares.

    ``guards=False`` returns the point and the residual only -- no winner
    polish, no derivative audit, no covariance, no rise test, no geometry --
    with every interval ABSENT (infinite stderr, `jacobian_source` "skipped").
    For scoring a reduction candidate by its residual, where the winner is
    refitted with the guards on before anything reads an interval: measured
    on the per-temperature path, the guards are what makes a fit cost 84 s a
    temperature (handoff section 3, PI 2026-09-28).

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
    descent = descend_joint(model, x0, n_multistart=n_multistart, max_nfev=max_nfev,
                            seed_label=seed_label, pins=pins, polish=guards)
    return descent.guard() if guards else descent.unguarded()


def descend_joint(model, x0, *, n_multistart=2, max_nfev=600,
                  seed_label="joint-thermo", pins=None, polish=True) -> "JointDescent":
    """`fit_joint`'s descents and, with ``polish``, its restart-at-winner rounds,
    stopping before any guard: the best admissible point with its residual and
    Jacobian, and what `JointDescent.guard()` needs to finish the fit.

    ``polish=False`` is the ``guards=False`` scoring path, which has never
    restarted at its winner; it stays that way so a reduction's scores do not
    move. Raises RuntimeError when no start reaches an admissible point, exactly
    as `fit_joint` always has.
    """
    import jax
    import jax.numpy as jnp
    from scipy import optimize

    held = dict(pins or {})
    unknown = sorted(set(held) - set(model.names))
    if unknown:
        raise KeyError(f"cannot pin {unknown}: this model has {list(model.names)}")
    full0 = np.asarray(x0, dtype=float).copy()
    for name, value in held.items():
        full0[model.names.index(name)] = float(value)
    free_positions = [i for i, n in enumerate(model.names) if n not in held]

    # The residual, Jacobian, certificate and constraints (`_joint_problem`, which
    # a worker process rebuilds from the same picklable inputs).
    problem_args = (model, full0, free_positions)
    problem = _joint_problem(*problem_args)
    certificate, pack, residual = problem.certificate, problem.pack, problem.residual
    residual_np, jac_np = problem.residual_np, problem.jac_np
    rejected_steps, start_point, feasible = problem.rejected, problem.start_point, problem.feasible
    _, _, _, _, iscale = model.slices()

    lower, upper = model.lower[free_positions], model.upper[free_positions]
    n_free = len(free_positions)
    rng = np.random.default_rng(zlib.crc32(seed_label.encode()))
    scale_jitter = 0.05 * (upper - lower)
    starts = [full0[free_positions]]
    while len(starts) < n_multistart:
        starts.append(np.clip(starts[0] + rng.normal(0, 1, n_free)
                              * scale_jitter, lower, upper))
    constraints = problem.constraints
    if constraints is not None:
        # every start is projected onto the feasible set (see `_joint_problem`)
        starts = [_project_feasible(s_, lower, upper, *constraints) for s_ in starts]

    certify = lambda free: certificate(pack(jnp.asarray(free)))
    admissible = lambda c: np.isfinite(c) and c <= _int.NEWTON_ADMISSIBLE
    best, costs, refused, errors = None, [], [], []
    descent = {}
    # The starts are independent descents: run concurrently (`parallel`), then
    # reduced here IN START ORDER, exactly as the serial loop did. Each unit
    # reports the steps it rejected; their sum is the counter the serial loop
    # accumulated.
    outcomes = _fit._parallel.map_units(
        _descend_joint_start, [(start, lower, upper, max_nfev) for start in starts],
        setup=_joint_problem, setup_args=problem_args, problem=problem)
    rejected_steps[0] = sum(rejected for _kind, _payload, rejected in outcomes)
    for i, (kind, payload, _rejected) in enumerate(outcomes):
        if kind == "error":
            costs.append(float("nan"))
            errors.append(f"start {i}: {payload}")
            continue
        sol, method, cert = payload
        # The cost a winner is chosen by, and the one reported: exactly rounded,
        # so it does not depend on which process evaluated it (sum_of_squares).
        sol.cost = 0.5 * _fit._parallel.sum_of_squares(sol.fun)
        costs.append(float(sol.cost))
        if not np.isfinite(sol.cost):
            continue
        if not admissible(cert):
            refused.append((cert, i))
            continue
        if best is None or sol.cost < best.cost:
            best = sol
            descent = _fit.descent_record(sol, max_nfev, method, start=i)
    if best is None:
        if refused:
            raise RuntimeError(
                f"all {len(starts)} joint-fit starts reached INADMISSIBLE trajectories (worst "
                f"Newton residual at best {min(c for c, _i in refused):.3g} against "
                f"{_int.NEWTON_ADMISSIBLE:g}): they are not solutions of the model, and their "
                "cost is not evidence about the parameters")
        raise RuntimeError(f"all {len(starts)} joint-fit starts failed:\n  " + "\n  ".join(errors))

    state = JointDescent(
        model=model, best=best, costs=costs, n_starts=len(starts), refused=refused,
        descent=descent, rejected_steps=rejected_steps, held=held,
        free_positions=free_positions, lower=lower, upper=upper, constraints=constraints,
        residual=residual, residual_np=residual_np, pack=pack, certificate=certificate,
        problem=problem, problem_args=problem_args)
    if not polish:
        return state

    # Restart at the winner (trust-region re-expansion; the same measured
    # 5-18% under-convergence as the axial fitters) -- and AGAIN while it
    # keeps paying. One restart was the rule until 2026-09-29, and notebook 5
    # measured its cost: the 19-parameter joint parent's children refitted to
    # 0.53 of its residual, i.e. the parent had stopped far short of its own
    # basin floor and every rung's ratio was read against a number that was
    # not the floor. A restart loop is the cheap half of the cure; the number
    # of rounds and the final first-order optimality are recorded so a reader
    # can see whether the fit stopped or was stopped.
    declines = []
    n_restarts = 0
    for _round in range(RESTART_ROUNDS if constraints is None else 0):
        # (an unconstrained polish would leave the constrained feasible set)
        polish = _fit.restart_at_winner(residual_np, best.x, jac_np,
                                        (lower, upper),
                                        max(max_nfev // 2, 50),
                                        log=declines.append)
        if polish is None or polish.cost > best.cost:
            break
        if not admissible(certify(polish.x)):
            declines.append("restart reached an inadmissible trajectory; kept the admissible winner")
            break
        gain = (best.cost - polish.cost) / max(best.cost, 1e-300)
        best = polish
        n_restarts += 1
        descent = _fit.descent_record(polish, max(max_nfev // 2, 50), "least_squares",
                                      restart_round=n_restarts)
        if gain < RESTART_STOP_RTOL:
            break

    state.best, state.descent, state.declines, state.n_restarts = best, descent, declines, n_restarts
    return state


@dataclass
class JointDescent:
    """Where `descend_joint` stopped: the best admissible point and the pieces a
    guard pass reads. `guard()` is the rest of `fit_joint`; `unguarded()` is its
    ``guards=False`` result. Neither changes the point: a caller may descend
    several starts, pick one by `rss` and `jacobian_was_finite`, and guard that
    one alone, and the guarded result is bit for bit what `fit_joint` returns.
    """

    model: object
    best: object                #: scipy's result at the best admissible point
    costs: list
    n_starts: int
    refused: list
    descent: dict
    rejected_steps: list        #: the fitter's live counter, read when a result is built
    held: dict
    free_positions: list
    lower: np.ndarray
    upper: np.ndarray
    constraints: object
    residual: object = field(repr=False)        #: JAX residual over the free vector
    residual_np: object = field(repr=False)     #: numpy, with step rejection
    pack: object = field(repr=False)
    certificate: object = field(repr=False)
    declines: list = field(default_factory=list)
    n_restarts: int = 0
    #: `_joint_problem(*problem_args)` and its arguments: what a worker rebuilds
    #: so the guards' evaluations can run in the pool (`parallel.evaluator`).
    problem: object = field(default=None, repr=False)
    problem_args: tuple = ()

    @property
    def rss(self) -> float:
        return _fit._parallel.sum_of_squares(self.best.fun)

    @property
    def jacobian_was_finite(self) -> bool:
        return bool(np.isfinite(np.asarray(self.best.jac)).all())

    def _per_run_r2(self, resid) -> list:
        out, pos = [], 0
        ssq = _fit._parallel.sum_of_squares
        for run in self.model.runs:
            m = len(run.observed)
            r, o = resid[pos:pos + m], np.asarray(run.observed)
            pos += m
            out.append(1.0 - ssq(r) / ssq(o - o.mean()))
        return out

    def unguarded(self) -> JointFitResult:
        import jax.numpy as jnp

        model, best = self.model, self.best
        resid = best.fun
        theta_full = np.asarray(self.pack(best.x))
        cov = np.full((model.n_params, model.n_params), np.nan)
        return JointFitResult(
            theta=theta_full, covariance=cov, names=model.names,
            pinned={n_: float(v) for n_, v in sorted(self.held.items())},
            per_run_r2=self._per_run_r2(resid), rss=_fit._parallel.sum_of_squares(resid),
            n_points=len(resid),
            converged=bool(best.success), message=str(best.message),
            descent=self.descent,
            newton_residual_max=self.certificate(jnp.asarray(theta_full)),
            optimality=float(best.optimality),
            n_starts_tried=self.n_starts, start_costs=self.costs, rejected_steps=self.rejected_steps[0],
            jacobian_was_finite=self.jacobian_was_finite,
            jacobian_source="skipped", derivative_audit={"verdict": "skipped"},
            beyond_linearization=[True] * model.n_params, direction_rises=[],
            geometry={"free": [], "refused_by_guard": [], "null_columns": [],
                      "flat_directions": [], "note": "guards skipped: a scoring fit, no intervals"},
            direction_half_widths=[])

    def guard(self) -> JointFitResult:
        import jax.numpy as jnp

        model, best = self.model, self.best
        free_positions, lower, upper = self.free_positions, self.lower, self.upper
        n_free = len(free_positions)
        resid = best.fun
        n = len(resid)
        s2 = _fit._parallel.sum_of_squares(resid) / max(n - n_free, 1)
        jac = np.asarray(best.jac)
        jac_finite = bool(np.isfinite(jac).all())
        # The guards' evaluations go through the same pool as the descents.
        evaluate = (None if self.problem is None else
                    _fit._parallel.evaluator(_joint_problem, self.problem_args, self.problem))
        audit = _derivcheck.audit_jacobian(self.residual_np, np.asarray(best.x), jac,
                                           evaluate=evaluate)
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
            self.residual_np, np.asarray(best.x), audit.jacobian, s2, at_bounds=active,
            unusable_extra=refused_columns, evaluate=evaluate)
        beyond_free = beyond_free | unquadratic

        # The joint manifold, same single determination -- see
        # `derivcheck.solution_geometry`. Named against the FREE positions, because
        # a geometry indexed against a different set than the covariance it
        # describes is the defect it exists to prevent.
        geometry = _derivcheck.solution_geometry(
            audit.jacobian, s2, [model.names[i] for i in free_positions],
            unusable_extra=refused_columns, at_bounds=active,
            theta=np.asarray(best.x), lower=lower, upper=upper)
        # The exact Hessian against the Gauss-Newton one, per live direction (see
        # fit._curvature_report and derivcheck.curvature_certificate).
        curvature = _fit._curvature_report(self.residual, self.pack, np.asarray(best.x),
                                           audit.jacobian, s2,
                                           [model.names[i] for i in free_positions],
                                           refused_columns, active)
        if artifact.any():
            cov_free[artifact, :] = 0.0
            cov_free[:, artifact] = 0.0
            for index in np.where(artifact)[0]:
                cov_free[index, index] = np.inf
        # Scatter back to full length so a pinned fit reports the same SHAPE as an
        # unpinned one and a held parameter reads as zero uncertainty rather than
        # as missing -- which is what lets the two be compared row by row.
        active_constraints = []
        if self.constraints is not None:
            slack = self.constraints[0] @ np.asarray(best.x) - self.constraints[1]
            on = [i for i, v in enumerate(slack) if v < CONSTRAINT_ACTIVE_TOL]
            active_constraints = [model.constraint_names[i] for i in on]
            if on:
                cov_free = _condition_on(cov_free, self.constraints[0][on])
        cov = np.zeros((model.n_params, model.n_params))
        cov[np.ix_(free_positions, free_positions)] = cov_free
        beyond = np.zeros(model.n_params, dtype=bool)
        beyond[free_positions] = beyond_free
        theta_full = np.asarray(self.pack(best.x))

        return JointFitResult(
            theta=theta_full, covariance=cov, names=model.names,
            pinned={n_: float(v) for n_, v in sorted(self.held.items())},
            per_run_r2=self._per_run_r2(resid), rss=_fit._parallel.sum_of_squares(resid), n_points=n,
            converged=bool(best.success),
            message="; ".join([str(best.message)] + self.declines),
            n_starts_tried=self.n_starts, start_costs=self.costs, rejected_steps=self.rejected_steps[0],
            jacobian_was_finite=jac_finite,
            jacobian_source=audit.jacobian_source,
            derivative_audit={**audit.as_dict(), "curvature": curvature},
            beyond_linearization=[bool(v) for v in beyond],
            direction_rises=direction_rises,
            geometry=geometry,
            direction_half_widths=direction_half_widths,
            newton_residual_max=self.certificate(jnp.asarray(theta_full)),
            optimality=float(best.optimality),
            n_restarts=self.n_restarts,
            active_constraints=active_constraints,
            descent=self.descent,
        )


