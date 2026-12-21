"""`tcat-fit`: the CLI, split out of a campaign's tools module on 2026-09-08 by call graph --
every name here is reachable from this tool's registration and no other tool's.

It is checked black-box against the hub's declaration:

    tcat-conform tcat-fit --as tcat-fit

The contract obligations -- exactly one artifact id on stdout, deterministic
ids, `--dry-run` that writes nothing, atomic commit, a provenance record -- are
carried by the SDK's `Tool`. What is left here is the three things only this
tool knows: its flags, which of them enter the hash, and what to write.
"""

from __future__ import annotations
import argparse
import dataclasses
import functools
import json
from pathlib import Path
import numpy as np
from tcat_fit import __version__  # noqa: E402
from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point
from tcat_tool.sdk.ensemble import Ensemble
from . import axial_fit as axial_fit_mod, fit as fitting, product
from . import simultaneous as simultaneous_mod
from . import solver_plugins
from . import simultaneous_differential as simdiff_mod
from . import probe as _probe
from . import starts as _starts
from tcat_kinetics import data, integrate as _int, mechanism as mech_mod
from tcat_tool.sdk import short_name
from tcat_kinetics.data import CENSORING_TREATMENTS, FIT_CHANNELS

#: This repository, stamped into every record this tool writes (not hashed:
#: the identity is the source digest; this says where that source lives).
SPOKE = "tcat-fit"
from tcat_kinetics.thermo_model import build_from_spec, spec_thermodynamics
from .joint import (UNSEEN_ANCHOR_MARGIN, default_start, descend_joint, fit_joint, measure_tau,
                    scale_centre, warm_start_for, warm_start_from_parent)


MODEL_FAMILY = "microkinetic"


#: The one uncertainty method this tool implements. The registry declares others;
#: stamping one of them on a Laplace draw would label an asymptotic approximation a
#: sampled posterior.
METHODS = ("laplace",)

#: Solver names the library keeps (for reproducibility of what was minted under
#: them) and the tool refuses, each with the reason.
RETIRED_SOLVERS = {
    "backward-euler-damped-6x6": (
        "is the retired 6+6 Newton budget, which left most trajectories at fitted "
        "constants unconverged; use backward-euler-damped-20x20 or the default"),
    **{name: f"was {why}, and is reserved but no longer implemented"
       for name, why in axial_fit_mod.REMOVED_SOLVERS.items()},
}

#: `rtol` is read by the error-controlled bed only, and this is its default there.
RTOL_DEFAULT = 1e-8


def _fit_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=MODEL_FAMILY,
                   help="model FAMILY from the hub's `models` registry (only "
                        f"{MODEL_FAMILY!r} is implemented). Which mechanism is fitted "
                        "comes from input 0, not from here")
    p.add_argument("--method", default="laplace",
                   help="uncertainty method (only 'laplace' is implemented: a draw from "
                        "the Laplace covariance at the optimum)")
    p.add_argument("--solver", default=None,
                   help="the integrator; its name is part of the artifact id. "
                        "Gradientless specifications (no reactor block): "
                        "sdirk2-damped-20x40 (default), sdirk2-gated-20x40 (the same "
                        "scheme with each Newton phase stopped at convergence), "
                        "backward-euler-damped-20x20; EXPERIMENTAL: "
                        "kvaerno3-diffrax-rtol1e-3 and collocation-simultaneous. "
                        "Bed specifications: backward-euler-damped (default, first order, "
                        "every start and trial step gated on its certificate), "
                        "backward-euler-gated-20x20 (the same bed with its surface "
                        "Newton solve run to convergence, at most 20 + 20), kvaerno5-diffrax "
                        "(error-controlled, tolerance --rtol; the choice for numbers to "
                        "quote; needs the adaptive extra), EXPERIMENTAL: "
                        "collocation-simultaneous (conservative bed only)")
    p.add_argument("--rtol", type=float, default=None,
                   help="relative tolerance of the error-controlled bed solver "
                        f"(kvaerno5-diffrax only; default {RTOL_DEFAULT:g}); refused "
                        "elsewhere")
    p.add_argument("--dt", type=float, default=0.05,
                   help="integration timestep in seconds")
    p.add_argument("--multistart", type=int, default=8,
                   help="number of optimiser starts for the anchor run (other runs "
                        "get half, at least two)")
    p.add_argument("--max-nfev", type=int, default=600,
                   help="maximum residual evaluations per start")
    p.add_argument("--censoring", default="ignore",
                   choices=CENSORING_TREATMENTS,
                   help="how to score a point whose observation is a bound. "
                        "ignore treats the bound as an exact measurement, which "
                        "is what least squares does and what biases the fit "
                        "toward it. one_sided penalises only predictions ABOVE "
                        "the bound, which is what the datum actually asserts")


def _fit_name(_args, inputs) -> str:
    """Name a campaign fit after the campaign, not after its first input.

    The SDK's default is the first input's name, which for a five-temperature
    fit reads `fit-<campaign>-run1-<temperature>-...` -- an id that names one run and holds
    all five. The longest shared prefix of the inputs is the campaign.
    """
    stems = [i.split("-20")[0] for i in inputs]
    parts = [s.split("-") for s in stems]
    shared = []
    for group in zip(*parts):
        if len(set(group)) != 1:
            break
        shared.append(group[0])
    # Drop the tool prefix the inputs carry (conc-, canon-), keep the rest.
    if shared and shared[0] in ("conc", "canon", "fit"):
        shared = shared[1:]
    return short_name("-".join(shared) + "-campaign") if shared else "campaign"


def _fit_hashed(args, params: dict) -> dict:
    """Every flag that changes the numbers, and nothing that does not.

    `--dt`, `--multistart` and `--max-nfev` ARE hashed even though they look
    like effort knobs. They are not: the timestep sets the discretisation error,
    and the start count and evaluation budget decide which local optimum is
    found. Two fits differing in any of them can return different rate
    constants, so they must be different artifacts.
    """
    out = dict(params)
    out.setdefault("model", args.model)
    out.setdefault("method", args.method)
    # `solver` is hashed ONLY when named, because its default differs by path:
    # the bed's is `backward-euler-damped`, the gradientless step's is the
    # 20x20 Newton budget. A single argparse default cannot be right for both,
    # and baking one into the hash made every gradientless fit record a solver
    # name its own branch then ignored -- one computation reachable under
    # several ids. Canonicalising the default away is the `start=best` and
    # `channels=co2` treatment: unspecified and explicitly-default are one
    # computation under one id, per path.
    if args.solver is not None:
        out.setdefault("solver", args.solver)
    # A plugin solver (`plugin:<name>`, contract 0.12.0) is hashed in its pinned
    # spelling, `plugin:<name>@<version>+<digest8>`: the name alone would give two
    # installs of different code one artifact id (fragile 2).
    if solver_plugins.is_plugin(out.get("solver")):
        try:
            out["solver"] = solver_plugins.canonical(out["solver"])
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
    # `rtol` is read by one solver only (kvaerno5-diffrax on the bed), so it is
    # hashed only when passed, its default spelling canonicalised away, and refused
    # on every path that does not read it (`_check_reads`).
    if args.rtol is not None:
        out.setdefault("rtol", args.rtol)
    if "rtol" in out and float(out["rtol"]) == RTOL_DEFAULT:
        del out["rtol"]
    out.setdefault("dt", args.dt)
    out.setdefault("multistart", args.multistart)
    out.setdefault("max_nfev", args.max_nfev)
    # Hashed: the two treatments differ wherever a prediction can fall below the
    # bound, so they are different computations and must not collide.
    out.setdefault("censoring", args.censoring)
    # `scale` (contract 0.10.0): hashed when passed, `fitted` canonicalised away; a
    # number is hashed in one spelling so `-3.5` and `-3.50` are one computation.
    if out.get("scale") == "fitted":
        del out["scale"]
    elif "scale" in out and out["scale"] != "physical":
        try:
            out["scale"] = repr(float(out["scale"]))
        except (TypeError, ValueError):
            pass                                   # refused, naming the field, in _fit
    # `start` arrives only when named (there is no argparse flag for it), so
    # unlike every parameter above it is absent by default. Canonicalise the
    # default AWAY rather than in, so `--param start=best` and omitting it are
    # one computation under one id -- and so the fits already minted without
    # it keep their ids. Hashing the two spellings differently would fork the
    # cache for identical work, which is the same class of bug as the reverse
    # (one id for two computations), just cheaper.
    if out.get("start") == "best":
        del out["start"]
    # `jitter_probe` (contract 0.7.0) is hashed when it runs: it adds a block to
    # the report and may mark the run stochastic. 0 and absent are one
    # computation under one id, so every fit minted before it keeps its id.
    if "jitter_probe" in out and int(out["jitter_probe"] or 0) == 0:
        del out["jitter_probe"]
    # `bounds` (contract 0.11.0) is hashed in ONE spelling -- sorted names, floats by
    # repr -- so two orderings or `-120` vs `-120.0` are one computation under one
    # id. A spelling that does not parse is left as given and refused, naming the
    # field, in `_passed_bounds`.
    if "bounds" in out:
        try:
            out["bounds"] = _canonical_bounds(out["bounds"])
        except (TypeError, ValueError):
            pass
    # `channels` is hashed only when passed, and the default spelling is removed
    # so an explicit channels=co2 and an unstated one are the SAME computation
    # under the same id -- exactly the start=best canonicalisation. It is not
    # setdefault-ed, because adding a key to every parameters dict would silently
    # re-key every previously minted fit artifact.
    if out.get("channels") == "co2":
        del out["channels"]
    # `bed_start` (contract 0.14.0) follows the same rule: `clean` is what every
    # bed fit before it computed, so its spelling is removed and those ids stand.
    if out.get("bed_start") == "clean":
        del out["bed_start"]
    # `weighting` closes a hash-completeness hole: unweighted and range-weighted fits were indistinguishable by id.
    # There is NO canonicalised default, because today's behavior differs by
    # path (differential unweighted, axial range-weighted) -- absence means
    # "whatever this path has always done" and every existing id keeps its
    # meaning; any explicit value hashes.
    #
    # `marginalize` follows the channels rule with default spelling "none";
    # the nuisance set is SORTED so 'a,b' and 'b,a' are one artifact.
    if out.get("marginalize") in ("none", ""):
        del out["marginalize"]
    elif "marginalize" in out:
        out["marginalize"] = ",".join(
            sorted(str(out["marginalize"]).split(",")))
    # The simultaneous transcription's knobs, hashed only when passed, default
    # spellings canonicalised away (simultaneous.DEFAULT_ELEMENT_S / _NCP).
    if "element_s" in out and float(out["element_s"]) == 0.15:
        del out["element_s"]
    if "ncp" in out and int(out["ncp"]) == 3:
        del out["ncp"]
    # The NLP backend of the differential transcription, same rule: the two
    # backends solve one system but a nonconvex NLP has local optima, so an
    # explicit non-default backend hashes; the default spelling is removed.
    if out.get("nlp_backend") == simdiff_mod.DEFAULT_BACKEND:
        del out["nlp_backend"]
    return out


#: What each fit path's objective ACTUALLY does with residual weights. The
#: hashed `weighting` parameter exists so the choice is readable from an
#: artifact id; the behaviors themselves predate it and differ by path.
_PATH_WEIGHTING = {"differential": "unweighted", "axial": "range"}


def _check_weighting(ctx: RunContext, path: str) -> None:
    """Refuse an explicit `weighting` this path does not implement.

    The parameter is declared and hashed so that unweighted and range-weighted
    fits stop being indistinguishable by id (a hash-completeness hole). Absence means the path's longstanding
    behavior. An explicit value either states that behavior (allowed -- but
    hashed, so the stated and unstated spellings are different ids ON PURPOSE:
    the explicit one certifies the choice) or asks for one this path does not
    implement, which must be a refusal rather than a silent no-op.
    `declared_noise_model` is the honest endpoint and needs the counts layer
    fitted with the calibration inside the forward model (task B0).
    """
    asked = ctx.parameters.get("weighting")
    if asked is None:
        return
    actual = _PATH_WEIGHTING[path]
    if str(asked) != actual:
        raise ToolError(
            f"weighting={asked!r} is not implemented on the {path} path, whose "
            f"objective is {actual!r}. declared_noise_model needs the counts "
            "layer fitted with the calibration inside the forward model; "
            "rewiring the objective is task B0, not a flag."
        )


#: Every parameter each fit path READS. A hashed parameter that the dispatched path
#: does not read is one computation under several ids (and the wrong one when a
#: user meant it to change something), so anything outside the path's set is
#: REFUSED by name (`_check_reads`). `model`, `method`, `dt`, `multistart`,
#: `max_nfev` and `censoring` are always in the parameters, and every path reads
#: them (the joint paths refuse a censoring treatment other than `ignore`).
_ALWAYS_READ = frozenset({"model", "method", "dt", "multistart", "max_nfev", "censoring",
                          "weighting"})
_PATH_READS = {
    "differential": {"solver", "start_time", "end_time", "jitter_probe", "scale"},
    "differential-simultaneous": {"solver", "element_s", "ncp", "window_s", "nlp_backend",
                                  "jitter_probe", "scale"},
    "joint": {"solver", "start", "start_time", "end_time", "jitter_probe", "scale",
              "bounds"},
    "axial": {"solver", "channels", "start_time", "end_time", "bed_start"},
    "axial-simultaneous": {"solver", "channels", "element_s", "ncp", "window_s"},
    "joint-axial": {"solver", "channels", "start", "start_time", "end_time", "bounds",
                    "bed_start"},
}


def _check_reads(ctx: RunContext, path: str, solver: str | None) -> None:
    """Refuse every parameter the dispatched path would not read, naming each."""
    allowed = _ALWAYS_READ | _PATH_READS[path]
    if path in ("axial", "joint-axial") and solver == axial_fit_mod.ADAPTIVE_SOLVER:
        allowed = allowed | {"rtol"}
    unread = sorted(set(ctx.parameters) - allowed)
    if unread:
        raise ToolError(
            f"{', '.join(unread)} {'is' if len(unread) == 1 else 'are'} not read on the "
            f"{path} path (solver {solver or 'default'}): refused, because a hashed "
            "parameter nothing reads mints a new id for an unchanged computation. This "
            f"path reads {', '.join(sorted(allowed))}.")


def energy_start(model, anchor_report):
    """Seed a joint TST model from a joint TST fit report by parameter NAME.

    Activation and adsorption (dH, dS) are per-site energies whose meaning does not
    depend on the reactor model or the temperature, so a catalyst's differential
    joint fit seeds its bed fit directly. The anchor's ``log10_scale`` is never
    carried (the bed has no fitted scale), a parameter the anchor lacks keeps the
    default start, and the result is clipped into THIS model's box -- which is what
    makes a passed `bounds` move a seed that sits outside it.

    Returns ``(x0, copied, missing)``.
    """
    from .joint import _clip_embedding
    value = dict(zip(anchor_report["parameters"], anchor_report["theta"]))
    x0 = default_start(model)
    copied = [n for n in model.names if n in value and n != "log10_scale"]
    for j, name in enumerate(model.names):
        if name in copied:
            x0[j] = float(value[name])
    x0 = _clip_embedding(model, x0)
    missing = [n for n in model.names if n not in copied and n != "log10_scale"]
    return x0, copied, missing


def _canonical_bounds(raw) -> str:
    """`bounds` in one spelling: a JSON object, names sorted, each pair as floats."""
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict):
        raise ValueError("bounds must be a JSON object")
    return json.dumps({str(k): [float(v[0]), float(v[1])] for k, v in sorted(value.items())},
                      separators=(",", ":"))


def _passed_bounds(ctx, model):
    """Apply `bounds` to a joint model by parameter NAME, or refuse naming the field.

    A passed box is a physical prior supplied at fit time, so that a bound one
    study needs (an atomic-O binding range on one metal, say) need not be written
    into a shared specification. It may only NARROW the specification's box:
    the specification's bounds carry the parameterisation's own physics (dS# <= 0
    on adsorption, the reverse-barrier rows), and a fit-time argument that could
    widen them would let a fit leave the space the specification defines. It is
    not a hold: an estimability hold is `pins=`, by removal from the optimisation
    vector, never a narrowed box.

    Returns ``(model, applied)`` where ``applied`` maps each passed name to
    ``{"specification": [lo, hi], "passed": [lo, hi]}`` for the report.
    """
    raw = ctx.parameters.get("bounds")
    if raw is None:
        return model, {}
    try:
        value = json.loads(_canonical_bounds(raw))
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise ToolError(
            "bounds must be a JSON object mapping a parameter name to [lower, upper], "
            f'e.g. \'{{"dH_O*": [-250, -120]}}\'; got {raw!r} ({exc})') from exc
    names = list(model.names)
    lower, upper = model.lower.copy(), model.upper.copy()
    applied = {}
    for name, (lo, hi) in value.items():
        if name not in names:
            raise ToolError(f"bounds names {name!r}, which is not a parameter of this model; "
                            f"its parameters are {names}")
        if name == "log10_scale":
            raise ToolError("bounds cannot set log10_scale; its box is the `scale` policy's")
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ToolError(f"bounds for {name!r} must be finite with lower < upper, got "
                            f"[{lo}, {hi}]")
        j = names.index(name)
        spec_lo, spec_hi = float(lower[j]), float(upper[j])
        if lo < spec_lo or hi > spec_hi:
            raise ToolError(
                f"bounds for {name!r} [{lo}, {hi}] reach outside the specification's box "
                f"[{spec_lo}, {spec_hi}]; a passed bound may only narrow it. Widening is a "
                "change to the specification, made there.")
        lower[j], upper[j] = lo, hi
        applied[name] = {"specification": [spec_lo, spec_hi], "passed": [lo, hi]}
    ctx.log("bounds passed at fit time: " + ", ".join(
        f"{n} {a['passed']} (specification {a['specification']})" for n, a in applied.items()))
    return dataclasses.replace(model, lower=lower, upper=upper), applied


def _scale(ctx):
    """The `scale` policy as `fit.resolve_scale` reads it, refused by name when bad."""
    try:
        return fitting.resolve_scale(ctx.parameters.get("scale", "fitted"))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


#: Which channel the objective is computed against. Censoring on this one
#: biases the fit; censoring elsewhere does not (yet) reach it.
FITTED_CHANNEL = "co2_frac"


def _report_censoring(ctx, document: dict, treatment: str) -> None:
    """Say out loud what this fit does with points that are bounds.

    Under `ignore` this is a warning, and a real limitation rather than a
    rounding one. A clamped point says the calibrated estimate fell at or below
    the floor; least squares hears "the estimate WAS the floor". Since clamping
    can only move a value up, the resulting pull is one-directional and does not
    average out -- and it bites hardest where the concentration is smallest. On
    this corpus that is almost entirely the O2-only lead-in and the post-run
    tail rather than the troughs inside the modulated window, which is why the
    measured cost is small; on a lower-conversion run it would not be.

    Warning rather than refusing, because refusing to fit censored data would
    block the only real dataset the project has. Logged per run with the
    fraction, so the number lands in the fit's own stderr rather than only in a
    schema field nobody re-reads.

    Under `one_sided` it is a confirmation, which matters just as much: a reader
    comparing two fits needs to see which treatment produced which, and the
    parameter is hashed precisely so the two cannot be confused later.
    """
    for column in _fitted_columns(ctx):
        channel = (document.get("channels") or {}).get(column) or {}
        censoring = channel.get("censoring") or {}
        if censoring.get("kind") in (None, "none"):
            if treatment != "ignore" and column == FITTED_CHANNEL:
                ctx.log(f"censoring={treatment} requested but {column} in "
                        f"{document.get('dataset_id')} declares none; nothing to do")
            continue
        fraction = censoring.get("fraction_censored")
        share = (f"{fraction:.1%}" if isinstance(fraction, (int, float))
                 else "an unstated share")
        where = (f"{share} of {column} is {censoring.get('kind')} at "
                 f"{censoring.get('lower_bound')}")
        _log_censoring(ctx, document, treatment, where,
                       zero_floor=censoring.get("lower_bound") == 0)


def _check_censoring(treatment: str, thermo_block) -> None:
    """Refuse a censoring treatment on a path that would not apply it.

    Neither joint fitter (differential or axial) has a censoring branch in its
    residual, so `one_sided` there was hashed, recorded and logged as applied
    while changing nothing but the id (tcat-fit#33). Refused before the runs
    load, so no "penalise only predictions ABOVE the bound" line is ever logged
    for a fit that does not do it.
    """
    if thermo_block and treatment != "ignore":
        raise ToolError(
            f"censoring={treatment} is not implemented on the joint "
            "(thermodynamic) fit: its residual has no censoring branch, so the "
            "value would change the artifact id and nothing else. Use "
            "censoring=ignore; to remove a clamp at zero, fit concentrations "
            "calibrated with floor_policy=preserve.")


def _fitted_columns(ctx) -> tuple:
    """The CSV columns the requested channel set scores against.

    Warning only about CO2 while fitting CO too would hide exactly the case the
    warning was written for.
    """
    # Test doubles carry only .log; a context with no parameters fits CO2 only.
    mode = str(getattr(ctx, "parameters", {}).get("channels", "co2"))
    return ("co_frac", "co2_frac") if mode == "co-and-co2" else ("co2_frac",)


def _log_censoring(ctx, document, treatment, where, zero_floor=False):
    # A model prediction here cannot go below zero, so at a zero floor the
    # one-sided residual max(predict - 0, 0) IS the ignore residual: advising
    # one_sided would change the id and nothing else (tcat-fit#33). Only the
    # pre-clamp values carry the information the clamp removed.
    if treatment == "ignore" and zero_floor:
        ctx.log(
            f"WARNING {document.get('dataset_id')}: {where}, and censoring=ignore "
            "treats those points as exact observations. Parameters this channel "
            "informs are biased toward the bound. That is a clamp at zero, which "
            "no censoring treatment can undo (a prediction cannot fall below "
            "zero, so one_sided equals ignore here); to keep the pre-clamp "
            "values, fit concentrations calibrated with floor_policy=preserve."
        )
    elif treatment == "ignore":
        ctx.log(
            f"WARNING {document.get('dataset_id')}: {where}, and censoring=ignore "
            "treats those points as exact observations. Parameters this channel "
            "informs are biased toward the bound. Pass censoring=one_sided to "
            "score them as the inequality they are."
        )
    else:
        ctx.log(
            f"{document.get('dataset_id')}: {where}; censoring={treatment}, so "
            "those points penalise only predictions ABOVE the bound."
        )


def _fit(ctx: RunContext) -> None:
    family = ctx.parameters.get("model", MODEL_FAMILY)
    if family != MODEL_FAMILY:
        raise ToolError(
            f"this spoke fits the {MODEL_FAMILY!r} family, not {family!r}. The family "
            "is hashed into the artifact id, so fitting a different kind of model "
            "under this name would put two computations on one id."
        )

    # Input 0 is WHAT to fit. Everything after it is data -- except an optional
    # prior fit artifact whose optimum seeds the warm start (routed by document
    # kind, like calibrate's inputs: an artifact carrying report.json instead
    # of dataset.json is the anchor). For a thermodynamically consistent
    # specification the anchor seeds the joint start; for a per-temperature fit
    # it seeds each run's start by constant NAME, which is what lets a nested
    # mechanism start at the optimum of the mechanism it contains.
    spec_document = _read_spec(ctx.input_path(0))
    mech = mech_mod.from_document(spec_document)
    thermo_block = spec_thermodynamics(mech)
    try:
        reactor_block = mech_mod.spec_reactor(mech)
    except ValueError as exc:
        # spec_reactor refuses unimplemented kinds/correlations by design; at the
        # tool boundary that refusal is a ToolError like any other bad input.
        raise ToolError(str(exc)) from exc
    if reactor_block:
        ctx.log(f"reactor: {reactor_block['kind']}, "
                f"{reactor_block.get('nodes', 21)} nodes, "
                f"rate basis {reactor_block.get('rate_basis', 'per-catalyst-mass')}")
    ctx.log(f"mechanism {mech.spec_id}: {len(mech.steps)} steps, "
            + (f"{len(mech.document.get('free_parameters', []))} physical "
               "parameters, joint across temperature"
               if thermo_block else f"{mech.n_constants} free constants"))

    method = str(ctx.parameters.get("method", "laplace"))
    if method not in METHODS:
        raise ToolError(
            f"method={method!r} is not implemented: this tool draws its ensemble from the "
            f"Laplace covariance ({list(METHODS)}), and labelling that draw {method!r} would "
            "claim a different kind of uncertainty")
    if ctx.parameters.get("marginalize"):
        raise ToolError(
            "marginalize is declared and hashed but not implemented in this "
            "tool: no public module propagates upstream uncertainty into a fit yet. "
            "Refusing rather than minting a conditional interval under a "
            "marginalized id."
        )
    solver_param = ctx.parameters.get("solver")
    if reactor_block and thermo_block:
        if solver_param == simultaneous_mod.SOLVER_NAME:
            raise ToolError(
                f"solver={solver_param!r} is not implemented on the joint bed fit, which "
                f"marches with {axial_fit_mod.DEFAULT_SOLVER!r} or "
                f"{axial_fit_mod.ADAPTIVE_SOLVER!r}; refused rather than marched under a "
                "simultaneous id")
        path = "joint-axial"
    elif reactor_block:
        path = ("axial-simultaneous" if solver_param == simultaneous_mod.SOLVER_NAME
                else "axial")
    elif thermo_block:
        path = "joint"
    else:
        path = ("differential-simultaneous" if solver_param == simultaneous_mod.SOLVER_NAME
                else "differential")
    _check_reads(ctx, path, solver_param)
    if solver_param in RETIRED_SOLVERS:
        raise ToolError(
            f"solver={solver_param!r} {RETIRED_SOLVERS[solver_param]}; it stays in the "
            "library so artifacts minted under it remain reproducible, and is refused here")

    dt = float(ctx.parameters.get("dt", 0.05))
    censoring = ctx.parameters.get("censoring", "ignore")
    _check_censoring(censoring, thermo_block)
    runs = []
    dataset_documents = []
    anchor_report = None
    # One classifier for every tool that reads a fit's inputs (tcat_kinetics.data):
    # the profile and the reduction rebuild a fit's residual from its provenance by
    # the SAME rule this fitter routes its --in list by, so they cannot drift again.
    if len(ctx.inputs) < 2:
        raise ToolError(
            "no concentration traces given. Input 0 is the model specification; "
            "pass at least one --in after it."
        )
    try:
        sorted_inputs = data.classify_fit_inputs(_Materialised(ctx.store),
                                                 {"inputs": list(ctx.inputs)})
    except data.FitInputsError as exc:
        raise ToolError(f"{exc}. Input 0 is the model specification; pass at least one "
                        "concentration dataset after it.") from None
    if len(sorted_inputs.seeds) > 1:
        raise ToolError("this fit was given two seeds (a fit anchor and a parent seed, "
                        "or two of either); pass one")
    for artifact_id, kind, index in sorted_inputs.seeds:
        directory = ctx.input_path(index)
        if kind == data.PARENT_SEED:
            anchor_report = _parent_seed(ctx, index, directory, spec_document)
        else:
            anchor_report = json.loads(
                (directory / "report.json").read_text(encoding="utf-8"))
            ctx.log(f"warm-start anchor: {artifact_id}")
    for artifact_id in sorted_inputs.data:
        directory = Path(ctx.store.get(artifact_id))
        document = data.read_dataset_document(directory)
        table = data.read_table(directory)
        dataset_documents.append(document)
        if reactor_block:
            try:
                runs.append(axial_fit_mod.axial_run_from(
                    mech, reactor_block, document, table))
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            ctx.log(f"loaded {runs[-1].label} at "
                    f"{runs[-1].temperature_K - 273.15:.0f} C, channels "
                    f"{sorted(runs[-1].channels)}")
        else:
            runs.append(_to_run(mech, document, table, dt))
            ctx.log(f"loaded {runs[-1].label} at "
                    f"{runs[-1].temperature_K - 273.15:.0f} C, "
                    f"{len(runs[-1].observed)} grid points")
        _report_censoring(ctx, document, censoring)
    # THE WINDOW. `start_time` / `end_time` (s, the record's clock) score only the
    # stamps between them; the integrator starts data.PULSE_BUFFER_S earlier from
    # a clean surface (data.window). Hashed like every parameter, and READ here or
    # refused.
    start_time, end_time = ctx.parameters.get("start_time"), ctx.parameters.get("end_time")
    # On the bed the window is applied in `axial_fit.prepare` (the inlet is
    # reconstructed over the whole record first, then cut), so it is carried there.
    if (start_time is not None or end_time is not None) and not reactor_block:
        try:
            runs = [data.window(r, None if start_time is None else float(start_time),
                                None if end_time is None else float(end_time)) for r in runs]
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        for r in runs:
            ctx.log(f"windowed {r.label}: integrated from {r.grid_t[0]:.1f} s, scored "
                    f"{r.observed_t[0]:.1f}-{r.observed_t[-1]:.1f} s ({len(r.observed)} stamps)")
    if not runs:
        raise ToolError(
            "no concentration traces given. Input 0 is the model specification; "
            "pass at least one --in after it."
        )
    if reactor_block and thermo_block:
        _check_weighting(ctx, path="axial")
        _fit_joint_axial(ctx, mech, reactor_block, runs, dataset_documents,
                         anchor_report)
        return
    if reactor_block:
        _fit_axial(ctx, mech, reactor_block, runs, dataset_documents,
                   anchor_report)
        return
    if thermo_block:
        _check_weighting(ctx, path="differential")
        _fit_joint(ctx, mech, runs, dataset_documents, anchor_report)
        return

    _check_weighting(ctx, path="differential")

    # THE GRADIENTLESS SOLVER, which until 2026-09-04 this branch ignored while
    # `_fit_hashed` hashed it -- one computation reachable under several ids,
    # the mirror image of an unhashed knob and cheap only by comparison.
    #
    # The name carries the implicit-solve budget because the budget changes the
    # trajectory: the retired `-6x6` value left most temperatures of a real
    # campaign with backward-Euler residuals orders above the 1e-6 admissibility
    # threshold, and an unconverged trajectory outfits any solution of the
    # equations. Both values are kept so artifacts minted under either stay
    # reproducible.
    solver = str(ctx.parameters.get("solver") or _int.DEFAULT_SOLVER)
    if solver == "backward-euler-damped":
        # The axial spelling. Refused rather than aliased: it named the 6+6
        # budget here, and silently promoting it to 20+20 would change what a
        # recorded id means.
        raise ToolError(
            "solver 'backward-euler-damped' is the AXIAL name; the "
            "gradientless path names its Newton budget because the budget "
            f"changes the trajectory. Use one of {list(_int.MARCHING_SOLVERS)} "
            f"(default {_int.DEFAULT_SOLVER}).")
    # The simultaneous transcription's knobs are hashed whenever passed
    # (`_fit_hashed`), so the path that runs must READ them and the path that
    # cannot must refuse them: a hashed parameter the computation
    # ignores is one computation under several ids.
    simultaneous_options = _simultaneous_options(ctx)
    if solver == simultaneous_mod.SOLVER_NAME:
        ctx.log(f"solver {solver} on the differential reactor: the coverage ODEs "
                "transcribed whole (radau collocation) and solved with the constants "
                f"as one NLP; backend {simultaneous_options.get('nlp_backend', simdiff_mod.DEFAULT_BACKEND)}"
                + (f", element_s={simultaneous_options['element_s']}" if 'element_s' in simultaneous_options else "")
                + (f", ncp={simultaneous_options['ncp']}" if 'ncp' in simultaneous_options else "")
                + (f", window_s={simultaneous_options['window_s']}" if 'window_s' in simultaneous_options else ""))
    else:
        if solver not in _int.MARCHING_SOLVERS:
            raise ToolError(
                f"unknown gradientless solver {solver!r}; expected one of "
                f"{sorted(_int.MARCHING_SOLVERS) + [simultaneous_mod.SOLVER_NAME]}")
        if simultaneous_options:
            raise ToolError(
                f"{sorted(simultaneous_options)} are parameters of the "
                f"{simultaneous_mod.SOLVER_NAME} solver and the marching solver {solver!r} "
                "would ignore them; a hashed parameter must be read, so they are refused")
        ctx.log(f"solver {solver} "
                + (f"(Newton budget {_int._budget(solver)}, " if solver != _int.KVAERNO3_SOLVER
                   else f"(error-controlled, rtol {_int.KVAERNO3_RTOL:g}, ")
                + f"admissibility {_int.NEWTON_ADMISSIBLE:g})")

    seeds = None
    if anchor_report is not None:
        seeds = _embedded_seeds(ctx, mech, runs, anchor_report)
        ctx.log("seeding every run from the anchor's optimum by constant name; "
                "constants the anchor lacks start at their lower bound")
    policy, value = _scale(ctx)
    ctx.log(f"scale: {policy}" + (f" at {value:g}" if value is not None else "")
            + "; physical log10 scale per run: "
            + ", ".join(f"{r.label} {r.physical_log10_scale:.3f}" if r.physical_log10_scale
                        is not None else f"{r.label} not stated ({', '.join(r.scale_missing)})"
                        for r in runs))
    try:
        results, log10_scale = fitting.fit_campaign(
            mech, runs,
            n_multistart=int(ctx.parameters["multistart"]),
            max_nfev=int(ctx.parameters["max_nfev"]),
            censoring=censoring,
            seeds=seeds,
            solver=solver,
            simultaneous_options=simultaneous_options or None,
            scale=ctx.parameters.get("scale", "fitted"),
        )
    except (_starts.NoAdmissibleStart, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    except RuntimeError as exc:                   # an anchor refused as unusable
        raise ToolError(str(exc)) from exc
    for r in results:
        ctx.log(f"{r.label}: R2={r.r_squared:.4f}, "
                f"{sum(r.identifiable)}/{mech.n_constants} identifiable")

    jitter = _probe_per_run(ctx, mech, runs, results, log10_scale, censoring, solver,
                            simultaneous_options or None)
    _write_ensemble(ctx, mech, results, log10_scale, jitter_probe=jitter)
    _write_model(ctx, mech, results, log10_scale, dataset_documents)


def _jitter_k(ctx) -> int:
    return int(ctx.parameters.get("jitter_probe", 0) or 0)


def _probe_per_run(ctx, mech, runs, results, log10_scale, censoring, solver, simultaneous_options):
    """`jitter_probe=k`: k guarded descents per run from its optimum, nudged by
    1e-10, compared on rank, held bounds and the identifiable flags (see
    `probe`). None when not asked for, so the report is unchanged."""
    k = _jitter_k(ctx)
    if k <= 0:
        return None
    kb = fitting.constant_bounds(mech)
    lower = np.concatenate([kb[:, 0], [-np.inf]])
    upper = np.concatenate([kb[:, 1], [np.inf]])
    max_nfev = int(ctx.parameters["max_nfev"])
    per_run = {}
    for run, r in zip(runs, results):
        x = np.concatenate([np.asarray(r.log10_k, dtype=float), [float(r.log10_scale)]])

        # A module-level function bound with partial, so the k descents can run
        # concurrently (`probe.run`, `parallel`).
        descend = functools.partial(
            _probe_descend_run, mech=mech, run=run, fit_kwargs=dict(
                max_nfev=max_nfev,
                # the anchor run fitted its scale; the others held the anchor's
                fix_log10_scale=None if r.scale_was_free else float(r.log10_scale),
                censoring=censoring, solver=solver,
                simultaneous_options=simultaneous_options,
                seed_label=f"{mech.spec_id}:{run.label}:jitter-probe"))

        base = _probe.summary(r.geometry, dict(zip(r.free_parameter_names, r.identifiable)))
        per_run[run.label] = _probe.run(k, x, base, descend, f"{mech.spec_id}:{run.label}",
                                        lower, upper, log=ctx.log)
    block = _probe.merge(per_run, verdict="identifiable")
    _probe.apply(ctx, block, log=ctx.log)
    return block


def _probe_descend_run(x0, *, mech, run, fit_kwargs):
    """One per-temperature probe descent (picklable: `probe.run` may run it in a worker)."""
    out = fitting.fit_run(mech, run, x0=[x0], n_multistart=1, guards=True, **fit_kwargs)
    return _probe.summary(out.geometry, dict(zip(out.free_parameter_names, out.identifiable)))


def _summarize_joint(res):
    return _probe.summary(res.geometry, dict(zip(res.names, res.beyond_linearization)))


def _probe_descend_joint(x0, *, model, max_nfev, seed_label, pins=None):
    """One joint probe descent (picklable: `probe.run` may run it in a worker)."""
    return _summarize_joint(fit_joint(model, x0, n_multistart=1, max_nfev=max_nfev,
                                      seed_label=seed_label, pins=pins))


def _probe_joint(ctx, mech, model, result, max_nfev, pins=None):
    """The joint path's probe: k guarded `fit_joint` descents from the optimum,
    compared on rank, held bounds and the linearisation flags."""
    k = _jitter_k(ctx)
    if k <= 0:
        return None

    descend = functools.partial(_probe_descend_joint, model=model, max_nfev=max_nfev,
                                seed_label=f"{mech.spec_id}:jitter-probe", pins=pins)

    one = _probe.run(k, np.asarray(result.theta, dtype=float), _summarize_joint(result), descend,
                     mech.spec_id, model.lower, model.upper, log=ctx.log)
    block = _probe.merge({"joint": one}, verdict="beyond_linearization")
    _probe.apply(ctx, block, log=ctx.log)
    return block


def _simultaneous_options(ctx) -> dict:
    """The simultaneous transcription's hashed knobs, as passed, typed."""
    out = {}
    if "element_s" in ctx.parameters:
        out["element_s"] = float(ctx.parameters["element_s"])
    if "ncp" in ctx.parameters:
        out["ncp"] = int(ctx.parameters["ncp"])
    if "window_s" in ctx.parameters:
        out["window_s"] = float(ctx.parameters["window_s"])
    if "nlp_backend" in ctx.parameters:
        backend = str(ctx.parameters["nlp_backend"])
        if backend not in simdiff_mod.BACKENDS:
            raise ToolError(f"nlp_backend must be one of {simdiff_mod.BACKENDS}, got {backend!r}")
        out["nlp_backend"] = backend
    return out


def _embedded_seeds(ctx, mech, runs, anchor_report):
    """One deterministic start per run, at the anchor fit's optimum.

    Constants are mapped by NAME, so a mechanism that nests the anchor's
    (extra reverses, a different network sharing steps) starts exactly where
    the anchor finished, with the constants the anchor lacks at their lower
    bound -- the embedding point, where a nesting mechanism reproduces the
    anchor's residual before taking a single optimiser step. That is what
    makes 'the richer mechanism can never fit worse' hold in the artifacts
    and not only in the algebra.
    """
    kb = fitting.constant_bounds(mech)
    by_T = {round(entry["temperature_K"], 3): entry
            for entry in anchor_report.get("runs", [])}
    if not by_T:
        raise ToolError(
            "the anchor fit's report has no per-run entries; a joint "
            "(arrhenius-detailed-balance) fit cannot anchor a per-temperature "
            "one. Anchor on a per-temperature fit of a nested mechanism."
        )
    seeds = []
    for run in runs:
        entry = by_T.get(round(run.temperature_K, 3))
        if entry is None:
            # No run at this temperature: embed from the anchor's NEAREST one.
            # A neighbouring temperature's optimum is the seeding family the
            # campaign chains through (cold starts can find nothing usable on a
            # run), and the embedding is the same
            # deterministic copy by constant name; the fit then measures what
            # the temperature step costs rather than where a cold multistart
            # happened to land. Until contract 0.7.0 this refused.
            nearest = min(by_T, key=lambda t: abs(t - run.temperature_K))
            entry = by_T[nearest]
            ctx.log(f"the anchor fit has no run at {run.temperature_K - 273.15:.0f} C; "
                    f"{run.label} embeds from its nearest, {nearest - 273.15:.0f} C "
                    f"({abs(nearest - run.temperature_K):.0f} K away)")
        anchor_k = dict(zip(entry["constants"], entry["log10_k"]))
        # A reduced mechanism records how each of its constants relates to its
        # parent's (`extensions.parameter_lineage`, written by tcat-reduce):
        # `same`, a `ratio` (K = k/k_-, a Briggs-Haldane Q = k_-p/k_j) or a
        # `product` (a lumped K k). Seeding from it puts the child at the
        # EMBEDDING POINT of the fit it was reduced against, under any move --
        # without it a lumped constant started at its lower bound and the
        # anchored refit landed at a negative R2 (2026-09-28).
        lineage = (mech.document.get("extensions") or {}).get("parameter_lineage") or {}
        for name in mech.constant_names:
            rule = lineage.get(name)
            if rule is None or (rule.get("kind") == "same" and rule.get("of") == [name]):
                continue                         # copied by name, if the anchor has it
            # The lineage OVERRIDES a same-named anchor constant: after a
            # Briggs-Haldane lump the child's k_-p is k_-p k_-j / k_j of the
            # parent, a different quantity under the parent's name.
            kind, of = rule.get("kind"), rule.get("of", [])
            if not all(o in anchor_k for o in of):
                continue
            if kind == "same" and len(of) == 1:
                anchor_k[name] = anchor_k[of[0]]
            elif kind == "ratio" and len(of) == 2:
                anchor_k[name] = anchor_k[of[0]] - anchor_k[of[1]]
            elif kind == "product":
                over = lineage[name].get("over", [])
                if not all(o in anchor_k for o in over):
                    continue
                anchor_k[name] = (float(sum(anchor_k[o] for o in of))
                                  - float(sum(anchor_k[o] for o in over)))
            else:
                continue
            ctx.log(f"seeded {name} as the {kind} of {of} from the anchor ({anchor_k[name]:.3f})")
        # The two older rules stay for specifications written by hand.
        for name in mech.constant_names:
            if name.startswith("K") and name not in anchor_k:
                i = name[1:]
                if f"k{i}" in anchor_k and f"k_{i}" in anchor_k:
                    anchor_k[name] = anchor_k[f"k{i}"] - anchor_k[f"k_{i}"]
                    ctx.log(f"seeded {name} = log10 k{i} - log10 k_{i} from the anchor "
                            f"({anchor_k[name]:.3f})")
        for step in mech.document["mechanism"]["steps"]:
            for term in (step.get("rate_law") or {}).get("denominator", {}).get("terms", []):
                name = term["constant"]
                ratio = (term.get("ratio_of") or {})
                if name in mech.constant_names and name not in anchor_k \
                        and ratio.get("numerator") in anchor_k and ratio.get("denominator") in anchor_k:
                    anchor_k[name] = anchor_k[ratio["numerator"]] - anchor_k[ratio["denominator"]]
                    ctx.log(f"seeded {name} = log10 {ratio['numerator']} - log10 "
                            f"{ratio['denominator']} from the anchor ({anchor_k[name]:.3f})")
        unmatched = [n for n in anchor_k if n not in mech.constant_names]
        if unmatched:
            ctx.log(f"anchor constants not in this mechanism, ignored: "
                    + ", ".join(unmatched))
        vector = [anchor_k.get(name, kb[i, 0])
                  for i, name in enumerate(mech.constant_names)]
        seeds.append(np.concatenate([vector, [entry["log10_scale"]]]))
    return seeds


def _axial_window(ctx) -> dict:
    """`start_time` / `end_time` / `bed_start` as `axial_fit.prepare` keywords
    (hashed; read here)."""
    out = {name: float(ctx.parameters[name]) for name in ("start_time", "end_time")
           if ctx.parameters.get(name) is not None}
    if ctx.parameters.get("bed_start") is not None:
        out["bed_start"] = str(ctx.parameters["bed_start"])
    return out


def _window_note(prepared) -> str:
    if prepared.score_window is None:
        return ("" if prepared.bed_start == "clean"
                else f"; integrated from the {prepared.bed_start} bed")
    t0, t1 = prepared.score_window
    return (f"; windowed: integrated from {prepared.times[0]:.1f} s "
            f"({prepared.bed_start} bed), "
            f"scored {t0:.1f}-{t1:.1f} s")


def _fit_axial(ctx: RunContext, mech, reactor, axial_runs, dataset_documents,
               anchor_report):
    """The per-temperature campaign, in the bed.

    Reuses the differential result plumbing whole: `fit_campaign_axial` returns
    `fit.FitResult`s (scale slot pinned at the bed-computed physical value), so
    `_write_ensemble` and `_write_model` run unchanged and the report keeps the
    per-temperature shape every reader already knows -- plus a `reactor` key, a
    per-run channel-R2 map, and the wall time, because a report that costs hours
    should say it cost hours.
    """
    import time

    began = time.perf_counter()
    dt = float(ctx.parameters.get("dt", 0.05))
    mode = str(ctx.parameters.get("channels", "co2"))
    if mode not in FIT_CHANNELS:
        raise ToolError(
            f"channels must be one of {sorted(FIT_CHANNELS)}, "
            f"got {mode!r}")
    censoring = ctx.parameters.get("censoring", "ignore")
    _check_weighting(ctx, path="axial")

    solver = str(ctx.parameters.get("solver") or "backward-euler-damped")
    simultaneous_options = {}
    if "element_s" in ctx.parameters:
        simultaneous_options["element_s"] = float(ctx.parameters["element_s"])
    if "ncp" in ctx.parameters:
        simultaneous_options["ncp"] = int(ctx.parameters["ncp"])
    if "window_s" in ctx.parameters:
        # The simultaneous path's cost lever: seconds of record to fit.
        # Hashed whenever passed (fewer data is a different computation);
        # absence is the full record, which is what every other fit does.
        simultaneous_options["window_s"] = float(ctx.parameters["window_s"])
    prepared = []
    for run in axial_runs:
        try:
            prepared.append(axial_fit_mod.prepare(
                mech, reactor, run, dt, solver=solver,
                simultaneous_options=simultaneous_options,
                rtol=float(ctx.parameters.get("rtol", RTOL_DEFAULT)),
                **_axial_window(ctx)))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        ctx.log(f"{run.label}: {len(prepared[-1].times)} steps of {dt*1e3:.1f} ms, "
                f"{prepared[-1].grid.n_nodes} nodes, solver {solver}"
                + _window_note(prepared[-1]))

    seeds = None
    if anchor_report is not None:
        # _embedded_seeds appends the anchor's scale; the axial parameter vector
        # has no scale slot, so the seed is the constants alone. Mapping is by
        # NAME, so this only makes sense when the anchor's units match this
        # spec's -- which the per-site mole-fraction axial variants guarantee
        # against the differential baseline, and nothing guarantees otherwise.
        seeds = [seed[:mech.n_constants] for seed in _embedded_seeds(
            ctx, mech, [p.run for p in prepared], anchor_report)]
        ctx.log("seeding every run from the anchor's optimum by constant name")

    try:
        results = axial_fit_mod.fit_campaign_axial(
            mech, reactor, prepared, mode=mode, censoring=censoring,
            n_multistart=int(ctx.parameters["multistart"]),
            max_nfev=int(ctx.parameters["max_nfev"]),
            seeds=seeds, log=ctx.log)
    except RuntimeError as exc:          # no admissible start, or an unusable anchor
        raise ToolError(str(exc)) from exc
    elapsed = time.perf_counter() - began
    for r in results:
        ctx.log(f"{r.label}: R2={r.r_squared:.4f}, "
                f"{sum(r.identifiable)}/{mech.n_constants} identifiable")
    ctx.log(f"campaign fitted in {elapsed:.0f} s")

    _write_ensemble(ctx, mech, results, results[0].log10_scale)
    _write_model(ctx, mech, results, results[0].log10_scale, dataset_documents)

    # Augment the per-temperature report in place: same shape, more truth.
    report_path = ctx.workdir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["reactor"] = dict(reactor)
    report["bed_start"] = prepared[0].bed_start
    report["channels_fitted"] = list(FIT_CHANNELS[mode])
    report["elapsed_s"] = round(elapsed, 1)
    report["derivative_audit_verdicts"] = {
        run_entry.get("label", str(i)): run_entry.get("jacobian_source")
        for i, run_entry in enumerate(report.get("runs", []))}
    report["scoring"] = [
        axial_fit_mod.scoring_summary(
            p, axial_fit_mod.per_run_constants(mech, p.run, r.log10_k),
            FIT_CHANNELS[mode])
        for p, r in zip(prepared, results)]
    report["scale_note"] = (
        "shared_log10_scale is the BED-COMPUTED physical coupling "
        "log10(N_sites / n_dot_total), reported in the slot the differential "
        "result shape reserves. It was not fitted: under the axial reactor the "
        "measured site density supplies it, which removes the differential "
        "treatment's degeneracy between the scale and the product-forming constant.")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _fit_joint_axial(ctx: RunContext, mech, reactor, axial_runs,
                     dataset_documents, anchor_report):
    """The thermodynamically consistent joint fit, in the bed.

    The parameterisation is `thermo_model.JointThermoModel`, verbatim -- physical
    (log10A, Ea, dH, dS) parameters, detailed balance, spec-supplied bounds.
    Only the forward model changed, which is the entire point: the (dH, dS)
    this reports MEAN the same thing as the differential joint fit's, so the
    two posteriors are comparable parameter by parameter. The model's scale
    parameter is pinned (the bed supplies the coupling); it stays in the
    reported vector at zero so the parameter names still line up.
    """
    import time

    began = time.perf_counter()
    dt = float(ctx.parameters.get("dt", 0.05))
    mode = str(ctx.parameters.get("channels", "co2"))
    if mode not in FIT_CHANNELS:
        raise ToolError(
            f"channels must be one of {sorted(FIT_CHANNELS)}, "
            f"got {mode!r}")
    multistart = int(ctx.parameters["multistart"])
    max_nfev = int(ctx.parameters["max_nfev"])

    solver = str(ctx.parameters.get("solver") or "backward-euler-damped")
    model = build_from_spec(mech, axial_runs)
    model, bounds_applied = _passed_bounds(ctx, model)
    prepared = []
    for run in axial_runs:
        try:
            prepared.append(axial_fit_mod.prepare(
                mech, reactor, run, dt, solver=solver,
                rtol=float(ctx.parameters.get("rtol", RTOL_DEFAULT)),
                **_axial_window(ctx)))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        note = _window_note(prepared[-1])
        if note:
            ctx.log(f"{run.label}:{note}")

    energy_anchor = (anchor_report is not None and "runs" not in anchor_report
                     and anchor_report.get("parameterisation") == model.parameterisation
                     and model.parameterisation == "tst-detailed-balance"
                     and "parameters" in anchor_report and "theta" in anchor_report)
    if anchor_report is not None and "runs" not in anchor_report and not energy_anchor:
        # A joint anchor in another parameterisation, or a parent seed: the joint
        # bed fit has no embedding rule for either (the differential joint path
        # does), so it is refused by name rather than silently ignored.
        raise ToolError(
            "the joint bed fit takes a PER-TEMPERATURE fit artifact as its anchor; it was "
            "given a joint fit report or a parent seed, which it cannot embed. Pass a "
            "per-temperature fit, or no anchor.")
    if energy_anchor:
        # A joint TST fit (differential or bed) in the SAME parameterisation: the
        # activation and adsorption (dH, dS) are per-site energies whose meaning
        # does not depend on the reactor model, so they are copied by NAME. The
        # anchor's log10_scale is not carried: the bed's scale slot is pinned.
        x0, copied, missing = energy_start(model, anchor_report)
        ctx.log(f"warm start from a joint TST anchor by name: {len(copied)} energies copied"
                + (f"; at the default start: {missing}" if missing else ""))
    elif anchor_report is not None:
        anchor_runs = sorted(anchor_report["runs"],
                             key=lambda r: r["temperature_K"])
        mid = anchor_runs[len(anchor_runs) // 2]
        unseen = _unmeasured(mid)
        x0 = warm_start_for(
            model, dict(zip(mid["constants"], mid["log10_k"])),
            mid["temperature_K"], log10_scale=mid["log10_scale"], unseen=unseen)
        if unseen and model.parameterisation == "tst-detailed-balance":
            ctx.log(f"anchor constants the anchor fit could not see (refused or unidentified), "
                    f"seeded at most {UNSEEN_ANCHOR_MARGIN} decades below a TST anchor: {list(unseen)}")
        ctx.log(f"warm start anchored in {mid.get('label', '?')}")
    else:
        x0 = default_start(model)

    start_choice = str(ctx.parameters.get("start", "best"))
    # The differential joint fit's second family brackets the SCALE degeneracy;
    # the axial model has no fitted scale, so the second deterministic family
    # here is the parameterisation's own default start instead.
    families = (("anchored", x0), ("default", default_start(model)))
    if start_choice != "best":
        families = tuple(f for f in families if f[0] == start_choice)
        if not families:
            raise ToolError("start must be 'best', 'anchored' or 'default', "
                            f"got {start_choice!r}")

    attempts, kept = [], []
    for label, start in families:
        ctx.log(f"start family {label}...")
        try:
            attempts.append(axial_fit_mod.fit_joint_axial(
                model, prepared, start, mode=mode,
                n_multistart=max(1, multistart // 2), max_nfev=max_nfev,
                seed_label=f"{mech.spec_id}:{label}", log=ctx.log))
            kept.append((label, start))
        except _starts.NoAdmissibleStart as exc:
            ctx.log(f"start {label}: refused -- {exc}")
    if not attempts:
        raise ToolError("every start family of the joint bed fit was refused (no admissible "
                        "start); see the log for each family's reasons")
    families = tuple(kept)
    best_index = min(range(len(attempts)),
                     key=lambda i: (not attempts[i].jacobian_was_finite,
                                    attempts[i].rss))
    result = attempts[best_index]
    start_label = families[best_index][0]
    tau, taus = axial_fit_mod.measure_tau_axial(model, result, prepared,
                                                mode=mode)
    elapsed = time.perf_counter() - began
    stderr = result.stderr(tau=1.0)
    stderr_tau = result.stderr(tau=tau)
    for (label, _), attempt in zip(families, attempts):
        ctx.log(f"start {label}: rss={attempt.rss:.4e} "
                f"jacobian_finite={attempt.jacobian_was_finite}")
    ctx.log(f"kept rss={result.rss:.4e}; tau={tau:.1f}; {elapsed:.0f} s")

    (ctx.workdir / "report.json").write_text(json.dumps({
        "spec_id": mech.spec_id,
        "parameterisation": model.parameterisation,
        "reactor": dict(reactor),
        "bed_start": prepared[0].bed_start,
        "channels_fitted": list(FIT_CHANNELS[mode]),
        "gas_parents": model.gas_parents,
        "gas_data_source": mech.document["thermodynamics"]["gas_data_source"],
        "parameters": list(result.names),
        "theta": [float(v) for v in result.theta],
        "stderr": [float(v) for v in stderr],
        "stderr_tau_inflated": [float(v) for v in stderr_tau],
        "tau_samples": float(tau),
        "tau_per_run": [float(t) for t in taus],
        "covariance": [[float(v) for v in row] for row in result.covariance],
        "rss": float(result.rss),
        "n_points": int(result.n_points),
        "per_run_r_squared": result.per_run_r2,
        # Window, stamps and n_eff per run, from one integration at the optimum:
        # what a gate on this fit is computed from (tcat-reduce#13).
        "scoring": [
            axial_fit_mod.scoring_summary(
                p, 10.0 ** np.asarray(model.log10_constants(
                    result.theta, p.run.temperature_K, model.gas_terms[i])),
                FIT_CHANNELS[mode])
            for i, p in enumerate(prepared)],
        "run_temperatures_K": [float(r.temperature_K) for r in axial_runs],
        "start": start_choice,
        "start_label": start_label,
        "start_costs": {label: float(a.rss)
                        for (label, _), a in zip(families, attempts)},
        "jacobian_was_finite": bool(result.jacobian_was_finite),
        "jacobian_source": result.jacobian_source,
        "newton_residual_max": result.newton_residual_max,
        "optimality": result.optimality,
        "n_restarts": int(result.n_restarts),
        "descent": dict(getattr(result, "descent", {}) or {}),
        "starts": dict(result.starts),
        "solver": solver,
        # Whether each variance may be quoted as an interval -- a separate claim
        # from the variance itself, carried so no reader has to infer it from
        # the magnitude. See derivcheck.beyond_linearization.
        "beyond_linearization": [bool(v) for v in result.beyond_linearization],
        # The manifold at this solution, recorded so `tcat-design` consumes it
        # instead of forming a second opinion about which directions are flat.
        "geometry": dict(getattr(result, "geometry", {}) or {}),
        "direction_half_widths": [float(v) for v in result.direction_half_widths],
        "direction_rises": [float(v) for v in result.direction_rises],
        "derivative_audit": result.derivative_audit,
        "converged": bool(result.converged),
        "message": result.message,
        "elapsed_s": round(elapsed, 1),
        "at_bounds": [entry for entry in _at_bounds(result, model)
                      if entry["parameter"] != "log10_scale"],
        **({"bounds_passed": bounds_applied} if bounds_applied else {}),
        "scale_note": (
            "log10_scale appears in `parameters` for alignment with the "
            "differential joint fit and was PINNED at zero, never fitted: "
            "the bed's measured site density supplies the coupling."),
        "caveats": (
            "Local Laplace covariance on a ridged landscape; "
            "stderr_tau_inflated is the honest column -- tau is measured from "
            "this fit's own residuals. Any entry in at_bounds means the "
            "unconstrained optimum lies outside the physical box: read those "
            "as constraints biting, not as measurements."),
    }, indent=2) + "\n", encoding="utf-8")

    _write_joint_ensemble(ctx, mech, model, result)
    _write_joint_model(ctx, mech, model, result, tau, dataset_documents, solver=solver,
                       channels=FIT_CHANNELS[mode],
                       scale_policy={"policy": "bed", "note": "pinned; the bed supplies the coupling"})


def _fit_joint(ctx: RunContext, mech, runs, dataset_documents, anchor_report):
    """The thermodynamically consistent path: one model, all temperatures.

    The specification asked for it (thermodynamics.parameterisation), so the
    free parameters are physical -- (log10A, Ea) per step, (dH_ads, dS_ads)
    per adsorbate -- and every reverse constant follows from detailed balance
    against the gas source the spec names. These constants are what a
    study is ultimately after, which is why this path mints artifacts like any
    other fit rather than living in a notebook.
    """
    # This path runs the marching solvers only. Until 2026-09-29 it never read
    # `solver`, so a joint spec fitted with `solver=collocation-simultaneous`
    # would have minted a shooting fit under a simultaneous id: a hashed
    # parameter that was never read.
    joint_solver = ctx.parameters.get("solver")
    if joint_solver not in (None, *_int.MARCHING_SOLVERS):
        raise ToolError(
            f"the joint (arrhenius-detailed-balance) path marches with one of "
            f"{list(_int.MARCHING_SOLVERS)} (default {_int.DEFAULT_SOLVER!r}); refusing to mint "
            f"under solver={joint_solver!r}, which it does not run")
    if joint_solver is not None:
        ctx.log(f"joint path solver {joint_solver}")
    if _simultaneous_options(ctx):
        raise ToolError("element_s / ncp / window_s / nlp_backend are parameters of the "
                        "collocation-simultaneous solver, which the joint path does not run")
    model = build_from_spec(mech, runs, solver=joint_solver)
    model, bounds_applied = _passed_bounds(ctx, model)
    multistart = int(ctx.parameters["multistart"])
    max_nfev = int(ctx.parameters["max_nfev"])
    # THE SCALE POLICY. `fitted`: the model's scale box is centred on the records'
    # physical value where every record states one (`thermo_model.build_from_spec`).
    # `physical` or a number: the scale is HELD, by removal from the optimisation
    # vector, at that value.
    policy, value = _scale(ctx)
    *_, iscale = model.slices()
    physical = data.campaign_physical_scale(runs)
    scale_pins = {}
    if policy == "physical":
        if physical is None:
            missing = sorted({m for r in runs for m in getattr(r, "scale_missing", ())})
            raise ToolError(
                "scale=physical needs every record's physical site-count scale, and "
                f"{[r.label for r in runs if r.physical_log10_scale is None]} do not state "
                f"{missing or 'it'}")
        scale_pins = {"log10_scale": physical}
    elif policy == "value":
        scale_pins = {"log10_scale": value}
    scale_record = {"policy": policy, "physical_log10_scale": physical,
                    **({"held_at": scale_pins["log10_scale"]} if scale_pins else
                       {"bounds": [float(model.lower[iscale]), float(model.upper[iscale])]})}
    ctx.log(f"scale: {scale_record}")

    if anchor_report is not None and "runs" not in anchor_report:
        # A JOINT anchor: the parent of a reduced mechanism, fitted jointly.
        # The child starts at the parent's optimum through its parameter
        # lineage -- the embedding point in the joint space (joint.warm_start_from_parent).
        # A PARENT SEED (contract 0.8.0) is already in THIS specification's
        # coordinates (`seed_of` was checked against it), so its "parent" is mech.
        if anchor_report.get("kind") == PARENT_SEED_KIND:
            parent_mech = mech
        else:
            parent_dir = next(ctx.input_path(i) for i in range(1, len(ctx.inputs))
                              if (ctx.input_path(i) / "report.json").exists()
                              and not (ctx.input_path(i) / "dataset.json").exists())
            parent_mech = mech_mod.from_document(_parent_spec_document(ctx, parent_dir))
        parent_model = build_from_spec(parent_mech, runs, solver=joint_solver)
        if list(parent_model.names) != list(anchor_report["parameters"]):
            raise ToolError(
                "the joint anchor's parameters do not match the model this tool builds for its "
                f"specification: anchor {anchor_report['parameters']}, built {list(parent_model.names)}")
        x0 = warm_start_from_parent(model, parent_model, np.asarray(anchor_report["theta"]))
        matched = [n for n in model.names if n in anchor_report["parameters"]]
        ctx.log(f"joint anchor: {len(matched)} of {model.n_params} parameters copied by name; "
                + (f"Briggs-Haldane pairs regressed for {list(model.q_names)}" if model.q_names else
                   "no Briggs-Haldane constant"))
    elif anchor_report is not None:
        # Anchor in ONE per-temperature basin -- the mid-campaign run, whose
        # fitted constants and equilibrium ladder seed (dH, dS) via the same
        # least-squares projection the warm start documents.
        anchor_runs = sorted(anchor_report["runs"],
                             key=lambda r: r["temperature_K"])
        mid = anchor_runs[len(anchor_runs) // 2]
        unseen = _unmeasured(mid)
        x0 = warm_start_for(
            model, dict(zip(mid["constants"], mid["log10_k"])),
            mid["temperature_K"], log10_scale=mid["log10_scale"], unseen=unseen)
        if unseen and model.parameterisation == "tst-detailed-balance":
            ctx.log(f"anchor constants the anchor fit could not see (refused or unidentified), "
                    f"seeded at most {UNSEEN_ANCHOR_MARGIN} decades below a TST anchor: {list(unseen)}")
    else:
        x0 = default_start(model)
    # The second family brackets the widest degeneracy -- the scale against the
    # product-forming constant -- by starting the scale at the centre of its box:
    # the record's physical value where the records state one (`joint.scale_centre`).
    x0_physical = x0.copy()
    x0_physical[iscale] = scale_centre(model)
    for name, held in scale_pins.items():
        x0[model.names.index(name)] = held
        x0_physical[model.names.index(name)] = held

    # `start` is hashed (when passed) because it selects the BASIN. On this
    # landscape the two deterministic start families converge to different
    # local optima -- anchored to interior/textbook thermochemistry, the
    # physical-scale bracket to a better-fitting bound-pinned corner -- and
    # which basin an artifact reports must be readable from its id. Each
    # family always gets multistart // 2 jittered starts, so a single-family
    # artifact reproduces the corresponding attempt of a `best` run exactly.
    start_choice = str(ctx.parameters.get("start", "best"))
    families = (("anchored", x0), ("physical-scale", x0_physical))
    if start_choice != "best":
        families = tuple(f for f in families if f[0] == start_choice)
        if not families:
            raise ToolError(
                "start must be 'best', 'anchored' or 'physical-scale', "
                f"got {start_choice!r}")

    # A family whose every start reaches a non-solution is REFUSED by the fitter;
    # it is logged and the other family decides. Both refused is
    # a refusal of the fit.
    # Each family is DESCENDED here and only the kept one is guarded below
    # (2026-10-16): the loser's audit, covariance, rise test and geometry were
    # computed and thrown away, one guard pass of the four a joint fit paid.
    attempts, kept_families = [], []
    for label, start in families:
        try:
            attempts.append(descend_joint(model, start, n_multistart=max(1, multistart // 2),
                                          max_nfev=max_nfev, seed_label=f"{mech.spec_id}:{label}",
                                          pins=scale_pins or None))
            kept_families.append((label, start))
        except RuntimeError as exc:
            ctx.log(f"start {label}: refused -- {exc}")
    if not attempts:
        raise ToolError("every start family of the joint fit was refused; see the log")
    families = tuple(kept_families)
    # Select by index, never by list.index(result): the result dataclass holds
    # numpy arrays, so its __eq__ is ambiguous and only an identity hit would
    # survive -- which is exactly why this worked whenever the first family won
    # and blew up the first time the second one did.
    best_index = min(range(len(attempts)),
                     key=lambda i: (not attempts[i].jacobian_was_finite,
                                    attempts[i].rss))
    result = attempts[best_index].guard()
    start_label = families[best_index][0]
    tau, taus = measure_tau(model, result)
    stderr = result.stderr(tau=1.0)
    stderr_tau = result.stderr(tau=tau)
    for (label, _), attempt in zip(families, attempts):
        ctx.log(f"start {label}: rss={attempt.rss:.4e} "
                f"jacobian_finite={attempt.jacobian_was_finite}")
    ctx.log(f"kept rss={result.rss:.4e}; tau={tau:.1f} samples -> intervals "
            f"sqrt(tau) wider; per-run R2 "
            + " ".join(f"{v:.3f}" for v in result.per_run_r2))

    # The mean driving composition per gas species, read off the mechanism's own
    # gas list (a fixed species name here used to raise AFTER the fit for a
    # mechanism without it).
    feed_mean = {name: float(np.mean([np.asarray(r.y)[:, j].mean() for r in runs]))
                 for j, name in enumerate(mech.gas)}
    jitter = _probe_joint(ctx, mech, model, result, max_nfev, pins=scale_pins or None)

    (ctx.workdir / "report.json").write_text(json.dumps({
        "spec_id": mech.spec_id,
        "parameterisation": model.parameterisation,
        "gas_parents": model.gas_parents,
        **({"jitter_probe": jitter} if jitter else {}),
        "gas_data_source": mech.document["thermodynamics"]["gas_data_source"],
        "parameters": list(result.names),
        "theta": [float(v) for v in result.theta],
        "stderr": [float(v) for v in stderr],
        "stderr_tau_inflated": [float(v) for v in stderr_tau],
        "tau_samples": float(tau),
        "tau_per_run": [float(t) for t in taus],
        "covariance": [[float(v) for v in row] for row in result.covariance],
        "rss": float(result.rss),
        "n_points": int(result.n_points),
        "per_run_r_squared": [float(v) for v in result.per_run_r2],
        "run_temperatures_K": [float(r.temperature_K) for r in runs],
        "feed_mean_mol_frac": feed_mean,
        "observed_species": sorted({r.observed_species for r in runs}),
        "solver": joint_solver or _int.DEFAULT_SOLVER,
        "scale_policy": scale_record,
        "starts": dict(result.starts),
        "start": start_choice,
        "start_label": start_label,
        "start_costs": {label: float(a.rss)
                        for (label, _), a in zip(families, attempts)},
        "jacobian_was_finite": bool(result.jacobian_was_finite),
        "jacobian_source": result.jacobian_source,
        "newton_residual_max": result.newton_residual_max,
        "optimality": result.optimality,
        "n_restarts": int(result.n_restarts),
        "descent": dict(getattr(result, "descent", {}) or {}),
        "constraints": list(getattr(model, "constraint_names", ()) or ()),
        "active_constraints": list(result.active_constraints),
        # Whether each variance may be quoted as an interval -- a separate claim
        # from the variance itself, carried so no reader has to infer it from
        # the magnitude. See derivcheck.beyond_linearization.
        "beyond_linearization": [bool(v) for v in result.beyond_linearization],
        # The manifold at this solution, recorded so `tcat-design` consumes it
        # instead of forming a second opinion about which directions are flat.
        "geometry": dict(getattr(result, "geometry", {}) or {}),
        "direction_half_widths": [float(v) for v in result.direction_half_widths],
        # Measured-over-predicted residual rise per live direction. The joint
        # result has carried this since the arbiter landed; only the per-run
        # writer was reporting it, so joint reports silently lacked a field
        # their consumers already guard for (`summaries.audit_table`).
        "direction_rises": [float(v) for v in result.direction_rises],
        "derivative_audit": result.derivative_audit,
        "converged": bool(result.converged),
        "message": result.message,
        # A parameter AT its physical bound is a finding, not a value: the
        # unconstrained optimum lies outside the physical box, so the bound is
        # doing the fitting. dS at 0 means "the model wants adsorption to lose
        # no entropy", which the parameterisation exists to forbid -- flag it
        # at the source rather than leaving readers to compare theta to the
        # spec's bounds by hand.
        "at_bounds": _at_bounds(result, model),
        **({"bounds_passed": bounds_applied} if bounds_applied else {}),
        "caveats": (
            "Local Laplace covariance on a ridged landscape: interval "
            "magnitudes move more between near-equivalent optima than the "
            "ranking does. stderr_tau_inflated is the honest column -- tau is "
            "measured from this fit's own residuals, not asserted. Any entry "
            "in at_bounds means the unconstrained optimum lies outside the "
            "physical box: read those values as constraints biting, not as "
            "measurements."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    _write_joint_ensemble(ctx, mech, model, result)
    _write_joint_model(ctx, mech, model, result, tau, dataset_documents,
                       solver=joint_solver or _int.DEFAULT_SOLVER,
                       channels=sorted({r.observed_species for r in runs}),
                       scale_policy=scale_record)


#: The document tcat-reduce writes when a rung stops `parent-not-optimal`.
PARENT_SEED_FILE = "parent-seed.json"
PARENT_SEED_KIND = "parent-seed"


class _Materialised:
    """The store as the fitter sees its own --in list: every input is materialised.

    The shared classifier treats an input the store does not hold as a seed it may
    skip (right for a tool REBUILDING a recorded fit) or refuses it. The fitter
    starts from the seed it is given and may pull an input from another site, so
    here every input exists and `get` pulls it, or raises naming it, as before."""

    def __init__(self, store):
        self._store = store

    def exists(self, artifact_id: str) -> bool:
        return True

    def get(self, artifact_id: str):
        return self._store.get(artifact_id)


def _parent_seed(ctx, index: int, directory, spec_document: dict) -> dict:
    """A tcat-reduce artifact as this fit's seed (contract 0.8.0, `parent_seed`).

    A rung that stops `parent-not-optimal` found a point where the parent fits
    better than at its reported optimum; tcat-reduce writes it as
    `parent-seed.json` in the SHAPE of a fit report's anchor, so it is read by the
    anchor's own code below and the refit's provenance cites the rung
    (2026-10-12). Refused by name when the reduce
    artifact carries no seed, or seeds another specification: a point in one
    mechanism's coordinates is not a start for another's.
    """
    path = directory / PARENT_SEED_FILE
    if not path.is_file():
        raise ToolError(
            f"input {index} ({ctx.inputs[index]}) is a tcat-reduce artifact with no "
            f"{PARENT_SEED_FILE}: only a rung that stopped `parent-not-optimal` carries a seed. "
            "To fit a reduced specification, pass the reduce artifact as input 0 instead.")
    seed = json.loads(path.read_text(encoding="utf-8"))
    want = spec_document.get("spec_id")
    if seed.get("seed_of") != want:
        raise ToolError(
            f"input {index} ({ctx.inputs[index]}) seeds {seed.get('seed_of')!r}, but this fit's "
            f"specification is {want!r}; a parent seed starts the refit of the parent it was "
            "found against, and of nothing else.")
    if seed.get("seed_of_artifact") and seed["seed_of_artifact"] != ctx.inputs[0]:
        raise ToolError(
            f"input {index} ({ctx.inputs[index]}) seeds artifact {seed['seed_of_artifact']}, "
            f"but input 0 is {ctx.inputs[0]}; pass the specification the rung reduced.")
    ctx.log(f"parent seed: {ctx.inputs[index]} (rung {seed.get('from_rung')}, "
            f"{seed.get('move')}{tuple(seed.get('steps') or ())} fitted {seed.get('child_ratio')} "
            "of the parent's residual)")
    return {**seed, "kind": PARENT_SEED_KIND}


def _parent_spec_document(ctx, parent_dir) -> dict:
    """The specification a joint anchor was fitted against: input 0 of its provenance."""
    from tcat_tool.sdk.provenance import read_record

    record = read_record(parent_dir)
    spec_id = (record.get("inputs") or [None])[0]
    if spec_id is None:
        raise ToolError("the joint anchor's provenance names no specification at input 0")
    from pathlib import Path

    return _read_spec(Path(ctx.store.get(spec_id)))


def _unmeasured(run: dict) -> tuple:
    """The anchor run's constants whose values are not evidence: refused by its guard
    OR not identifiable.

    Both kinds seed the joint fit just below their transition-state anchor where they
    sit above it (`joint.warm_start_tst`). Reading only the guard's refusals made the
    warm start depend on WHICH check flagged an unmeasured constant: on a set of
    anchored fits (2026-09-30) one constant was unidentified but not refused, drifted to
    the TST ceiling, and the joint fit refused to start over a negligible head room.
    A constant the anchor fit identified is still refused there -- that is the finding."""
    refused = list((run.get("geometry") or {}).get("refused_by_guard", []))
    unidentified = [n for n, ok in zip(run.get("constants", []), run.get("identifiable", [])) if not ok]
    return tuple(dict.fromkeys(refused + unidentified))


def _at_bounds(result, model, rel_tol: float = 1e-4) -> list:
    out = []
    for n, v, lo, hi in zip(result.names, result.theta,
                            model.lower, model.upper):
        tol = rel_tol * max(1.0, abs(hi - lo))
        if abs(v - lo) <= tol:
            out.append({"parameter": n, "value": float(v), "bound": "lower"})
        elif abs(v - hi) <= tol:
            out.append({"parameter": n, "value": float(v), "bound": "upper"})
    return out


#: The joint fit's identifiability flag, for coordinates in mixed units: a 95%
#: half-width below this fraction of the parameter's declared half-range, the
#: variance inside the quadratic's validity, and the parameter estimated.
JOINT_IDENTIFIABLE_FRACTION = 0.25
JOINT_IDENTIFIABILITY_CRITERION = (
    f"estimated (not held), 1.96*stderr below {JOINT_IDENTIFIABLE_FRACTION} of the declared "
    "half-range, and not beyond_linearization -- a coarse flag; read the covariance")


def _write_joint_ensemble(ctx, mech, model, result):
    import zlib

    rng = np.random.default_rng(zlib.crc32(f"{mech.spec_id}:joint".encode()))
    cov = np.asarray(result.covariance, dtype=float)
    # An INFINITE diagonal entry marks a curvature-artifact direction (see the
    # fitter's guard), and a direction beyond the linearisation is one the quadratic
    # does not describe: both are HELD at the point estimate in every draw, and the
    # rest are drawn conditional on them, inside the model's box (`laplace_draws`).
    sampled = sampled_mask(cov, result.beyond_linearization)
    ridges = ridge_pairs(cov, result.beyond_linearization, list(result.names),
                         getattr(result, "geometry", None))
    samples, n_clipped = laplace_draws(rng, result.theta, cov, sampled, model.lower,
                                       model.upper, n_samples=400, ridges=ridges)
    for r in ridges:
        sampled = np.array(sampled, dtype=bool)
        sampled[r["indices"]] = True

    declared_units = {p["name"]: p.get("units")
                      for p in mech.document.get("free_parameters", [])}
    units = [declared_units.get(n) or "" for n in result.names]
    stderr = result.stderr(tau=1.0)
    held = set(getattr(result, "pinned", {}) or {})
    identifiable = [bool(1.96 * s < JOINT_IDENTIFIABLE_FRACTION * (hi - lo) / 2)
                    and not bool(b) and n not in held
                    for n, s, lo, hi, b in zip(result.names, stderr, model.lower, model.upper,
                                               result.beyond_linearization)]
    not_sampled = [n for n, ok in zip(result.names, sampled) if not ok]

    Ensemble(
        method=ctx.parameters.get("method", "laplace"),
        parameter_names=list(result.names),
        parameter_units=units,
        parameter_transform="mixed",
        point_estimate=[float(v) for v in result.theta],
        samples=[[float(v) for v in row] for row in samples],
        identifiability={
            "criterion": JOINT_IDENTIFIABILITY_CRITERION,
            "identifiable": [n for n, ok in zip(result.names, identifiable) if ok],
            "unidentifiable": [n for n, ok in zip(result.names, identifiable) if not ok],
            "not_sampled": not_sampled,
            "sampled": [n not in not_sampled for n in result.names],
            "ridges": _ridge_report(ridges, list(result.names)),
            "draws_clipped_to_box": int(n_clipped),
            "max_abs_correlation": _max_off_diagonal(result.covariance),
        },
        notes=(
            "JOINT thermodynamically consistent fit: physical parameters, "
            "parameter_transform 'mixed' -- log10 pre-exponentials beside "
            "linear kJ/mol and J/(mol K); read parameter_units. Samples are "
            "Laplace draws; the tau-inflated errors are in report.json."
            + (f" Held at the point estimate in every draw (held, with no usable "
               f"curvature, or beyond the linearisation), so their constant column is not "
               f"an uncertainty: {', '.join(not_sampled)}. The rest are drawn conditional "
               "on those values, inside the model's box."
               if not_sampled else "")
            + "".join(f" {r['parameters'][0]} and {r['parameters'][1]} lie on a ridge: each "
                      f"alone is beyond the linearisation, but {r['drawn']} is determined "
                      f"(95% half-width {r['drawn_half_width_95']:.2g}); the ridge direction is "
                      "held and the combination is drawn, so the two columns move together by "
                      "the combination's spread, which is not either constant's own interval."
                      for r in _ridge_report(ridges, list(result.names)))
        ),
    ).write(ctx.workdir)
    ctx.log(f"wrote ensemble: {len(result.names)} physical parameters")


def _write_joint_model(ctx, mech, model, result, tau, dataset_documents, *, solver,
                       channels, scale_policy):
    from tcat_data import validate_model

    document = product.build_joint_model_document(
        mech=mech, model=model, result=result, tau=tau,
        dataset_documents=dataset_documents,
        fit_artifact_id=ctx.artifact_id, parameters=ctx.parameters,
        solver=solver, channels=channels, scale_policy=scale_policy,
        tool_version=FIT.tool_version)
    report = validate_model(document)
    if not report.ok:
        raise ToolError(
            f"the model document does not validate; refusing to commit it "
            f"inside a valid artifact:\n{report.render()}")
    for warning in report.warnings:
        ctx.log(f"model document warning: {warning}")
    (ctx.workdir / "model.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8")
    ctx.log(f"wrote model document {document['model_id']}")


def _write_model(ctx, mech, results, log10_scale, dataset_documents):
    """Emit the fitted model as a `model` document beside the ensemble.

    A conscious contract decision, recorded in the fit declaration's notes: the
    artifact's declared output kind stays `uncertainty-ensemble`, and the model
    document rides in the same directory the way report.json already does. The
    ensemble is the parameters; this is the product wrapper a registry lists and
    a publication cites -- and it is validated before writing, because an
    invalid model document in a valid artifact would surface at registration
    time with the artifact already immutable.
    """
    import zlib

    from tcat_data import validate_model

    anchor = max(results, key=lambda r: r.temperature_K)
    seed = zlib.crc32(f"{mech.spec_id}:{anchor.label}".encode())

    document = product.build_model_document(
        mech=mech,
        results=results,
        log10_scale=log10_scale,
        dataset_documents=dataset_documents,
        fit_artifact_id=ctx.artifact_id,
        parameters=ctx.parameters,
        seed=seed,
        tool_version=FIT.tool_version,
    )
    report = validate_model(document)
    if not report.ok:
        raise ToolError(
            f"the model document does not validate; refusing to commit it inside "
            f"a valid artifact:\n{report.render()}"
        )
    for warning in report.warnings:
        ctx.log(f"model document warning: {warning}")

    (ctx.workdir / "model.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8"
    )
    ctx.log(f"wrote model document {document['model_id']}")


def _max_off_diagonal(cov):
    """Largest absolute off-diagonal correlation, as a one-number summary.

    Reported because it is the number that says whether treating the parameters
    as independent would have been defensible. Near 1 means at least two
    constants are determined only in combination.
    """
    if cov is None:
        return None
    cov = np.asarray(cov, dtype=float)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    denom = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.max(np.abs(off))) if off.size else 0.0


def _read_spec(directory) -> dict:
    from pathlib import Path as _Path

    directory = _Path(directory)
    for candidate in sorted(directory.glob("*.json")):
        if candidate.name == "provenance.json":
            continue
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if "spec_id" in document and "family" in document:
            return document
    raise ToolError(
        f"input 0 ({directory.name}) is not a model specification. tcat-fit takes "
        "the specification first and the traces after it -- register one with "
        "tcat-spec."
    )


def _to_run(mech, document, table, dt, observed_species="CO2"):
    """`data.run_from`, with its errors re-raised as tool errors.

    The shaping logic lives in data.py because that module owns "reading an
    artifact into the shape the science needs", and because an example notebook
    needs to call it without importing a private name out of the CLI layer.
    """
    try:
        return data.run_from(mech, document, table, dt, observed_species)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


#: Truncation by rejection gives up after this many rounds of `n_samples` draws;
#: rows still outside the box are then clipped onto it, and the ensemble says how many.
MAX_REJECTION_ROUNDS = 200


def sampled_mask(cov, beyond) -> np.ndarray:
    """Which parameters a Laplace draw may move: a finite positive variance AND not
    beyond the linearisation (`FitResult.beyond_linearization`).

    The second condition is the one that was missing. The guarded covariance keeps
    a poorly determined direction's variance FINITE on purpose (its ordering is
    information), so a draw along it moved constants by tens or thousands of decades
    -- a value no box admits and no rate constant has. Beyond the linearisation the
    quadratic the variance is read from does not describe the residual; drawing from
    it is drawing from an approximation outside its own domain.
    """
    variances = np.diag(np.asarray(cov, dtype=float))
    beyond = np.asarray(list(beyond) + [False] * (len(variances) - len(beyond)), dtype=bool)
    return np.isfinite(variances) & (variances > 0.0) & ~beyond[:len(variances)]


#: Two parameters whose fitted correlation reaches this are one degree of freedom
#: wearing two names -- the pair rule `tcat-design` designs on, so the ensemble and
#: the design read one ridge the same way.
RIDGE_CORRELATION = 0.95

#: A variance at or below this (sd 1e-6 decades) is the guard's zero, not a precision:
#: no rate constant is determined to a millionth of a decade (`tcat-design`'s
#: ZERO_VARIANCE). A pair member at the guard's zero is a null column, never a ridge.
RIDGE_ZERO_VARIANCE = 1e-12


def _combination_label(names, coefficients) -> str:
    """(`log10_k1`, `log10_k_1`), (1, -1) -> `log10(k1/k_1)`; the design's spelling."""
    out = ""
    for i, (name, c) in enumerate(zip(names, coefficients)):
        base = "scale" if name == "log10_scale" else str(name).removeprefix("log10_")
        power = f"{abs(c):.3g}"
        term = base if power == "1" else f"{base}^{power}"
        out = (term if c > 0 else f"1/{term}") if i == 0 else \
            out + ("*" if c > 0 else "/") + term
    return f"log10({out})"


def ridge_pairs(cov, beyond, names, geometry=None) -> list[dict]:
    """The ridges an ensemble should hold as DIRECTIONS rather than as parameters.

    Two parameters each beyond the linearisation can still fix one combination
    tightly: k1 and k_1 of a fast adsorption slide together along a ridge thousands
    of decades long while K1 = k1/k_1 is known to thousandths. Holding both
    parameters holds K1 with them, so the ensemble showed no spread in the quantity
    the data determine best, and every constant correlated with it came out too
    narrow (k2 13x in the synthetic example). The ridge is one direction; the
    combination orthogonal to it is another, and only the first is beyond the
    linearisation.

    A pair qualifies when both members are beyond the linearisation, both have a
    variance above the guard's zero and inside the fit's free set, and they are one
    degree of freedom: a two-constant flat direction in the fit's geometry, or a
    fitted correlation of at least RIDGE_CORRELATION (the design's pair rule). The
    combination is released only when its own 95% half-width is inside the
    linearisation by the fit's own test (`derivcheck.DETERMINED_HALF_WIDTH_DECADES`,
    the width past which `beyond_linearization` refuses a direction); otherwise the
    pair stays held. Pairs are disjoint, strongest correlation first.

    Returns one dict per released ridge: indices, the unit `drawn` and `held`
    2-vectors (smallest- and largest-variance eigenvectors of the pair's covariance
    block), the combination's name and its 95% half-width."""
    from .derivcheck import DETERMINED_HALF_WIDTH_DECADES

    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    beyond = list(beyond) + [False] * (n - len(beyond))
    geometry = geometry or {}
    bare = [str(x).removeprefix("log10_") for x in names]
    free = {str(x).removeprefix("log10_") for x in geometry.get("free") or []}
    excluded = {str(x).removeprefix("log10_") for x in
                (geometry.get("null_columns") or []) + (geometry.get("refused_by_guard") or [])}
    diag = np.diag(cov)
    candidates = [i for i in range(n)
                  if beyond[i] and np.isfinite(diag[i]) and diag[i] > RIDGE_ZERO_VARIANCE
                  and np.isfinite(cov[i]).all() and bare[i] not in excluded
                  and (not free or bare[i] in free)]
    nominated = []
    for direction in geometry.get("flat_directions") or []:
        keys = [str(k).removeprefix("log10_") for k in direction]
        if len(keys) == 2 and all(k in bare for k in keys):
            i, j = bare.index(keys[0]), bare.index(keys[1])
            if i in candidates and j in candidates:
                nominated.append((-2.0, min(i, j), max(i, j)))
    for a, i in enumerate(candidates):
        for j in candidates[a + 1:]:
            r = cov[i, j] / np.sqrt(diag[i] * diag[j])
            if abs(r) >= RIDGE_CORRELATION:
                nominated.append((-abs(r), i, j))
    out, used = [], set()
    for _r, i, j in sorted(nominated):
        if i in used or j in used:
            continue
        block = cov[np.ix_([i, j], [i, j])]
        w, v = np.linalg.eigh(0.5 * (block + block.T))
        drawn, held = v[:, 0], v[:, 1]
        if drawn[0] < 0:
            drawn = -drawn
        if held[0] < 0:
            held = -held
        # The width of the NAMED combination (first coefficient 1), not of the unit
        # eigenvector: log10(k1/k_1) is sqrt(2) wider than (k1 - k_1)/sqrt(2).
        half = 1.96 * np.sqrt(max(float(w[0]), 0.0)) / abs(float(drawn[0]))
        if not (w[0] > RIDGE_ZERO_VARIANCE and half <= DETERMINED_HALF_WIDTH_DECADES):
            continue
        out.append({"indices": [int(i), int(j)], "drawn": drawn, "held": held,
                    "combination": _combination_label([names[i], names[j]],
                                                      drawn / drawn[0]),
                    "half_width_95": float(half)})
        used |= {i, j}
    return out


def laplace_draws(rng, mean, cov, sampled, lower, upper, *, n_samples, ridges=()):
    """Draws from the Laplace covariance, held parameters fixed, inside the box.

    Parameters not `sampled` are HELD at the point estimate in every row; the sampled
    ones are drawn from the CONDITIONAL covariance given the held ones (the Schur
    complement), so the rows describe the sampled parameters with the others at
    their values -- which is what holding them means -- rather than a marginal that
    still carries the held directions' variance. Rows outside [lower, upper] are
    rejected and redrawn (a truncated Gaussian): a box is a hard statement about
    what a parameter can be. Returns (samples, n_clipped).

    `ridges` (from `ridge_pairs`) hold a DIRECTION instead of two parameters: each
    pair is rotated onto its (drawn, held) eigenvectors, the held coordinate is
    conditioned on like a held parameter and the drawn one is sampled, and every row
    is rotated back. The rotation is orthonormal, so nothing else changes; the box
    is tested on the rotated-back rows, where it is a box."""
    mean = np.asarray(mean, dtype=float)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    n = len(mean)
    samples = np.tile(mean, (n_samples, 1))
    cov = np.asarray(cov, dtype=float)
    cov = np.where(np.isfinite(cov), cov, 0.0) if ridges else cov
    cov = 0.5 * (cov + cov.T)
    sampled = np.array(sampled, dtype=bool)
    rotation = np.eye(n)
    for ridge in ridges:
        i, j = ridge["indices"]
        rotation[np.ix_([i, j], [i, j])] = np.vstack([ridge["drawn"], ridge["held"]])
        sampled[i], sampled[j] = True, False
    moving = sampled.copy()
    for ridge in ridges:
        moving[ridge["indices"]] = True
    if ridges:
        cov = rotation @ cov @ rotation.T
        cov = 0.5 * (cov + cov.T)
    s_idx = np.where(sampled)[0]
    if len(s_idx) == 0:
        return samples, 0
    h_idx = np.where(~sampled)[0]
    cov_ss = cov[np.ix_(s_idx, s_idx)]
    if len(h_idx):
        cov_sh = np.where(np.isfinite(cov[np.ix_(s_idx, h_idx)]), cov[np.ix_(s_idx, h_idx)], 0.0)
        cov_hh = np.where(np.isfinite(cov[np.ix_(h_idx, h_idx)]), cov[np.ix_(h_idx, h_idx)], 0.0)
        cov_ss = cov_ss - cov_sh @ np.linalg.pinv(cov_hh, hermitian=True) @ cov_sh.T
        cov_ss = 0.5 * (cov_ss + cov_ss.T)
    values, vectors = np.linalg.eigh(cov_ss)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    m_idx = np.where(moving)[0]
    lo, hi = lower[m_idx], upper[m_idx]
    rotated_mean = rotation @ mean

    def draw(k):
        rows = np.tile(rotated_mean, (k, 1))
        rows[:, s_idx] += rng.normal(size=(k, len(s_idx))) @ root.T
        return (rows @ rotation)[:, m_idx]       # rotation is orthonormal: R^T x'

    accepted = []
    for _round in range(MAX_REJECTION_ROUNDS):
        draws = draw(n_samples)
        inside = np.all((draws >= lo) & (draws <= hi), axis=1)
        accepted.extend(draws[inside])
        if len(accepted) >= n_samples:
            break
    n_clipped = max(n_samples - len(accepted), 0)
    if n_clipped:
        accepted.extend(np.clip(draw(n_clipped), lo, hi))
    samples[:, m_idx] = np.asarray(accepted[:n_samples])
    return samples, n_clipped


def _ridge_report(ridges, names) -> list[dict]:
    """The ensemble's record of each ridge held as a direction."""
    return [{"parameters": [names[i] for i in r["indices"]],
             "drawn": r["combination"],
             "drawn_half_width_95": r["half_width_95"],
             "held_direction": {names[i]: float(c) for i, c in zip(r["indices"], r["held"])},
             "meaning": ("drawn along the combination only; the two columns move together "
                         "by the combination's spread, which is not either constant's own "
                         "interval -- each alone is beyond the linearisation")}
            for r in ridges]


def _draw_laplace(rng, anchor, *, n_samples, lower, upper):
    """Draw from the FULL Laplace covariance, not from its diagonal.

    Drawing each parameter independently was the original mistake here, and it
    is a quiet one: the samples look right, the marginal intervals are correct,
    and everything downstream that uses only marginals agrees. What is lost is
    the correlation structure -- and that is precisely what an uncertainty
    ensemble exists to carry. `tcat-fit`'s own declaration says so: a covariance
    summary is a derived artifact "because Gaussian summaries discard exactly the
    correlation structure design needs". A diagonal draw discards it just as
    thoroughly while looking like a sample.

    It matters most where it is hardest to notice. In this fit the rate constants
    are strongly correlated -- several are only determined as products -- so an
    independent draw implies a posterior far tighter than the data supports, and
    every D-optimal design computed from it would be optimising the wrong
    information matrix.

    The covariance is regularised onto the positive semi-definite cone before
    sampling. `pinv(J^T J)` on a rank-deficient Jacobian -- which is what an
    unidentifiable constant produces -- can come back with small negative
    eigenvalues from rounding, and `multivariate_normal` would either warn or
    quietly return nonsense.
    """
    cov = anchor.covariance
    mean = np.asarray(anchor.free_point_estimate, dtype=float)
    if cov is None:
        sd = np.r_[np.asarray(anchor.log10_k_stderr, float), float(anchor.log10_scale_stderr)]
        cov = np.diag(np.where(np.isfinite(sd), sd, 0.0) ** 2)
    sampled = sampled_mask(cov, anchor.beyond_linearization or [])
    ridges = ridge_pairs(cov, anchor.beyond_linearization or [],
                         list(anchor.free_parameter_names), getattr(anchor, "geometry", None))
    samples, n_clipped = laplace_draws(rng, mean, cov, sampled, lower, upper,
                                       n_samples=n_samples, ridges=ridges)
    for r in ridges:
        sampled = np.array(sampled, dtype=bool)
        sampled[r["indices"]] = True
    return samples, sampled, n_clipped, ridges


def _write_ensemble(ctx, mech, results, log10_scale, jitter_probe=None):
    """Emit the uncertainty ensemble, plus a per-run report beside it."""
    anchor = max(results, key=lambda r: r.temperature_K)
    declared_units = {p["name"]: p.get("units")
                      for p in mech.document.get("free_parameters", [])}
    # The scale factor is a fitted parameter and belongs in the ensemble with the
    # rest. Leaving it in a sibling report file meant the ensemble -- the document
    # experiment design consumes -- could not reconstruct the prediction it
    # describes, because `predict` takes the constants AND the scale.
    names = list(anchor.free_parameter_names)
    units = [declared_units.get(n.removeprefix("log10_")) or "log10(1/s)"
             for n in anchor.free_parameter_names]
    if anchor.scale_was_free:
        units[-1] = "log10(mol_sites/(mol/s))"

    # crc32 over the mechanism and run, not hash(): Python salts str hashes per
    # process, so hash() would draw a different ensemble on every invocation and
    # the artifact would not be reproducible from its own id.
    import zlib

    rng = np.random.default_rng(zlib.crc32(f"{mech.spec_id}:{anchor.label}".encode()))
    kb = fitting.constant_bounds(mech)
    scale_box = data.fitted_scale_box(anchor.scale_policy)
    samples, sampled, n_clipped, ridges = _draw_laplace(
        rng, anchor, n_samples=400, lower=np.r_[kb[:, 0], scale_box[0]],
        upper=np.r_[kb[:, 1], scale_box[1]])
    # A parameter held by the fit, at a bound, refused by the guard, or lying along
    # a direction beyond the linearisation is HELD AT ITS POINT ESTIMATE in every
    # draw: its column in the ensemble is a constant, which is not a statement that
    # it is known.
    not_sampled = [n for n, ok in zip(names, sampled) if not ok]
    flags = product.identifiable_with_scale(anchor)
    policy = (anchor.scale_policy or {}).get("policy", "fitted")
    max_corr = _max_off_diagonal(anchor.covariance)

    Ensemble(
        method=ctx.parameters.get("method", "laplace"),
        parameter_names=names,
        parameter_units=units,
        parameter_transform="log10",
        point_estimate=[float(v) for v in anchor.free_point_estimate],
        samples=[[float(v) for v in row] for row in samples],
        identifiability={
            "criterion": fitting.IDENTIFIABILITY_CRITERION,
            "identifiable": [n for n, ok in zip(names, flags) if ok],
            "unidentifiable": [n for n, ok in zip(names, flags) if not ok],
            "not_sampled": not_sampled,
            "sampled": [n not in not_sampled for n in names],
            "ridges": _ridge_report(ridges, names),
            "draws_clipped_to_box": int(n_clipped),
            "scale_was_fitted": bool(anchor.scale_was_free),
            "max_abs_correlation": max_corr,
            "criterion_caveat": (
                "The identifiable flags are MARGINAL: each is a 95% interval half-width "
                "for one constant with the others free. A large off-diagonal correlation "
                f"({max_corr:.3f} here) means constants can be determined essentially only "
                "in combination -- each with a tight marginal interval while the pair is "
                "undetermined along the ridge between them. Profile likelihood "
                "(tcat-profile) is the criterion that looks at the covariance rather than "
                "its diagonal." if max_corr is not None else
                "The identifiable flags are MARGINAL; no covariance was recorded."),
        },
        convergence={
            "converged": all(r.converged for r in results),
            "r_squared": {r.label: float(r.r_squared) for r in results},
            # Derivative provenance: which Jacobian each run's covariance was
            # built on, per the mint-time audit (derivcheck.audit_jacobian).
            "jacobian_source": {r.label: r.jacobian_source for r in results},
            "newton_residual_max": {
                r.label: (float(r.newton_residual_max)
                          if r.newton_residual_max is not None else None)
                for r in results},
            "solver": anchor.solver,
            "starts": {r.label: dict(r.starts) for r in results},
        },
        notes=(
            "Samples are drawn from the FULL Laplace covariance, not from its "
            "diagonal: the correlation structure is the part an experiment-design "
            "criterion actually uses.\n\n"
            f"Fitted by tcat-fit against mechanism {mech.spec_id!r} "
            f"({mech.name}): {len(mech.steps)} steps, {mech.n_constants} free "
            "constants, solver "
            f"{anchor.solver}. The mechanism is input 0 of this artifact, so the "
            "provenance chain records exactly which one produced these numbers and "
            "a different mechanism is a different artifact rather than an edit. "
            f"The point estimate is the {anchor.temperature_K - 273.15:.0f} C anchor "
            f"run; site-count scale policy {policy!r} "
            + ("(fitted at the anchor and held at that value for the other runs)."
               if policy == "fitted" and not (anchor.scale_policy or {}).get("policy") == "bed"
               else "(held, not fitted)." if policy in ("physical", "value")
               else "(supplied by the bed).")
            + "\n\nThe samples are a Laplace (delta-method) draw about the optimum in "
            "log10 space: they describe local curvature, not the full posterior."
            + (" The non-anchor runs held the anchor's fitted scale: their stderr is "
               "conditional on that value, their identifiable flags propagate its "
               "uncertainty (report.json runs[].held_scale, conditional_on); the flags "
               "here are the anchor's."
               if policy == "fitted" and len(results) > 1 else "")
            + (f" Held at the point estimate in every draw (held by the fit, at a bound, "
               f"refused by the guard, or along a direction beyond the linearisation), so "
               f"their constant column is not an uncertainty: {', '.join(not_sampled)}. The "
               "other parameters are drawn conditional on those values."
               if not_sampled else "")
            + "".join(f" {r['parameters'][0]} and {r['parameters'][1]} lie on a ridge: each "
                      f"alone is beyond the linearisation, but {r['drawn']} is determined "
                      f"(95% half-width {r['drawn_half_width_95']:.2g}); the ridge direction is "
                      "held and the combination is drawn, so the two columns move together by "
                      "the combination's spread, which is not either constant's own interval."
                      for r in _ridge_report(ridges, names))
            + " Every draw lies inside the parameters' boxes (a truncated Gaussian)."
        ),
    ).write(ctx.workdir)

    report = {
        "family": MODEL_FAMILY,
        "spec_id": mech.spec_id,
        "mechanism_name": mech.name,
        "n_steps": len(mech.steps),
        "n_free_constants": mech.n_constants,
        "constants": list(mech.constant_names),
        "shared_log10_scale": float(log10_scale),
        # The gas each run's objective compared against, as the joint report states
        # it: a consumer predicting this fit's observable (tcat-design) reads it here
        # instead of assuming one.
        **({"observed_species": observed} if (observed := sorted(
            {r.observed_species for r in results if getattr(r, "observed_species", None)}))
           else {}),
        "runs": [r.as_dict() for r in results],
        **({"jitter_probe": jitter_probe} if jitter_probe else {}),
        "arrhenius": [
            a for a in (fitting.arrhenius(results, i)
                        for i in range(mech.n_constants)) if a
        ],
        "arrhenius_caveat": (
            "NOT PHYSICALLY RECONCILED. These are weighted regressions of the fitted "
            "per-temperature constants against 1/T, a diagnostic of how well the "
            "temperatures agree with each other, not a kinetic result: nothing "
            "constrains an activation energy's sign, and the regressions are weighted by "
            "the per-run CONDITIONAL stderr: a held scale's error is one offset common to "
            "every run, which moves an intercept and not a slope (each run's "
            "`held_scale` carries the marginal widths). A thermodynamically consistent "
            "fit across temperature is a specification with a thermodynamics block."
        ),
        "identifiability_criterion": fitting.IDENTIFIABILITY_CRITERION,
    }
    (ctx.workdir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


FIT = Tool(
    spoke=SPOKE,
    version=__version__,
    # The tcat-* libraries whose source is part of this tool's identity. Declared,
    # and a test asserts the declaration covers the measured import closure.
    libraries=("tcat_kinetics",),
    name="tcat-fit",
    prefix="fit",
    help="Fit the microkinetic mechanism of the model specification (input 0) to "
         "measured concentration transients.",
    epilog="Input 0 is the model specification; inputs 1.. are concentration datasets, "
           "plus at most one seed (a fit artifact or a tcat-reduce parent seed), routed by "
           "document kind. See the README for which parameters each path reads.",
    run=_fit,
    min_inputs=1,
    add_arguments=_fit_arguments,
    hashed_parameters=_fit_hashed,
    artifact_name=_fit_name,
    default_durability="durable",
    # One id, one set of bytes -- unless a run's jitter probe finds its geometry
    # machine-sensitive, in which case THAT run is minted stochastic
    # (`probe.apply`; tcat-tool-standard#22, stage 2).
    determinism="deterministic",
    # A --param key the hub declaration does not list is refused before the id is
    # computed; a key the declaration lists but the dispatched path does not read
    # is refused in `_check_reads`.
    known_parameters="declaration",
    notes="The mechanism is input 0, a model-spec artifact; see tcat_kinetics.mechanism.",
)


fit_main = entry_point(FIT)

