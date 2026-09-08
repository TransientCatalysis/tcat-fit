"""The three conforming commands this spoke provides.

    tcat-ingest-coox     --manifest <dataset.json>      -> canonical artifact
    tcat-calibrate-coox  --in RAW --in CAL              -> derived artifact
    tcat-fit-coox        --in CONC [--in CONC ...]      -> uncertainty ensemble

Each is checked black-box against the hub's declaration:

    tcat-conform tcat-fit-coox --as tcat-fit

The contract obligations -- exactly one artifact id on stdout, deterministic
ids, `--dry-run` that writes nothing, atomic commit, a provenance record -- are
carried by the SDK's `Tool`. What is left here is the three things only this
spoke knows: its flags, which of them enter the hash, and what to write.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

#: This spoke's identity, hashed into every artifact these tools mint.
#: Bump `__version__` in `tcat_coox/__init__.py` whenever a change here
#: alters what a tool OUTPUTS -- that is what makes older artifacts stale
#: instead of silently reused. `tcat-spoke fingerprint --check` enforces it.
SPOKE = "tcat-analysis-coox"

from tcat_coox import __version__  # noqa: E402


from tcat_analysis.sdk.contract import RunContext, Tool, ToolError, entry_point
from tcat_analysis.sdk.ensemble import Ensemble

from . import (axial_fit as axial_fit_mod, calibrate,
               campaign as campaign_mod, data,
               design as design_mod, fit as fitting,
               integrate as _int,
               mechanism as mech_mod, product, report as report_mod)

CONVERTER = "ms-csv"
MODEL_FAMILY = "microkinetic"


def _short_name(text: str) -> str:
    """A name segment for an artifact id: lowercase, hyphenated, no run of dashes.

    The id grammar allows [a-z0-9] separated by single hyphens. Names here come
    from dataset ids, which already satisfy that, but they are normalised anyway
    so an id is never rejected for a character nobody chose deliberately.
    """
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in text.lower())
    return "-".join(part for part in cleaned.split("-") if part) or "artifact"


def _ingest_name(args, _inputs) -> str:
    """Name an ingest artifact after the dataset it ingests.

    Without this the name segment falls back to the tool prefix, and every
    ingested artifact reads `canon-canon-<date>-<hash>` -- which is a valid id
    that tells a human nothing about which run it holds.
    """
    import json as _json

    document = _json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    return _short_name(document.get("dataset_id", "dataset"))


# ----------------------------------------------------------------- spec


def _spec_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", required=True, metavar="PATH",
                   help="model-spec document to register (the boundary exception: "
                        "minting a specification's first id is what this does)")


def _spec_hashed(args, params: dict) -> dict:
    """Hash the specification body itself.

    THE reason a mechanism can be an artifact at all. The id is a content hash of
    what the mechanism actually says, so two mechanisms differing in a single
    reversibility flag get different ids with nobody coordinating to make that
    true -- which is exactly what a curated name registry was there to guarantee,
    and could only guarantee by review.
    """
    out = dict(params)
    document = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out.setdefault("spec_id", document.get("spec_id", "unknown"))
    body = {k: v for k, v in document.items()
            if k in ("family", "mechanism", "architecture", "library",
                     "free_parameters", "parameter_transform")}
    out.setdefault("specification", body)
    return out


def _spec_name(args, _inputs) -> str:
    document = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    return _short_name(document.get("spec_id", "spec"))


def _spec(ctx: RunContext) -> None:
    path = Path(ctx.args.spec).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))

    from tcat_standard import validate_model_spec

    report = validate_model_spec(document)
    if not report.ok:
        raise ToolError(
            f"{path.name} is not a valid model specification:\n{report.render()}"
        )
    for warning in report.warnings:
        ctx.log(f"warning {warning}")

    # Parse it here as well as validate it. The schema says the document is
    # well formed; this says the mechanism is one this spoke can actually build,
    # and finding that out now beats finding out inside a fit.
    if document.get("family") == "microkinetic":
        parsed = mech_mod.from_document(document)
        ctx.log(parsed.describe())
        checked = mech_mod.validate_with_discopt(
            parsed, [1.0] * parsed.n_constants, 500.0
        )
        if not checked["ok"]:
            raise ToolError(
                "discopt-mkm rejects this mechanism (element or site balance): "
                + "; ".join(checked["errors"])
            )
        ctx.log(f"discopt-mkm validates it; {parsed.n_constants} free constants")

    # Stamp the artifact id into the committed copy, under extensions -- the
    # designated escape hatch, ignored by validation and NOT part of the hashed
    # body. Downstream documents (the model product) cite the mechanism by this
    # id; without the stamp they would have to reconstruct it from provenance,
    # which a document reader may not have access to.
    committed = dict(document)
    committed.setdefault("extensions", {})["artifact_id"] = ctx.artifact_id
    (ctx.workdir / "model-spec.json").write_text(
        json.dumps(committed, indent=2) + "\n", encoding="utf-8"
    )


# --------------------------------------------------------------- design


def _design_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--criterion", default="ds-optimal",
                   help="design criterion from the hub's `design-criteria` registry")
    p.add_argument("--protocol", default="prbs",
                   help="protocol family to design over")
    p.add_argument("--n-candidates", type=int, default=240,
                   help="grid size cap; the enumerated grid is truncated to this")
    p.add_argument("--dt", type=float, default=0.05,
                   help="integration timestep for candidate simulation")
    p.add_argument("--bounds", default="prototype-2026-08-25",
                   help="which design-bounds table to use")
    p.add_argument("--seed", type=int, default=1,
                   help="LFSR seed proposed for every candidate")


def _design_hashed(args, params: dict) -> dict:
    """Everything that changes which experiment is proposed.

    `--bounds` is hashed by NAME because the bounds table is prototype data
    derived from the measured envelope, not reactor limits anyone has signed
    off: when Rioux supplies real limits the table changes, and every design
    computed under the old one must remain distinguishable rather than being
    silently superseded.

    `design_budget_s` is the one deliberate EXCLUSION, joining `--resume-from`
    as a parameter that cannot change what a committed artifact says. It is a
    wall-clock ceiling that makes scoring REFUSE rather than truncate, so a run
    either produces the whole design or produces nothing; two budgets that both
    complete produce byte-identical output. Hashing it would split one result
    across as many ids as people had patience, which is the opposite of what
    content addressing is for. Its cost is real and stated: raising it is how a
    slow posterior gets designed for, and the refusal message says so.
    """
    out = {k: v for k, v in params.items() if k != "design_budget_s"}
    out.setdefault("criterion", args.criterion)
    out.setdefault("protocol", args.protocol)
    out.setdefault("n_candidates", args.n_candidates)
    out.setdefault("dt", args.dt)
    out.setdefault("bounds", args.bounds)
    out.setdefault("seed", args.seed)
    return out


def _design_name(_args, inputs) -> str:
    stem = inputs[0].split("-20")[0] if inputs else "design"
    parts = [p for p in stem.split("-") if p not in ("fit", "conc", "canon")]
    return _short_name("-".join(parts) + "-next") if parts else "design"


CRITERION_KEYS = {
    "d-optimal": "log_det_v_post",
    "ds-optimal": "ds_log_det_v_targets",
    "e-optimal": "e_max_eig_v",
}


def _design(ctx: RunContext) -> None:
    """Rank candidate experiments against the current posterior.

    Reads the fit artifact whole: the ensemble for the parameter estimate, the
    report for the covariance and residual scale, and the model document for
    the mechanism it cites -- then resolves that mechanism through the store.
    Design needs the forward model, and the declaration deliberately does not
    pass it: the provenance chain already records which mechanism produced this
    posterior, and re-deriving it from the chain is what keeps a design from
    being computed against a mechanism the fit never used.
    """
    criterion = ctx.parameters.get("criterion", "ds-optimal")
    if criterion == "max-discrimination":
        _design_discriminate(ctx)
        return
    if criterion not in CRITERION_KEYS:
        raise ToolError(
            f"this spoke implements {sorted(CRITERION_KEYS)} plus "
            f"max-discrimination (two fit inputs), not {criterion!r}. "
            "eig needs a SAMPLED posterior and is declared in the hub but "
            "not implemented here."
        )

    fit_dir = ctx.input_path(0)
    ensemble = _read_named(fit_dir, "parameter_names")
    report = json.loads((fit_dir / "report.json").read_text(encoding="utf-8"))
    model = json.loads((fit_dir / "model.json").read_text(encoding="utf-8"))

    if report.get("reactor") is not None:
        # Refuse rather than design with the wrong forward model: the candidate
        # simulator in design.py is the GRADIENTLESS predictor (scale x
        # production), and scoring axial-posterior candidates through it would
        # rank experiments for a reactor the fit did not use. Silent wrongness
        # in a designed experiment costs a beam run, not a warning.
        raise ToolError(
            "this fit was made under an axially-dispersed reactor "
            f"({report['reactor'].get('kind')}), and the design candidate "
            "simulator is differential. Designing against an axial posterior "
            "needs an axial score_candidate, which is not implemented -- see "
            "AFFILIATED-TOOLS.md and the September agenda."
        )


    mech = _resolve_mechanism(ctx, model)
    ctx.log(f"designing against mechanism {mech.spec_id}")

    if report.get("parameterisation") in campaign_mod.JOINT_PARAMETERISATIONS:
        _design_thermo(ctx, mech, report, criterion)
        return

    names = list(ensemble["parameter_names"])
    estimate = np.asarray(ensemble["point_estimate"], dtype=float)
    anchor = max(report["runs"], key=lambda r: r["temperature_K"])
    covariance = np.asarray(anchor["covariance"], dtype=float)
    if covariance.shape[0] != len(names):
        raise ToolError(
            f"the ensemble names {len(names)} parameters but the report's "
            f"covariance is {covariance.shape[0]}x{covariance.shape[0]}; refusing "
            "to design against a mismatched posterior"
        )

    # FIX AND DESIGN. Pin what the fit could not separate, then design for what
    # is left -- which is also what makes the information matrix invertible on
    # the determined subspace without a manual sensitivity pre-screen.
    pins = design_mod.select_pins(covariance, names)
    pinned = {p.index for p in pins}
    free_indices = [i for i in range(len(names)) if i not in pinned]
    if not free_indices:
        raise ToolError("every parameter was pinned; nothing left to design for")
    for pin in pins:
        ctx.log(f"pinned {pin.name}: {pin.reason}")

    free_cov = covariance[np.ix_(free_indices, free_indices)]

    # Ds targets: the worst-determined survivors, which is the whole point of
    # targeted design -- an all-parameter criterion spends its budget on
    # constants that are already pinned down.
    marginals = np.sqrt(np.clip(np.diag(free_cov), 0.0, None))
    order = np.argsort(marginals)[::-1]
    targets = sorted(order[: max(1, len(order) // 3)].tolist())
    ctx.log("Ds targets: " + ", ".join(names[free_indices[t]] for t in targets))

    sigma2 = _residual_variance(report)
    feed_o2 = _feed_o2(report)
    grid = design_mod.candidate_grid(
        anchor_temperature_K=anchor["temperature_K"], feed_o2=feed_o2,
        seed=int(ctx.parameters.get("seed", 1)),
    )[: int(ctx.parameters.get("n_candidates", 240))]
    ctx.log(f"scoring {len(grid)} candidates (sigma^2 = {sigma2:.3e})")

    scores = []
    for i, candidate in enumerate(grid):
        scores.append(design_mod.score_candidate(
            mech, candidate,
            free_estimate=estimate, prior_covariance=free_cov,
            free_indices=free_indices, target_positions=targets,
            sigma2=sigma2, dt=float(ctx.parameters.get("dt", 0.05)),
        ))
        if (i + 1) % 40 == 0:
            ctx.log(f"  {i + 1}/{len(grid)}")

    key = CRITERION_KEYS[criterion]
    ranked = sorted(scores, key=lambda s: getattr(s, key))
    best = ranked[0]

    winner = dict(best.candidate)
    winner["notes"] = (
        f"DESIGNED by tcat-design-coox under {criterion}, against the posterior "
        f"in {ctx.inputs[0]}. Ds gain {best.ds_gain:.3f}x on targets "
        + ", ".join(names[free_indices[t]] for t in targets)
        + f"; dynamic information ratio {best.dir_ratio:.1f}. "
        + ("PINNED for this design: "
           + "; ".join(f"{p.name} ({p.reason})" for p in pins)
           if pins else "No parameters needed pinning.")
        + " Bounds are PROTOTYPE, derived from the measured campaign envelope "
          "and pending Rioux-lab sign-off -- see the design report."
    )
    from tcat_standard import validate_protocol
    check = validate_protocol(winner)
    if not check.ok:
        raise ToolError(
            f"the designed protocol does not validate; refusing to propose an "
            f"experiment nobody can ingest:\n{check.render()}"
        )

    (ctx.workdir / "protocol.json").write_text(
        json.dumps(winner, indent=2) + "\n", encoding="utf-8")

    inert = [s for s in scores if s.dir_ratio < 1.0]
    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": criterion,
        "spec_id": mech.spec_id,
        "posterior_from": ctx.inputs[0],
        "parameters": names,
        "pinned": [{"name": p.name, "reason": p.reason} for p in pins],
        "ds_targets": [names[free_indices[t]] for t in targets],
        "residual_variance": sigma2,
        "bounds": design_mod.PROTOTYPE_BOUNDS,
        "n_candidates": len(scores),
        "n_inert_candidates": len(inert),
        "inert_note": (
            "A candidate whose predicted observable never moves more than ~1 "
            "sigma cannot identify anything, whatever its determinant says. "
            "Counted here as a triage check on the grid, not silently dropped."
        ),
        "ranking": [
            {
                "rank": i + 1,
                "temperature_C": s.candidate["base_conditions"]["temperature_K"] - 273.15,
                "bit_period_s": s.candidate["parameters"]["waveform"]["bit_period_s"],
                "register_length": s.candidate["parameters"]["waveform"]["register_length"],
                "high_mol_frac": s.candidate["parameters"]["high_mol_frac"],
                "log_det_v_post": s.log_det_v_post,
                "ds_log_det_v_targets": s.ds_log_det_v_targets,
                "e_max_eig_v": s.e_max_eig_v,
                "ds_gain": s.ds_gain,
                "dir_ratio": s.dir_ratio,
            }
            for i, s in enumerate(ranked[:20])
        ],
        "caveats": (
            "Local design at the current estimate: the information matrix is "
            "evaluated where the fit landed, so a design is only as good as that "
            "estimate. The loop is self-correcting in the usual way -- design, "
            "measure, refit, redesign -- but a single round proves nothing on its "
            "own. Validate with predicted-vs-actual information gain (the closed "
            "loop in pipeline/run_doe_loop.py) before trusting a ranking."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    ctx.log(f"best: {best.candidate['base_conditions']['temperature_K'] - 273.15:.0f} C, "
            f"bit period {best.candidate['parameters']['waveform']['bit_period_s']} s, "
            f"Ds gain {best.ds_gain:.3f}x, DIR {best.dir_ratio:.1f}")
    if len(inert) == len(scores):
        ctx.log("WARNING: every candidate is inert (DIR < 1) -- the grid cannot "
                "inform this posterior")


def _read_named(directory, marker):
    for candidate in sorted(directory.glob("*.json")):
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if marker in document:
            return document
    raise ToolError(f"no document with {marker!r} in {directory.name}")


def _resolve_mechanism(ctx, model):
    ref = (model.get("architecture") or {}).get("mechanism_ref")
    if not ref:
        raise ToolError(
            "the fit's model document cites no mechanism_ref, so the mechanism "
            "it used cannot be recovered. Re-run the fit with a registered "
            "specification."
        )
    spec_id = ref.removeprefix("art://")
    try:
        spec_dir = Path(ctx.store.get(spec_id))
    except Exception as exc:
        raise ToolError(
            f"the mechanism {spec_id} is not in this store: {exc}. Design needs "
            "the forward model, so the specification must travel with the fit."
        ) from None
    return mech_mod.from_document(_read_named(spec_dir, "spec_id"))


def _residual_variance(report):
    """Noise scale implied by the fit, since no channel states one.

    Pooled residual sum of squares over degrees of freedom. Honest but weak: it
    conflates model error with measurement error, so a design computed from it
    inherits that conflation. The alternative -- assuming a sigma -- would be
    worse and less visible.
    """
    total_rss = sum(r["residual_sum_of_squares"] for r in report["runs"])
    total_n = sum(r["n_points"] for r in report["runs"])
    dof = max(total_n - report["n_free_constants"] - 1, 1)
    return float(total_rss / dof)


def _feed_o2(report):
    return 0.195


# --------------------------------------------------------------- ingest


def _ingest_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--manifest", required=True, metavar="PATH",
                   help="dataset document to ingest (the one exception to "
                        "inputs-are-ids: this is what mints the first id)")
    p.add_argument("--converter", default=CONVERTER,
                   help="converter name from the hub's `converters` registry")


def _ingest_hashed(args, params: dict) -> dict:
    """Hash the converter, the dataset id, and the source checksums.

    The checksums are the point: two runs of this tool over the same manifest
    must agree, and if the bytes under the manifest change the id must change
    with them. Matches the hub's `ingest.tool.json` declaration exactly.
    """
    out = dict(params)
    document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out.setdefault("converter", args.converter)
    out.setdefault("dataset_id", document.get("dataset_id", "unknown"))
    out.setdefault(
        "source_sha256",
        sorted(f["sha256"] for f in document.get("files", []) if "sha256" in f),
    )
    return out


def _ingest(ctx: RunContext) -> None:
    manifest = Path(ctx.args.manifest).resolve()
    document = json.loads(manifest.read_text(encoding="utf-8"))
    ctx.log(f"ingesting {document.get('dataset_id')} from {manifest.name}")

    _validate_or_raise(document, "dataset")

    root = manifest.parent
    while root != root.parent and not (root / ".standard-version").exists():
        root = root.parent

    entries = document.get("files", [])
    if len(entries) != 1:
        raise ToolError(
            f"this converter handles one file per dataset; {document.get('dataset_id')} "
            f"lists {len(entries)}"
        )
    entry = entries[0]
    if "path" not in entry:
        raise ToolError(
            "the file entry has no `path`; a url or lfs_oid input needs a fetch step "
            "this spoke does not implement"
        )

    source = (root / entry["path"]).resolve()
    if not source.exists():
        raise ToolError(f"{entry['path']} does not exist under {root}")

    _check_sha256(source, entry["sha256"])
    shutil.copy2(source, ctx.workdir / source.name)
    (ctx.workdir / "dataset.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8"
    )
    ctx.log(f"checksum verified; copied {source.name}")


# ------------------------------------------------------------ calibrate


def _calibrate_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--interpolation", default="hold_constant",
                   help="interpolation rule from the hub's registry")
    p.add_argument("--sensor-model", default="ms-deconvolved-linear",
                   help="sensor model name from the hub's registry")
    p.add_argument("--floor-policy", default="apply",
                   choices=calibrate.FLOOR_POLICIES,
                   help="apply: clamp at the calibration's floor, reproducing the "
                        "source export. preserve: keep the pre-clamp value, which "
                        "is the unbiased estimate. Either way the censoring flag "
                        "marks the same points")


def _calibrate_hashed(args, params: dict) -> dict:
    """Everything that changes the numbers, and nothing that does not.

    floor_policy belongs here and it is not a formality: the two settings differ
    on 18.4% of the CO2 points in this corpus. Left unhashed, a clamped trace and
    an unclamped one would collide on the same artifact id and the cache would
    hand back whichever ran first, forever.
    """
    out = dict(params)
    out.setdefault("interpolation", args.interpolation)
    out.setdefault("floor_policy", args.floor_policy)
    if args.sensor_model is not None:
        out.setdefault("sensor_model", args.sensor_model)
    return out


def _read_calibrations(ctx, count: int) -> dict[str, dict]:
    """The calibration inputs, keyed by kind.

    Two are required and the chain needs both: a sensitivity without a cracking
    matrix cannot deconvolve, and a matrix without sensitivities cannot reach
    mole fractions. Refusing a partial pair is better than applying half a
    calibration and labelling the result derived.
    """
    found: dict[str, dict] = {}
    for index in range(1, count):
        document = _read_calibration(ctx.input_path(index))
        kind = document.get("kind", "other")
        if kind in found:
            raise ToolError(
                f"two calibrations of kind {kind!r} were supplied "
                f"({found[kind].get('calibration_id')} and "
                f"{document.get('calibration_id')}); which one applies is not "
                "something this tool should guess"
            )
        found[kind] = document
    missing = {"ms_sensitivity", "ms_fragmentation"} - set(found)
    if missing:
        raise ToolError(
            f"the MS chain needs both an ms_sensitivity and an ms_fragmentation "
            f"calibration; missing {sorted(missing)} (got {sorted(found) or 'none'})"
        )
    return found


def _calibrate(ctx: RunContext) -> None:
    """Raw ion counts to mole fractions, and say which points are bounds.

    The chain itself is in calibrate.py. What happens here is the artifact work:
    read the inputs, refuse to double-correct, run the chain, and write a derived
    dataset whose censoring blocks tell everything downstream which of its CO2
    points are measurements and which are the clamp.

    The double-correction guard is the part worth keeping in view. A calibrate
    step that silently re-applied a correction already present would produce a
    plausible trace, a valid artifact id, and wrong numbers, with no error
    anywhere -- so a dataset that already records this calibration under
    `corrections_applied` is refused rather than quietly processed.
    """
    signal_dir = ctx.input_path(0)
    document = data.read_dataset_document(signal_dir)
    table = data.read_table(signal_dir)

    calibrations = _read_calibrations(ctx, len(ctx.inputs))
    sensitivity = calibrations["ms_sensitivity"]
    fragmentation = calibrations["ms_fragmentation"]

    names = data.applied_correction_names(document)
    already = data.applied_correction_refs(document)

    ctx.log(f"sensitivity {sensitivity.get('calibration_id')}")
    ctx.log(f"fragmentation {fragmentation.get('calibration_id')}")
    ctx.log(f"dataset records corrections already applied: {sorted(names) or 'none'}")

    for calibration in (sensitivity, fragmentation):
        cal_id = calibration.get("calibration_id", "unknown")
        if f"art://{cal_id}" in already or cal_id in already:
            raise ToolError(
                f"dataset {document.get('dataset_id')} already records "
                f"{cal_id} under corrections_applied. Applying it again would "
                "look completely normal and be wrong. This tool wants the RAW "
                "counts layer; the pre-calibrated extract is not its input."
            )
    if "linear_calibration" in names or "ms_fragmentation_split" in names:
        raise ToolError(
            f"dataset {document.get('dataset_id')} records "
            f"{sorted(names & {'linear_calibration', 'ms_fragmentation_split'})} "
            "as already applied, so it is not a raw-count layer. Point this tool "
            "at the counts."
        )

    result = calibrate.apply_calibration(
        table, sensitivity, fragmentation,
        floor_policy=ctx.parameters.get("floor_policy", "apply"),
    )

    out: dict = {}
    for prefix in ("co", "o2", "ar", "co2"):
        time_column = f"{prefix}_time_s"
        if time_column in table:
            out[time_column] = table[time_column]
        out[f"{prefix}_frac"] = result.columns[f"{prefix}_frac"]

    channels = _calibrated_channels(document, result)
    for channel, mask in sorted(result.censored.items()):
        flag = f"{channel}_censored"
        out[flag] = mask.astype(float)
        ctx.log(f"{channel}: {int(mask.sum())} of {len(mask)} points "
                f"({mask.mean():.1%}) are at the floor, flagged in {flag}")

    derived = dict(document)
    derived["layer"] = "derived"
    derived["calibration_ref"] = f"art://{sensitivity.get('calibration_id')}"
    derived["dataset_id"] = f"{document['dataset_id']}-conc"
    derived["channels"] = channels
    derived["files"] = []
    derived["corrections_applied"] = (
        list(document.get("corrections_applied") or [])
        + [
            {
                "name": "ms_fragmentation_split",
                "description": (
                    "Cracking contributions deconvolved: "
                    + ", ".join(
                        f"{key} = {value}" for key, value in
                        sorted((fragmentation["entries"][0].get("matrix") or {}).items())
                    )
                    + ". CO was deconvolved before the O2 channel consumed it."
                ),
                "artifact_ref": f"art://{fragmentation.get('calibration_id')}",
            },
            {
                "name": "linear_calibration",
                "description": (
                    "Ion counts mapped to mole fractions, including the CO2 "
                    "channel's pressure normalisation and CO-tracking baseline. "
                    "The O2 channel is calibrated against counts divided by "
                    "analyser pressure."
                ),
                "artifact_ref": f"art://{sensitivity.get('calibration_id')}",
            },
        ]
        + (
            [{
                "name": "floor_clamp",
                "description": (
                    "Channels with a declared floor were clamped at it: "
                    + ", ".join(f"{name} at {value}"
                                for name, value in sorted(result.floors.items()))
                    + ". Which points that bound applies to is in each channel's "
                    "censoring.flag_column -- they are NOT measurements of the "
                    "floor value."
                ),
                "artifact_ref": f"art://{sensitivity.get('calibration_id')}",
            }]
            if ctx.parameters.get("floor_policy", "apply") == "apply"
            and result.floors else []
        )
    )
    derived["provenance"] = {
        **document.get("provenance", {}),
        "artifact_id": ctx.artifact_id,
        "tool": {"name": "tcat-calibrate", "version": "0.2.0", "git_sha": "unknown"},
        "inputs": list(ctx.inputs),
        "parameters": dict(ctx.parameters),
        "durability": ctx.durability,
    }
    policy = ctx.parameters.get("floor_policy", "apply")
    derived["notes"] = (
        (document.get("notes", "") + "\n\n").strip()
        + "\n\nDERIVED FROM RAW COUNTS by tcat-calibrate: cracking "
        "deconvolution, pressure normalisation, baseline subtraction, and a "
        "linear sensitivity, in that order. Reproducing the source workbook's "
        "own mole fractions from this chain is a test in this spoke "
        "(tests/test_calibration.py).\n\n"
        + (
            "floor_policy=apply: clamped points carry the floor value and are "
            "flagged. A least-squares fit that ignores the flag treats each one "
            "as an exact observation and is biased toward the bound."
            if policy == "apply" else
            "floor_policy=preserve: the pre-clamp value is kept, negative "
            "excursions included. Not physical point by point, but unbiased, "
            "and the flag still marks which points the source would have clamped."
        )
    ).strip()

    _write_table(ctx.workdir / "concentrations.csv", out)
    (ctx.workdir / "dataset.json").write_text(
        json.dumps(derived, indent=2) + "\n", encoding="utf-8"
    )
    ctx.log(f"wrote {len(next(iter(out.values())))} rows, "
            f"{len(out)} columns, floor_policy={policy}")


def _calibrated_channels(document: dict, result) -> dict:
    """Channel declarations for the derived layer.

    Built from the source dataset's own channels so the time columns, species,
    and m/z carry over, and so a censored channel's flag column is declared
    beside it rather than appearing in the CSV undocumented.
    """
    source = document.get("channels") or {}
    channels: dict[str, dict] = {}

    for prefix, species, mz in (("co", "CO", 28), ("o2", "O2", 32),
                                ("ar", "Ar", 40), ("co2", "CO2", 44)):
        time_column = f"{prefix}_time_s"
        if time_column in source:
            channels[time_column] = dict(source[time_column])
        counts = source.get(f"{prefix}_counts") or {}
        channel = f"{prefix}_frac"
        channels[channel] = {
            "units": "1",
            "quantity": "mole_fraction",
            "mz": counts.get("mz", mz),
            "species": counts.get("species", species),
            "uncertainty": {
                "kind": "none",
                "noise_model": {
                    "family": "unknown",
                    "notes": ("The counts carry a counting-statistics floor, but "
                              "propagating it through this chain needs the "
                              "calibration's own uncertainty, and none is stated "
                              "in the source. Declared unknown rather than "
                              "invented."),
                },
            },
        }
        if time_column in channels:
            channels[channel]["time_column"] = time_column

    for channel, mask in sorted(result.censored.items()):
        flag = f"{channel}_censored"
        channels[flag] = {
            "units": "1",
            "quantity": "censoring_flag",
            "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
            "notes": f"1 where {channel} is at its floor rather than measured.",
        }
        channels[channel]["censoring"] = {
            "kind": "left_clipped",
            "lower_bound": float(result.floors[channel]),
            "flag_column": flag,
            "fraction_censored": round(float(mask.mean()), 6),
            "recoverable": True,
            "notes": ("The source clamps this channel at the floor after "
                      "background subtraction. Recoverable: the pre-clamp value "
                      "follows from the raw counts in the canonical layer, so "
                      "re-running with floor_policy=preserve recovers it."),
        }
    return channels


# ------------------------------------------------------------------ fit


def _fit_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=MODEL_FAMILY,
                   help="model FAMILY from the hub's `models` registry. Which "
                        "mechanism is fitted comes from input 0, not from here")
    p.add_argument("--method", default="laplace",
                   help="uncertainty method from the hub's registry")
    # backward-euler-damped: same primal (fixed-iteration Newton, bit-identical
    # trajectories); derivatives by the implicit function theorem at the solved
    # step rather than through the unrolled iterations. Renamed BECAUSE it is
    # hashed: the unrolled tangent recursion has its own stability boundary,
    # and past it (a constant on its 1e9 bound) the AD Jacobian reached 1e150
    # where finite differences of the same prediction give 1e-2 -- so fits made
    # under the two derivative rules are different computations and must not
    # share an id. Artifacts minted as "backward-euler" carry the old rule in
    # their parameters, truthfully.
    p.add_argument("--solver", default=None,
                   help="transient integrator (identity includes the derivative "
                        "rule). Axial specs also accept kvaerno5-diffrax: the same "
                        "equations under an error-controlled ESDIRK method whose "
                        "tolerance is --rtol (needs diffrax); and "
                        "collocation-simultaneous: the whole trajectory and the "
                        "constants solved together as one NLP, conservative bed only")
    p.add_argument("--rtol", type=float, default=1e-8,
                   help="relative tolerance of an error-controlled solver "
                        "(kvaerno5-diffrax); otherwise used only when "
                        "cross-checking the integrator")
    p.add_argument("--dt", type=float, default=0.05,
                   help="integration timestep in seconds")
    p.add_argument("--multistart", type=int, default=8,
                   help="number of optimiser starts for the anchor run")
    p.add_argument("--max-nfev", type=int, default=600,
                   help="maximum residual evaluations per start")
    p.add_argument("--seed", type=int, default=None,
                   help="unused; multistart seeds derive from the run label so a "
                        "fit is reproducible without one")
    p.add_argument("--censoring", default="ignore",
                   choices=fitting.CENSORING_TREATMENTS,
                   help="how to score a point whose observation is a bound. "
                        "ignore treats the bound as an exact measurement, which "
                        "is what least squares does and what biases the fit "
                        "toward it. one_sided penalises only predictions ABOVE "
                        "the bound, which is what the datum actually asserts")
    p.add_argument("--resume-from", default=None, metavar="ARTIFACT_ID",
                   help="resume from an ephemeral checkpoint")


def _fit_name(_args, inputs) -> str:
    """Name a campaign fit after the campaign, not after its first input.

    The SDK's default is the first input's name, which for a five-temperature
    fit reads `fit-coox-b27-run1-200c-...` -- an id that names one run and holds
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
    return _short_name("-".join(shared) + "-campaign") if shared else "campaign"


def _fit_hashed(args, params: dict) -> dict:
    """Every flag that changes the numbers, and nothing that does not.

    `--resume-from` is excluded on purpose, and the hub's declaration records
    why: a fit resumed from a checkpoint and one run straight through are the
    same computation and must land on the same id.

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
    out.setdefault("rtol", args.rtol)
    out.setdefault("dt", args.dt)
    out.setdefault("multistart", args.multistart)
    out.setdefault("max_nfev", args.max_nfev)
    # Hashed: on this corpus the two treatments differ on 18.4% of the fitted
    # channel's points, so they are different computations and must not collide.
    out.setdefault("censoring", args.censoring)
    if args.seed is not None:
        out.setdefault("seed", args.seed)
    # `start` arrives only when named (there is no argparse flag for it), so
    # unlike every parameter above it is absent by default. Canonicalise the
    # default AWAY rather than in, so `--param start=best` and omitting it are
    # one computation under one id -- and so the fits already minted without
    # it keep their ids. Hashing the two spellings differently would fork the
    # cache for identical work, which is the same class of bug as the reverse
    # (one id for two computations), just cheaper.
    if out.get("start") == "best":
        del out["start"]
    # `channels` is hashed only when passed, and the default spelling is removed
    # so an explicit channels=co2 and an unstated one are the SAME computation
    # under the same id -- exactly the start=best canonicalisation. It is not
    # setdefault-ed, because adding a key to every parameters dict would silently
    # re-key every previously minted fit artifact.
    if out.get("channels") == "co2":
        del out["channels"]
    # `weighting` closes the hash-completeness hole the meeting doc's section 1.9
    # names: unweighted and range-weighted fits were indistinguishable by id.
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
    return out


#: What each fit path's objective ACTUALLY does with residual weights. The
#: hashed `weighting` parameter exists so the choice is readable from an
#: artifact id; the behaviors themselves predate it and differ by path.
_PATH_WEIGHTING = {"differential": "unweighted", "axial": "range"}


def _check_weighting(ctx: RunContext, path: str) -> None:
    """Refuse an explicit `weighting` this path does not implement.

    The parameter is declared and hashed so that unweighted and range-weighted
    fits stop being indistinguishable by id (the hash-completeness hole the
    meeting doc's section 1.9 names). Absence means the path's longstanding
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
        _log_censoring(ctx, document, treatment, where)


def _fitted_columns(ctx) -> tuple:
    """The CSV columns the requested channel set scores against.

    Warning only about CO2 while fitting CO too would hide exactly the case the
    warning was written for.
    """
    # Test doubles carry only .log; a context with no parameters fits CO2 only.
    mode = str(getattr(ctx, "parameters", {}).get("channels", "co2"))
    return ("co_frac", "co2_frac") if mode == "co-and-co2" else ("co2_frac",)


def _log_censoring(ctx, document, treatment, where):
    if treatment == "ignore":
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
    thermo_block = campaign_mod.spec_thermodynamics(mech)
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

    dt = float(ctx.parameters.get("dt", 0.05))
    censoring = ctx.parameters.get("censoring", "ignore")
    runs = []
    dataset_documents = []
    anchor_report = None
    for index in range(1, len(ctx.inputs)):
        directory = ctx.input_path(index)
        if not (directory / "dataset.json").exists() \
                and (directory / "report.json").exists():
            anchor_report = json.loads(
                (directory / "report.json").read_text(encoding="utf-8"))
            ctx.log(f"warm-start anchor: {ctx.inputs[index]}")
            continue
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
    if not runs:
        raise ToolError(
            "no concentration traces given. Input 0 is the model specification; "
            "pass at least one --in after it."
        )
    if ctx.parameters.get("marginalize"):
        raise ToolError(
            "marginalize is declared and hashed but not yet wired into this "
            "implementation; the marginalized-Laplace prototype lives in "
            "tcat_coox.marginalize and runs on a committed fit artifact. "
            "Refusing rather than minting a conditional interval under a "
            "marginalized id."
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
    # the mirror image of fragile point 2 and cheap only by comparison.
    #
    # The name carries the implicit-solve budget because the budget changes the
    # trajectory: the retired `-6x6` value left four of five B29 temperatures
    # with backward-Euler residuals of 0.04-9.06 against a 1e-6 admissibility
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
            f"changes the trajectory. Use one of {sorted(_int.NEWTON_BUDGETS)} "
            f"(default {_int.DEFAULT_SOLVER}).")
    if solver not in _int.NEWTON_BUDGETS:
        raise ToolError(
            f"unknown gradientless solver {solver!r}; expected one of "
            f"{sorted(_int.NEWTON_BUDGETS)}")
    ctx.log(f"solver {solver} "
            f"(Newton budget {_int.NEWTON_BUDGETS[solver]}, admissibility "
            f"{_int.NEWTON_ADMISSIBLE:g})")

    seeds = None
    if anchor_report is not None:
        seeds = _embedded_seeds(ctx, mech, runs, anchor_report)
        ctx.log("seeding every run from the anchor's optimum by constant name; "
                "constants the anchor lacks start at their lower bound")
    results, log10_scale = fitting.fit_campaign(
        mech, runs,
        n_multistart=int(ctx.parameters.get("multistart", 8)),
        max_nfev=int(ctx.parameters.get("max_nfev", 600)),
        censoring=censoring,
        seeds=seeds,
        solver=solver,
    )
    for r in results:
        ctx.log(f"{r.label}: R2={r.r_squared:.4f}, "
                f"{sum(r.identifiable)}/{mech.n_constants} identifiable")

    _write_ensemble(ctx, mech, results, log10_scale)
    _write_model(ctx, mech, results, log10_scale, dataset_documents)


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
            raise ToolError(
                f"the anchor fit has no run at {run.temperature_K - 273.15:.0f} C, "
                f"so {run.label} has nothing to embed. Anchor and data must "
                "cover the same temperatures."
            )
        anchor_k = dict(zip(entry["constants"], entry["log10_k"]))
        unmatched = [n for n in anchor_k if n not in mech.constant_names]
        if unmatched:
            ctx.log(f"anchor constants not in this mechanism, ignored: "
                    + ", ".join(unmatched))
        vector = [anchor_k.get(name, kb[i, 0])
                  for i, name in enumerate(mech.constant_names)]
        seeds.append(np.concatenate([vector, [entry["log10_scale"]]]))
    return seeds


class _TemperatureStub:
    """A run knowing only its temperature -- what build_from_spec needs when
    reconstructing a fitted model from a report rather than from data."""

    def __init__(self, temperature_K):
        self.temperature_K = temperature_K


def _posterior_from_report(mech, report):
    """Rebuild the (model, result) pair a joint fit's report describes."""
    stubs = [_TemperatureStub(t) for t in report["run_temperatures_K"]]
    model = campaign_mod.build_from_spec(mech, stubs)
    result = campaign_mod.JointFitResult(
        theta=np.asarray(report["theta"], dtype=float),
        covariance=np.asarray(report["covariance"], dtype=float),
        names=tuple(report["parameters"]),
        per_run_r2=list(report["per_run_r_squared"]),
        rss=float(report["rss"]), n_points=int(report["n_points"]),
        converged=True, message="")
    return model, result


def _design_discriminate(ctx: RunContext) -> None:
    """Design the experiment two fitted posteriors DISAGREE about most.

    Why this exists, concretely: the joint fit has two basins -- textbook
    thermochemistry, and a better-fitting bound-pinned corner -- and no
    parameter-precision criterion can choose between them, because each sees
    one posterior at a time. Worse, the experiment that would settle the CO
    adsorption thermochemistry (dose CO in binary pulses with NO oxygen and
    watch the uptake) is invisible to every CO2-scored criterion: with no O2
    both hypotheses predict an identically zero CO2 trace, so the candidate
    scores zero information. The discriminating signal lives in the CO
    OUTLET, which only a criterion comparing two hypotheses' predicted
    outlets can see. This is the in-situ version of 'get an independent CO
    adsorption measurement'.
    """
    if len(ctx.inputs) != 2:
        raise ToolError(
            "criterion=max-discrimination takes exactly two fit artifacts "
            f"(the competing hypotheses); got {len(ctx.inputs)} inputs. "
            "Pass the two fits as --in <fit A> --in <fit B>."
        )
    competitors, feed_o2, anchor_T = [], None, None
    for index in range(2):
        directory = ctx.input_path(index)
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if report.get("parameterisation") not in campaign_mod.JOINT_PARAMETERISATIONS:
            raise ToolError(
                f"{ctx.inputs[index]} is not a joint detailed-balance "
                "fit. Discrimination candidates sweep temperature, so both "
                "competitors must be posteriors that can PREDICT any "
                "candidate temperature; a per-temperature fit cannot."
            )
        model_doc = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        mech = _resolve_mechanism(ctx, model_doc)
        model, result = _posterior_from_report(mech, report)
        sigma2_eff = (report["rss"]
                      / max(report["n_points"] - len(report["theta"]), 1))
        competitors.append((model, result, sigma2_eff,
                            float(report["tau_samples"])))
        feed_o2 = float(report["feed_o2_mol_frac"])
        anchor_T = max(report["run_temperatures_K"])
        ctx.log(f"competitor {index}: {mech.spec_id}, "
                f"start {report.get('start_label', '?')}, "
                f"rss {report['rss']:.3e}")

    n_cap = int(ctx.parameters.get("n_candidates", 240))
    dt = float(ctx.parameters.get("dt", 0.05))
    seed = int(ctx.parameters.get("seed", 1))
    # The measured feed AND zero oxygen. The zero-O2 half is the point: it is
    # the candidate family every CO2-information criterion scores at zero.
    grid = []
    for o2 in (feed_o2, 0.0):
        grid.extend(design_mod.candidate_grid(
            anchor_temperature_K=anchor_T, feed_o2=o2, seed=seed)[:n_cap])
    ctx.log(f"scoring {len(grid)} candidates ({n_cap} at feed O2, "
            f"{len(grid) - n_cap} at zero O2) on CO2 + CO outlets")

    scored = campaign_mod.predicted_divergence(competitors, grid, dt=dt)
    best = scored[0]
    if best["z2_total"] <= 0:
        raise ToolError(
            "no candidate separates the two posteriors: every predicted "
            "divergence is zero. The competitors may be the same optimum."
        )

    winner = dict(best["candidate"])
    winner["notes"] = (
        "DESIGNED by tcat-design-coox (max-discrimination) between "
        f"{ctx.inputs[0]} and {ctx.inputs[1]}. Predicted separation "
        f"z2={best['z2_total']:.0f} ("
        + ", ".join(f"{k}: {v:.0f}" for k, v in best["z2_by_channel"].items())
        + "). The run whose outcome the two hypotheses disagree about most."
    )
    from tcat_standard import validate_protocol
    check = validate_protocol(winner)
    if not check.ok:
        raise ToolError(
            "the designed protocol does not validate; refusing to propose an "
            f"experiment nobody can ingest:\n{check.render()}")
    (ctx.workdir / "protocol.json").write_text(
        json.dumps(winner, indent=2) + "\n", encoding="utf-8")

    def _row(rank, s):
        cand = s["candidate"]
        return {
            "rank": rank,
            "temperature_C": cand["base_conditions"]["temperature_K"] - 273.15,
            "o2_mol_frac": cand["base_conditions"]["feed_mol_frac"].get("O2", 0.0),
            "bit_period_s": cand["parameters"]["waveform"]["bit_period_s"],
            "register_length": cand["parameters"]["waveform"]["register_length"],
            "high_mol_frac": cand["parameters"]["high_mol_frac"],
            "z2_total": s["z2_total"],
            "z2_by_channel": s["z2_by_channel"],
        }

    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": "max-discrimination",
        "competitors": list(ctx.inputs),
        "observables": ["CO2", "CO"],
        "n_candidates": len(scored),
        "ranking": [_row(i + 1, s) for i, s in enumerate(scored[:20])],
        "best_at_feed_o2": next(
            (_row(i + 1, s) for i, s in enumerate(scored)
             if s["candidate"]["base_conditions"]["feed_mol_frac"].get("O2")),
            None),
        "best_at_zero_o2": next(
            (_row(i + 1, s) for i, s in enumerate(scored)
             if not s["candidate"]["base_conditions"]["feed_mol_frac"].get("O2")),
            None),
        "caveats": (
            "Predictions are at each posterior's point estimate -- local, like "
            "every design here. The CO outlet is modelled as feed + scale * "
            "net production, the same convention the CO2 fit uses; using it as "
            "a fitted observable requires the designed run to log its valve "
            "schedule, which a designed protocol does by construction. The O2 "
            "contrast is binary {feed, 0}; intermediate levels were not swept."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    top = _row(1, best)
    ctx.log(f"best: {top['temperature_C']:.0f} C, O2={top['o2_mol_frac']:.2f}, "
            f"{top['bit_period_s']} s bits, z2={top['z2_total']:.0f} "
            + str({k: round(v) for k, v in top['z2_by_channel'].items()}))


def _design_thermo(ctx: RunContext, mech, report, criterion) -> None:
    """Design over the PHYSICAL parameters, with temperature a design variable.

    Under the per-temperature parameterisation, a candidate at an unvisited
    temperature was not even in the model. Here (log10A, Ea, dH, dS) predict
    every temperature, and dH/dS are separated by the SLOPE of dG against T --
    so where in T the next run goes matters more than its waveform, and the
    Ds targets default to the thermochemistry block, because those constants
    are the deliverable.
    """
    if criterion != "ds-optimal":
        raise ToolError(
            "the thermodynamically consistent design implements ds-optimal "
            f"over the (dH, dS) block, not {criterion!r} -- the physical "
            "constants are the target, so an all-parameter criterion would "
            "spend the budget on pre-exponentials nobody asked about."
        )

    model, result = _posterior_from_report(mech, report)
    tau = float(report["tau_samples"])

    grid = design_mod.candidate_grid(
        anchor_temperature_K=max(report["run_temperatures_K"]),
        feed_o2=float(report["feed_o2_mol_frac"]),
        seed=int(ctx.parameters.get("seed", 1)),
    )[: int(ctx.parameters.get("n_candidates", 240))]
    targets = [i for i, n in enumerate(model.names)
               if n.startswith(("dH_", "dS_"))]
    ctx.log(f"scoring {len(grid)} candidates over the thermochemistry block "
            f"(tau={tau:.1f})")

    # A wall-clock budget that REFUSES rather than truncates. Truncating would
    # make the artifact's content depend on machine speed while its id did not,
    # which is exactly what content addressing is for. So this decides whether
    # an artifact is committed at all -- and is therefore NOT hashed, because it
    # cannot change what a committed artifact says.
    try:
        scored, prior_sd, reduction = campaign_mod.score_candidates(
            model, result, grid, targets=targets, tau=tau,
            dt=float(ctx.parameters.get("dt", 0.05)),
            budget_s=float(ctx.parameters.get("design_budget_s", 900.0)),
            log=ctx.log)
    except campaign_mod.DesignBudgetExceeded as exc:
        raise ToolError(str(exc)) from exc
    sequence, final_sd = campaign_mod.greedy_campaign(
        result, scored, targets=targets, tau=tau, n_runs=3,
        free=reduction["free"], f_prior=reduction["f_prior"])
    best = scored[0]

    winner = dict(best["candidate"])
    winner["notes"] = (
        f"DESIGNED by tcat-design-coox ({report.get('parameterisation')} posterior, "
        f"ds-optimal over the thermochemistry block) against {ctx.inputs[0]}. "
        f"Ds gain per target {best['ds_gain_per_target']:.2f}x. Temperature is "
        "a design variable under this parameterisation; the bounds are "
        "PROTOTYPE pending Rioux-lab sign-off."
    )
    from tcat_standard import validate_protocol
    check = validate_protocol(winner)
    if not check.ok:
        raise ToolError(
            "the designed protocol does not validate; refusing to propose an "
            f"experiment nobody can ingest:\n{check.render()}")
    (ctx.workdir / "protocol.json").write_text(
        json.dumps(winner, indent=2) + "\n", encoding="utf-8")

    usable = [i for i in targets
              if np.isfinite(prior_sd[i]) and prior_sd[i] > 1e-15]
    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": "ds-optimal",
        "parameterisation": report.get("parameterisation"),
        "spec_id": mech.spec_id,
        "posterior_from": ctx.inputs[0],
        "parameters": list(model.names),
        "ds_targets": [model.names[i] for i in usable],
        "tau_samples": tau,
        "bounds": design_mod.PROTOTYPE_BOUNDS,
        "n_candidates": len(scored),
        # What the criterion RESTS ON, beside what it recommends. `held` is the
        # leave-out set the estimates are biased by; `bounded_by_box_not_data`
        # names the parameters the data has not located inside their own
        # admissible range, so the prior that bounds them is the specification's
        # box rather than any measurement. A reader deciding whether to believe
        # a gain needs both.
        "held_at_current_values": reduction["held"],
        "bounded_by_box_not_data": reduction["box_capped"],
        "prior": ("fit covariance + maximum-entropy Gaussian matched to each "
                  "parameter's admissible range (Chaloner & Verdinelli 1995; "
                  "Franceschini & Macchietto 2008)"),
        "ranking": [
            {"rank": i + 1,
             "temperature_C": s["candidate"]["base_conditions"]["temperature_K"] - 273.15,
             "bit_period_s": s["candidate"]["parameters"]["waveform"]["bit_period_s"],
             "register_length": s["candidate"]["parameters"]["waveform"]["register_length"],
             "high_mol_frac": s["candidate"]["parameters"]["high_mol_frac"],
             "ds_gain_per_target": s["ds_gain_per_target"],
             "dir_ratio": s["dir_ratio"]}
            for i, s in enumerate(scored[:20])
        ],
        "greedy_campaign": [
            {"run": i + 1,
             "temperature_C": pick["candidate"]["base_conditions"]["temperature_K"] - 273.15,
             "bit_period_s": pick["candidate"]["parameters"]["waveform"]["bit_period_s"],
             "cumulative_gain_per_target": pick["cumulative_gain_per_target"]}
            for i, pick in enumerate(sequence)
        ],
        "predicted_interval_widths_95": {
            model.names[i]: {"prior": float(2 * 1.96 * prior_sd[i]),
                             "after_campaign": float(2 * 1.96 * final_sd[i])}
            for i in usable
        },
        "caveats": (
            "Local design at the current estimate, on a ridged landscape: "
            "gains are bounded by the box prior, so a gain near 1 means the "
            "designed run does not locate that target inside its admissible "
            "range -- an honest null, not a scoring failure. Gain magnitudes "
            "remain local predictions rather than forecasts, and the "
            "extreme-temperature "
            "recommendation is simultaneously the strongest test of the "
            "Arrhenius/detailed-balance structure -- an extrapolation, and "
            "deliberately so."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    ctx.log(
        f"best: {winner['base_conditions']['temperature_K'] - 273.15:.0f} C, "
        f"bit period {winner['parameters']['waveform']['bit_period_s']} s; "
        "greedy sequence "
        + " -> ".join(f"{p['candidate']['base_conditions']['temperature_K'] - 273.15:.0f}C"
                      for p in sequence))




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
    if mode not in axial_fit_mod.FIT_CHANNELS:
        raise ToolError(
            f"channels must be one of {sorted(axial_fit_mod.FIT_CHANNELS)}, "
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
                rtol=float(ctx.parameters.get("rtol", 1e-8))))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        ctx.log(f"{run.label}: {len(prepared[-1].times)} steps of {dt*1e3:.1f} ms, "
                f"{prepared[-1].grid.n_nodes} nodes, solver {solver}")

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

    results = axial_fit_mod.fit_campaign_axial(
        mech, reactor, prepared, mode=mode, censoring=censoring,
        n_multistart=int(ctx.parameters.get("multistart", 3)),
        max_nfev=int(ctx.parameters.get("max_nfev", 150)),
        seeds=seeds, log=ctx.log)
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
    report["channels_fitted"] = list(axial_fit_mod.FIT_CHANNELS[mode])
    report["elapsed_s"] = round(elapsed, 1)
    report["derivative_audit_verdicts"] = {
        run_entry.get("label", str(i)): run_entry.get("jacobian_source")
        for i, run_entry in enumerate(report.get("runs", []))}
    report["scale_note"] = (
        "shared_log10_scale is the BED-COMPUTED physical coupling "
        "log10(N_sites / n_dot_total), reported in the slot the differential "
        "result shape reserves. It was not fitted: under the axial reactor the "
        "measured site density supplies it, which is what removes the "
        "differential treatment's scale/k5 degeneracy.")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _fit_joint_axial(ctx: RunContext, mech, reactor, axial_runs,
                     dataset_documents, anchor_report):
    """The thermodynamically consistent joint fit, in the bed.

    The parameterisation is `campaign.JointThermoModel`, verbatim -- physical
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
    if mode not in axial_fit_mod.FIT_CHANNELS:
        raise ToolError(
            f"channels must be one of {sorted(axial_fit_mod.FIT_CHANNELS)}, "
            f"got {mode!r}")
    multistart = int(ctx.parameters.get("multistart", 4))
    max_nfev = int(ctx.parameters.get("max_nfev", 300))

    solver = str(ctx.parameters.get("solver") or "backward-euler-damped")
    model = campaign_mod.build_from_spec(mech, axial_runs)
    prepared = []
    for run in axial_runs:
        try:
            prepared.append(axial_fit_mod.prepare(
                mech, reactor, run, dt, solver=solver,
                rtol=float(ctx.parameters.get("rtol", 1e-8))))
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    if anchor_report is not None and "runs" in anchor_report:
        anchor_runs = sorted(anchor_report["runs"],
                             key=lambda r: r["temperature_K"])
        mid = anchor_runs[len(anchor_runs) // 2]
        x0 = campaign_mod.warm_start_for(
            model, dict(zip(mid["constants"], mid["log10_k"])),
            mid["temperature_K"], log10_scale=mid["log10_scale"])
        ctx.log(f"warm start anchored in {mid.get('label', '?')}")
    else:
        x0 = campaign_mod.default_start(model)

    start_choice = str(ctx.parameters.get("start", "best"))
    # The differential joint fit's second family brackets the SCALE degeneracy;
    # the axial model has no fitted scale, so the second deterministic family
    # here is the parameterisation's own default start instead.
    families = (("anchored", x0), ("default", campaign_mod.default_start(model)))
    if start_choice != "best":
        families = tuple(f for f in families if f[0] == start_choice)
        if not families:
            raise ToolError("start must be 'best', 'anchored' or 'default', "
                            f"got {start_choice!r}")

    attempts = []
    for label, start in families:
        ctx.log(f"start family {label}...")
        attempts.append(axial_fit_mod.fit_joint_axial(
            model, prepared, start, mode=mode,
            n_multistart=max(1, multistart // 2), max_nfev=max_nfev,
            seed_label=f"{mech.spec_id}:{label}", log=ctx.log))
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
        "channels_fitted": list(axial_fit_mod.FIT_CHANNELS[mode]),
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
        "run_temperatures_K": [float(r.temperature_K) for r in axial_runs],
        "start": start_choice,
        "start_label": start_label,
        "start_costs": {label: float(a.rss)
                        for (label, _), a in zip(families, attempts)},
        "jacobian_was_finite": bool(result.jacobian_was_finite),
        "jacobian_source": result.jacobian_source,
        # Whether each variance may be quoted as an interval -- a separate claim
        # from the variance itself, carried so no reader has to infer it from
        # the magnitude. See derivcheck.beyond_linearization.
        "beyond_linearization": [bool(v) for v in result.beyond_linearization],
        # The manifold at this solution, recorded so `tcat-design` consumes it
        # instead of forming a second opinion about which directions are flat.
        "geometry": dict(getattr(result, "geometry", {}) or {}),
        "direction_half_widths": [float(v) for v in result.direction_half_widths],
        # No `direction_rises` here, deliberately: `fit_joint_axial` does not
        # call `derivcheck.quadratic_validity`, so there is nothing to report
        # and an empty list would read as "no direction failed" rather than
        # "nobody asked". The gradientless joint path DOES compute it, which
        # means the axial joint's intervals are missing a guard the others
        # have -- recorded as a gap, not papered over with a default.
        "derivative_audit": result.derivative_audit,
        "converged": bool(result.converged),
        "message": result.message,
        "elapsed_s": round(elapsed, 1),
        "at_bounds": [entry for entry in _at_bounds(result, model)
                      if entry["parameter"] != "log10_scale"],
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
    _write_joint_model(ctx, mech, model, result, tau, dataset_documents)


def _fit_joint(ctx: RunContext, mech, runs, dataset_documents, anchor_report):
    """The thermodynamically consistent path: one model, all temperatures.

    The specification asked for it (thermodynamics.parameterisation), so the
    free parameters are physical -- (log10A, Ea) per step, (dH_ads, dS_ads)
    per adsorbate -- and every reverse constant follows from detailed balance
    against the gas source the spec names. These constants are the project's
    actual deliverable (M9), which is why this path mints artifacts like any
    other fit rather than living in a notebook.
    """
    model = campaign_mod.build_from_spec(mech, runs)
    multistart = int(ctx.parameters.get("multistart", 8))
    max_nfev = int(ctx.parameters.get("max_nfev", 600))

    if anchor_report is not None:
        # Anchor in ONE per-temperature basin -- the mid-campaign run, whose
        # fitted constants and equilibrium ladder seed (dH, dS) via the same
        # least-squares projection the warm start documents.
        anchor_runs = sorted(anchor_report["runs"],
                             key=lambda r: r["temperature_K"])
        mid = anchor_runs[len(anchor_runs) // 2]
        x0 = campaign_mod.warm_start_for(
            model, dict(zip(mid["constants"], mid["log10_k"])),
            mid["temperature_K"], log10_scale=mid["log10_scale"])
    else:
        x0 = campaign_mod.default_start(model)
    x0_physical = x0.copy()
    x0_physical[-1] = -3.75          # bracket the widest degeneracy: the scale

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

    attempts = [campaign_mod.fit_joint(
                    model, start, n_multistart=max(1, multistart // 2),
                    max_nfev=max_nfev,
                    seed_label=f"{mech.spec_id}:{label}")
                for label, start in families]
    # Select by index, never by list.index(result): the result dataclass holds
    # numpy arrays, so its __eq__ is ambiguous and only an identity hit would
    # survive -- which is exactly why this worked whenever the first family won
    # and blew up the first time the second one did.
    best_index = min(range(len(attempts)),
                     key=lambda i: (not attempts[i].jacobian_was_finite,
                                    attempts[i].rss))
    result = attempts[best_index]
    start_label = families[best_index][0]
    tau, taus = campaign_mod.measure_tau(model, result)
    stderr = result.stderr(tau=1.0)
    stderr_tau = result.stderr(tau=tau)
    for (label, _), attempt in zip(families, attempts):
        ctx.log(f"start {label}: rss={attempt.rss:.4e} "
                f"jacobian_finite={attempt.jacobian_was_finite}")
    ctx.log(f"kept rss={result.rss:.4e}; tau={tau:.1f} samples -> intervals "
            f"sqrt(tau) wider; per-run R2 "
            + " ".join(f"{v:.3f}" for v in result.per_run_r2))

    feed_o2 = float(np.mean([np.asarray(r.y)[:, list(mech.gas).index("O2")].mean()
                             for r in runs]))

    (ctx.workdir / "report.json").write_text(json.dumps({
        "spec_id": mech.spec_id,
        "parameterisation": model.parameterisation,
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
        "per_run_r_squared": [float(v) for v in result.per_run_r2],
        "run_temperatures_K": [float(r.temperature_K) for r in runs],
        "feed_o2_mol_frac": feed_o2,
        "start": start_choice,
        "start_label": start_label,
        "start_costs": {label: float(a.rss)
                        for (label, _), a in zip(families, attempts)},
        "jacobian_was_finite": bool(result.jacobian_was_finite),
        "jacobian_source": result.jacobian_source,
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
    _write_joint_model(ctx, mech, model, result, tau, dataset_documents)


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


def _write_joint_ensemble(ctx, mech, model, result):
    import zlib

    rng = np.random.default_rng(zlib.crc32(f"{mech.spec_id}:joint".encode()))
    cov = np.asarray(result.covariance, dtype=float)
    # An INFINITE diagonal entry marks a curvature-artifact direction (see the
    # fitter's guard): its interval is honestly unbounded, but a sampler cannot
    # draw from it. Those directions are sampled at ZERO variance -- visibly
    # under-dispersed rather than explosively wrong -- and land in
    # not_identifiable below, which is the claim that matters.
    unusable = ~np.isfinite(np.diag(cov))
    if unusable.any():
        cov = cov.copy()
        cov[unusable, :] = 0.0
        cov[:, unusable] = 0.0
    # Regularise onto the PSD cone exactly as the per-temperature draw does.
    sym = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(sym)
    cov_psd = (vecs * np.clip(vals, 0.0, None)) @ vecs.T
    samples = rng.multivariate_normal(result.theta, cov_psd, size=400,
                                      method="svd")

    declared_units = {p["name"]: p.get("units")
                      for p in mech.document.get("free_parameters", [])}
    units = [declared_units.get(n) or "" for n in result.names]
    stderr = result.stderr(tau=1.0)
    identifiable = [bool(1.96 * s < 0.25 * (hi - lo) / 2) for s, lo, hi in
                    zip(stderr, model.lower, model.upper)]

    Ensemble(
        method=ctx.parameters.get("method", "laplace"),
        parameter_names=list(result.names),
        parameter_units=units,
        parameter_transform="mixed",
        point_estimate=[float(v) for v in result.theta],
        samples=[[float(v) for v in row] for row in samples],
        identifiability={
            "criterion": ("1.96*stderr below a quarter of the declared "
                          "half-range -- a coarse flag; read the covariance"),
            "identifiable": [n for n, ok in zip(result.names, identifiable) if ok],
            "not_identifiable": [n for n, ok in zip(result.names, identifiable)
                                 if not ok],
            "max_abs_correlation": _max_off_diagonal(result.covariance),
        },
        notes=(
            "JOINT thermodynamically consistent fit: physical parameters, "
            "parameter_transform 'mixed' -- log10 pre-exponentials beside "
            "linear kJ/mol and J/(mol K); read parameter_units. Samples are "
            "Laplace draws; the honest tau-inflated errors are in report.json."
        ),
    ).write(ctx.workdir)
    ctx.log(f"wrote ensemble: {len(result.names)} physical parameters")


def _write_joint_model(ctx, mech, model, result, tau, dataset_documents):
    from tcat_standard import validate_model

    document = product.build_joint_model_document(
        mech=mech, model=model, result=result, tau=tau,
        dataset_documents=dataset_documents,
        fit_artifact_id=ctx.artifact_id, parameters=ctx.parameters)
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

    from tcat_standard import validate_model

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
        "tcat-spec-coox."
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


def _draw_laplace(rng, anchor, *, n_samples):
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
    mean = anchor.free_point_estimate
    if cov is None:
        sigma = np.where(np.isfinite(anchor.log10_k_stderr), anchor.log10_k_stderr, 0.0)
        return anchor.log10_k[None, :] + rng.normal(
            size=(n_samples, len(sigma))) * sigma[None, :]

    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)
    values, vectors = np.linalg.eigh(cov)
    values = np.clip(values, 0.0, None)
    root = vectors @ np.diag(np.sqrt(values))
    draws = rng.normal(size=(n_samples, cov.shape[0])) @ root.T
    return mean[None, :] + draws


def _write_ensemble(ctx, mech, results, log10_scale):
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
    samples = _draw_laplace(rng, anchor, n_samples=400)

    Ensemble(
        method=ctx.parameters.get("method", "laplace"),
        parameter_names=names,
        parameter_units=units,
        parameter_transform="log10",
        point_estimate=[float(v) for v in anchor.free_point_estimate],
        samples=[[float(v) for v in row] for row in samples],
        identifiability={
            "criterion": (
                f"95% interval half-width below "
                f"{fitting.IDENTIFIABLE_HALF_WIDTH_DECADES} decades in log10 space"
            ),
            "identifiable": [n for n, ok in zip(names, anchor.identifiable) if ok],
            "not_identifiable": [n for n, ok in zip(names, anchor.identifiable) if not ok],
            "scale_was_fitted": bool(anchor.scale_was_free),
            "max_abs_correlation": _max_off_diagonal(anchor.covariance),
            "criterion_caveat": (
                "The identifiable flags above are MARGINAL: each is a 95% interval "
                "half-width for one constant with the others free. That is not "
                "sufficient on this fit. The largest off-diagonal correlation is "
                f"{_max_off_diagonal(anchor.covariance):.3f}, meaning at least two "
                "constants are determined essentially only as a product -- each has "
                "a tight marginal interval while the pair is undetermined along the "
                "ridge between them. A constant can therefore be flagged "
                "identifiable here and still not be separately measurable. Milestone "
                "M9 asks for identifiable constants, and answering it honestly needs "
                "a criterion that looks at the covariance rather than its diagonal: "
                "profile likelihood is the usual one."
            ),
        },
        convergence={
            "converged": all(r.converged for r in results),
            "r_squared": {r.label: float(r.r_squared) for r in results},
            # Derivative provenance: which Jacobian each run's covariance was
            # built on, per the mint-time audit (derivcheck.audit_jacobian).
            # "ad-verified" or "fd" are usable; "none" means every stderr in
            # that run is infinite because nothing could be certified.
            "jacobian_source": {r.label: r.jacobian_source for r in results},
            "newton_residual_max": {
                r.label: (float(r.newton_residual_max)
                          if r.newton_residual_max is not None else None)
                for r in results},
        },
        notes=(
            "Samples are drawn from the FULL Laplace covariance, not from its "
            "diagonal: the correlation structure is the part an experiment-design "
            "criterion actually uses, and several of these constants are only "
            "determined as products.\n\n"
            f"Fitted by tcat-fit-coox against mechanism {mech.spec_id!r} "
            f"({mech.name}): {len(mech.steps)} steps, {mech.n_constants} free "
            "constants. The mechanism is input 0 of this artifact, so the "
            "provenance chain records exactly which one produced these numbers and "
            "a different mechanism is a different artifact rather than an edit. "
            f"The point estimate is the {anchor.temperature_K - 273.15:.0f} C anchor "
            "run, whose site-count scale factor was fitted and then held for the "
            "other temperatures.\n\n"
            "Two honest caveats. The samples are a Laplace (delta-method) draw about "
            "the optimum in log10 space, so they describe local curvature and not the "
            "full posterior. And the non-anchor runs were fitted with the scale factor "
            "HELD at the anchor's estimate, which makes their intervals narrower than "
            "they should be, because the uncertainty in that held value is not "
            "propagated. The identifiability flags reported here are the anchor's, "
            "which does not have that problem."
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
        "runs": [r.as_dict() for r in results],
        "arrhenius": [
            a for a in (fitting.arrhenius(results, i)
                        for i in range(mech.n_constants)) if a
        ],
        "arrhenius_caveat": (
            "NOT PHYSICALLY RECONCILED. These are regressions of the fitted "
            "constants against 1/T, and they are reported because the regression is "
            "what the data supports -- not because the activation energies are "
            "believable. Several come out negative for steps where that is hard to "
            "justify, and the intervals on the non-anchor runs are too narrow "
            "because the site-count scale factor was held rather than propagated. "
            "Treat this block as a diagnostic of how well the temperatures agree "
            "with each other, not as a kinetic result."
        ),
    }
    (ctx.workdir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------- helpers


def _validate_or_raise(document, kind):
    from tcat_standard import validate_dataset

    report = validate_dataset(document) if kind == "dataset" else None
    if report is not None and not report.ok:
        raise ToolError(
            f"the manifest does not validate against the data standard:\n{report.render()}"
        )


def _check_sha256(path: Path, expected: str) -> None:
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ToolError(
            f"{path.name}: checksum mismatch.\n  manifest: {expected}\n  file:     {digest}\n"
            "The bytes are not the ones the manifest describes; ingesting them would "
            "put a wrong artifact under a correct-looking id."
        )


def _read_calibration(directory: Path) -> dict:
    directory = Path(directory)
    for candidate in sorted(directory.glob("*.json")):
        if candidate.name == "provenance.json":
            continue
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if "calibration_id" in document:
            return document
    raise ToolError(f"no calibration document in {directory}")


def _write_table(path: Path, table: dict) -> None:
    names = list(table)
    n = len(table[names[0]])
    with path.open("w", newline="\n", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(names)
        for i in range(n):
            writer.writerow([repr(float(table[name][i])) for name in names])


# ------------------------------------------------------------------ tools

DESIGN = Tool(
    spoke=SPOKE,
    version=__version__,
    name="tcat-design",
    prefix="design",
    help="Rank candidate PRBS experiments against the current posterior.",
    epilog=("Fix-and-design: parameters the fit could not separate are pinned at\n"
            "their estimates and the design targets what is left."),
    run=_design,
    min_inputs=1,
    # 2 only for criterion=max-discrimination (the competing hypothesis);
    # every single-posterior criterion still takes exactly one fit.
    max_inputs=2,
    add_arguments=_design_arguments,
    hashed_parameters=_design_hashed,
    artifact_name=_design_name,
    default_durability="durable",
    notes="tcat-analysis-coox. Bayesian-augmented information, exact jacfwd "
          "sensitivities, PROTOTYPE bounds pending Rioux sign-off.",
)

SPEC = Tool(
    spoke=SPOKE,
    version=__version__,
    name="tcat-spec",
    prefix="spec",
    help="Register a model specification -- a mechanism -- as an artifact.",
    epilog=("The id is a content hash of the specification body, so two mechanisms\n"
            "cannot collide and neither needs anyone's approval to exist."),
    run=_spec,
    min_inputs=0,
    max_inputs=0,
    add_arguments=_spec_arguments,
    hashed_parameters=_spec_hashed,
    artifact_name=_spec_name,
    default_durability="durable",
    notes="tcat-analysis-coox. Validates against the standard and checks discopt "
          "can build the mechanism before committing it.",
)

INGEST = Tool(
    spoke=SPOKE,
    version=__version__,
    name="tcat-ingest",
    prefix="canon",
    help="Convert a PSU CO-oxidation MS workbook export into a canonical artifact.",
    run=_ingest,
    min_inputs=0,
    max_inputs=0,
    add_arguments=_ingest_arguments,
    hashed_parameters=_ingest_hashed,
    artifact_name=_ingest_name,
    default_durability="durable",
    notes="tcat-analysis-coox. Verifies the manifest's checksum before copying.",
)

# ---------------------------------------------------------------- report


def _report_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--publication", required=True, metavar="PATH",
                   help="the publication document to report on. A boundary "
                        "exception like --spec: a manuscript record is authored, "
                        "not produced by a tool")
    p.add_argument("--checklist-version", default="2.2.0",
                   help="which pinned TRACE-AI version to fill. Re-pinning is a "
                        "deliberate act: revised item wording changes what is "
                        "being claimed")


def _report_hashed(args, params: dict) -> dict:
    """The checklist version, and the claims profile that interprets it.

    Both change the output, so both are hashed. Two reports at different
    checklist versions are answering differently-worded questions and must not
    collide on one id.
    """
    out = dict(params)
    out.setdefault("checklist_version", args.checklist_version)
    document = json.loads(Path(args.publication).read_text(encoding="utf-8"))
    out.setdefault("publication_id", document.get("publication_id", "unknown"))
    return out


def _report_name(args, _inputs) -> str:
    document = json.loads(Path(args.publication).read_text(encoding="utf-8"))
    return _short_name(document.get("publication_id", "publication"))


def _report(ctx: RunContext) -> None:
    """Fill the pinned TRACE-AI checklist from what the records actually say.

    The discipline, and the reason this is a tool rather than a document
    somebody maintains: it never emits "N-A". Every item comes back satisfied
    with evidence, partial with what is missing named, or a gap with a reason a
    reader can judge. An item nobody looked at, reported as not-applicable, is
    how a checklist becomes worse than no checklist.
    """
    path = Path(ctx.args.publication).resolve()
    publication = json.loads(path.read_text(encoding="utf-8"))

    from tcat_standard import validate_publication

    report = validate_publication(publication)
    if not report.ok:
        raise ToolError(
            f"{path.name} is not a valid publication document:\n{report.render()}"
        )

    version = ctx.parameters.get("checklist_version", "2.2.0")
    filled = report_mod.build(publication, ctx.store.root, version)

    for line in report_mod.render(filled).splitlines():
        ctx.log(line)

    gaps = [i["id"] for i in filled["items"] if i["status"] == "gap"]
    partial = [i["id"] for i in filled["items"] if i["status"] == "partial"]
    ctx.log(f"gaps: {', '.join(gaps) or 'none'}")
    ctx.log(f"partial: {', '.join(partial) or 'none'}")
    if filled["generated_from"]["unresolved_refs"]:
        ctx.log("WARNING: the publication cites artifacts that are not in this "
                "store, so their items could not be substantiated at all")

    (ctx.workdir / "trace-ai-checklist.json").write_text(
        json.dumps(filled, indent=2) + "\n", encoding="utf-8")
    (ctx.workdir / "trace-ai-report.txt").write_text(
        report_mod.render(filled), encoding="utf-8")


REPORT = Tool(
    spoke=SPOKE,
    version=__version__,
    name="tcat-report",
    prefix="report",
    help="Fill the pinned TRACE-AI checklist from accumulated provenance.",
    run=_report,
    min_inputs=0,
    max_inputs=0,
    add_arguments=_report_arguments,
    hashed_parameters=_report_hashed,
    artifact_name=_report_name,
    default_durability="durable",
    notes="tcat-analysis-coox. Reads a publication document and walks provenance "
          "backwards from every artifact it names. Emits satisfied / partial / "
          "gap -- never N-A.",
)


CALIBRATE = Tool(
    spoke=SPOKE,
    version=__version__,
    name="tcat-calibrate",
    prefix="conc",
    help="Raw MS ion counts to mole fractions, flagging points that are bounds.",
    run=_calibrate,
    # The contract minimum, not this chain's requirement. Counting inputs is the
    # wrong gate: what this tool needs is a sensitivity AND a cracking matrix,
    # and "you gave me a sensitivity but no fragmentation matrix" is a far more
    # useful failure than "expected 3 inputs, got 2". _read_calibrations says
    # exactly that, by kind.
    min_inputs=2,
    max_inputs=4,
    add_arguments=_calibrate_arguments,
    hashed_parameters=_calibrate_hashed,
    default_durability="durable",
    notes="tcat-analysis-coox. Inputs: raw-count dataset, ms_sensitivity, "
          "ms_fragmentation. Emits mole fractions plus a censoring flag per "
          "clamped channel.",
)

FIT = Tool(
    spoke=SPOKE,
    version=__version__,
    name="tcat-fit",
    prefix="fit",
    help="Fit the five-step LH CO oxidation mechanism to measured CO2 transients.",
    epilog="Backed by discopt-mkm for the mechanism; see integrate.py for the solver.",
    run=_fit,
    min_inputs=1,
    add_arguments=_fit_arguments,
    hashed_parameters=_fit_hashed,
    artifact_name=_fit_name,
    default_durability="durable",
    notes="tcat-analysis-coox. Eight-constant variant; see mechanism.py.",
)

# Every artifact these tools mint records which repository the implementation
# lives in (provenance tool.spoke) -- typed, so a reader or a diagram never
# has to parse it out of the free-text notes.
for _tool in (DESIGN, SPEC, INGEST, REPORT, CALIBRATE, FIT):
    _tool.spoke = "tcat-analysis-coox"

design_main = entry_point(DESIGN)
spec_main = entry_point(SPEC)
ingest_main = entry_point(INGEST)
calibrate_main = entry_point(CALIBRATE)
fit_main = entry_point(FIT)
report_main = entry_point(REPORT)
