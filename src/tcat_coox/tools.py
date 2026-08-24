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

from tcat_analysis.sdk.contract import RunContext, Tool, ToolError, entry_point
from tcat_analysis.sdk.ensemble import Ensemble

from . import data, fit as fitting
from .mechanism import CONSTANT_NAMES

CONVERTER = "ms-csv"
MODEL_NAME = "co-ox-5step"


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
    p.add_argument("--sensor-model", default=None,
                   help="sensor model name from the hub's registry")


def _calibrate_hashed(args, params: dict) -> dict:
    out = dict(params)
    out.setdefault("interpolation", args.interpolation)
    if args.sensor_model is not None:
        out.setdefault("sensor_model", args.sensor_model)
    return out


def _calibrate(ctx: RunContext) -> None:
    """Apply a calibration -- or establish that it has already been applied.

    For this campaign the second case is the real one, and it is the reason
    `corrections_applied` exists in the standard. The workbook these numbers came
    from had the MS fragmentation split and the linear calibration applied
    upstream, before anyone here saw the file. So this tool's job is not to
    multiply anything: it is to CHECK, and to refuse to double-correct.

    A calibrate step that silently applied a correction already present would
    produce a plausible trace, a valid artifact id, and wrong numbers -- with no
    error anywhere. That is the failure this guards.
    """
    signal_dir = ctx.input_path(0)
    calibration_dir = ctx.input_path(1)

    document = data.read_dataset_document(signal_dir)
    calibration = _read_calibration(calibration_dir)
    table = data.read_table(signal_dir)

    cal_id = calibration.get("calibration_id", "unknown")
    already = data.applied_correction_refs(document)
    names = data.applied_correction_names(document)
    ctx.log(f"calibration {cal_id} (kind {calibration.get('kind')})")
    ctx.log(f"dataset records corrections already applied: {sorted(names) or 'none'}")

    if f"art://{cal_id}" in already or cal_id in already:
        ctx.log("this calibration is already applied upstream -- passing through")
        applied = False
    elif calibration.get("kind") == "ms_fragmentation" and "ms_fragmentation_split" in names:
        raise ToolError(
            f"dataset {document.get('dataset_id')} records that a fragmentation split "
            f"is already applied, but calibration {cal_id} would apply another. "
            "Applying it twice would look completely normal and be wrong; if this is "
            "a different split, say so in corrections_applied."
        )
    else:
        raise ToolError(
            f"calibration {cal_id} is not recorded in this dataset's "
            "corrections_applied, and this spoke only handles pre-calibrated legacy "
            "data. Applying a sensitivity here is unimplemented -- it needs the raw "
            "ion currents, which this campaign's export does not contain."
        )

    derived = dict(document)
    derived["layer"] = "derived"
    derived["calibration_ref"] = f"art://{cal_id}"
    derived["dataset_id"] = f"{document['dataset_id']}-conc"
    derived["provenance"] = {
        **document.get("provenance", {}),
        "artifact_id": ctx.artifact_id,
        "tool": {"name": "tcat-calibrate", "version": "0.1.0", "git_sha": "unknown"},
        "inputs": list(ctx.inputs),
        "parameters": dict(ctx.parameters),
        "durability": ctx.durability,
    }
    derived["notes"] = (
        (document.get("notes", "") + "\n\n").strip()
        + "\n\nCalibration pass-through: the cited calibration was already applied "
        "upstream, so no transformation was performed here. The citation is what "
        "makes the trace re-derivable if that calibration is ever revised."
    ).strip()

    _write_table(ctx.workdir / "concentrations.csv", table)
    (ctx.workdir / "dataset.json").write_text(
        json.dumps(derived, indent=2) + "\n", encoding="utf-8"
    )
    ctx.log(f"wrote {len(next(iter(table.values())))} rows; transformed={applied}")


# ------------------------------------------------------------------ fit


def _fit_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=MODEL_NAME,
                   help="model name from the hub's `models` registry")
    p.add_argument("--method", default="laplace",
                   help="uncertainty method from the hub's registry")
    p.add_argument("--solver", default="backward-euler",
                   help="transient integrator")
    p.add_argument("--rtol", type=float, default=1e-8,
                   help="tolerance used when cross-checking the integrator")
    p.add_argument("--dt", type=float, default=0.05,
                   help="integration timestep in seconds")
    p.add_argument("--multistart", type=int, default=8,
                   help="number of optimiser starts for the anchor run")
    p.add_argument("--max-nfev", type=int, default=600,
                   help="maximum residual evaluations per start")
    p.add_argument("--seed", type=int, default=None,
                   help="unused; multistart seeds derive from the run label so a "
                        "fit is reproducible without one")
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
    out.setdefault("solver", args.solver)
    out.setdefault("rtol", args.rtol)
    out.setdefault("dt", args.dt)
    out.setdefault("multistart", args.multistart)
    out.setdefault("max_nfev", args.max_nfev)
    if args.seed is not None:
        out.setdefault("seed", args.seed)
    return out


def _fit(ctx: RunContext) -> None:
    model = ctx.parameters.get("model", MODEL_NAME)
    if model != MODEL_NAME:
        raise ToolError(
            f"this spoke implements {MODEL_NAME!r}, not {model!r}. Capability names "
            "are hashed into artifact ids, so quietly fitting a different mechanism "
            "under this one would put two computations on a single id."
        )

    dt = float(ctx.parameters.get("dt", 0.05))
    runs = []
    for index in range(len(ctx.inputs)):
        directory = ctx.input_path(index)
        document = data.read_dataset_document(directory)
        table = data.read_table(directory)
        runs.append(_to_run(document, table, dt))
        ctx.log(f"loaded {runs[-1].label} at {runs[-1].temperature_K - 273.15:.0f} C, "
                f"{len(runs[-1].y_co)} grid points")

    results, log10_scale = fitting.fit_campaign(
        runs,
        n_multistart=int(ctx.parameters.get("multistart", 8)),
        max_nfev=int(ctx.parameters.get("max_nfev", 600)),
    )
    for r in results:
        ctx.log(f"{r.label}: R2={r.r_squared:.4f}, "
                f"{sum(r.identifiable)}/{len(CONSTANT_NAMES)} identifiable")

    _write_ensemble(ctx, runs, results, log10_scale)


def _to_run(document, table, dt):
    """Resample one dataset's channels onto the integrator's uniform grid."""
    temperature = data.temperature_K(document)
    channels = {}
    for species, (t_col, y_col) in data.SPECIES_CHANNELS.items():
        if t_col not in table or y_col not in table:
            if species == "Ar":
                continue
            raise ToolError(f"dataset is missing {t_col}/{y_col}")
        _, values = fitting.resample(table[t_col], table[y_col], dt)
        channels[species] = values

    n = min(len(v) for v in channels.values())
    return fitting.Run(
        label=document.get("dataset_id", "run"),
        temperature_K=temperature,
        dt=dt,
        # Clipped at zero: the MS baseline dips slightly negative, and a negative
        # mole fraction is a measurement artefact, not a physical input.
        y_co=np.clip(channels["CO"][:n], 0.0, None),
        y_o2=np.clip(channels["O2"][:n], 1e-9, None),
        y_co2=np.clip(channels["CO2"][:n], 0.0, None),
    )


def _write_ensemble(ctx, runs, results, log10_scale):
    """Emit the uncertainty ensemble, plus a per-run report beside it."""
    anchor = max(results, key=lambda r: r.temperature_K)
    names = [f"log10_{n}" for n in CONSTANT_NAMES]
    units = ["log10(1/(mol_frac s))" if n in ("k1", "k2")
             else "log10(1/s)" for n in CONSTANT_NAMES]

    rng = np.random.default_rng(abs(hash(anchor.label)) % (2**32))
    sigma = np.where(np.isfinite(anchor.log10_k_stderr), anchor.log10_k_stderr, 0.0)
    samples = (anchor.log10_k[None, :]
               + rng.normal(size=(400, len(CONSTANT_NAMES))) * sigma[None, :])

    Ensemble(
        method=ctx.parameters.get("method", "laplace"),
        parameter_names=names,
        parameter_units=units,
        parameter_transform="log10",
        point_estimate=[float(v) for v in anchor.log10_k],
        samples=[[float(v) for v in row] for row in samples],
        identifiability={
            "criterion": (
                f"95% interval half-width below "
                f"{fitting.IDENTIFIABLE_HALF_WIDTH_DECADES} decades in log10 space"
            ),
            "identifiable": [
                n for n, ok in zip(names, anchor.identifiable) if ok
            ],
            "not_identifiable": [
                n for n, ok in zip(names, anchor.identifiable) if not ok
            ],
        },
        convergence={
            "converged": all(r.converged for r in results),
            "r_squared": {r.label: float(r.r_squared) for r in results},
        },
        notes=(
            "Fitted by tcat-fit-coox against the five-step LH CO oxidation mechanism, "
            "with steps 4 and 5 irreversible (eight free constants). The point "
            f"estimate is the {anchor.temperature_K - 273.15:.0f} C anchor run, whose "
            "site-count scale factor was fitted and then held for the other "
            "temperatures.\n\n"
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
        "model": MODEL_NAME,
        "mechanism": "5-step LH, steps 4 and 5 irreversible",
        "shared_log10_scale": float(log10_scale),
        "runs": [r.as_dict() for r in results],
        "arrhenius": [
            a for a in (fitting.arrhenius(results, i)
                        for i in range(len(CONSTANT_NAMES))) if a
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

INGEST = Tool(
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

CALIBRATE = Tool(
    name="tcat-calibrate",
    prefix="conc",
    help="Attach a calibration to a CO-oxidation trace, refusing to double-correct.",
    run=_calibrate,
    min_inputs=2,
    max_inputs=2,
    add_arguments=_calibrate_arguments,
    hashed_parameters=_calibrate_hashed,
    default_durability="durable",
    notes="tcat-analysis-coox. Pass-through for pre-calibrated legacy data.",
)

FIT = Tool(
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

ingest_main = entry_point(INGEST)
calibrate_main = entry_point(CALIBRATE)
fit_main = entry_point(FIT)
