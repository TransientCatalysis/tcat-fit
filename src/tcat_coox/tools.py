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

from . import data, fit as fitting, mechanism as mech_mod, product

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
    p.add_argument("--model", default=MODEL_FAMILY,
                   help="model FAMILY from the hub's `models` registry. Which "
                        "mechanism is fitted comes from input 0, not from here")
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
    family = ctx.parameters.get("model", MODEL_FAMILY)
    if family != MODEL_FAMILY:
        raise ToolError(
            f"this spoke fits the {MODEL_FAMILY!r} family, not {family!r}. The family "
            "is hashed into the artifact id, so fitting a different kind of model "
            "under this name would put two computations on one id."
        )

    # Input 0 is WHAT to fit. Everything after it is data.
    spec_document = _read_spec(ctx.input_path(0))
    mech = mech_mod.from_document(spec_document)
    ctx.log(f"mechanism {mech.spec_id}: {len(mech.steps)} steps, "
            f"{mech.n_constants} free constants")

    dt = float(ctx.parameters.get("dt", 0.05))
    runs = []
    dataset_documents = []
    for index in range(1, len(ctx.inputs)):
        directory = ctx.input_path(index)
        document = data.read_dataset_document(directory)
        table = data.read_table(directory)
        dataset_documents.append(document)
        runs.append(_to_run(mech, document, table, dt))
        ctx.log(f"loaded {runs[-1].label} at {runs[-1].temperature_K - 273.15:.0f} C, "
                f"{len(runs[-1].observed)} grid points")
    if not runs:
        raise ToolError(
            "no concentration traces given. Input 0 is the model specification; "
            "pass at least one --in after it."
        )

    results, log10_scale = fitting.fit_campaign(
        mech, runs,
        n_multistart=int(ctx.parameters.get("multistart", 8)),
        max_nfev=int(ctx.parameters.get("max_nfev", 600)),
    )
    for r in results:
        ctx.log(f"{r.label}: R2={r.r_squared:.4f}, "
                f"{sum(r.identifiable)}/{mech.n_constants} identifiable")

    _write_ensemble(ctx, mech, results, log10_scale)
    _write_model(ctx, mech, results, log10_scale, dataset_documents)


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
    """Resample one dataset's channels onto the integrator's uniform grid.

    The driving signal is assembled in the MECHANISM's gas order, so a mechanism
    naming different species picks up the right columns without any change here.
    A species the mechanism declares but the dataset does not measure is fed as
    zero, which is correct for a product that starts absent and is the honest
    failure mode for anything else -- it shows up immediately as a bad fit rather
    than as a silently wrong column.
    """
    temperature = data.temperature_K(document)
    resampled = {}
    for species, (t_col, y_col) in data.SPECIES_CHANNELS.items():
        if t_col in table and y_col in table:
            _, values = fitting.resample(table[t_col], table[y_col], dt)
            resampled[species] = values

    if observed_species not in resampled:
        raise ToolError(
            f"dataset {document.get('dataset_id')} has no {observed_species} channel "
            f"to fit against; it carries {sorted(resampled)}"
        )
    n = min(len(v) for v in resampled.values())

    columns = []
    for species in mech.gas:
        if species in resampled:
            floor = 1e-9 if species != observed_species else 0.0
            columns.append(np.clip(resampled[species][:n], floor, None))
        else:
            columns.append(np.zeros(n))

    return fitting.Run(
        label=document.get("dataset_id", "run"),
        temperature_K=temperature,
        dt=dt,
        y=np.stack(columns, axis=1),
        # Clipped at zero: the MS baseline dips slightly negative, and a negative
        # mole fraction is a measurement artefact, not a physical input.
        observed=np.clip(resampled[observed_species][:n], 0.0, None),
        observed_species=observed_species,
    )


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

SPEC = Tool(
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

spec_main = entry_point(SPEC)
ingest_main = entry_point(INGEST)
calibrate_main = entry_point(CALIBRATE)
fit_main = entry_point(FIT)
