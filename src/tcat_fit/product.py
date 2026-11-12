"""Build the `model` document: the fitted model as a distributable product.

The ensemble answers "how uncertain are the parameters"; the report answers
"what happened in this run". Neither is the thing a paper cites or a registry
lists. The `model` document is -- it is the standard's shape for a fitted model
as a research product, and it is what TRACE-AI items B1/B2/B3/B5 become
structural through: architecture, training data, metrics-with-intervals, and
uncertainty all live in named fields instead of in prose.

Built as a pure function over things the fit already computed, because that is
the point worth proving: nothing here required new information. The only fields
a machine cannot fill are the ones that are genuinely human -- `limitations` is
assembled from the fit's own recorded caveats, and access/license are inherited
from the training data, since a model fitted to unreleased data is not more
releasable than the data is.
"""

from __future__ import annotations

import re

import numpy as np

from tcat_data import make_artifact_id

from tcat_fit.fit import IDENTIFIABILITY_CRITERION, scale_identifiable
from tcat_kinetics import integrate as _int

#: Most restrictive first. A model inherits the most restrictive access and
#: license among its training datasets: derived numbers are not more releasable
#: than the data they were fitted to.
_ACCESS_ORDER = ("internal", "staged", "public")
_LICENSE_ORDER = ("proprietary", "CC-BY-4.0", "CC0-1.0", "MIT")

_ID_PATTERN = re.compile(
    r"^(?P<tool>[a-z][a-z0-9]*)-(?P<name>[a-z0-9]+(?:-[a-z0-9]+)*)-"
    r"(?P<date>\d{4}-\d{2}-\d{2})-(?P<hash>[0-9a-f]{6,16})$"
)


def _most_restrictive(values, order, field):
    chosen = None
    for candidate in order:
        if candidate in values:
            chosen = candidate
            break
    if chosen is None:
        raise ValueError(f"no recognised {field} among training data: {sorted(values)}")
    return chosen


def model_id_for(fit_artifact_id: str, tool_version: str) -> str:
    """Mint the model document's id from the fit artifact it describes.

    Deterministic in the fit id, so a cache-hit re-run of the fit reproduces the
    same model id -- the two documents travel together, and two ids for one fit
    would mean a registry could hold both without either being wrong.
    `tool_version` is the RUNNING tool's identity (`Tool.tool_version`), read, never
    stamped: a literal here once hashed every model id under a version no tool had.
    """
    match = _ID_PATTERN.match(fit_artifact_id)
    if not match:
        raise ValueError(f"{fit_artifact_id!r} is not a well-formed artifact id")
    return make_artifact_id(
        tool="model",
        name=match["name"],
        when=match["date"],
        tool_name="tcat-fit",
        tool_version=str(tool_version),
        inputs=[fit_artifact_id],
        parameters={},
    )


def solver_record(solver) -> dict:
    """The integrator that ran and what its name denotes, READ from the solver name
    (never a literal: a stamped value once named a solver no implementation had)."""
    out = {"solver": solver}
    if solver in _int.NEWTON_BUDGETS or solver in _int.SDIRK2_SOLVERS:
        projected, polish = _int._budget(solver)
        out["newton_budget"] = {"projected": int(projected), "polish": int(polish)}
    elif solver == "backward-euler-damped":
        projected, polish = _int.AXIAL_NEWTON_BUDGET
        out["newton_budget"] = {"projected": int(projected), "polish": int(polish)}
    return out


def _channels(results) -> list[str]:
    """The fitted channels, read from what each run reports."""
    out = []
    for r in results:
        for name in (getattr(r, "channels", None) or ()):
            if name not in out:
                out.append(name)
    return out


def build_model_document(*, mech, results, log10_scale, dataset_documents,
                         fit_artifact_id, parameters, seed, tool_version):
    """Assemble a validating `model` document from what the fit computed.

    `dataset_documents` are the dataset docs of the traces fitted, in input
    order. `parameters` is the fit's hashed-parameter dict, which is where the
    solver configuration already lives. `tool_version` is the running tool's
    identity, hashed into the model id.
    """
    anchor = max(results, key=lambda r: r.temperature_K)

    dataset_ids = [d["dataset_id"] for d in dataset_documents]
    sample_ids = sorted({d["sample_id"] for d in dataset_documents if d.get("sample_id")})
    batch_ids = sorted({d["batch_id"] for d in dataset_documents if d.get("batch_id")})

    access = _most_restrictive(
        {d.get("access_status", "internal") for d in dataset_documents},
        _ACCESS_ORDER, "access_status",
    )
    license_ = _most_restrictive(
        {d.get("license", "proprietary") for d in dataset_documents},
        _LICENSE_ORDER, "license",
    )

    r2_values = [float(r.r_squared) for r in results]
    names = list(anchor.free_parameter_names)
    max_corr = _max_abs_correlation(anchor.covariance)

    return {
        "schema_version": "0.1.0",
        "model_id": model_id_for(fit_artifact_id, tool_version),
        "family": "microkinetic",
        # The registry name the fit ran under. Which MECHANISM was fitted is not
        # a registry name at all -- it is the model-spec artifact cited in
        # architecture.mechanism_ref, which is the whole design.
        "algorithm": "microkinetic",
        "interpretable": True,
        "description": (
            f"{mech.name}, fitted to {len(results)} transient(s) spanning "
            f"{min(r.temperature_K for r in results) - 273.15:.0f}-"
            f"{max(r.temperature_K for r in results) - 273.15:.0f} C. "
            f"Mechanism {mech.spec_id!r}; the fitted parameters ARE the cited "
            "uncertainty ensemble."
        ),
        "architecture": _architecture(mech),
        "hyperparameters": {
            **solver_record(anchor.solver),
            "dt_s": float(parameters["dt"]),
            "multistart": int(parameters["multistart"]),
            "max_nfev": int(parameters["max_nfev"]),
            "channels": _channels(results),
            "parameter_transform": "log10",
            "anchor_run": anchor.label,
            "scale_policy": dict(anchor.scale_policy or {}),
            "starts_rule": dict(anchor.starts or {}),
        },
        "seed": int(seed),
        "parameters_ref": f"art://{fit_artifact_id}",
        "uncertainty_ref": f"art://{fit_artifact_id}",
        "training_data": {
            "dataset_ids": dataset_ids,
            "sample_ids": sample_ids,
            "n_observations": int(sum(r.n_points for r in results)),
            "splits": _no_split(batch_ids),
        },
        "metrics": {
            "trace_r_squared": {
                "value": float(np.mean(r2_values)),
                "units": "1",
                "split": "all",
                "interval": [float(min(r2_values)), float(max(r2_values))],
                "interval_kind": "min-max over runs",
                "n": len(r2_values),
                "notes": (
                    "R^2 of the predicted vs measured product trace, per "
                    "temperature, on the data the model was fit to. A spread over "
                    "runs, not a confidence interval: computing one honestly needs "
                    "a bootstrap this fit does not run."
                ),
            },
        },
        "identifiability": {
            "identifiable": [n for n, ok in zip(names, identifiable_with_scale(anchor)) if ok],
            "unidentifiable": [n for n, ok in zip(names, identifiable_with_scale(anchor)) if not ok],
            "criterion": IDENTIFIABILITY_CRITERION + ", at the anchor temperature",
            "notes": (
                "MARGINAL flags, and on this fit that is not sufficient: the "
                f"largest off-diagonal parameter correlation is {max_corr:.3f}, so "
                "constants can carry tight marginal intervals while being "
                "determined only in combination. Counting identifiable "
                "constants honestly needs profile "
                "likelihood over these parameters, not this criterion."
                if max_corr is not None else
                "Marginal flags; no covariance was recorded for this fit."
            ),
        },
        "limitations": _limitations(mech, results, log10_scale, max_corr),
        "example_use": "tcat-fit --in <model spec> --in <concentration traces>",
        "access_status": access,
        "license": license_,
        "notes": (
            "Emitted by tcat-fit alongside the uncertainty ensemble it "
            "cites. The ensemble is the parameters; this document is the product "
            "wrapper a registry lists and a publication cites."
        ),
    }


def _no_split(batch_ids) -> dict:
    """The split block of a fit to all data. 'none' is legal BECAUSE it must be
    stated: it changes what every metric means. The note is read off the batches."""
    if len(batch_ids) == 1:
        note = (f"Fit to all data; nothing held out. Every run shares batch_id "
                f"{batch_ids[0]}, so no grouped split is possible from these runs -- a "
                "held-out test needs a second batch.")
    else:
        note = (f"Fit to all data; nothing held out, although the runs span batches "
                f"{batch_ids} and a grouped split by batch_id is possible.")
    return {"strategy": "none", "grouped_by": ["batch_id"], "train": list(batch_ids),
            "notes": note}


def build_joint_model_document(*, mech, model, result, tau, dataset_documents,
                               fit_artifact_id, parameters, solver=None, channels=(),
                               scale_policy=None, tool_version):
    """The model document for a thermodynamically consistent JOINT fit.

    One model across every campaign temperature: the parameters are physical
    -- (log10A, Ea) per step, (dH_ads, dS_ads) per adsorbate -- and these are
    the constants a study is ultimately after, so this document is
    the product wrapper that path mints.
    """
    import numpy as np

    dataset_ids = [d["dataset_id"] for d in dataset_documents]
    sample_ids = sorted({d["sample_id"] for d in dataset_documents
                         if d.get("sample_id")})
    batch_ids = sorted({d["batch_id"] for d in dataset_documents
                        if d.get("batch_id")})
    access = _most_restrictive(
        {d.get("access_status", "internal") for d in dataset_documents},
        _ACCESS_ORDER, "access_status")
    license_ = _most_restrictive(
        {d.get("license", "proprietary") for d in dataset_documents},
        _LICENSE_ORDER, "license")

    temps = [float(r.temperature_K) for r in model.runs]
    # The differential joint fit reports one R2 per run; the axial joint fit
    # reports one per run per CHANNEL (a dict), because fitting the CO outlet is
    # its point. The model document's metric is the mean over whatever was
    # fitted; per-channel detail stays in the report.
    r2 = [float(np.mean([value for key, value in entry.items()
                         if key not in ("label", "temperature_K")]))
          if isinstance(entry, dict) else float(entry)
          for entry in result.per_run_r2]
    max_corr = _max_abs_correlation(result.covariance)
    stderr_tau = result.stderr(tau=tau)
    physical = {name: {"value": float(v), "stderr_tau_inflated": float(s)}
                for name, v, s in zip(result.names, result.theta, stderr_tau)
                if name.startswith(("dH_", "dS_", "Ea_"))}

    block = _architecture(mech)
    forwards = ("transition-state (dH#, dS#) forward constants"
                if model.parameterisation == "tst-detailed-balance"
                else "Arrhenius (log10A, Ea) forward constants")
    block["summary"] = (
        f"{len(mech.steps)} elementary steps over adsorbates "
        f"{', '.join(mech.adsorbates)}; thermodynamically consistent JOINT "
        f"parameterisation ({model.parameterisation}) -- {len(result.names)} physical "
        f"parameters ({forwards}, fitted adsorption dH/dS, one site-count scale), "
        "every reverse constant from detailed balance."
    )
    block["n_parameters"] = len(result.names)

    return {
        "schema_version": "0.1.0",
        "model_id": model_id_for(fit_artifact_id, tool_version),
        "family": "microkinetic",
        "algorithm": "microkinetic",
        "interpretable": True,
        "description": (
            f"{mech.name}, fitted JOINTLY to {len(model.runs)} "
            f"transient(s) spanning {min(temps) - 273.15:.0f}-"
            f"{max(temps) - 273.15:.0f} C under the specification's "
            f"{model.parameterisation} parameterisation. The fitted "
            "adsorption enthalpies and entropies are physical quantities; "
            "comparing them against an independently measured catalyst "
            "property is the test of whether they mean anything."
        ),
        "architecture": block,
        "hyperparameters": {
            **solver_record(solver),
            "dt_s": float(parameters["dt"]),
            "multistart": int(parameters["multistart"]),
            "max_nfev": int(parameters["max_nfev"]),
            "channels": list(channels),
            "parameterisation": model.parameterisation,
            "scale_policy": dict(scale_policy or {}),
            "starts_rule": dict(getattr(result, "starts", {}) or {}),
            "parameter_transform": "mixed",
            "gas_data_source":
                mech.document["thermodynamics"]["gas_data_source"],
            "tau_samples": float(tau),
        },
        "parameters_ref": f"art://{fit_artifact_id}",
        "uncertainty_ref": f"art://{fit_artifact_id}",
        "training_data": {
            "dataset_ids": dataset_ids,
            "sample_ids": sample_ids,
            "n_observations": int(result.n_points),
            "splits": _no_split(batch_ids),
        },
        "metrics": {
            "trace_r_squared": {
                "value": float(np.mean(r2)),
                "units": "1",
                "split": "all",
                "interval": [float(min(r2)), float(max(r2))],
                "interval_kind": "min-max over runs",
                "n": len(r2),
                "notes": (
                    "Per-temperature R^2 of one JOINT model. Expect it below the "
                    "per-temperature scheme's: fewer, physically coupled parameters "
                    "no longer absorb correlated model error the way independent "
                    "per-temperature constants can."
                ),
            },
        },
        "identifiability": {
            "identifiable": [],
            "unidentifiable": [],
            "criterion": (
                "not flagged per-parameter here: read the tau-inflated errors "
                "in the fit report, and treat interval MAGNITUDES as "
                "ridge-local Laplace curvatures"
            ),
            "notes": (
                f"Largest off-diagonal correlation {max_corr:.3f}. Physical "
                "parameters with tau-inflated one-sigma errors: "
                + "; ".join(f"{k}={v['value']:.1f}+/-"
                            f"{v['stderr_tau_inflated']:.1f}"
                            for k, v in sorted(physical.items())
                            if k.startswith(("dH_", "dS_")))
                if max_corr is not None else "no covariance recorded"
            ),
        },
        "limitations": (
            "Joint Laplace covariance on a ridged landscape: interval "
            "magnitudes move more between near-equivalent optima than the "
            "ranking does. A parameter the fitted channels do not inform carries "
            "an interval this fit cannot narrow (read beyond_linearization and the "
            "geometry in the report). The fitted dH_ads/dS_ads are conditional on "
            "the mechanism and on the gas tables the specification names. No held-out "
            "data: metrics are goodness of fit, not predictive skill."
        ),
        "example_use": "tcat-fit --in <model spec with a thermodynamics block> --in <traces at several temperatures>",
        "access_status": access,
        "license": license_,
        "notes": (
            "Emitted by tcat-fit's joint path alongside the mixed-"
            "transform uncertainty ensemble it cites."
        ),
    }


def _architecture(mech):
    """Architecture block, omitting mechanism_ref when the spec was never
    registered -- the field is optional, and a null where a string belongs is a
    schema error, not a statement of absence."""
    from tcat_kinetics import mechanism as _mech

    axial = _mech.spec_reactor(mech) is not None
    # Under the axial reactor there is no fitted scale: the bed's measured site
    # density supplies the coupling, so the parameter count is the constants.
    coupling = ("the bed's measured site density supplying the coupling"
                if axial else "one shared site-count scale factor")
    block = {
        "summary": (
            f"{len(mech.steps)} elementary steps over adsorbates "
            f"{', '.join(mech.adsorbates)}; {mech.n_constants} free rate "
            f"constants plus {coupling}."
        ),
        "n_parameters": mech.n_constants + (0 if axial else 1),
        "n_species": len(mech.adsorbates) + len(mech.gas),
        "n_reactions": len(mech.steps),
    }
    ref = _spec_ref(mech)
    if ref:
        block["mechanism_ref"] = f"art://{ref}"
    return block


def _spec_ref(mech):
    """The spec artifact id, recorded by tcat-spec into the document it commits.

    Falls back to None for a spec document that was never registered -- the
    field is optional, and inventing an id would break the chain worse than
    omitting it.
    """
    return (mech.document.get("extensions") or {}).get("artifact_id")


def identifiable_with_scale(anchor) -> list[bool]:
    """The constants' flags plus the scale's, by the same criterion
    (`fit.scale_identifiable`): a held scale is never identifiable."""
    return list(anchor.identifiable) + [scale_identifiable(anchor)]


def _max_abs_correlation(cov):
    if cov is None:
        return None
    cov = np.asarray(cov, dtype=float)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    denom = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denom > 0, cov / denom, 0.0)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.max(np.abs(off))) if off.size else 0.0


def _reactor_limitation(mech) -> str:
    """What the reactor treatment means for where this model may be used.

    Conditional on the specification, because the two treatments have genuinely
    different validity envelopes and a released model that misstates its own is worse
    than one that says nothing. The differential line was previously emitted on every
    artifact including, once this branch landed, ones where it was false.
    """
    from tcat_kinetics import mechanism as _mech

    reactor = _mech.spec_reactor(mech)
    if reactor is None:
        return ("Differential-reactor approximation: the catalyst is assumed to see "
                "the measured outlet composition, which bounds validity to low "
                "conversion. The fitted scale factor absorbs the site count and is "
                "degenerate with the last step's rate constant; only their product "
                "is determined.")
    nodes = reactor.get("nodes", "an unstated number of")
    method = reactor.get("inlet_reconstruction", {}).get("method", "tracer-shift")
    detail = ""
    if method == "tracer-shift":
        detail = (" The reactor inlet is not logged: it is reconstructed from the "
                  "co-fed inert tracer displaced by one empty-bed residence time, "
                  "which is exact for plug flow and approximate in a dispersing bed, "
                  "so a systematic inlet error is possible and is not in the stated "
                  "intervals.")
    return (f"One-dimensional axially-dispersed packed bed at {nodes} nodes, "
            "isothermal, with no radial gradient and no intraparticle resistance. "
            "The site density is taken from the bed record rather than fitted, so "
            "every rate constant is conditional on that measurement." + detail)


def _limitations(mech, results, log10_scale, max_corr):
    """Assemble the limitations statement from the fit's own recorded caveats.

    Prose, but not invented prose: every clause traces to a number or a policy
    this pipeline computed or declared. The DMSP requires limitations on
    appropriate use, and a model released without stated limits will be applied
    outside them. Clauses that are only true of one reactor treatment are
    CONDITIONAL on it -- the differential scale-factor caveats were briefly
    emitted on axial artifacts, where they were false, which is exactly the
    failure a limitations block exists to prevent.
    """
    from tcat_kinetics import mechanism as _mech

    axial = _mech.spec_reactor(mech) is not None
    t_lo = min(r.temperature_K for r in results) - 273.15
    t_hi = max(r.temperature_K for r in results) - 273.15
    fitted = _channels(results)
    channels = (f"the {' and '.join(fitted)} trace(s)" if fitted else "the observed trace")
    parts = [
        f"Fitted to {channels}, at {t_lo:.0f}-{t_hi:.0f} C, on data with no "
        "stated measurement uncertainty -- every interval derives from residual "
        "scatter.",
        _reactor_limitation(mech),
        "Parameter uncertainties are a Laplace approximation about one optimum; "
        "they describe local curvature, not the posterior.",
    ]
    if max_corr is not None and max_corr > 0.9:
        parts.append(
            f"The parameter covariance carries a {max_corr:.3f} correlation: at "
            "least two constants are determined essentially only in combination, "
            "so individual values must not be quoted as separately measured."
        )
    if not axial:
        anchor = max(results, key=lambda r: r.temperature_K)
        policy = (anchor.scale_policy or {}).get("policy", "fitted")
        physical = (anchor.scale_policy or {}).get("physical_log10_scale")
        if policy == "fitted":
            parts.append(
                f"The shared site-count scale factor (10^{log10_scale:.2f}) was fitted, not "
                "measured, and is degenerate with the product-forming constant: absolute "
                "per-site rates are only as good as it."
                + (f" The record's physical value is 10^{physical:.2f}." if physical is not None
                   else " The records state no physical value to compare it with."))
            parts.append(
                "No held-out data: metrics are goodness of fit, not predictive skill. "
                "Non-anchor temperatures were fitted with the scale factor held, so "
                "their intervals omit its uncertainty.")
        else:
            parts.append(
                f"The site-count scale factor was HELD ({policy}), not fitted: every rate "
                "constant is conditional on that value.")
            parts.append("No held-out data: metrics are goodness of fit, not predictive skill.")
    else:
        parts.append(
            "No held-out data: metrics are goodness of fit, not predictive skill."
        )
    return " ".join(parts)
