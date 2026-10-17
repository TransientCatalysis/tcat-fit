"""The jitter probe: is this optimum's geometry a property of the data, or of the last bit?

PI decision 2026-10-11 (tcat-campaign-coox#28; contract 0.7.0, `jitter_probe`).
The joint parent of notebook 5 was minted as one id on two CPU architectures
with a different rank (2 vs 4), a different active-bound set (`log10_scale` on
its bound on x86 only) and a flipped reachability verdict, while R^2 agreed to
five digits. Its spectrum spans twenty decades, so where an optimiser stops
along a numerically null direction is set by last-bit arithmetic -- and XLA CPU
is bit-reproducible on one architecture whatever the thread count (measured
2026-10-10), so a probe cannot vary execution. It has to perturb inputs.

`k` extra descents start from the optimum with a relative jitter of 1e-10 on
every free parameter (deterministic draws, seeded from the spec and run so the
artifact reproduces from its id). Each is refitted with the guards on, so its
geometry is computed, and compared with the main result on three things a
claim can rest on: the Jacobian's rank, the set of parameters held at a bound,
and a per-parameter verdict (identifiable flags on the per-temperature path,
the linearisation flags on the joint one). Any difference marks the fit
MACHINE-SENSITIVE: the run is recorded `stochastic` (tcat-tool-standard#22,
stage 2), so a store that later receives the same id with other bytes keeps
both as realizations instead of refusing one as a defect.
"""

from __future__ import annotations

import zlib

import numpy as np

#: Relative size of the perturbation. Far above the last bit (2e-16) and far
#: below anything the data could resolve, so a descent that lands elsewhere
#: has moved for numerical reasons, not physical ones.
RELATIVE_JITTER = 1e-10

#: What the probe compares, in the order the `changed` entries name them.
COMPARED = ("rank", "active_bounds", "verdicts")


def starts(x, k, seed_label, lower=None, upper=None, relative=RELATIVE_JITTER):
    """`k` jittered copies of the optimum `x`, inside the box when one is given.

    crc32 of the label, not hash(): Python salts str hashes per process, and a
    probe that drew differently on every invocation would not reproduce from
    the artifact's own id.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(zlib.crc32(f"{seed_label}:jitter-probe".encode()))
    scale = np.where(x != 0.0, np.abs(x), 1.0)
    out = []
    for _ in range(int(k)):
        y = x + relative * scale * rng.normal(size=x.shape)
        if lower is not None and upper is not None:
            y = np.clip(y, np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
        out.append(y)
    return out


def summary(geometry, verdicts) -> dict:
    """What one result contributes to the comparison.

    `active_bounds` reads `geometry["near_bounds"]` (derivcheck, 2026-10-11),
    whose `held` flag is the fitter's own at-bound decision, so the probe and
    the covariance agree on which parameters were held.
    """
    g = dict(geometry or {})
    return {
        "rank": g.get("rank"),
        "active_bounds": sorted(e["parameter"] for e in g.get("near_bounds", []) if e.get("held")),
        "verdicts": {str(n): bool(v) for n, v in (verdicts or {}).items()},
    }


def compare(k, base, probes) -> dict:
    """The block one run of the probe records. `probes[i]` is None for a
    descent the fitter refused, which counts as a change: a 1e-10 nudge should
    not reach a non-solution."""
    changed = []
    for i, p in enumerate(probes):
        if p is None:
            changed.append({"probe": i, "what": "refused"})
            continue
        for key in COMPARED:
            if p[key] != base[key]:
                changed.append({"probe": i, "what": key, "base": base[key], "probe_value": p[key]})
    return {
        "k": int(k),
        "relative_jitter": RELATIVE_JITTER,
        "rank": [base["rank"]] + [None if p is None else p["rank"] for p in probes],
        "active_bounds": [base["active_bounds"]] + [None if p is None else p["active_bounds"] for p in probes],
        "machine_sensitive": bool(changed),
        "changed": changed,
    }


def _descend_unit(_problem, unit):
    """One probe descent as a `parallel` unit: the fitter's refusal of a
    non-solution (RuntimeError) is an outcome, not an exception."""
    descend, x0 = unit
    try:
        return "ok", descend(x0)
    except RuntimeError as exc:
        return "refused", str(exc)


def _picklable(obj) -> bool:
    import pickle

    try:
        pickle.dumps(obj)
    except Exception:                                 # noqa: BLE001 -- any failure means "no"
        return False
    return True


def run(k, x, base, descend, seed_label, lower=None, upper=None, log=None) -> dict:
    """`descend(x0) -> summary` for each jittered start; the comparison block.

    The descents are independent, so a picklable `descend` (a module-level
    function, or a `functools.partial` of one) runs them concurrently
    (`parallel.map_units`); a closure runs them in this process. Either way they
    are compared in start order, so the block is the same.
    """
    from . import parallel as _parallel

    xs = starts(x, k, seed_label, lower, upper)
    units = [(descend, x0) for x0 in xs]
    if _picklable(descend):
        outcomes = _parallel.map_units(_descend_unit, units, log=log)
    else:
        outcomes = [_descend_unit(None, u) for u in units]
    probes = []
    for i, (kind, payload) in enumerate(outcomes):
        if kind == "refused":                             # the fitter's refusal of a non-solution
            probes.append(None)
            if log:
                log(f"jitter probe {i + 1}/{k}: refused -- {payload[:160]}")
            continue
        probes.append(payload)
        if log:
            p = probes[-1]
            log(f"jitter probe {i + 1}/{k}: rank {p['rank']} (base {base['rank']}), "
                f"held {p['active_bounds']}")
    return compare(k, base, probes)


def merge(per_run: dict, verdict: str) -> dict:
    """One report block over several runs (the per-temperature path has one
    descent set per run; the joint path has one)."""
    runs = dict(per_run)
    changed = [{"run": label, **c} for label, b in runs.items() for c in b["changed"]]
    any_block = next(iter(runs.values()))
    return {
        "k": any_block["k"],
        "relative_jitter": RELATIVE_JITTER,
        "verdict": verdict,
        "runs": runs,
        "machine_sensitive": bool(changed),
        "changed": changed,
    }


def apply(ctx, block, log=None) -> None:
    """Stage 2 of tcat-tool-standard#22: a machine-sensitive run is minted
    `stochastic`, so a collection keeps its realizations side by side."""
    if block and block.get("machine_sensitive"):
        ctx.determinism = "stochastic"
        if log:
            log(f"jitter probe: {len(block['changed'])} change(s) across {block['k']} descents "
                "-- this fit is MACHINE-SENSITIVE and is recorded stochastic: "
                + "; ".join(f"{c.get('run', 'joint')}: {c['what']}" for c in block["changed"][:6]))
    elif block and log:
        log(f"jitter probe: {block['k']} descents, rank and held set unchanged")
