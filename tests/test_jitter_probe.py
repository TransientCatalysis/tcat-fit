"""The jitter probe (contract 0.7.0, `jitter_probe`; tcat-campaign-coox#28).

Is an optimum's geometry a property of the data or of the last bit? k guarded
descents from a 1e-10 nudge, compared on rank, held bounds and a verdict; any
change marks the run machine-sensitive and mints it stochastic.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import test_hardening_2026_09_29 as H                     # noqa: E402  (the synthetic fixtures)
from tcat_kinetics import mechanism as mech_mod            # noqa: E402

from tcat_fit import fit as F                              # noqa: E402
from tcat_fit import probe                                 # noqa: E402
from tcat_fit.cli import _fit_hashed                       # noqa: E402


def test_starts_are_deterministic_tiny_and_inside_the_box():
    x = np.array([1.0, -3.0, 0.0, 5.0])
    a = probe.starts(x, 3, "spec:run", lower=[0.0, -3.0, -1.0, 0.0], upper=[2.0, 0.0, 1.0, 5.0])
    b = probe.starts(x, 3, "spec:run", lower=[0.0, -3.0, -1.0, 0.0], upper=[2.0, 0.0, 1.0, 5.0])
    assert len(a) == 3 and all(np.array_equal(p, q) for p, q in zip(a, b))
    for y in a:
        assert np.all(np.abs(y - x) <= 1e-9 * np.maximum(np.abs(x), 1.0))
        assert y[1] >= -3.0 and y[3] <= 5.0                 # clipped, never outside the box
        assert np.any(y != x)                                # and not a no-op
    assert probe.starts(x, 3, "spec:other")[0][0] != a[0][0]


def _summary(rank, held, verdicts):
    return {"rank": rank, "active_bounds": sorted(held), "verdicts": dict(verdicts)}


def test_compare_flags_rank_held_set_and_verdict_changes_and_a_refusal():
    base = _summary(4, ["log10_scale"], {"k1": True, "k2": False})
    same = probe.compare(2, base, [_summary(4, ["log10_scale"], {"k1": True, "k2": False})] * 2)
    assert same["machine_sensitive"] is False and same["changed"] == []
    assert same["rank"] == [4, 4, 4] and same["k"] == 2 and same["relative_jitter"] == 1e-10

    moved = probe.compare(3, base, [
        _summary(2, ["log10_scale"], {"k1": True, "k2": False}),      # rank
        _summary(4, [], {"k1": True, "k2": False}),                   # held set
        None,                                                         # refused
    ])
    assert moved["machine_sensitive"] is True
    assert [c["what"] for c in moved["changed"]] == ["rank", "active_bounds", "refused"]
    assert moved["rank"] == [4, 2, 4, None]

    flipped = probe.compare(1, base, [_summary(4, ["log10_scale"], {"k1": False, "k2": False})])
    assert [c["what"] for c in flipped["changed"]] == ["verdicts"]


def test_apply_marks_a_sensitive_run_stochastic_and_leaves_a_clean_one_alone():
    base = _summary(4, [], {})
    block = probe.merge({"r1": probe.compare(1, base, [_summary(3, [], {})])}, verdict="identifiable")
    assert block["machine_sensitive"] and block["changed"][0]["run"] == "r1"
    ctx = SimpleNamespace(determinism=None)
    lines = []
    probe.apply(ctx, block, log=lines.append)
    assert ctx.determinism == "stochastic" and "MACHINE-SENSITIVE" in lines[0]

    ctx = SimpleNamespace(determinism=None)
    probe.apply(ctx, probe.merge({"r1": probe.compare(1, base, [base])}, verdict="identifiable"))
    assert ctx.determinism is None
    probe.apply(ctx, None)
    assert ctx.determinism is None


def test_zero_and_absent_are_one_computation_under_one_id():
    args = SimpleNamespace(model="microkinetic", method="laplace", solver=None, rtol=1e-8,
                           dt=0.05, multistart=8, max_nfev=600, censoring="ignore", seed=None)
    absent = _fit_hashed(args, {})
    assert _fit_hashed(args, {"jitter_probe": 0}) == absent
    assert _fit_hashed(args, {"jitter_probe": "0"}) == absent
    assert _fit_hashed(args, {"jitter_probe": 2})["jitter_probe"] == 2


def test_two_descents_from_a_converged_synthetic_optimum_agree():
    """The honest positive case: on a well-posed synthetic fit a 1e-10 nudge
    lands on the same rank, the same held set and the same flags."""
    mech = mech_mod.from_document(json.loads(H.IRREV.read_text("utf-8")))
    run = H._run(mech)
    x0 = np.concatenate([H.TRUE, [H.LOG10_SCALE]])
    base = F.fit_run(mech, run, n_multistart=1, max_nfev=80, x0=x0)
    kb = F.constant_bounds(mech)
    lower, upper = np.concatenate([kb[:, 0], [-np.inf]]), np.concatenate([kb[:, 1], [np.inf]])
    x = np.concatenate([base.log10_k, [base.log10_scale]])

    def descend(start):
        out = F.fit_run(mech, run, x0=[start], n_multistart=1, max_nfev=80)
        return probe.summary(out.geometry, dict(zip(out.free_parameter_names, out.identifiable)))

    summary = probe.summary(base.geometry, dict(zip(base.free_parameter_names, base.identifiable)))
    assert summary["rank"] is not None
    block = probe.run(2, x, summary, descend, f"{mech.spec_id}:{run.label}", lower, upper)
    assert block["k"] == 2 and len(block["rank"]) == 3 and len(block["active_bounds"]) == 3
    assert block["machine_sensitive"] is False, block["changed"]
