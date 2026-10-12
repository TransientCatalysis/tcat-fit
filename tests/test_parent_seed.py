"""A tcat-reduce artifact as tcat-fit's seed (contract 0.8.0, `parent_seed`).

A rung that stops `parent-not-optimal` writes `parent-seed.json` in the shape of a
fit report's anchor; tcat-fit reads it with the anchor's own code, so the parent
refit's provenance cites the rung (tcat-campaign-coox#28; PI, 2026-10-12).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tcat_kinetics import mechanism as mech_mod
from tcat_tool.sdk.contract import ToolError

from tcat_fit import cli

_EXAMPLES = Path(os.environ.get("TCAT_STANDARD_EXAMPLES")
                 or Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples")
SPEC = _EXAMPLES / "model-spec-co-ox-irreversible.json"
pytestmark = pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")

SPEC_ART = "spec-co-ox-2026-10-12-aaaaaa"
RED_ART = "red-co-ox-2026-10-12-bbbbbb"


def _ctx():
    lines = []
    return SimpleNamespace(log=lines.append, lines=lines,
                           inputs=[SPEC_ART, "conc-x-2026-10-12-cccccc", RED_ART])


def _reduce_dir(tmp_path, seed: dict | None):
    d = tmp_path / RED_ART
    d.mkdir()
    (d / "reduce-report.json").write_text("{}")
    if seed is not None:
        (d / "parent-seed.json").write_text(json.dumps(seed))
    return d


def _spec():
    return json.loads(SPEC.read_text("utf-8"))


def _per_t_seed(spec, **extra):
    mech = mech_mod.from_document(spec)
    names = list(mech.constant_names)
    return {"kind": "parent-seed", "seed_of": spec["spec_id"], "seed_of_artifact": SPEC_ART,
            "from_rung": 1, "move": "vanish", "steps": ["O*"], "child_ratio": 0.89,
            "runs": [{"label": "run5", "temperature_K": 459.15, "constants": names,
                      "log10_k": [1.5] * len(names), "log10_scale": -2.25}], **extra}


def test_a_seed_is_read_through_the_anchor_code(tmp_path):
    spec = _spec()
    ctx = _ctx()
    seed = cli._parent_seed(ctx, 2, _reduce_dir(tmp_path, _per_t_seed(spec)), spec)
    assert seed["kind"] == cli.PARENT_SEED_KIND
    assert any("parent seed: " + RED_ART in line for line in ctx.lines)
    mech = mech_mod.from_document(spec)
    (start,) = cli._embedded_seeds(ctx, mech, [SimpleNamespace(label="run5", temperature_K=459.15)], seed)
    assert np.allclose(start, [1.5] * mech.n_constants + [-2.25])


def test_a_reduce_artifact_without_a_seed_is_refused_by_name(tmp_path):
    spec = _spec()
    with pytest.raises(ToolError, match="no parent-seed.json"):
        cli._parent_seed(_ctx(), 2, _reduce_dir(tmp_path, None), spec)


def test_a_seed_of_another_specification_is_refused(tmp_path):
    spec = _spec()
    with pytest.raises(ToolError, match="seeds 'some-other-spec'"):
        cli._parent_seed(_ctx(), 2, _reduce_dir(tmp_path, _per_t_seed(spec, seed_of="some-other-spec")), spec)


def test_a_seed_of_another_spec_artifact_is_refused(tmp_path):
    spec = _spec()
    seed = _per_t_seed(spec, seed_of_artifact="spec-co-ox-2026-10-12-dddddd")
    with pytest.raises(ToolError, match="pass the specification the rung reduced"):
        cli._parent_seed(_ctx(), 2, _reduce_dir(tmp_path, seed), spec)
