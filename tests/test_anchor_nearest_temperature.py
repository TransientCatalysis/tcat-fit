"""A per-temperature anchor seeds a run the anchor never fitted, from its nearest
temperature (tcat-campaign-coox#29). It used to refuse."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tcat_kinetics import mechanism as mech_mod

from tcat_fit import cli

import os

_EXAMPLES = Path(os.environ.get("TCAT_STANDARD_EXAMPLES")
                 or Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples")
SPEC = _EXAMPLES / "model-spec-co-ox-irreversible.json"
pytestmark = pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")


def _ctx():
    lines = []
    return SimpleNamespace(log=lines.append, lines=lines)


def test_a_run_at_an_unseen_temperature_embeds_from_the_nearest_one():
    mech = mech_mod.from_document(json.loads(SPEC.read_text("utf-8")))
    names = list(mech.constant_names)
    report = {"runs": [
        {"temperature_K": 459.15, "constants": names, "log10_k": [1.0] * len(names), "log10_scale": -2.0},
        {"temperature_K": 473.15, "constants": names, "log10_k": [3.0] * len(names), "log10_scale": -3.0},
    ]}
    runs = [SimpleNamespace(label="b29-191", temperature_K=464.15),   # nearest: 459.15
            SimpleNamespace(label="b29-210", temperature_K=483.15)]   # nearest: 473.15
    ctx = _ctx()
    seeds = cli._embedded_seeds(ctx, mech, runs, report)
    assert np.allclose(seeds[0], [1.0] * len(names) + [-2.0])
    assert np.allclose(seeds[1], [3.0] * len(names) + [-3.0])
    assert any("embeds from its nearest, 186 C" in line for line in ctx.lines)
    assert any("embeds from its nearest, 200 C" in line for line in ctx.lines)


def test_an_exact_temperature_still_wins_over_a_nearer_rounding():
    mech = mech_mod.from_document(json.loads(SPEC.read_text("utf-8")))
    names = list(mech.constant_names)
    report = {"runs": [{"temperature_K": 459.15, "constants": names,
                        "log10_k": [2.0] * len(names), "log10_scale": -1.0}]}
    ctx = _ctx()
    (seed,) = cli._embedded_seeds(ctx, mech, [SimpleNamespace(label="x", temperature_K=459.15)], report)
    assert np.allclose(seed, [2.0] * len(names) + [-1.0]) and not ctx.lines
