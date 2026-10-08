"""An anchored Arrhenius joint fit starts and runs (tcat-fit#13).

Both CLI call sites pass `unseen=` to `warm_start_for`, which forwarded it unfiltered to
the Arrhenius `warm_start`; every anchored Arrhenius fit died on a TypeError before its
first residual, and no test ran that path.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from tcat_kinetics import data as _data                 # noqa: E402
from tcat_kinetics import integrate as it               # noqa: E402
from tcat_kinetics import mechanism as mech_mod         # noqa: E402
from tcat_kinetics.thermo_model import build_from_spec  # noqa: E402
from tcat_fit import joint                               # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
pytestmark = pytest.mark.skipif(not (EXAMPLES / "model-spec-co-ox-thermo.json").exists(),
                                reason="spec examples not generated")


def _model(spec):
    mech = mech_mod.from_document(json.loads((EXAMPLES / spec).read_text("utf-8")))
    n = 41
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])
    runs = [_data.Run(label=f"T{T:.0f}", temperature_K=T, dt=0.05, y=y,
                      observed=1e-3 * (1.0 + 0.1 * np.sin(np.arange(n) * 0.3)))
            for T in (459.15, 473.15)]
    return build_from_spec(mech, runs)


def _anchor(model):
    """A per-temperature anchor as the CLI reads it: every forward constant at 1e2."""
    names = [n for n in model.mech.constant_names if not n.startswith("k_")]
    return {n: 2.0 for n in names}, (names[-1],)


def test_an_anchored_arrhenius_joint_fit_starts_and_runs():
    model = _model("model-spec-co-ox-thermo.json")
    assert model.parameterisation == "arrhenius-detailed-balance"
    fitted, unseen = _anchor(model)
    x0 = joint.warm_start_for(model, fitted, 466.15, log10_scale=-3.5, unseen=unseen)
    res = joint.fit_joint(model, x0, n_multistart=1, max_nfev=3, guards=False)
    assert res.newton_residual_max <= it.NEWTON_ADMISSIBLE


def test_the_tst_start_still_receives_unseen():
    model = _model("model-spec-co-ox-tst.json")
    fitted, unseen = _anchor(model)
    capped = joint.warm_start_for(model, fitted, 466.15, log10_scale=-3.5, unseen=unseen)
    free = joint.warm_start_for(model, fitted, 466.15, log10_scale=-3.5)
    assert np.all(np.isfinite(capped)) and np.all(np.isfinite(free))
