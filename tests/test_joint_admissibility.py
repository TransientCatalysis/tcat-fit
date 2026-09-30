"""The joint fitter takes its minimum over ADMISSIBLE starts only (fragile 47).

Until 2026-09-30 it took the minimum over every start: a joint O* child walked
to a trajectory whose worst Newton residual was 1.3e3 and whose RSS sat 12%
below its converged parent's, and it came back marked converged.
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

SPEC = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / "model-spec-co-ox-tst.json"
pytestmark = pytest.mark.skipif(not SPEC.exists(), reason="spec examples not generated")


def _model():
    mech = mech_mod.from_document(json.loads(SPEC.read_text("utf-8")))
    n = 41
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])
    runs = [_data.Run(label=f"T{T:.0f}", temperature_K=T, dt=0.05, y=y, observed=1e-3 * (1.0 + 0.1 * np.sin(np.arange(n) * 0.3)))
            for T in (459.15, 473.15)]
    return build_from_spec(mech, runs)


def test_a_joint_fit_whose_every_start_is_a_non_solution_is_refused_by_name(monkeypatch):
    model = _model()
    monkeypatch.setattr(it, "NEWTON_ADMISSIBLE", -1.0)       # every trajectory "fails"
    with pytest.raises(RuntimeError, match="INADMISSIBLE"):
        joint.fit_joint(model, joint.default_start(model), n_multistart=1, max_nfev=3,
                        guards=False)


def test_an_admissible_joint_fit_still_returns_its_certificate():
    model = _model()
    res = joint.fit_joint(model, joint.default_start(model), n_multistart=1, max_nfev=3, guards=False)
    assert res.newton_residual_max <= it.NEWTON_ADMISSIBLE


def test_a_trial_point_that_is_not_a_solution_is_rejected_and_counted(monkeypatch):
    """Step rejection: with the threshold below the start's own certificate every
    trial point is refused, the fit cannot move, and the refusal is a raise --
    never a returned non-solution."""
    model = _model()
    x0 = joint.default_start(model)
    monkeypatch.setattr(it, "NEWTON_ADMISSIBLE", 1e-30)
    with pytest.raises(RuntimeError, match="INADMISSIBLE|failed"):
        joint.fit_joint(model, x0, n_multistart=1, max_nfev=5, guards=False)
