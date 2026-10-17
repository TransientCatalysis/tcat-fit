"""The joint and per-temperature fitters run on `sdirk2-gated-20x40` (contract 0.9.0).

A fitter must be reached by a test that RUNS it (Working conventions). The gated
solver is a different computation from the capped one, so the two fits are not
held to bit identity: the gated fit must certify, and from the same start with the
same budget it must reach the same objective to well inside anything a fit reports.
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


def _model(solver):
    mech = mech_mod.from_document(json.loads(SPEC.read_text("utf-8")))
    n = 201
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])
    runs = [_data.Run(label=f"T{T:.0f}", temperature_K=T, dt=0.05, y=y,
                      observed=1e-3 * (1.0 + 0.1 * np.sin(np.arange(n) * 0.3)))
            for T in (459.15, 473.15)]
    return build_from_spec(mech, runs, solver=solver)


def test_the_gated_solver_is_accepted_by_name_and_is_not_the_default():
    assert it.SDIRK2_GATED_SOLVER in it.MARCHING_SOLVERS
    assert it.DEFAULT_SOLVER != it.SDIRK2_GATED_SOLVER


def test_a_joint_fit_on_the_gated_solver_certifies_and_reaches_the_capped_objective():
    fits = {}
    for solver in (it.SDIRK2_SOLVER, it.SDIRK2_GATED_SOLVER):
        model = _model(solver)
        assert model.solver == solver
        fits[solver] = joint.fit_joint(model, joint.default_start(model), n_multistart=1,
                                       max_nfev=8, guards=False)
    capped, gated = fits[it.SDIRK2_SOLVER], fits[it.SDIRK2_GATED_SOLVER]
    assert gated.newton_residual_max <= it.NEWTON_ADMISSIBLE
    assert np.isfinite(gated.rss)
    assert abs(gated.rss - capped.rss) <= 1e-6 * capped.rss, (capped.rss, gated.rss)
