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


def test_a_linearly_constrained_joint_fit_stays_feasible():
    """With a constraint cutting through the unconstrained optimum, the fit ends on
    the feasible side (trust-constr from a start projected onto the feasible set)."""
    import dataclasses

    model = _model()
    x0 = joint.default_start(model)
    j = model.names.index("log10_scale")
    free_fit = joint.fit_joint(model, x0, n_multistart=1, max_nfev=20, guards=False)
    row = np.zeros(model.n_params); row[j] = 1.0
    bound = float(free_fit.theta[j]) + 0.5
    model = dataclasses.replace(model, constraint_A=row[None, :], constraint_b=np.array([bound]),
                                constraint_names=("scale floor",))
    res = joint.fit_joint(model, x0, n_multistart=1, max_nfev=20, guards=False)
    assert res.theta[j] >= bound - 1e-6


def test_conditioning_on_an_active_constraint_removes_its_variance_and_nothing_orthogonal():
    """The linear form of a parameter at its bound: Sigma - Sigma a (a Sigma a)^-1 a Sigma.
    The constrained combination has no variance; a non-finite row is left alone."""
    from tcat_fit.joint import _condition_on
    cov = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, np.inf]])
    a = np.array([[1.0, 1.0, 0.0]])
    c = _condition_on(cov, a)
    assert float(a[0, :2] @ c[:2, :2] @ a[0, :2]) == pytest.approx(0.0, abs=1e-12)
    assert np.isinf(c[2, 2])
    assert c[0, 0] < cov[0, 0]


def test_the_reverse_barrier_rows_are_the_forward_barrier_minus_the_reaction_enthalpy():
    """Row algebra on the TST example: at the default start each row's value equals
    dH#_i - (adsorbate stoichiometry . dH) - gas enthalpy term, and the spec flag is
    what turns the rows on."""
    import json as _json
    from tcat_kinetics import mechanism as mech_mod
    from tcat_kinetics.thermo_model import build_from_spec

    doc = _json.loads(SPEC.read_text("utf-8"))
    base = _model()
    unflagged = dict(doc, thermodynamics={k: v for k, v in doc["thermodynamics"].items()
                                          if k != "reverse_barriers"})
    assert build_from_spec(mech_mod.from_document(unflagged), list(base.runs)).constraint_A is None
    doc["thermodynamics"]["reverse_barriers"] = "non-negative"
    model = build_from_spec(mech_mod.from_document(doc), list(base.runs))
    assert len(model.constraint_names) == 5
    x = joint.default_start(model)
    i4 = model.constraint_names.index("reverse barrier (S4 surface reaction)")
    names = list(model.names)
    by_hand = (x[names.index("dHact_k4")] - (x[names.index("dH_CO2*")]
               - x[names.index("dH_CO*")] - x[names.index("dH_O*")]))
    # the S4 row carries the gas term CO + 1/2 O2 -> CO2 (-283 kJ/mol) on its right-hand side
    assert model.constraint_A[i4] @ x - model.constraint_b[i4] == pytest.approx(
        by_hand - model.constraint_b[i4], abs=1e-9)
    assert -290.0 < model.constraint_b[i4] < -275.0


def test_an_unidentified_anchor_constant_is_unmeasured_whether_or_not_the_guard_refused_it():
    """The warm start caps an UNMEASURED constant at its TST anchor and refuses a measured
    one above it. Which check flagged it must not matter: k5 at 191 C on the anchored B29
    fits was unidentified but not refused, and the joint fit refused to start."""
    from tcat_fit.cli import _unmeasured

    run = {"constants": ["k1", "k4", "k5"], "identifiable": [True, False, False],
           "geometry": {"refused_by_guard": ["k4"]}}
    assert _unmeasured(run) == ("k4", "k5")
    assert _unmeasured({"constants": ["k1"], "identifiable": [True], "geometry": {}}) == ()
