"""Every fit records how its winning descent stopped (tcat-campaign-coox#28).

The reduction ladder's 50-evaluation scoring descent decided a verdict, and
nothing in the artifact said it had run out of budget: a budget-terminated fit
and a converged one were indistinguishable.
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
from tcat_fit import joint                                 # noqa: E402


def test_the_record_names_each_solvers_stop_codes():
    ls = F.descent_record(SimpleNamespace(status=0, nfev=50, message="m"), 50)
    assert ls == {"method": "least_squares", "nfev": 50, "max_nfev": 50, "status": 0,
                  "stop": "max_nfev reached", "budget_exhausted": True}
    assert F.descent_record(SimpleNamespace(status=2, nfev=17), 50)["stop"] == "ftol"
    tc = F.descent_record(SimpleNamespace(status=1, nfev=9), 600, "trust-constr", start=3)
    assert tc["stop"] == "gtol" and not tc["budget_exhausted"] and tc["start"] == 3
    assert F.descent_record(SimpleNamespace(status=0, nfev=600), 600, "trust-constr")["budget_exhausted"]


def _irrev():
    if not H.IRREV.exists():
        pytest.skip("spec examples not generated")
    mech = mech_mod.from_document(json.loads(H.IRREV.read_text("utf-8")))
    return mech, H._run(mech)


def test_a_per_temperature_fit_capped_far_from_its_optimum_says_the_budget_ran_out():
    mech, run = _irrev()
    r = F.fit_run(mech, run, n_multistart=1, max_nfev=2, guards=False,
                  x0=np.concatenate([H.TRUE + 0.8, [H.LOG10_SCALE]]))
    assert r.descent["budget_exhausted"] and r.descent["stop"] == "max_nfev reached"
    assert r.descent["max_nfev"] == 2 and r.descent["nfev"] >= 2
    assert r.as_dict()["descent"] == r.descent


def test_a_per_temperature_fit_from_its_optimum_stops_on_a_tolerance():
    mech, run = _irrev()
    r = F.fit_run(mech, run, n_multistart=1, max_nfev=80,
                  x0=np.concatenate([H.TRUE, [H.LOG10_SCALE]]))
    assert not r.descent["budget_exhausted"]
    assert r.descent["status"] in (1, 2, 3, 4) and r.descent["nfev"] < 80
    assert r.as_dict()["descent"]["stop"] in ("gtol", "ftol", "xtol", "ftol and xtol")


def test_a_joint_fit_records_the_winning_starts_descent():
    model = H._joint_model()
    r = joint.fit_joint(model, joint.default_start(model), n_multistart=1, max_nfev=4, guards=False)
    d = r.descent
    assert d["method"] in ("least_squares", "trust-constr") and d["start"] == 0
    assert d["max_nfev"] == 4 and d["budget_exhausted"] == (d["status"] == 0)
