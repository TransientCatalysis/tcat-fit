"""`bounds` (contract 0.11.0) and the energy anchor on the joint bed fit.

A physical prior one study needs -- an atomic-O binding range on one metal -- is
passed at fit time by parameter name, hashed in one spelling, may only narrow the
specification's box, and is reported beside the specification's own. A joint TST
fit seeds a joint TST bed fit by name, because its energies do not depend on the
reactor model.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import test_axial_window as W                                   # noqa: E402
from tcat_fit import cli                                        # noqa: E402
from tcat_kinetics import mechanism as mech_mod                 # noqa: E402
from tcat_kinetics.thermo_model import build_from_spec         # noqa: E402
from tcat_tool.sdk.contract import ToolError                    # noqa: E402


@pytest.fixture(scope="module")
def model():
    spec = W._EXAMPLES / "model-spec-co-ox-axial-tst.json"
    mech = mech_mod.from_document(json.loads(spec.read_text("utf-8")))
    return build_from_spec(mech, [W._synthetic_run()])


def _ctx(**parameters):
    return SimpleNamespace(parameters=parameters, log=lambda s: None)


def test_a_passed_bound_narrows_the_named_parameter_and_is_reported_beside_the_specification(model):
    j = list(model.names).index("dH_O*")
    spec_box = [float(model.lower[j]), float(model.upper[j])]
    narrowed, applied = cli._passed_bounds(_ctx(bounds='{"dH_O*": [-250, -120]}'), model)
    assert (narrowed.lower[j], narrowed.upper[j]) == (-250.0, -120.0)
    assert applied == {"dH_O*": {"specification": spec_box, "passed": [-250.0, -120.0]}}
    others = [i for i in range(len(model.names)) if i != j]
    assert np.array_equal(narrowed.lower[others], model.lower[others])
    assert np.array_equal(narrowed.upper[others], model.upper[others])


def test_no_bounds_leaves_the_model_untouched(model):
    same, applied = cli._passed_bounds(_ctx(), model)
    assert same is model and applied == {}


@pytest.mark.parametrize("raw,match", [
    ('{"dH_O*": [-400, -120]}', "may only narrow"),
    ('{"dH_nope": [-250, -120]}', "not a parameter of this model"),
    ('{"dH_O*": [-120, -250]}', "lower < upper"),
    ('{"dH_O*": [-250, "inf"]}', "finite"),
    ('[-250, -120]', "JSON object"),
    ('not json', "JSON object"),
])
def test_a_bound_that_widens_misnames_or_misorders_is_refused_by_name(model, raw, match):
    with pytest.raises(ToolError, match=match):
        cli._passed_bounds(_ctx(bounds=raw), model)


def test_the_scale_box_is_not_a_passable_bound():
    stand_in = SimpleNamespace(names=("log10_scale",), lower=np.array([-9.0]),
                               upper=np.array([-1.0]))
    with pytest.raises(ToolError, match="scale"):
        cli._passed_bounds(_ctx(bounds='{"log10_scale": [-5, -4]}'), stand_in)


def test_two_spellings_of_one_box_are_one_hashed_value():
    a = cli._canonical_bounds('{"dH_O*": [-250, -120], "dS_O*": [-200, 0]}')
    b = cli._canonical_bounds('{"dS_O*":[-200.0,0.0],"dH_O*":[-250.0,-120.0]}')
    assert a == b


def test_bounds_is_read_on_the_joint_paths_and_refused_on_the_per_run_ones():
    base = {"model": "microkinetic", "method": "laplace", "dt": 0.05, "multistart": 1,
            "max_nfev": 1, "censoring": "ignore", "bounds": '{"dH_O*":[-250,-120]}'}
    for path in ("joint", "joint-axial"):
        cli._check_reads(_ctx(**base), path, None)
    for path in ("differential", "axial"):
        with pytest.raises(ToolError, match="bounds is not read"):
            cli._check_reads(_ctx(**base), path, None)


def test_a_joint_tst_report_seeds_by_name_without_its_scale_and_inside_the_passed_box(model):
    names = [n for n in model.names if n != "log10_scale"]
    theta = {n: 0.5 * (lo + hi) for n, lo, hi in zip(model.names, model.lower, model.upper)}
    theta["dH_O*"] = -19.0                           # the undetermined differential value
    report = {"parameterisation": "tst-detailed-balance",
              "parameters": names + ["log10_scale"],
              "theta": [theta[n] for n in names] + [-3.0]}
    x0, copied, missing = cli.energy_start(model, report)
    assert set(copied) == set(names) and missing == []
    j = list(model.names).index("dH_O*")
    assert x0[j] == pytest.approx(-19.0)
    narrowed, _ = cli._passed_bounds(_ctx(bounds='{"dH_O*": [-250, -120]}'), model)
    x0, _, _ = cli.energy_start(narrowed, report)
    assert -250.0 <= x0[j] <= -120.0
