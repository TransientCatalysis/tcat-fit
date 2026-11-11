"""What tcat-fit does with a quasi-equilibrated mechanism: seed its K, refuse the rest.

A reduced mechanism (tcat-reduce's output) carries `K{i}` where its parent had
`k{i}` and `k_{i}`; the anchor path seeds it from the parent's ratio so the
child re-enters the fitter warm. The simultaneous transcription and the joint
model have no slot for a multiplier and refuse by name, because under JAX
``k[None]`` broadcasts instead of raising.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from tcat_fit import threshold

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"

pytestmark = pytest.mark.skipif(not PARENT.exists(), reason="spec examples not generated")


def _child(pos):
    from tcat_kinetics import mechanism as mech_mod

    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][pos]["constraint"] = {"kind": "equilibrated"}
    return mech_mod.from_document(doc)


def test_the_f_form_threshold_for_d_removed_parameters_reduces_to_the_profile_threshold_at_one():
    from scipy import stats

    n_eff, p = 130.0, 8
    dof = n_eff - p
    profile = 1.0 + float(stats.f.ppf(0.95, 1, dof)) / dof
    assert threshold.f_form_threshold(n_eff, p) == pytest.approx(profile)
    assert threshold.f_form_threshold(n_eff, p, n_removed=1) == pytest.approx(profile)
    # Removing three parameters at once is a wider gate than removing one, and
    # narrower than three one-parameter gates compounded.
    three = threshold.f_form_threshold(n_eff, p, n_removed=3)
    assert profile < three < profile ** 3
    with pytest.raises(ValueError, match="n_removed"):
        threshold.f_form_threshold(n_eff, p, n_removed=0)


def test_the_profile_tool_still_reads_the_threshold_off_this_module():
    """The move is pure motion: `tcat_profile.walk` re-exports the three names."""
    # The submodule, not the package: a sibling checkout can leave an empty
    # namespace importable, and skipping on the package name would let the test
    # run and fail on an import instead of skipping. tcat-profile depends on
    # tcat-fit, never the reverse, so this skips wherever it is not installed.
    pf = pytest.importorskip("tcat_profile.walk")

    assert pf.f_form_threshold is threshold.f_form_threshold
    assert pf.effective_n is threshold.effective_n
    assert pf.integrated_autocorrelation is threshold.integrated_autocorrelation


def test_the_anchor_seeds_a_K_slot_from_the_parents_forward_and_reverse_by_name():
    pytest.importorskip("jax")
    from tcat_fit.cli import _embedded_seeds

    @dataclass
    class Run:
        label: str
        temperature_K: float

    class Ctx:
        def __init__(self):
            self.lines = []

        def log(self, msg):
            self.lines.append(msg)

    mech = _child(2)                                   # K3 replaces k3, k_3
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k_4", "k5", "k_5"]
    values = [6.0, 2.0, 4.0, 1.0, 3.5, 5.0, 3.0, 2.0, 3.0, 1.0]     # invented
    anchor = {"runs": [{"temperature_K": 459.15, "constants": names,
                        "log10_k": values, "log10_scale": -4.0}]}
    ctx = Ctx()
    seeds = _embedded_seeds(ctx, mech, [Run("run-186c", 459.15)], anchor)
    assert len(seeds) == 1
    seed = dict(zip(mech.constant_names, seeds[0][:-1]))
    assert seed["K3"] == pytest.approx(3.5 - 5.0)
    assert seed["k1"] == 6.0 and seed["k_5"] == 1.0
    assert seeds[0][-1] == -4.0
    assert any("seeded K3" in line for line in ctx.lines)
    # k3 and k_3 are reported as ignored, not silently dropped.
    assert any("k3" in line and "ignored" in line for line in ctx.lines)


def test_the_simultaneous_transcription_refuses_an_equilibrated_step_by_name():
    pytest.importorskip("jax")
    from tcat_fit import simultaneous

    mech = _child(0)
    with pytest.raises(ValueError, match="S1 CO adsorption") as err:
        simultaneous._step_rates(mech, np.ones(mech.n_constants), [0.0] * 4, [0.0] * 3)
    assert "simultaneous transcription" in str(err.value)


def test_a_scoring_fit_without_guards_reports_no_interval_rather_than_an_unverified_one():
    """`guards=False` returns the point and the residual only: stderr inf, nothing
    identifiable, jacobian_source 'skipped'. A consumer that reads an interval
    off such a result reads infinity, never a number nobody audited."""
    pytest.importorskip("jax")
    import json

    from tcat_fit import fit as F
    from tcat_kinetics import data, mechanism as mech_mod

    spec = json.loads((SPECS / "model-spec-co-ox-irreversible.json").read_text("utf-8"))
    mech = mech_mod.from_document(spec)
    n = 201
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])
    rng = np.random.default_rng(0)
    run = data.Run(label="synthetic", temperature_K=460.0, dt=0.05, y=y,
                   observed=rng.uniform(0.0, 1e-3, n), grid_t=np.arange(n) * 0.05,
                   observed_t=np.arange(n) * 0.05)
    result = F.fit_run(mech, run, n_multistart=1, max_nfev=5, guards=False)
    assert result.jacobian_source == "skipped" and not any(result.identifiable)
    assert np.isinf(result.log10_k_stderr).all() and np.isfinite(result.residual_sum_of_squares)
    assert result.geometry["flat_directions"] == [] and "skipped" in result.geometry["note"]


def test_the_anchor_seeds_a_lumped_product_constant_from_its_recorded_lineage():
    """A lumped constant K4 k5 has no name rule; the specification's
    `extensions.parameter_lineage` says what it is, and the seed follows it."""
    pytest.importorskip("jax")
    from tcat_fit.cli import _embedded_seeds
    from tcat_kinetics import mechanism as mech_mod

    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][3] = {"equation": "CO* + O* -> CO2 + 2 *", "reversible": False,
                                    "rate_law": {"site_exponent": -1}}
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] not in ("k_4", "k5", "k_5")]
    doc["extensions"] = {"parameter_lineage": {"k4": {"kind": "product", "of": ["K4", "k5"]},
                                               "k3": {"kind": "same", "of": ["k3"]}}}
    mech = mech_mod.from_document(doc)

    @dataclass
    class Run:
        label: str
        temperature_K: float

    class Ctx:
        lines: list = []

        def log(self, msg):
            self.lines.append(msg)

    anchor = {"runs": [{"temperature_K": 459.15,
                        "constants": ["k1", "k_1", "k2", "k_2", "k3", "k_3", "K4", "k5"],
                        "log10_k": [3.0, 1.0, -0.5, -3.0, 0.5, 5.0, -1.5, 7.0], "log10_scale": -4.0}]}
    seeds = _embedded_seeds(Ctx(), mech, [Run("run-186c", 459.15)], anchor)
    seed = dict(zip(mech.constant_names, seeds[0][:-1]))
    assert seed["k4"] == pytest.approx(-1.5 + 7.0) and seed["k3"] == 0.5


def test_the_joint_warm_start_from_a_parent_copies_by_lineage_and_regresses_a_briggs_haldane_pair():
    """A child joint model starts at its parent's joint optimum: shared physical
    parameters by name (through the lineage where a step was renumbered), and a
    Q pair from the Arrhenius line through the parent's log10 Q at the run
    temperatures -- exact when the parent ratio is a pure Arrhenius ratio."""
    from tcat_kinetics import mechanism as mech_mod
    from tcat_kinetics.thermo import LN10
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_fit import joint

    thermo_spec = SPECS / "model-spec-co-ox-thermo.json"
    if not thermo_spec.exists():
        pytest.skip("thermo example not generated")
    parent_doc = json.loads(thermo_spec.read_text("utf-8"))
    child_doc = copy.deepcopy(parent_doc)
    # a hand-written Briggs-Haldane child: S4+S5 merged, CO2* gone, Q4a = k_4 / k5
    child_doc["mechanism"]["steps"][3] = {
        "equation": "CO* + O* -> CO2 + 2 *", "reversible": True, "name": "S4+S5",
        "rate_law": {"denominator": {"constant_term": 1.0,
                                     "terms": [{"constant": "Q4a", "factors": {"*": 1}}]}}}
    del child_doc["mechanism"]["steps"][4]
    child_doc["mechanism"]["adsorbates"] = [a for a in child_doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    child_doc["free_parameters"] = [p for p in child_doc["free_parameters"]
                                    if not p["name"].endswith("_k5") and not p["name"].endswith("CO2*")]
    child_doc["extensions"] = {"parameter_lineage": {
        **{n: {"kind": "same", "of": [n]} for n in ("k1", "k_1", "k2", "k_2", "k3", "k_3", "k4")},
        "Q4a": {"kind": "ratio", "of": ["k_4", "k5"]}}}

    class Run:
        def __init__(self, T):
            self.temperature_K = T
            self.label = f"T{T:.0f}"

    runs = [Run(459.15), Run(464.15), Run(473.15)]
    parent = build_from_spec(mech_mod.from_document(parent_doc), runs)
    child = build_from_spec(mech_mod.from_document(child_doc), runs)
    rng = np.random.default_rng(5)
    theta_p = parent.lower + rng.uniform(0.3, 0.7, parent.n_params) * (parent.upper - parent.lower)
    theta_c = joint.warm_start_from_parent(child, parent, theta_p)
    for name in child.names:
        if name in parent.names and not name.startswith("log10_scale"):
            assert theta_c[child.names.index(name)] == pytest.approx(theta_p[parent.names.index(name)], abs=0.5)
    # the pair reproduces the parent's log10 Q at each run temperature
    p_names = tuple(parent.mech.constant_names) + tuple(parent.mech.derived_names)
    R = child.mech.gas_constant
    dH = theta_c[child.names.index("dH_Q4a")] * 1000.0
    dS = theta_c[child.names.index("dS_Q4a")]
    for r, run in enumerate(runs):
        k = dict(zip(p_names, np.asarray(parent.log10_constants(theta_p, run.temperature_K, parent.gas_terms[r]))))
        want = k["k_4"] - k["k5"]
        got = dS / (R * LN10) - dH / (R * run.temperature_K * LN10)
        assert got == pytest.approx(want, abs=0.05), (run.temperature_K, got, want)


def test_the_anchor_seeds_a_product_lineage_with_a_divisor_and_overrides_the_same_name():
    """After a Briggs-Haldane lump the child's k_-4 is the parent's k_-4 k_-5 / k5:
    the lineage rule fires even though the anchor has a constant of that name."""
    from tcat_kinetics import mechanism as mech_mod
    from tcat_fit import cli

    class Ctx:
        def log(self, *_a, **_k):
            pass

    class Run:
        temperature_K = 459.15
        label = "a"

    child_doc = json.loads((SPECS / "model-spec-co-ox-reversible-full.json").read_text("utf-8"))
    child_doc["extensions"] = {"parameter_lineage": {
        "k_4": {"kind": "product", "of": ["k_4", "k_5"], "over": ["k5"]}}}
    mech = mech_mod.from_document(child_doc)
    entry = {"temperature_K": 459.15, "constants": list(mech.constant_names),
             "log10_k": [1.0] * mech.n_constants, "log10_scale": -3.0}
    for name, value in (("k_4", 3.0), ("k_5", 2.0), ("k5", 0.5)):
        entry["log10_k"][entry["constants"].index(name)] = value
    seeds = cli._embedded_seeds(Ctx(), mech, [Run()], {"runs": [entry]})
    assert seeds[0][mech.constant_names.index("k_4")] == pytest.approx(3.0 + 2.0 - 0.5)
    assert seeds[0][mech.constant_names.index("k5")] == pytest.approx(0.5)
