"""Hashed parameters are READ or refused (finding 4), reports are read and not stamped
(finding 7), one tau estimator, and the declaration matches the code.

A parameter the dispatched path does not read used to be hashed and accepted: one
computation under several ids, and the wrong computation for a user who meant it to
change something. Report fields named a solver no implementation has, a Newton budget
that was not the one used, and a disagreement nobody computed.
"""

from __future__ import annotations

import io
import json
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from tcat_fit import axial_fit as af                      # noqa: E402
from tcat_fit import cli                                  # noqa: E402
from tcat_fit import joint, product, threshold            # noqa: E402
from tcat_kinetics import integrate as it                 # noqa: E402
from tcat_tool.sdk.contract import ToolError              # noqa: E402

SRC = Path(cli.__file__).resolve().parent


def _ctx(**parameters):
    base = {"model": "microkinetic", "method": "laplace", "dt": 0.05, "multistart": 8,
            "max_nfev": 600, "censoring": "ignore"}
    return SimpleNamespace(parameters={**base, **parameters}, log=lambda s: None)


@pytest.mark.parametrize("path,key,value", [
    ("differential", "channels", "co-and-co2"),
    ("differential", "start", "anchored"),
    ("differential", "rtol", 1e-6),
    ("differential", "element_s", 0.2),
    ("joint", "rtol", 1e-6),
    ("axial", "jitter_probe", 2),
    ("axial", "scale", "physical"),
    ("axial", "nlp_backend", "pounce"),
    ("axial-simultaneous", "start_time", 10.0),
    ("joint-axial", "jitter_probe", 1),
    ("differential-simultaneous", "start_time", 10.0),
])
def test_a_parameter_the_dispatched_path_does_not_read_is_refused_by_name(path, key, value):
    with pytest.raises(ToolError, match=f"{key} is not read on the {path} path"):
        cli._check_reads(_ctx(**{key: value}), path, None)


def test_rtol_is_read_by_the_error_controlled_bed_and_refused_by_the_fixed_step_one():
    cli._check_reads(_ctx(rtol=1e-6), "axial", af.ADAPTIVE_SOLVER)
    with pytest.raises(ToolError, match="rtol"):
        cli._check_reads(_ctx(rtol=1e-6), "axial", "backward-euler-damped")


def test_every_path_accepts_what_it_reads():
    cli._check_reads(_ctx(start_time=1.0, end_time=2.0, jitter_probe=2, scale="physical",
                          solver=it.SDIRK2_SOLVER), "differential", it.SDIRK2_SOLVER)
    cli._check_reads(_ctx(channels="co-and-co2", start="anchored"), "joint-axial", None)


def test_the_retired_and_removed_solvers_are_refused_at_the_tool():
    assert "backward-euler-damped-6x6" in cli.RETIRED_SOLVERS
    assert {"linear-cn-damped", "qss-gas-damped"} <= set(cli.RETIRED_SOLVERS)
    assert "backward-euler-damped-6x6" in it.NEWTON_BUDGETS      # kept in the library


def test_the_seed_and_resume_flags_are_gone_until_implemented():
    import argparse

    parser = argparse.ArgumentParser()
    cli._fit_arguments(parser)
    options = {a for action in parser._actions for a in action.option_strings}
    assert "--seed" not in options and "--resume-from" not in options
    assert parser.parse_args([]).rtol is None


def test_rtol_and_scale_hash_only_when_they_change_the_computation():
    args = SimpleNamespace(model="microkinetic", method="laplace", solver=None, rtol=None, dt=0.05,
                           multistart=8, max_nfev=600, censoring="ignore")
    assert "rtol" not in cli._fit_hashed(args, {})
    assert "rtol" not in cli._fit_hashed(SimpleNamespace(**{**vars(args), "rtol": 1e-8}), {})
    assert cli._fit_hashed(SimpleNamespace(**{**vars(args), "rtol": 1e-6}), {})["rtol"] == 1e-6
    assert "scale" not in cli._fit_hashed(args, {"scale": "fitted"})
    assert cli._fit_hashed(args, {"scale": "-3.50"})["scale"] == cli._fit_hashed(args, {"scale": "-3.5"})["scale"]


# ------------------------------------------------------------------ reports read

def _result(**extra):
    base = dict(spec_id="s", label="r", temperature_K=460.0, log10_k=np.zeros(2),
                log10_k_stderr=np.full(2, 0.1), log10_scale=-3.0, r_squared=0.9, n_points=40,
                correlation=np.eye(3), converged=True, covariance=np.eye(3) * 1e-4,
                log10_scale_stderr=0.05, scale_was_free=True, constant_names=("k1", "k2"),
                identifiable=[True, False], beyond_linearization=[False, True, False],
                solver="sdirk2-gated-20x40", channels=("CO2",),
                scale_policy={"policy": "fitted", "physical_log10_scale": -3.1},
                starts={"tried": 4, "refused": 0, "failed": 0, "admissible": 4})
    from tcat_fit.fit import FitResult
    return FitResult(**{**base, **extra})


def test_the_model_document_reads_the_solver_and_budget_that_ran():
    import json as _json
    from tcat_kinetics import mechanism as mech_mod

    spec = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / \
        "model-spec-co-ox-irreversible.json"
    mech = mech_mod.from_document(_json.loads(spec.read_text("utf-8")))
    document = product.build_model_document(
        mech=mech, results=[_result()], log10_scale=-3.0,
        dataset_documents=[{"dataset_id": "d", "access_status": "public", "license": "CC-BY-4.0",
                            "batch_id": "b1"}],
        fit_artifact_id="fit-x-2026-11-12-abcdef",
        parameters={"dt": 0.05, "multistart": 4, "max_nfev": 50}, seed=1,
        tool_version=cli.FIT.tool_version)
    hp = document["hyperparameters"]
    assert hp["solver"] == "sdirk2-gated-20x40"
    assert hp["newton_budget"] == {"projected": 20, "polish": 40}
    assert hp["channels"] == ["CO2"]
    assert hp["scale_policy"]["policy"] == "fitted"
    assert "backward-euler\"" not in _json.dumps(document)
    assert "chemisorption" not in document["limitations"]
    assert document["identifiability"]["criterion"].startswith("estimated (not held)")


def test_the_scale_flag_follows_the_constants_rule():
    assert product.identifiable_with_scale(_result())[-1] is True
    assert product.identifiable_with_scale(
        _result(beyond_linearization=[False, False, True]))[-1] is False
    assert product.identifiable_with_scale(_result(scale_was_free=False))[-1] is False


def _string_literals(path: Path) -> list[str]:
    out = []
    for token in tokenize.generate_tokens(io.StringIO(path.read_text("utf-8")).readline):
        if token.type == tokenize.STRING and not token.string.startswith(('"""', "'''", 'r"""')):
            out.append(token.string.strip("'\"f"))
    return out


def test_the_joint_fitter_reads_the_observed_species_instead_of_naming_one():
    literals = _string_literals(SRC / "joint.py")
    assert "CO2" not in literals and "O2" not in literals
    assert not any('index("O2")' in line for line in (SRC / "cli.py").read_text("utf-8").splitlines()
                   if not line.lstrip().startswith("#"))


# ------------------------------------------------------------------ one tau estimator

def test_every_tau_is_the_one_estimator(monkeypatch):
    calls = []
    real = threshold.median_tau

    def counting(residuals):
        calls.append(len(residuals))
        return real(residuals)

    monkeypatch.setattr(threshold, "median_tau", counting)
    model = SimpleNamespace(
        integrator=lambda: (None, lambda k, y, dt, th, sp: np.ones(len(y))),
        mech=SimpleNamespace(adsorbates=("A*",)), slices=lambda: (0, 0, 0, 0, 0),
        runs=[SimpleNamespace(temperature_K=450.0, y=np.ones((20, 1)), dt=0.1,
                              observed=np.linspace(0, 1, 20), observed_species="P",
                              scored_on_grid=True)],
        gas_terms=[None], log10_constants=lambda theta, T, g: np.zeros(1))
    tau, taus = joint.measure_tau(model, SimpleNamespace(theta=np.zeros(1)))
    assert calls == [1] and np.isfinite(tau)


def test_the_tau_estimator_is_exactly_rounded():
    """The same residual at two buffer alignments gives the same tau to the bit."""
    rng = np.random.default_rng(3)
    big = np.cumsum(rng.normal(size=4097))
    a = np.array(big[1:4097])
    b = big[1:4097]                                    # a view, offset by one element
    assert threshold.integrated_autocorrelation(a) == threshold.integrated_autocorrelation(b)


# ------------------------------------------------------------------ declaration ties

def _declaration():
    from tcat_tool.declare import tool
    return tool("tcat-fit")


def test_the_declaration_lists_every_parameter_some_path_reads_with_the_cli_defaults():
    import argparse

    declared = {p["name"]: p for p in _declaration()["parameters"]}
    read = set(cli._ALWAYS_READ).union(*cli._PATH_READS.values()) | {"rtol", "marginalize"}
    assert read <= set(declared), sorted(read - set(declared))
    parser = argparse.ArgumentParser()
    cli._fit_arguments(parser)
    defaults = vars(parser.parse_args([]))
    for name in ("dt", "multistart", "max_nfev", "censoring", "method", "model"):
        assert declared[name].get("default") == defaults[name], name
    assert declared["rtol"]["default"] == cli.RTOL_DEFAULT
    assert "seed" not in declared and "resume_from" not in declared
    assert _declaration()["resumable"] is False
    assert "DRAFT" not in json.dumps(_declaration())


def test_every_solver_name_in_the_registry_is_accepted_or_refused_by_the_code():
    from tcat_fit import simultaneous as sim
    from tcat_tool.declare import capability

    registry = {e["name"]: e for e in capability("solvers")["entries"]}
    accepted = set(it.MARCHING_SOLVERS) | set(af.AXIAL_SOLVERS) | {sim.SOLVER_NAME}
    accepted -= set(cli.RETIRED_SOLVERS)
    live = {n for n, e in registry.items() if e["status"] in ("available", "prototype")}
    assert live == accepted
    deprecated = {n for n, e in registry.items() if e["status"] == "deprecated"}
    assert deprecated == set(cli.RETIRED_SOLVERS)
    assert {registry[n]["status"] for n in (it.KVAERNO3_SOLVER, sim.SOLVER_NAME)} == {"prototype"}


def test_the_ensemble_says_which_parameters_were_sampled_at_zero_variance(tmp_path):
    """A held or refused parameter has a zero covariance row: its column in the draw is
    a constant, which the ensemble must not let a reader take for a known value."""
    from tcat_kinetics import mechanism as mech_mod

    spec = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / \
        "model-spec-co-ox-irreversible.json"
    mech = mech_mod.from_document(json.loads(spec.read_text("utf-8")))
    n = mech.n_constants
    cov = np.eye(n + 1) * 1e-4
    cov[0, 0] = 0.0                                  # the first constant: held
    cov[n, n] = 0.0                                  # the scale: held
    result = _result(log10_k=np.zeros(n), log10_k_stderr=np.r_[0.0, np.full(n - 1, 0.01)],
                     correlation=np.eye(n + 1), covariance=cov, constant_names=mech.constant_names,
                     identifiable=[False] + [True] * (n - 1),
                     beyond_linearization=[False] * (n + 1), scale_was_free=False,
                     log10_scale_stderr=0.0)
    ctx = SimpleNamespace(parameters={"method": "laplace"}, workdir=tmp_path, log=lambda s: None)
    cli._write_ensemble(ctx, mech, [result], -3.0)
    ensemble = json.loads((tmp_path / "ensemble.json").read_text("utf-8"))
    ident = ensemble["identifiability"]
    names = ensemble["parameter_names"]
    assert ident["not_sampled"] == [names[0], names[-1]]
    assert ident["sampled"] == [False] + [True] * (n - 1) + [False]
    assert "Held at the point estimate" in ensemble["notes"]


def _irreversible_mech():
    from tcat_kinetics import mechanism as mech_mod

    spec = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / \
        "model-spec-co-ox-irreversible.json"
    return mech_mod.from_document(json.loads(spec.read_text("utf-8")))


def test_no_draw_moves_along_a_direction_beyond_the_linearisation_or_leaves_the_box(tmp_path):
    """The guarded covariance keeps an undetermined direction's variance FINITE (its
    ordering is information), and the ensemble drew along it: a constant with a
    standard error of a thousand decades came out of the sampler thousands of decades
    from any value its box admits. Such a parameter is held at its point estimate in
    every draw and marked unsampled; every other draw stays inside the box."""
    mech = _irreversible_mech()
    n = mech.n_constants
    fitting_bounds = np.asarray(F_bounds(mech))
    centre = 0.5 * (fitting_bounds[:, 0] + fitting_bounds[:, 1])
    estimate = centre.copy()
    estimate[1] = fitting_bounds[1, 1] - 0.05           # near its upper edge
    cov = np.eye(n + 1) * 0.3 ** 2                       # 0.3 decades: crosses that edge
    cov[0, 0] = 1.0e6                                    # a thousand decades
    cov[0, 2] = cov[2, 0] = 0.9 * 1.0e3 * 0.3            # and correlated with another
    result = _result(log10_k=estimate, log10_k_stderr=np.sqrt(np.diag(cov))[:n],
                     log10_scale=-3.0, correlation=np.eye(n + 1), covariance=cov,
                     constant_names=mech.constant_names, identifiable=[False] + [True] * (n - 1),
                     beyond_linearization=[True] + [False] * n, scale_was_free=True,
                     log10_scale_stderr=0.3,
                     scale_policy={"policy": "fitted", "bounds": [-4.0, -2.0]})
    ctx = SimpleNamespace(parameters={"method": "laplace"}, workdir=tmp_path, log=lambda s: None)
    cli._write_ensemble(ctx, mech, [result], -3.0)
    ensemble = json.loads((tmp_path / "ensemble.json").read_text("utf-8"))
    samples = np.loadtxt(tmp_path / "samples.csv", delimiter=",", skiprows=1)
    upper = np.r_[fitting_bounds[:, 1], -2.0]
    lower = np.r_[fitting_bounds[:, 0], -4.0]
    assert (samples >= lower).all() and (samples <= upper).all()
    assert np.all(samples[:, 0] == estimate[0])
    assert ensemble["identifiability"]["sampled"][0] is False
    assert ensemble["identifiability"]["sampled"][1:] == [True] * n
    # the constant near its edge is still drawn, on both sides of its estimate
    assert samples[:, 1].min() < estimate[1] < samples[:, 1].max()
    assert ensemble["identifiability"]["draws_clipped_to_box"] == 0


def F_bounds(mech):
    from tcat_fit import fit as F

    return F.constant_bounds(mech)


def test_held_parameters_condition_the_others_rather_than_widen_them():
    """A parameter held at its estimate takes its covariance with it: the others are
    drawn from the conditional (Schur complement), which for a perfectly correlated
    pair is a point."""
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.999999], [0.999999, 1.0]])
    samples, clipped = cli.laplace_draws(rng, [0.0, 0.0], cov, [False, True], [-10, -10],
                                         [10, 10], n_samples=200)
    assert clipped == 0
    assert np.all(samples[:, 0] == 0.0)
    assert np.std(samples[:, 1]) < 0.01


def test_the_model_id_is_derived_from_the_running_tools_identity():
    """Not from a literal version: a literal hashed every model id under a version no
    tool had, so two tool versions minting from one fit id gave one model id."""
    fit_id = "fit-x-2026-11-12-abcdef"
    running = product.model_id_for(fit_id, cli.FIT.tool_version)
    assert running != product.model_id_for(fit_id, "0.1.0")
    assert running == product.model_id_for(fit_id, cli.FIT.tool_version)


def _ridge_cov():
    """A fast-adsorption ridge: k1 and k_1 each ~5000 decades, K1 = k1/k_1 to 0.004,
    and k2 correlated with K1 -- the covariance of the synthetic example's 450 K fit,
    reduced to three parameters."""
    ridge, k1_sd, k2_sd, rho = 5.0e3, 0.004, 0.0067, 0.99
    # coordinates (u = K1 direction, w = ridge direction, k2), then rotated back
    c = np.zeros((3, 3))
    c[0, 0] = k1_sd ** 2 / 2                     # u = (k1 - k_1)/sqrt2, so var K1 = 2 var u
    c[1, 1] = ridge ** 2
    c[2, 2] = k2_sd ** 2
    c[0, 2] = c[2, 0] = rho * np.sqrt(c[0, 0]) * k2_sd
    r = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    return r.T @ c @ r


def test_a_ridge_is_held_as_a_direction_and_its_combination_keeps_its_spread():
    """k1 and k_1 are each beyond the linearisation, but K1 = k1/k_1 is known to
    thousandths of a decade. Holding the two PARAMETERS held K1 with them: the
    ensemble showed no spread in the best-determined quantity and k2, correlated with
    it, came out 13x too narrow. Holding the ridge DIRECTION draws K1 at its own
    spread, keeps k1 + k_1 fixed, and gives k2 its full width."""
    cov = _ridge_cov()
    beyond = [True, True, False]
    ridges = cli.ridge_pairs(cov, beyond, ["log10_k1", "log10_k_1", "log10_k2"])
    assert len(ridges) == 1 and ridges[0]["combination"] == "log10(k1/k_1)"
    assert ridges[0]["half_width_95"] == pytest.approx(1.96 * 0.004, rel=1e-3)
    rng = np.random.default_rng(1)
    sampled = cli.sampled_mask(cov, beyond)
    samples, clipped = cli.laplace_draws(rng, [9.0, 7.0, 2.0], cov, sampled, [-20] * 3,
                                         [20] * 3, n_samples=4000, ridges=ridges)
    assert clipped == 0
    K1 = samples[:, 0] - samples[:, 1]
    assert np.std(K1) == pytest.approx(np.sqrt(np.array([1, -1, 0]) @ cov @ [1, -1, 0]), rel=0.05)
    assert np.allclose(samples[:, 0] + samples[:, 1], 16.0, atol=1e-9)   # the ridge is held
    assert np.std(samples[:, 2]) == pytest.approx(np.sqrt(cov[2, 2]), rel=0.05)
    # the old behaviour, for the record: holding the parameters collapses both
    old, _ = cli.laplace_draws(np.random.default_rng(1), [9.0, 7.0, 2.0], cov, sampled,
                               [-20] * 3, [20] * 3, n_samples=4000)
    assert np.std(old[:, 0] - old[:, 1]) == 0.0
    assert np.std(old[:, 2]) < 0.2 * np.sqrt(cov[2, 2])


def test_a_ridge_whose_combination_is_itself_wide_stays_held():
    """The combination is released only inside the linearisation's own width test; a
    pair that is one degree of freedom but determines nothing stays held."""
    cov = np.array([[1e8, 1e8 - 1e2], [1e8 - 1e2, 1e8]])     # combination sd ~14 decades
    assert cli.ridge_pairs(cov, [True, True], ["log10_k1", "log10_k_1"]) == []


def test_a_null_column_never_forms_a_ridge():
    """Two null columns carry roundoff-sized variances whose correlation can be ~1;
    the guard's zero is not a precision and the pair is not a ridge."""
    cov = np.array([[5e-20, 2.8e-24], [2.8e-24, 1.5e-28]])
    assert cli.ridge_pairs(cov, [True, True], ["log10_k_2", "log10_k_3"]) == []
    geometry = {"free": ["k1"], "null_columns": ["k_1"]}
    assert cli.ridge_pairs(_ridge_cov()[:2, :2], [True, True], ["log10_k1", "log10_k_1"],
                           geometry) == []
