"""Gas thermochemistry and thermodynamic closure.

The load-bearing test is the inversion: adsorbate free energies are CHOSEN,
rate constants are constructed from them by the textbook relations, and the
closure must hand both back -- the derived reverse constant and the adsorbate
ladder. A sign error anywhere in the affine map fails it by decades, so there
is no way to pass it by accident.

The tabulated numbers are guarded by self-checks against quantities that were
NOT typed into this repository: the CODATA S(298.15) values and the textbook
dG(298.15) of CO oxidation. A transcription error in a Shomate coefficient
shows up there before it shows up in a fitted rate constant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tcat_fit import fit as fitting
from tcat_kinetics import mechanism, thermo

EXAMPLES = Path(__file__).resolve().parent.parent.parent / "tcat-data-standard" / "examples"
CLOSURE = EXAMPLES / "model-spec-co-ox-reversible.json"

requires_examples = pytest.mark.skipif(
    not CLOSURE.exists(),
    reason="tcat-data-standard examples not checked out alongside this spoke",
)


def load_closure():
    return mechanism.from_document(
        json.loads(CLOSURE.read_text(encoding="utf-8")))


# ---- the tabulated numbers are self-checked, not trusted -----------------


@pytest.mark.parametrize("species", sorted(thermo.SPECIES))
def test_the_shomate_fit_reproduces_the_codata_entropy_it_sits_beside(species):
    """S(298.15) from the Shomate coefficients must agree with the CODATA value
    recorded next to them. The two entered this file through different
    keystrokes, so agreement catches a transcription error in either."""
    fitted = thermo.entropy(species, 298.15)
    assert fitted == pytest.approx(thermo.SPECIES[species]["s298"], abs=0.05)


@pytest.mark.parametrize("species", sorted(thermo.SPECIES))
def test_the_enthalpy_increment_vanishes_at_the_reference_temperature(species):
    assert thermo.enthalpy_increment(species, 298.15) == pytest.approx(0.0, abs=30.0)


def test_co_oxidation_reaction_gibbs_matches_the_textbook_value():
    """dG(298.15) for CO + 1/2 O2 -> CO2 is -257.2 kJ/mol in every compilation.
    Getting this right requires the enthalpy anchors, the entropies, AND their
    combination rule to all be right at once."""
    value, sigma = thermo.reaction_gibbs({"CO": -1, "O2": -0.5, "CO2": 1}, 298.15)
    assert value / 1000.0 == pytest.approx(-257.2, abs=0.1)
    assert 0.0 < sigma / 1000.0 < 1.0


def test_extrapolating_past_a_shomate_range_is_refused_by_name():
    """The polynomial keeps returning plausible numbers outside its fitted
    range; the refusal is the only thing that makes the boundary visible.
    O2's set ends at 700 K, well below CO's, so it is the one that bites."""
    with pytest.raises(ValueError, match="O2.*no Shomate range"):
        thermo.entropy("O2", 800.0)


def test_an_unknown_species_is_refused_with_the_inventory():
    with pytest.raises(ValueError, match="C3H8"):
        thermo.gas_gibbs("C3H8", 500.0)


# ---- the closure --------------------------------------------------------


@requires_examples
def test_the_closed_cycle_reproduces_the_overall_equilibrium_constant():
    """The whole point of closure, asserted directly: around the cycle
    S1 + S2/2 + S3/2 + S4 + S5 the adsorbate free energies cancel, so the
    product of the step equilibrium constants must equal the gas-phase
    K(T) for CO + 1/2 O2 -> CO2 -- computed here independently, not read
    back out of the module's own map."""
    mech = load_closure()
    T, P = 493.15, thermo.AMBIENT_PRESSURE_PA
    log10_k = np.array([3.0, 1.5, 2.0, 0.5, 1.7, -1.0, 4.0, 3.2, 0.8])
    cmap = thermo.closure_map(mech, T)
    k_full = np.asarray(cmap.extend_log10(log10_k))
    assert len(k_full) == mech.n_slots == 10

    def log10_K(step):
        return (np.log10(k_full[step["forward_index"]])
                - np.log10(k_full[step["reverse_index"]]))

    sigma = (1.0, 0.5, 0.5, 1.0, 1.0)
    cycle = sum(s * log10_K(step) for s, step in zip(sigma, mech.steps))

    dg, _ = thermo.reaction_gibbs({"CO": -1, "O2": -0.5, "CO2": 1}, T)
    delta_nu = -0.5
    log10_K_overall_x = (-dg / (mech.gas_constant * T * thermo.LN10)
                         - delta_nu * np.log10(P / thermo.STANDARD_PRESSURE_PA))
    assert cycle == pytest.approx(log10_K_overall_x, abs=1e-9)


@requires_examples
def test_chosen_adsorbate_free_energies_are_recovered_exactly():
    """The inversion. Adsorbate free energies are chosen, every fitted constant
    is CONSTRUCTED from them by K = exp(-dG/RT) with the pressure-basis
    correction, and the closure must return both the chosen ladder and the
    reverse constant those free energies imply. A sign error anywhere in the
    affine map misses by decades."""
    mech = load_closure()
    T, P = 473.15, thermo.AMBIENT_PRESSURE_PA
    R = mech.gas_constant
    chosen = {"CO*": -120e3, "O2*": -55e3, "O*": -95e3, "CO2*": -370e3}
    g_ads = np.array([chosen[a] for a in mech.adsorbates])
    log10_pr = np.log10(P / thermo.STANDARD_PRESSURE_PA)

    def log10_K_x(step):
        row = thermo._adsorbate_row(step, len(mech.adsorbates))
        gas_stoich, delta_nu = thermo._step_gas_terms(step)
        dg = row @ g_ads + sum(nu * thermo.gas_gibbs(s, T)
                               for s, nu in gas_stoich.items())
        return -dg / (R * T * thermo.LN10) - delta_nu * log10_pr

    x = np.zeros(mech.n_constants)
    for step in mech.steps:
        x[step["forward_index"]] = 3.0
        if step["reverse_index"] is not None and step["reverse_index"] < mech.n_constants:
            x[step["reverse_index"]] = 3.0 - log10_K_x(step)

    cmap = thermo.closure_map(mech, T)
    recovered = cmap.adsorbate_offsets + R * T * thermo.LN10 * (
        cmap.adsorbate_transform @ x)
    np.testing.assert_allclose(recovered, g_ads, rtol=0, atol=1e-6)

    k_full = np.asarray(cmap.extend_log10(x))
    closed_step = mech.steps[3]
    assert np.log10(k_full[closed_step["reverse_index"]]) == pytest.approx(
        3.0 - log10_K_x(closed_step), abs=1e-9)


@requires_examples
def test_a_closure_the_reversible_steps_cannot_determine_is_refused_by_name():
    """Make S1 irreversible and CO* is determined by nothing -- the
    pseudo-inverse would silently return a minimum-norm free energy for it.
    The refusal must name the adsorbate, because 'singular matrix' sends
    someone to the wrong file."""
    doc = json.loads(CLOSURE.read_text(encoding="utf-8"))
    doc["mechanism"]["steps"][0]["reversible"] = False
    doc["free_parameters"] = [p for p in doc["free_parameters"]
                              if p["name"] != "k_1"]
    mech = mechanism.from_document(doc)
    with pytest.raises(ValueError, match="CO\\*"):
        thermo.closure_map(mech, 473.15)


@requires_examples
def test_a_source_mismatch_is_refused_not_recomputed():
    """The constraint's source string and this module's data are hashed into
    the same artifact id; letting them disagree would put two computations on
    one id, which is the cache-poisoning failure the whole store guards
    against."""
    doc = json.loads(CLOSURE.read_text(encoding="utf-8"))
    doc["mechanism"]["steps"][3]["constraint"]["source"] = "somebody's spreadsheet"
    mech = mechanism.from_document(doc)
    with pytest.raises(ValueError, match="source"):
        thermo.closure_map(mech, 473.15)


@requires_examples
def test_a_mechanism_without_closure_returns_none_not_an_empty_map():
    doc = json.loads(CLOSURE.read_text(encoding="utf-8"))
    del doc["mechanism"]["steps"][3]["constraint"]
    doc["free_parameters"].append(
        {"name": "k_4", "units": "log10(1/s)", "bounds": [-6.0, 6.0]})
    assert thermo.closure_map(mechanism.from_document(doc), 473.15) is None


# ---- the derived constant reaches the fit report -------------------------


@requires_examples
def test_a_fit_of_the_closure_mechanism_reports_the_derived_constant():
    """End to end on a short synthetic transient: the closed constant must
    arrive in the result with an interval carrying BOTH contributions -- the
    fit's and the tables' -- because only one of them shrinks with more data."""
    mech = load_closure()
    rng = np.random.default_rng(7)
    n, dt = 400, 0.05
    co = 0.02 * (1 + np.sign(np.sin(np.linspace(0, 20, n))))
    y = np.stack([co, np.full(n, 0.19), np.zeros(n)], axis=1)

    from tcat_kinetics import integrate as _int

    truth = np.array([3.0, 1.5, 2.0, 0.5, 1.7, -1.0, 4.0, 3.2, 0.8])
    cmap = thermo.closure_map(mech, 493.15)
    _integrate, production = _int.compile_integrator(mech)
    clean = _int.clean_surface(mech)
    observed = 10.0 ** -3.8 * np.asarray(production(
        np.asarray(cmap.extend_log10(truth)), y, dt, clean, "CO2"))
    observed = observed + rng.normal(0.0, 1e-9, n)

    run = fitting.Run("synthetic", 493.15, dt, y, observed)
    result = fitting.fit_run(mech, run, n_multistart=2, max_nfev=150,
                             x0=np.concatenate([truth, [-3.8]]))

    assert result.constant_names == mech.constant_names          # 9 fitted
    assert len(result.derived_constants) == 1
    derived = result.derived_constants[0]
    assert derived["name"] == "k_4~closure"
    assert np.isfinite(derived["log10_value"])
    assert derived["stderr_tables_decades"] > 0
    assert derived["stderr_total_decades"] >= derived["stderr_tables_decades"]
    # The truth was generated by this same closure, so the fit must land on it.
    assert derived["log10_value"] == pytest.approx(
        float(cmap.offsets[0] + cmap.weights[0] @ truth), abs=0.2)


@requires_examples
def test_adsorbate_enthalpy_and_entropy_come_back_from_a_synthetic_campaign():
    """dH and dS per adsorbate are FITTED quantities: construct a campaign
    whose constants follow G_ads(T) = dH - T*dS exactly, and the van 't Hoff
    regression must return the dH and dS that built it."""
    mech = load_closure()
    R = mech.gas_constant
    dh = {"CO*": -140e3, "O2*": -45e3, "O*": -110e3, "CO2*": -400e3}
    ds = {"CO*": -160.0, "O2*": -120.0, "O*": -90.0, "CO2*": -180.0}
    log10_pr = np.log10(thermo.AMBIENT_PRESSURE_PA / thermo.STANDARD_PRESSURE_PA)

    results = []
    for T in (459.15, 473.15, 486.15, 499.15, 513.15):
        g_ads = np.array([dh[a] - T * ds[a] for a in mech.adsorbates])

        x = np.zeros(mech.n_constants)
        for step in mech.steps:
            x[step["forward_index"]] = 3.0
            if (step["reverse_index"] is not None
                    and step["reverse_index"] < mech.n_constants):
                row = thermo._adsorbate_row(step, len(mech.adsorbates))
                gas_stoich, delta_nu = thermo._step_gas_terms(step)
                dg = row @ g_ads + sum(nu * thermo.gas_gibbs(s, T)
                                       for s, nu in gas_stoich.items())
                x[step["reverse_index"]] = 3.0 - (
                    -dg / (R * T * thermo.LN10) - delta_nu * log10_pr)

        n = mech.n_constants
        cov = np.zeros((n + 1, n + 1))
        cov[:n, :n] = np.eye(n) * 1e-4
        results.append(fitting.FitResult(
            mech.spec_id, f"T{T:.0f}", T, x, np.full(n, 0.01), -3.8, 0.99,
            1000, np.eye(n), True, covariance=cov,
            constant_names=mech.constant_names))

    fitted = thermo.adsorbate_thermochemistry(mech, results)
    assert {row["adsorbate"] for row in fitted} == set(mech.adsorbates)
    for row in fitted:
        assert row["dH_kJ_per_mol"] == pytest.approx(
            dh[row["adsorbate"]] / 1000.0, abs=0.5)
        assert row["dS_J_per_mol_K"] == pytest.approx(
            ds[row["adsorbate"]], abs=1.0)
