"""A constant determined only through a held scale is not identifiable when the
scale it rests on was another fit's undetermined estimate.

On a three-step Langmuir-Hinshelwood mechanism whose surface relaxes faster than
the sampling, the observable carries the O2 adsorption constant only as a product
with the site-count scale. The anchor run of a campaign fits the scale and cannot
split that product; a run that then HOLDS the anchor's scale determines the
constant to a hundredth of a decade -- at whatever value the anchor's scale landed
on. Until 2026-11-12 that run called it identifiable. Now the held scale carries
its variance and such a constant is recorded `conditional_on` the scale instead;
under `scale=physical` (an assumption stated in the record, not an estimate) it
stays identifiable.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tcat_kinetics import data as _data                  # noqa: E402
from tcat_kinetics import integrate as it                # noqa: E402
from tcat_kinetics import mechanism as mech_mod          # noqa: E402

from tcat_fit import fit as F                            # noqa: E402

SPEC = {
    "schema_version": "0.9.0", "spec_id": "lh3-held-scale-test", "family": "microkinetic",
    "name": "three-step LH, reversible", "parameter_transform": "log10",
    "mechanism": {
        "sites": [{"name": "*", "density": 1.0}],
        "gas": [{"name": "CO"}, {"name": "O2"}, {"name": "CO2"}],
        "adsorbates": [{"name": "CO*", "site": "*", "composition": {"C": 1, "O": 1}},
                       {"name": "O*", "site": "*", "composition": {"O": 1}}],
        "steps": [{"equation": "CO + * -> CO*", "name": "R1", "reversible": True},
                  {"equation": "O2 + 2 * -> 2 O*", "name": "R2", "reversible": True},
                  {"equation": "CO* + O* -> CO2 + 2 *", "name": "R3", "reversible": True}],
        "activity_basis": "mole_fraction", "gas_constant_J_per_mol_K": 8.314},
    "free_parameters": [
        {"name": "k1", "bounds": [4.0, 13.5]}, {"name": "k_1", "bounds": [2.0, 13.0]},
        {"name": "k2", "bounds": [-2.0, 6.0]}, {"name": "k_2", "bounds": [-16.0, -2.0]},
        {"name": "k3", "bounds": [0.0, 9.0]}, {"name": "k_3", "bounds": [-16.0, -2.0]}],
}
#: Invented constants of the same character as the example campaign's: adsorption
#: near its Eyring limit, a fast surface, two effectively irreversible steps.
TRUE = {450.0: np.array([12.97, 10.47, 1.99, -12.4, 4.57, -13.1]),
        460.0: np.array([12.98, 10.54, 2.23, -11.9, 4.76, -12.5])}
LOG10_SCALE = -3.57
DT = 0.05
N = 400


def _mech():
    return mech_mod.from_document(SPEC)


def _run(mech, temperature_K, seed, label):
    t = np.arange(N) * DT
    bits = (np.sin(2 * np.pi * t / 4.0) + 0.3 * np.sin(2 * np.pi * t / 1.7)) > 0
    co = 0.010 + 0.020 * bits.astype(float)
    # first-order mixing, as every measured feed has
    smooth = np.empty_like(co)
    smooth[0] = co[0]
    for i in range(1, N):
        smooth[i] = smooth[i - 1] + (co[i] - smooth[i - 1]) * (1 - np.exp(-DT / 1.0))
    y = np.column_stack([smooth, np.full(N, 0.10), np.zeros(N)])
    _integ, production = it.compile_integrator(mech)
    prod = np.asarray(production(jnp.asarray(10.0 ** TRUE[temperature_K]), jnp.asarray(y), DT,
                                 jnp.zeros(len(mech.adsorbates)), "CO2"))
    clean = 10.0 ** LOG10_SCALE * prod
    rng = np.random.default_rng(seed)
    observed = clean + rng.normal(0.0, 0.01 * clean.max(), N)
    run = _data.Run(label=label, temperature_K=temperature_K, dt=DT, y=y, observed=observed)
    run.physical_log10_scale = LOG10_SCALE
    return run


@pytest.fixture(scope="module")
def campaign():
    mech = _mech()
    runs = [_run(mech, 450.0, 1, "cool"), _run(mech, 460.0, 2, "hot")]
    seeds = [np.append(TRUE[450.0], LOG10_SCALE), np.append(TRUE[460.0], LOG10_SCALE)]
    fitted, _shared = F.fit_campaign(mech, runs, n_multistart=2, max_nfev=200, seeds=seeds)
    physical, _ = F.fit_campaign(mech, runs, n_multistart=2, max_nfev=200, seeds=seeds,
                                 scale="physical")
    return mech, runs, fitted, physical


def _k2(result):
    return dict(zip(result.constant_names, result.identifiable))["k2"]


def test_the_anchor_does_not_identify_a_scale_it_only_sees_as_a_product(campaign):
    _mech_, _runs, fitted, _physical = campaign
    anchor = next(r for r in fitted if r.scale_was_free)
    assert not F.scale_identifiable(anchor)
    assert not _k2(anchor)


def test_a_constant_resting_on_the_anchors_undetermined_scale_is_not_identifiable(campaign):
    """The gate: conditionally the constant passes the rule (narrow, inside the
    quadratic); with the held scale's variance propagated it does not, and the
    reason is recorded by name."""
    _mech_, _runs, fitted, _physical = campaign
    held = next(r for r in fitted if not r.scale_was_free)
    assert not _k2(held)
    assert held.held_scale["identifiable_conditional"][2] is True
    assert held.conditional_on == {"k2": ["log10_scale"]}
    assert held.held_scale["anchor_scale_identifiable"] is False
    assert held.held_scale["log10_k_stderr_marginal"][2] > 1.0
    # k2 moves one-for-one against the held scale: the data fixes k2 * scale, and the
    # constant's error is the held value's error times this sensitivity
    assert held.held_scale["scale_sensitivity"][2] == pytest.approx(-1.0, abs=0.02)
    anchor = next(r for r in fitted if r.scale_was_free)
    k2_error = held.log10_k[2] - TRUE[held.temperature_K][2]
    scale_error = anchor.log10_scale - LOG10_SCALE
    assert k2_error == pytest.approx(-scale_error, abs=0.05)
    # the conditional interval is still reported, and still narrow: it is the
    # curvature at the held value, and it is labelled as such
    assert held.log10_k_stderr[2] < 0.05
    assert held.as_dict()["conditional_on"] == {"k2": ["log10_scale"]}


def test_a_scale_held_at_its_physical_value_leaves_the_constant_identifiable(campaign):
    _mech_, _runs, _fitted, physical = campaign
    for result in physical:
        assert _k2(result)
        assert result.conditional_on == {}
        assert result.held_scale == {}


def test_an_identified_anchor_scale_propagates_its_own_variance():
    """With an anchor that DID identify its scale, the prior is the anchor's
    interval (not the box), so a tightly held scale changes nothing."""
    anchor = F.FitResult(
        spec_id="s", label="a", temperature_K=460.0, log10_k=np.zeros(2),
        log10_k_stderr=np.full(2, 0.01), log10_scale=-3.0, r_squared=0.99, n_points=10,
        correlation=np.eye(3), converged=True, log10_scale_stderr=0.02, scale_was_free=True,
        beyond_linearization=[False, False, False],
        scale_policy={"policy": "fitted", "bounds": [-5.0, -1.0]})
    prior = F.held_scale_prior(anchor)
    assert prior["anchor_scale_identifiable"] is True
    assert prior["variance"] == pytest.approx(0.02 ** 2)
    anchor.log10_scale_stderr = 0.5
    prior = F.held_scale_prior(anchor)
    assert prior["anchor_scale_identifiable"] is False
    assert prior["variance"] == pytest.approx(4.0 ** 2 / 12.0)


def test_the_marginal_is_the_scale_variance_along_an_exact_product():
    """A column equal to the scale's: conditionally determined to the noise, and
    marginally exactly as uncertain as the scale."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    jac = np.column_stack([a, b])
    stderr, sensitivity = F.marginal_over_held_scale(jac, b, s2=1e-6, variance=0.25)
    assert stderr[1] == pytest.approx(0.5, rel=1e-3)
    assert stderr[0] < 1e-2
    assert sensitivity == pytest.approx([0.0, -1.0], abs=1e-9)
