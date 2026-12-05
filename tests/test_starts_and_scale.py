"""One start rule for every path (ruling 37), the scale policy (ruling 36) and the
identifiability rule (every path requires the rise test's agreement).

The per-temperature path used to draw its random starts uniformly over the WHOLE box
-- 20 to 30 decades on a wide specification -- where almost every point is a
trajectory that does not respond to the data. The scale's box was one rig's, fixed;
and a narrow interval the rise test refused still counted as identifiable.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import test_hardening_2026_09_29 as H                     # noqa: E402
from tcat_kinetics import data as _data                    # noqa: E402
from tcat_kinetics import mechanism as mech_mod            # noqa: E402

from tcat_fit import fit as F                              # noqa: E402
from tcat_fit import joint                                 # noqa: E402
from tcat_fit import starts as st                          # noqa: E402


def _mech():
    return mech_mod.from_document(json.loads(H.IRREV.read_text("utf-8")))


# ------------------------------------------------------------------ the start rule

def test_the_first_start_is_the_centre_and_every_draw_sits_within_the_half_width():
    lower, upper = np.full(4, -16.0), np.full(4, 14.0)
    starts = st.draw(lower, upper, 50, "seed-text")
    centre = 0.5 * (lower + upper)
    assert np.array_equal(starts[0], centre)
    spread = np.abs(np.asarray(starts) - centre)
    assert spread.max() <= st.START_HALF_WIDTH_DECADES + 1e-12
    assert spread.max() > 0.5 * st.START_HALF_WIDTH_DECADES     # the cloud is not degenerate


def test_deterministic_starts_come_first_and_centre_the_draws():
    lower, upper = np.zeros(2), np.full(2, 10.0)
    seed = np.array([9.5, 0.2])
    starts = st.draw(lower, upper, 6, "s", deterministic=[seed, np.array([3.0, 3.0])])
    assert np.array_equal(starts[0], seed) and np.array_equal(starts[1], [3.0, 3.0])
    drawn = np.asarray(starts[2:])
    assert (np.abs(drawn - seed) <= st.START_HALF_WIDTH_DECADES + 1e-12).all()
    assert (drawn >= lower).all() and (drawn <= upper).all()          # clipped to the box


def test_the_draws_are_reproducible_from_the_seed_text_alone():
    a = st.draw(np.zeros(3), np.ones(3) * 5, 5, "same")
    b = st.draw(np.zeros(3), np.ones(3) * 5, 5, "same")
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_per_temperature_fit_records_every_starts_fate_and_the_rule():
    mech = _mech()
    result = F.fit_run(mech, H._run(mech), n_multistart=3, max_nfev=5, x0=[np.append(H.TRUE, H.LOG10_SCALE)])
    assert result.starts["tried"] == 3
    assert result.starts["tried"] == (result.starts["admissible"] + result.starts["refused"]
                                      + result.starts["failed"])
    assert result.starts["rule"] == st.RULE
    assert result.starts["half_width"] == st.START_HALF_WIDTH_DECADES
    assert result.as_dict()["starts"] == result.starts


def test_a_fit_whose_every_start_fails_is_refused_naming_options_the_cli_has(monkeypatch):
    mech = _mech()
    monkeypatch.setattr(F._parallel, "map_units",
                        lambda fn, units, **kw: [("error", "ValueError: synthetic") for _ in units])
    with pytest.raises(st.NoAdmissibleStart) as caught:
        F.fit_run(mech, H._run(mech), n_multistart=2, max_nfev=5)
    message = str(caught.value)
    assert "--multistart" in message and "synthetic" in message
    assert "Newton budget rather than the tolerance" not in message


def test_the_joint_starts_follow_the_same_rule_with_widths_per_unit_family():
    widths = st.joint_half_widths(["log10A_k1", "Ea_k1", "dH_CO*", "dS_CO*", "dSact_k2",
                                   "dHact_k2", "log10_scale"])
    assert list(widths) == [st.START_HALF_WIDTH_DECADES, st.START_HALF_WIDTH_KJ_PER_MOL,
                            st.START_HALF_WIDTH_KJ_PER_MOL, st.START_HALF_WIDTH_J_PER_MOL_K,
                            st.START_HALF_WIDTH_J_PER_MOL_K, st.START_HALF_WIDTH_KJ_PER_MOL,
                            st.START_HALF_WIDTH_DECADES]
    with pytest.raises(ValueError, match="no start half-width"):
        st.joint_half_widths(["mystery"])


def test_a_reduced_tst_childs_coordinates_have_widths():
    """tcat-reduce's landscape names for a reduced TST child (network._landscape_description)."""
    widths = st.joint_half_widths(["H_TS5", "S_TS5", "logA_TS1", "dH_O2*-CO*", "dS_O*-CO*"])
    assert list(widths) == [st.START_HALF_WIDTH_KJ_PER_MOL, st.START_HALF_WIDTH_J_PER_MOL_K,
                            st.START_HALF_WIDTH_DECADES, st.START_HALF_WIDTH_KJ_PER_MOL,
                            st.START_HALF_WIDTH_J_PER_MOL_K]


# ------------------------------------------------------------------ the scale

def _document(**base):
    return {"dataset_id": "d", "protocol": {"base_conditions": base}}


def test_the_physical_scale_is_read_from_the_record_in_the_kinetics_library():
    doc = _document(catalyst_mass_g=0.05, total_flow_sccm=50.0, injector_sccm=5.0,
                    bed={"site_density_umol_per_g": 100.0})
    value, missing = _data.record_log10_scale(doc)
    assert missing == []
    assert value == pytest.approx(_data.physical_log10_scale(0.05, 100.0, 55.0))
    assert not hasattr(F, "physical_log10_scale")         # one definition, in the data layer


def test_a_record_without_a_site_density_names_the_field_it_lacks():
    value, missing = _data.record_log10_scale(_document(catalyst_mass_g=0.05, total_flow_sccm=50.0))
    assert value is None
    assert missing == ["protocol.base_conditions.bed.site_density_umol_per_g"]


def test_the_scale_box_keeps_its_width_and_centres_on_the_physical_value():
    lo, hi = _data.LOG10_SCALE_BOUNDS
    assert _data.scale_box(None) == (lo, hi)
    box = _data.scale_box(-0.87)
    assert box[1] - box[0] == pytest.approx(hi - lo)
    assert 0.5 * (box[0] + box[1]) == pytest.approx(-0.87)


def test_a_fitted_scale_is_searched_in_the_box_centred_on_the_record():
    mech = _mech()
    run = H._run(mech)
    run.physical_log10_scale = -3.0
    result = F.fit_run(mech, run, n_multistart=2, max_nfev=5)
    assert result.scale_policy["centred_on"] == "physical"
    assert np.mean(result.scale_policy["bounds"]) == pytest.approx(-3.0)
    assert result.scale_policy["bounds"][0] <= result.log10_scale <= result.scale_policy["bounds"][1]


def test_scale_physical_holds_each_run_at_its_records_value():
    mech = _mech()
    runs = [H._run(mech, 460.0, seed=1, label="a"), H._run(mech, 470.0, seed=2, label="b")]
    runs[0].physical_log10_scale, runs[1].physical_log10_scale = -3.7, -3.9
    results, _shared = F.fit_campaign(mech, runs, n_multistart=2, max_nfev=5, scale="physical",
                                      seeds=[np.append(H.TRUE, -3.7), np.append(H.TRUE, -3.9)])
    assert [r.log10_scale for r in results] == [-3.7, -3.9]
    assert not any(r.scale_was_free for r in results)
    assert all(r.scale_policy["policy"] == "physical" for r in results)


def test_scale_physical_is_refused_naming_the_missing_record_field():
    mech = _mech()
    run = H._run(mech)
    run.scale_missing = ("protocol.base_conditions.catalyst_mass_g",)
    with pytest.raises(ValueError, match="catalyst_mass_g"):
        F.fit_campaign(mech, [run], scale="physical")


def test_a_bad_scale_value_is_refused_naming_the_field():
    with pytest.raises(ValueError, match="scale must be"):
        F.resolve_scale("bogus")
    assert F.resolve_scale("-3.5") == ("value", -3.5)
    assert F.resolve_scale(None) == ("fitted", None)


def test_the_joint_scale_start_is_the_box_centre_not_a_hard_coded_value():
    model = H._joint_model()
    *_, iscale = model.slices()
    centre = 0.5 * (model.lower[iscale] + model.upper[iscale])
    assert joint.default_start(model)[iscale] == pytest.approx(centre)
    assert joint.scale_centre(model) == pytest.approx(centre)


def test_the_joint_scale_box_centres_on_the_records_physical_value():
    from tcat_kinetics.thermo_model import build_from_spec

    mech = mech_mod.from_document(json.loads(H.THERMO.read_text("utf-8")))
    runs = [H._run(_mech(), T, seed=s, label=f"T{T:.0f}", gas=H._smooth_gas())
            for T, s in ((459.15, 1), (473.15, 2))]
    for run in runs:
        run.physical_log10_scale = -1.0
    model = build_from_spec(mech, runs)
    *_, iscale = model.slices()
    assert 0.5 * (model.lower[iscale] + model.upper[iscale]) == pytest.approx(-1.0)


# ------------------------------------------------------------------ identifiability

def test_a_narrow_interval_the_rise_test_refused_is_not_identifiable():
    flags = F.identifiable_flags([0.1, 0.1, 0.9, 0.1], [False, True, False, False], held={3})
    assert flags == [True, False, False, False]


def test_every_flagged_constant_of_a_fit_passed_the_rise_test():
    mech = _mech()
    result = F.fit_run(mech, H._run(mech), n_multistart=1, max_nfev=20,
                       x0=[np.append(H.TRUE, H.LOG10_SCALE)])
    for ok, beyond in zip(result.identifiable, result.beyond_linearization):
        assert not (ok and beyond)
