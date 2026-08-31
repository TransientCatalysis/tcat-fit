"""Estimability ranking and subset selection, on problems with known answers.

Every test here is a linear least-squares problem, deliberately: the whole
point of the module is to decide which parameters are worth estimating, and on
a linear-Gaussian problem the bias-variance trade it approximates can be
reasoned about exactly. Nothing in this file integrates anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcat_coox import estimability as est


def _orthonormal(n, k, seed=0):
    q, _r = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, k)))
    return q


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #

def test_the_dominant_column_is_ranked_first_and_a_collinear_twin_falls_to_the_bottom():
    """Two mechanisms cost rank -- small sensitivity and duplicated
    sensitivity -- and the orthogonalisation has to catch the second one. The
    twin has nearly the largest column norm in the matrix; ranked on magnitude
    alone it would come second."""
    basis = _orthonormal(80, 3, seed=1)
    dominant = 10.0 * basis[:, 0]
    twin = 0.99 * dominant + 0.05 * basis[:, 1]
    other = 5.0 * basis[:, 2]
    jacobian = np.column_stack([dominant, twin, other])

    ranked = est.rank_parameters(jacobian, ("dominant", "twin", "other"))

    assert ranked.ranked_names[0] == "dominant"
    assert ranked.ranked_names[-1] == "twin"
    assert ranked.unrankable == []
    # Yao's magnitudes: the twin's is what survives projection, not its norm.
    assert ranked.residual_norms[0] > ranked.residual_norms[1]
    assert ranked.residual_norms[-1] < 1.0
    assert ranked.cumulative_fraction[-1] == pytest.approx(1.0, abs=1e-9)
    assert all(b >= a for a, b in zip(ranked.cumulative_fraction,
                                      ranked.cumulative_fraction[1:]))


def test_a_negligible_column_is_reported_unrankable_rather_than_ranked():
    """Below the floor the ordering is describing round-off. A parameter there
    cannot be estimated from this Jacobian at all, which is a different
    statement from "it ranked last"."""
    basis = _orthonormal(60, 3, seed=2)
    jacobian = np.column_stack([basis[:, 0], basis[:, 1], 1e-15 * basis[:, 2]])

    ranked = est.rank_parameters(jacobian, ("a", "b", "invisible"))

    assert ranked.unrankable == ["invisible"]
    assert "invisible" not in ranked.ranked_names
    assert len(ranked.order) == 2


def test_the_scaled_jacobian_is_the_ranking_input_unchanged_when_scales_are_none():
    """scales=None means Z == J deliberately: the fit's channel weights are
    already Yao's 1/sigma_y, and one decade is the uniform natural scale of a
    log10 constant. A prior width that is NOT uniform must be able to change
    the order, or the option is decorative."""
    basis = _orthonormal(50, 2, seed=3)
    jacobian = np.column_stack([1.0 * basis[:, 0], 0.9 * basis[:, 1]])

    plain = est.rank_parameters(jacobian, ("wide", "narrow"))
    assert plain.ranked_names == ["wide", "narrow"]
    assert plain.scales is None
    assert plain.residual_norms[0] == pytest.approx(1.0)

    scaled = est.rank_parameters(jacobian, ("wide", "narrow"),
                                 scales=[1.0, 10.0])
    assert scaled.ranked_names == ["narrow", "wide"]
    assert scaled.residual_norms[0] == pytest.approx(9.0)


def test_all_columns_tiny_is_a_named_error_not_a_ranking():
    """Subnormal sensitivities square to zero, so every norm underflows and
    there is nothing to order. Returning an arbitrary permutation here would
    be the worst outcome: the sweep downstream would then fix parameters on
    the strength of a coin flip."""
    with pytest.raises(ValueError, match="no measurable column"):
        est.rank_parameters(np.full((10, 3), 1e-320), ("a", "b", "c"))


def test_the_magnitude_break_finds_a_clean_gap_and_admits_a_dirty_one():
    """The prior-free reading. On a ranking with a decisive fall-off it must
    name the position; on a smooth one it must report a gap ratio near 1 rather
    than a confident answer, because there is nothing there to find."""
    basis = _orthonormal(120, 4, seed=4)
    clean = np.column_stack([10.0 * basis[:, 0], 8.0 * basis[:, 1],
                             0.02 * basis[:, 2], 0.01 * basis[:, 3]])
    ranked = est.rank_parameters(clean, ("a", "b", "c", "d"))
    broken = est.magnitude_break(ranked)
    assert broken["k_gap"] == 2
    assert broken["gap_ratio"] > 100
    assert broken["k_cutoff"] == 2

    smooth = np.column_stack([(1.0 - 0.1 * i) * basis[:, i] for i in range(4)])
    gentle = est.magnitude_break(est.rank_parameters(smooth,
                                                     ("a", "b", "c", "d")))
    assert gentle["gap_ratio"] < 1.5
    assert gentle["k_cutoff"] == 4


def test_a_non_finite_jacobian_is_refused_by_name():
    jacobian = np.ones((10, 2))
    jacobian[3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        est.rank_parameters(jacobian, ("a", "b"))


# --------------------------------------------------------------------------- #
# Subset selection
# --------------------------------------------------------------------------- #

def _linear_subset_problem(*, weak=0.01, x_true=(2.0, -1.0, 0.5, 0.0, 0.0),
                           seed=5, n=200):
    """A design whose last two columns barely move the output, carrying true
    coefficients of zero -- so fixing them at their nominal zero costs no bias
    and saves the variance of estimating them. The MSE criterion should find
    exactly that."""
    rng = np.random.default_rng(seed)
    design = rng.normal(size=(n, 5))
    design[:, 3:] *= weak
    observed = design @ np.asarray(x_true) + 0.1 * rng.normal(size=n)
    names = ("a", "b", "c", "d", "e")

    def fit_k(estimated):
        columns = [names.index(nm) for nm in estimated]
        sub = design[:, columns]
        coef, *_ = np.linalg.lstsq(sub, observed, rcond=None)
        residual = sub @ coef - observed
        return float(residual @ residual), n

    return design, names, fit_k


def test_the_mse_criterion_recovers_the_true_subset_on_a_linear_gaussian_problem():
    design, names, fit_k = _linear_subset_problem()
    ranked = est.rank_parameters(design, names)
    assert ranked.ranked_names[3:] == ["d", "e"] or \
        set(ranked.ranked_names[3:]) == {"d", "e"}

    chosen = est.select_subset(fit_k, ranked,
                               nominal_values={n: 0.0 for n in names})

    assert chosen.k_star == 3
    assert set(chosen.estimated) == {"a", "b", "c"}
    assert set(chosen.fixed) == {"d", "e"}
    assert chosen.rows[chosen.k_star - 1]["r_cc"] < 0.0
    assert "CONDITIONAL" in chosen.conditional_statement
    assert chosen.rss_source.startswith("sweep-k=5")


def test_everything_is_estimated_when_no_simplification_lowers_the_expected_mse():
    """Every column carries real signal, so dropping any of them buys bias far
    larger than the variance it saves. r_CC is then non-negative everywhere and
    the k = p row, which is zero by construction, wins."""
    design, names, fit_k = _linear_subset_problem(
        weak=1.0, x_true=(2.0, -1.5, 1.2, -0.9, 0.7))
    ranked = est.rank_parameters(design, names)

    chosen = est.select_subset(fit_k, ranked,
                               nominal_values={n: 0.0 for n in names})

    assert chosen.k_star == 5
    assert chosen.fixed == {}
    assert chosen.rows[-1]["r_cc"] == pytest.approx(0.0)
    assert "All 5 parameters are estimated" in chosen.conditional_statement


def test_a_held_parameters_zero_column_never_reaches_the_estimated_set():
    """End to end: a parameter the Jacobian cannot see is fixed by the ranking
    before the criterion is consulted, so fit_k is never asked to estimate it.
    That is what makes the sweep affordable on a problem where estimating it
    would not converge at all."""
    design, names, fit_k = _linear_subset_problem(weak=1.0)
    design = design.copy()
    design[:, 4] = 0.0                        # "e" moves nothing

    def guarded_fit(estimated):
        assert "e" not in estimated, "the sweep tried to estimate a dead column"
        return fit_k(estimated)

    ranked = est.rank_parameters(design, names)
    assert ranked.unrankable == ["e"]

    chosen = est.select_subset(guarded_fit, ranked,
                               nominal_values={n: 0.0 for n in names})

    assert "e" not in chosen.estimated
    assert chosen.fixed["e"] == 0.0
    assert chosen.k_star <= 4


def test_the_effective_sample_size_replaces_the_sample_count_everywhere():
    """PRBS residuals are autocorrelated, so N must be the count of
    INDEPENDENT observations -- in the studentising denominator as well as in
    the MSE weight. Passing n_eff has to be identical to having observed that
    many points, and it has to shrink r_C by exactly the dof ratio."""
    design, names, fit_k = _linear_subset_problem()
    ranked = est.rank_parameters(design, names)
    nominal = {n: 0.0 for n in names}

    raw = est.select_subset(fit_k, ranked, nominal_values=nominal)
    reduced = est.select_subset(fit_k, ranked, nominal_values=nominal,
                                n_eff=raw.n / 10.0)
    stated = est.select_subset(fit_k, ranked, nominal_values=nominal,
                               n=raw.n / 10.0)

    p = len(ranked.ranked_names)
    ratio = (raw.n / 10.0 - p) / (raw.n - p)
    for row_raw, row_eff, row_stated in zip(raw.rows, reduced.rows,
                                            stated.rows):
        assert row_eff["r_c"] == pytest.approx(row_raw["r_c"] * ratio)
        assert row_eff["r_cc"] == pytest.approx(row_stated["r_cc"])
    assert reduced.n_eff_used == pytest.approx(raw.n / 10.0)
    assert raw.n_eff_used is None


def test_nominals_taken_from_the_full_fit_degenerate_and_say_so():
    """The one failure of this method that looks exactly like a result.

    The full-fit optimum is feasible in every subset problem, so fixing
    parameters AT it costs no objective: RSS_k == RSS_p for every k, the bias
    term vanishes, and the criterion reduces to "estimate as few parameters as
    possible" -- silently, consistently, with no error anywhere. Measured on
    the real bed fit before it was understood. The nominals have to be a prior.
    """
    design, names, _fit = _linear_subset_problem(weak=1.0)
    observed = (design @ np.array([2.0, -1.0, 0.5, 0.3, -0.4])
                + 0.1 * np.random.default_rng(7).normal(size=len(design)))
    full, *_ = np.linalg.lstsq(design, observed, rcond=None)

    def fit_at_full_optimum(estimated):
        columns = [names.index(nm) for nm in estimated]
        held = full.copy()
        offset = observed - design @ held + design[:, columns] @ held[columns]
        coef, *_ = np.linalg.lstsq(design[:, columns], offset, rcond=None)
        x = held.copy()
        x[columns] = coef
        residual = design @ x - observed
        return float(residual @ residual), len(observed)

    ranked = est.rank_parameters(design, names)
    chosen = est.select_subset(fit_at_full_optimum, ranked,
                               nominal_values=dict(zip(names, full)))

    assert chosen.degenerate_nominals is True
    assert chosen.k_star == 1, "the degenerate criterion always keeps one"
    assert chosen.as_dict()["degenerate_nominals"] is True


def test_a_refit_that_fails_is_recorded_and_skipped_rather_than_selected():
    design, names, fit_k = _linear_subset_problem()
    ranked = est.rank_parameters(design, names)

    def flaky(estimated):
        if len(estimated) == 2:
            raise RuntimeError("every start failed")
        return fit_k(estimated)

    chosen = est.select_subset(flaky, ranked,
                               nominal_values={n: 0.0 for n in names})

    assert [f["k"] for f in chosen.failed] == [2]
    assert 2 not in [row["k"] for row in chosen.rows]
    assert chosen.k_star == 3


def test_a_cached_sweep_does_not_refit():
    design, names, fit_k = _linear_subset_problem()
    ranked = est.rank_parameters(design, names)
    calls = []

    def counted(estimated):
        calls.append(estimated)
        return fit_k(estimated)

    cache = {}
    first = est.select_subset(counted, ranked, cache=cache)
    assert len(calls) == 5
    second = est.select_subset(counted, ranked, cache=cache)
    assert len(calls) == 5, "the second sweep refitted"
    assert second.k_star == first.k_star
    assert all(row["cached"] for row in second.rows)


def test_a_failed_refit_is_cached_too_so_a_second_pass_does_not_repeat_it():
    """Failures here are deterministic -- the same start walking into the same
    divergent trajectory -- and they cost as much as the successes. A second
    pass over the same sweep (the raw-N variant, say) must not pay for them
    again, and must reach the same conclusion about them."""
    design, names, fit_k = _linear_subset_problem()
    ranked = est.rank_parameters(design, names)
    attempts = []

    def flaky(estimated):
        attempts.append(estimated)
        if len(estimated) == 2:
            raise RuntimeError("every start failed")
        return fit_k(estimated)

    cache = {}
    first = est.select_subset(flaky, ranked, cache=cache)
    assert len(attempts) == 5
    second = est.select_subset(flaky, ranked, cache=cache)
    assert len(attempts) == 5, "the failed refit was repeated"
    assert [f["k"] for f in second.failed] == [f["k"] for f in first.failed]
    assert "every start failed" in second.failed[0]["reason"]


def test_an_empty_ranking_is_a_named_error():
    empty = est.RankResult(names=("a",), order=[], ranked_names=[],
                           residual_norms=[], cumulative_fraction=[],
                           unrankable=["a"])
    with pytest.raises(ValueError, match="ranking has no ranked parameters"):
        est.select_subset(lambda names_: (1.0, 10), empty)


def test_a_sweep_that_stops_moving_is_flagged_rather_than_believed():
    """Freeing a parameter cannot RAISE the objective, so `search_regressed`
    only catches half the defect. A run of exactly-FLAT rows makes every r_C
    above it zero by construction, and the criterion then prefers the largest
    such k for a reason that has nothing to do with the data.

    Measured 2026-08-31 on the TST bed sweep: eight consecutive additions
    returned rss 1.43612 to six figures while the fitter's own derivative audit
    reported `none` at each one -- a stalled search on unusable tangents, which
    the objective alone cannot tell apart from "no information here".
    """
    names = [f"p{i}" for i in range(8)]
    jac = np.zeros((80, 8))
    rng = np.random.default_rng(11)
    for j in range(8):
        jac[:, j] = rng.normal(size=80) * (10.0 ** -j)
    ranking = est.rank_parameters(jac, names)

    # Improves to k=3, then stops dead -- the shape of a stalled optimiser.
    plateau = 1.43612

    def fit_k(estimated):
        k = len(estimated)
        return (max(plateau, 3.0 - 0.5 * k), 80)

    chosen = est.select_subset(fit_k, ranking, rss_full=plateau, n=80, n_eff=80,
                              nominal_values={n: 0.0 for n in names},
                              cache={})
    assert chosen.stalled_from is not None, "the flat tail must be detected"
    # k=4 is the last that MOVED (3.0 - 0.5*4 = 1.0, floored at the
    # plateau), so k=5 is the first row whose objective matches its
    # predecessor -- that is where the stall run begins.
    assert chosen.stalled_from == 5, chosen.stalled_from
    assert chosen.stalled_rows == 4
    assert all(r["search_stalled"] for r in chosen.rows
               if r["k"] >= chosen.stalled_from)
    assert not any(r["search_stalled"] for r in chosen.rows
                   if r["k"] < chosen.stalled_from)


def test_a_single_flat_row_mid_sweep_is_not_a_stalled_search():
    """One uninformative parameter in the middle of a working sweep is an
    ordinary result, not an optimiser failure. `stalled_from` is read from the
    END for exactly this reason."""
    names = [f"p{i}" for i in range(6)]
    rng = np.random.default_rng(5)
    jac = np.column_stack([rng.normal(size=60) * (10.0 ** -j) for j in range(6)])
    ranking = est.rank_parameters(jac, names)

    steps = {1: 3.0, 2: 2.0, 3: 2.0, 4: 1.5, 5: 1.2, 6: 1.0}

    def fit_k(estimated):
        return (steps[len(estimated)], 60)

    chosen = est.select_subset(fit_k, ranking, rss_full=1.0, n=60, n_eff=60,
                              nominal_values={n: 0.0 for n in names}, cache={})
    assert chosen.stalled_from is None, \
        "a sweep still moving at the top is not stalled"
    assert sum(1 for r in chosen.rows if r["search_stalled"]) == 1
