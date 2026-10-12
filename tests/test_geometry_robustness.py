"""Spectrum health on `solution_geometry` (PI, 2026-10-11; tcat-campaign-coox#28).

The rank used to be read off the raw spectrum relative to sigma_max, so it moved
when one dominant column (`log10_scale`, landing on its bound on one machine and
not the other) entered or left the free set.
"""

import numpy as np

from tcat_fit import derivcheck as dc


def _jac(rng, n=200, p=5):
    return rng.normal(size=(n, p))


def test_the_rank_does_not_move_when_one_column_is_rescaled():
    rng = np.random.default_rng(0)
    J = _jac(rng)
    J[:, 4] = J[:, 3] + 0.01 * rng.normal(size=J.shape[0])   # one near-dependent pair
    names = list("abcde")
    base = dc.solution_geometry(J, 1.0, names)
    for factor in (1e-3, 1e3):
        K = J.copy(); K[:, 0] *= factor                        # a dominant (or tiny) column
        g = dc.solution_geometry(K, 1.0, names)
        assert g["rank"] == base["rank"] == 4
        assert np.allclose(g["singular_values_relative"], base["singular_values_relative"])
    # the unscaled spectrum, still reported, is the one that moves
    K = J.copy(); K[:, 0] *= 1e3
    assert not np.allclose(dc.solution_geometry(K, 1.0, names)["singular_values_relative_unscaled"],
                           base["singular_values_relative_unscaled"])


def test_flat_directions_are_loadings_in_parameter_space():
    rng = np.random.default_rng(1)
    J = _jac(rng, p=3)
    J[:, 1] = 2.0 * J[:, 0]                                    # J (1, -0.5, 0) = 0, whatever the scaling
    g = dc.solution_geometry(J, 1.0, ["a", "b", "c"])
    (d,) = g["flat_directions"]
    assert set(d) == {"a", "b"} and abs(d["b"] / d["a"] + 0.5) < 1e-3
    assert g["n_numerically_null"] == 1


def test_gap_ratio_and_rank_robust_read_the_values_across_the_cut():
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.normal(size=(100, 4)))
    def with_sigma(s):
        return U @ np.diag(s)                                  # orthogonal columns: scaling is a no-op
    clean = dc.solution_geometry(with_sigma([1.0, 1.0, 1.0, 1.0]) @ np.diag([1, 1, 1, 1]), 1.0, list("abcd"))
    assert clean["gap_ratio"] == float("inf") and clean["rank_robust"]
    # non-orthogonal: two columns nearly parallel, then barely parallel
    for eps, robust in ((1e-3, True), (0.07, False)):
        J = U.copy(); J[:, 3] = U[:, 2] + eps * U[:, 3]
        g = dc.solution_geometry(J, 1.0, list("abcd"))
        rel = g["singular_values_relative"]
        k = g["rank"]
        if k < len(rel):
            assert abs(g["gap_ratio"] - rel[k - 1] / rel[k]) < 1e-12
        assert g["rank_robust"] is (g["gap_ratio"] >= dc.RANK_GAP_MIN)


def test_near_bounds_names_held_and_unheld_parameters():
    rng = np.random.default_rng(3)
    J = _jac(rng, p=3)
    g = dc.solution_geometry(J, 1.0, ["a", "b", "c"], at_bounds=[0],
                             theta=[0.0, 9.95, 5.0], lower=[0.0, 0.0, 0.0], upper=[10.0, 10.0, 10.0])
    got = {e["parameter"]: e for e in g["near_bounds"]}
    assert set(got) == {"a", "b"}
    assert got["a"]["held"] and got["a"]["bound"] == "lower" and got["a"]["fraction"] == 0.0
    assert not got["b"]["held"] and got["b"]["bound"] == "upper"
    assert "near_bounds" not in dc.solution_geometry(J, 1.0, ["a", "b", "c"])
