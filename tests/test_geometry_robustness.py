"""Spectrum health on `solution_geometry` (2026-10-11).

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


def _ridge_with_a_dead_column(seed=3, n=300):
    """k1 and k_1 move together for free (an equilibrium constant is all the data
    sees), k2 is determined, and k_2's column is numerically zero -- a sensitivity
    of 1e-13 along k2's -- the shape of a six-run synthetic fit whose report read
    `{k_2: -1}` as BOTH flat directions while its covariance showed the k1/k_1 ridge."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    J = np.column_stack([a, -a, b, 1e-13 * (b + 0.01 * rng.normal(size=n))])
    return J, ["k1", "k_1", "k2", "k_2"]


def test_a_numerically_null_column_is_null_not_free():
    """Scaled to unit norm, a column of norm 1e-13 is noise of order one: it entered
    the spectrum as a fake determined direction and inflated the rank."""
    J, names = _ridge_with_a_dead_column()
    g = dc.solution_geometry(J, 1.0, names)
    assert g["null_columns"] == ["k_2"]
    assert g["free"] == ["k1", "k_1", "k2"]
    assert g["rank"] == 2


def test_the_ridge_is_the_only_flat_direction_and_a_dead_column_is_not_one():
    J, names = _ridge_with_a_dead_column()
    (ridge,) = dc.solution_geometry(J, 1.0, names)["flat_directions"]
    assert set(ridge) == {"k1", "k_1"} and ridge["k1"] == ridge["k_1"]


def test_two_flat_vectors_dominated_by_one_small_column_read_as_two_distinct_directions():
    """Mapped back to parameter space (divided by the column norms), two flat
    singular vectors that both carry a little weight on a small-norm column are
    both dominated by it; read one at a time they said the same thing twice."""
    scale = np.array([1.0, 1.0, 1e-6])
    flat_rows = np.array([[0.70, 0.70, 1e-3],      # the ridge, with a little of the small column
                          [0.0, 0.0, 1.0]])        # the small column itself
    old_reading = [frozenset(n for n, w in zip("abc", v / np.max(np.abs(v))) if abs(w) > 0.2)
                   for v in flat_rows / scale]
    assert old_reading[0] == old_reading[1] == frozenset("c")   # the defect, reproduced
    readings = [frozenset(n for n, w in zip("abc", v) if abs(w) > 0.2)
                for v in dc.flat_basis(flat_rows, scale)]
    assert sorted(map(sorted, readings)) == [["a", "b"], ["c"]]


def test_a_two_dimensional_flat_subspace_reads_as_two_distinct_sparse_directions():
    """Both flat singular vectors of a 2-D null space can be dominated by the same
    small-norm column once mapped back to parameter space; the reduced basis gives
    each direction its own pivot, so the two readings cannot coincide."""
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=300), rng.normal(size=300)
    small = 1e-4 * rng.normal(size=300)
    # null space: (1, 1, 0, 0) and (0, 0, 1, 1e4-ish): c and d trade off; c is small
    J = np.column_stack([a, -a, small, -small, b])
    g = dc.solution_geometry(J, 1.0, ["k1", "k_1", "k3", "k_3", "k2"])
    directions = g["flat_directions"]
    assert len(directions) == 2
    assert {frozenset(d) for d in directions} == {frozenset({"k1", "k_1"}),
                                                  frozenset({"k3", "k_3"})}
