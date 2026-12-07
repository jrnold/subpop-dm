import numpy as np
import pytest
from scipy import sparse
from scipy.stats import wasserstein_distance

from subpopdm import metrics, options, shares

PRM = shares.ShareParams(seed=1, n_boot=50, min_n_store=1, min_n_eff=1)


def test_weighted_shares_and_kish_n_eff():
    idx = np.array([0, 0, 1, 2, -1])
    w = np.array([1.0, 3.0, 2.0, 2.0, 5.0])
    G = sparse.csr_matrix(np.array([[1, 1], [1, 0], [1, 1], [1, 0], [1, 1]], dtype=np.float32))
    boot = shares.bootstrap_counts(5, PRM.n_boot, PRM.seed, 0)
    cells = shares.item_cells(idx, 3, w, G, boot)
    np.testing.assert_allclose(cells.counts[:, 0], [4.0, 2.0, 2.0])
    np.testing.assert_allclose(cells.counts[:, 1], [1.0, 2.0, 0.0])
    assert cells.n.tolist() == [4, 2]
    assert cells.n_eff[0] == pytest.approx(8.0**2 / (1 + 9 + 4 + 4))
    kinds = [options.SUBSTANTIVE, options.SUBSTANTIVE, options.REFUSED]
    rows = shares.cell_rows(cells, ["all", "g"], kinds, [1.0, 2.0, float("nan")], True, PRM)
    assert rows[0]["shares"] == pytest.approx([0.5, 0.25, 0.25])
    assert rows[0]["shares_sub"] == pytest.approx([2 / 3, 1 / 3])


def test_bootstrap_counts_sum_to_n_and_are_seeded():
    a = shares.bootstrap_counts(100, 20, 7, 3)
    assert (a.sum(axis=0) == 100).all()
    np.testing.assert_array_equal(a, shares.bootstrap_counts(100, 20, 7, 3))
    assert not np.array_equal(a, shares.bootstrap_counts(100, 20, 7, 4))


def test_floor_shrinks_with_sample_size():
    rng = np.random.default_rng(0)
    floors = []
    for n in (200, 3200):
        idx = rng.integers(0, 4, n)
        G = sparse.csr_matrix(np.ones((n, 1), dtype=np.float32))
        cells = shares.item_cells(idx, 4, np.ones(n), G, shares.bootstrap_counts(n, 100, 1, n))
        row = shares.cell_rows(
            cells, ["all"], [options.SUBSTANTIVE] * 4, [1.0, 2.0, 3.0, 4.0], True, PRM
        )[0]
        floors.append(row["floor_wd_sub"])
    assert floors[1] < floors[0] / 3  # about 1/sqrt(16) = 1/4


def test_wasserstein_matches_scipy_and_handles_unsorted_positions():
    p, q = np.array([0.2, 0.5, 0.3]), np.array([0.6, 0.1, 0.3])
    pos = np.array([1.0, 3.0, 2.0])
    expected = wasserstein_distance(pos, pos, p, q) / 2.0
    assert metrics.wasserstein(p, q, pos) == pytest.approx(expected)


def test_wasserstein_drops_off_scale_options_and_renormalizes():
    p, q = np.array([0.2, 0.2, 0.6]), np.array([0.5, 0.0, 0.5])
    pos = np.array([1.0, 2.0, np.nan])
    assert metrics.wasserstein(p, q, pos) == pytest.approx(0.5)  # [0.5, 0.5] vs [1, 0]
    assert np.isnan(metrics.wasserstein(np.array([0.0, 0.0, 1.0]), q, pos))


def test_option_index():
    out = shares.option_index(np.array([1.0, 99.0, np.nan, 7.0]), [1.0, 2.0, 99.0])
    assert out.tolist() == [0, 2, -1, -1]


def test_tiny_cell_is_kept_with_nan_floors():
    idx = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    G = sparse.csr_matrix(np.column_stack([np.ones(10), np.eye(10)[0]]).astype(np.float32))
    boot = shares.bootstrap_counts(10, 3, 1, 0)
    cells = shares.item_cells(idx, 2, np.ones(10), G, boot)
    rows = shares.cell_rows(cells, ["all", "one"], [options.SUBSTANTIVE] * 2, [1.0, 2.0], True, PRM)
    one = rows[1]
    assert one["n"] == 1
    assert one["shares"] == [1.0, 0.0]
    assert one["n_boot_nonempty"] <= 3
