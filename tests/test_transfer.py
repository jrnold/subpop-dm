"""Matrix-completion baselines (src/subpopdm/transfer.py) and the context/target split."""

import importlib.util
from pathlib import Path

import numpy as np
import yaml

from subpopdm import transfer

_spec = importlib.util.spec_from_file_location(
    "build_transfer_split", Path(__file__).parents[1] / "scripts" / "build_transfer_split.py"
)
bts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bts)


def test_departure_round_trips_through_the_topline():
    rng = np.random.default_rng(0)
    top = rng.dirichlet(np.ones(4))
    assert np.allclose(transfer.add_back(top, np.zeros(4)), top)
    d = transfer.departure(rng.dirichlet(np.ones(4)), top)
    assert np.isclose(d.sum(), 0)
    q = transfer.add_back(top, d)
    assert np.isclose(q.sum(), 1)
    assert (q > 0).all()


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 5))
    beta = rng.normal(size=(5, 3))
    y = x @ beta
    x_new = rng.normal(size=(1, 5))
    pred = transfer.ridge_predict(x, y, x_new[0], scales=(1e-6,))
    assert np.allclose(pred, x_new @ beta, atol=1e-3)


def test_ridge_without_training_rows_predicts_no_departure():
    assert np.array_equal(
        transfer.ridge_predict(np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(4)), np.zeros(3)
    )


def test_low_rank_completion_recovers_a_low_rank_matrix_from_partial_cells():
    rng = np.random.default_rng(2)
    m = rng.normal(size=(12, 2)) @ rng.normal(size=(2, 20))
    mask = rng.random(m.shape) < 0.8
    full = transfer.complete_low_rank(m, mask, rank=2, lam=1e-3, n_iter=200)
    # Predicting zero for the hidden cells would give an error equal to np.abs(m).mean().
    assert np.abs(full - m)[~mask].mean() < 0.4 * np.abs(m).mean()


def test_blocked_holdout_never_sees_the_blocks_hidden_cells():
    rng = np.random.default_rng(3)
    m = rng.normal(size=(6, 8))
    mask = np.ones_like(m, dtype=bool)
    hide = np.array([5, 6, 7])
    blocks = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    base = transfer.lowrank_loo(m, mask, hide, rank=2, lam=1.0, blocks=blocks)
    changed = m.copy()
    changed[np.ix_([0, 1], hide)] += 100.0  # the first block's own hidden cells
    again = transfer.lowrank_loo(changed, mask, hide, rank=2, lam=1.0, blocks=blocks)
    assert np.allclose(base[[0, 1]], again[[0, 1]])


def test_split_gives_every_target_a_same_topic_context_anchor():
    topics = yaml.safe_load((Path(__file__).parents[1] / "gss_topics.yaml").read_text())
    split = bts.build(topics)
    items = {i for v in topics.values() for i in v["items"]}
    assert set(split["context"]) | set(split["targets"]) == items
    assert not set(split["context"]) & set(split["targets"])
    for t, info in split["targets"].items():
        assert info["anchors"]
        assert set(info["anchors"]) <= set(topics[info["topic"]]["items"])
        assert t not in info["anchors"]
    # The committed file is what the script produces.
    committed = yaml.safe_load((Path(__file__).parents[1] / "gss_transfer_split.yaml").read_text())
    assert committed == split
