"""The topline swap: identities it must satisfy."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import topline_swap as ts

RNG = np.random.default_rng(1)


def test_group_blind_model_becomes_the_topline():
    top = RNG.dirichlet(np.ones(4))
    q = np.tile(RNG.dirichlet(np.ones(4)), (5, 1))
    np.testing.assert_allclose(ts.swap(q, top), np.tile(top, (5, 1)))


def test_swap_only_uses_the_gaps():
    """Tilting every group's prediction by the same factor per option changes nothing."""
    top = RNG.dirichlet(np.ones(3))
    base, gaps = RNG.dirichlet(np.ones(3)), np.exp(RNG.normal(0, 0.3, (6, 3)))
    a = ts.swap(base * gaps / (base * gaps).mean(0), top)
    np.testing.assert_allclose(a.sum(1), 1)
    b = ts.swap(top * gaps / gaps.mean(0), top)
    np.testing.assert_allclose(a, b)


def test_right_gaps_beat_copying_the_topline():
    p = RNG.dirichlet(np.full(3, 20), size=8)
    top = p.mean(0)
    assert ts.kl(p, ts.swap(p, top)).mean() < 1e-12 < ts.kl(p, np.tile(top, (8, 1))).mean()


def test_kl_ignores_zero_shares():
    assert np.isclose(ts.kl(np.array([[1.0, 0.0]]), np.array([[0.5, 0.5]]))[0], np.log(2))
