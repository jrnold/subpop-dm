"""Identities of the cross-entropy decomposition (scripts/group_decomposition_ce.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import group_decomposition_ce as gc

from subpopdm import metrics as sm

EPS = 1e-4


def _questions(rng, nq=12):
    out = []
    for _ in range(nq):
        g, k = rng.integers(3, 9), rng.integers(2, 6)
        p, q = rng.dirichlet(np.ones(k), size=g), rng.dirichlet(np.ones(k) * 2, size=g)
        p[0, 0] = 0.0
        p[0] /= p[0].sum()
        out.append((p, q, rng.integers(100, 2000, size=g).astype(float)))
    return out


def _m(qs, eps=EPS):
    return gc.metrics(np.sum([gc.question_sums(*x, eps) for x in qs], axis=0))


def test_parts_add_up_to_the_pipelines_kl_and_cross_entropy():
    qs = _questions(np.random.default_rng(1))
    m = _m(qs)
    kl = np.concatenate([sm.kl(p, q, EPS) for p, q, _ in qs]).mean()
    ce = np.concatenate([sm.cross_entropy(p, q, EPS) for p, q, _ in qs]).mean()
    assert np.isclose(m["avg_kl"] + m["diff_kl"], kl)
    assert np.isclose(m["kl"], kl)
    assert np.isclose(m["ce"], ce)


def test_group_blind_scores_zero_and_perfect_scores_100_on_differences():
    qs = _questions(np.random.default_rng(2))
    blind = _m([(p, np.tile(q.mean(0), (len(q), 1)), n) for p, q, n in qs])
    assert np.isclose(blind["diff_index"], 0)
    assert np.isclose(blind["diff_resolution"], 0)
    big = np.inf
    perfect = _m([(p, p, np.full(len(p), big)) for p, _, _ in qs], eps=1e-12)
    assert np.isclose(perfect["diff_index"], 100, atol=1e-6)
    assert np.isclose(perfect["avg_index"], 100, atol=1e-6)


def test_uniform_guess_scores_zero_on_the_overall_answer():
    qs = [
        (p, np.full_like(p, 1 / p.shape[1]), n) for p, _, n in _questions(np.random.default_rng(3))
    ]
    assert np.isclose(_m(qs)["avg_index"], 0)


def test_noise_correction_recovers_true_indices_under_sampling():
    """A model equal to the true shares should score about 100 despite sampled observations."""
    rng = np.random.default_rng(4)
    qs = []
    for _ in range(3000):
        k = rng.integers(2, 6)
        base = rng.dirichlet(np.ones(k) * 4)
        true = np.stack([rng.dirichlet(base * 60 + 1) for _ in range(8)])
        n = rng.integers(100, 400, size=8)
        obs = np.stack([rng.multinomial(m, t) / m for m, t in zip(n, true, strict=True)])
        qs.append((obs, true, n.astype(float)))
    m = _m(qs, eps=1e-12)
    assert abs(m["diff_index"] - 100) < 2
    assert abs(m["avg_index"] - 100) < 1
