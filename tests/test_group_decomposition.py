"""Identities of the average-answer / between-group decomposition (scripts/group_decomposition.py)."""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "group_decomposition",
    Path(__file__).parents[1] / "scripts" / "group_decomposition.py",
)
gd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gd)


def _questions(rng, nq=12):
    out = []
    for _ in range(nq):
        g, k = rng.integers(3, 9), rng.integers(2, 6)
        p = rng.dirichlet(np.ones(k), size=g)
        q = rng.dirichlet(np.ones(k) * 2, size=g)
        n = rng.integers(100, 2000, size=g).astype(float)
        out.append((p, q, n))
    return out


def test_brier_index_is_the_noise_corrected_brier_skill_over_uniform():
    rng = np.random.default_rng(1)
    qs = _questions(rng)
    m = gd.metrics(np.sum([gd.question_sums(*x) for x in qs], axis=0))
    d = du = noise = 0.0
    for p, q, n in qs:
        v = q * (1 - q) / (n[:, None] - 1)
        d += ((p - q) ** 2).sum()
        du += ((1 / q.shape[1] - q) ** 2).sum()
        noise += v.sum()
    assert np.isclose(m["brier_index"], 100 * (1 - (d - noise) / (du - noise)))


def test_index_splits_into_resolution_and_calibration():
    rng = np.random.default_rng(2)
    m = gd.metrics(np.sum([gd.question_sums(*x) for x in _questions(rng)], axis=0))
    for part in ("avg", "diff"):
        r, s = m[f"{part}_direction"], m[f"{part}_magnitude"]
        assert np.isclose(m[f"{part}_index"], 100 * (2 * r * s - s**2))
        assert np.isclose(m[f"{part}_index"], m[f"{part}_resolution"] - m[f"{part}_miscal"])
        if r > 0:
            assert np.isclose(m[f"{part}_miscal"], 100 * (r - s) ** 2)


def test_group_blind_answer_scores_zero_on_differences():
    rng = np.random.default_rng(3)
    qs = [(np.tile(p.mean(0), (len(p), 1)), q, n) for p, q, n in _questions(rng)]
    m = gd.metrics(np.sum([gd.question_sums(*x) for x in qs], axis=0))
    assert np.isclose(m["diff_index"], 0) and np.isclose(m["diff_direction"], 0)
