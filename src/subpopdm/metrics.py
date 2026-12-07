"""Distances between response distributions, vectorized over leading axes."""

import numpy as np


def tvd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Total variation distance over the last axis."""
    return 0.5 * np.abs(p - q).sum(axis=-1)


def wasserstein(p: np.ndarray, q: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """1-Wasserstein distance on ordinal positions, divided by the scale's range.

    ``p`` and ``q`` are distributions over the same options (last axis), and ``positions``
    gives each option's place on the scale. Dividing by the range puts every item on [0, 1],
    as in OpinionQA and SubPOP. Options with a NaN position are off the scale: they are dropped
    and ``p`` and ``q`` renormalized over the rest, with NaN where either has no mass left.
    """
    positions = np.asarray(positions, dtype=float)
    on = ~np.isnan(positions)
    if not on.all():
        p, q, positions = p[..., on], q[..., on], positions[on]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = p / p.sum(axis=-1, keepdims=True)
            q = q / q.sum(axis=-1, keepdims=True)
    order = np.argsort(positions, kind="stable")
    x = positions[order]
    span = x[-1] - x[0] if len(x) else 0.0
    if span <= 0:
        return np.full(np.broadcast_shapes(p.shape, q.shape)[:-1], np.nan)
    cdf_diff = np.cumsum(p[..., order] - q[..., order], axis=-1)[..., :-1]
    return (np.abs(cdf_diff) * np.diff(x)).sum(axis=-1) / span


def kl(p: np.ndarray, q: np.ndarray, eps: float) -> np.ndarray:
    """KL(p || q) over the last axis, with ``q`` smoothed by ``eps`` and renormalized."""
    q = (q + eps) / (q + eps).sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / q), 0.0)
    return terms.sum(axis=-1)


def brier(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Brier score against observed shares ``p``: the squared distance Σ_k (p_k − q_k)²."""
    return ((p - q) ** 2).sum(axis=-1)


def cross_entropy(p: np.ndarray, q: np.ndarray, eps: float) -> np.ndarray:
    """Soft cross-entropy −Σ p log q, with ``q`` smoothed by ``eps`` and renormalized.

    Equals KL(p || q) plus the entropy of ``p``, so it ranks models as KL does within a cell.
    """
    q = (q + eps) / (q + eps).sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(q), 0.0)
    return -terms.sum(axis=-1)


def _cumulative(p: np.ndarray, q: np.ndarray, positions: np.ndarray):
    """Cumulative shares at the K − 1 thresholds of the options on the scale, or None.

    Options with a NaN position are dropped and ``p`` and ``q`` renormalized, as in
    ``wasserstein``. Returns ``(F_p, F_q)`` ordered by position, or None for fewer than two
    options on the scale.
    """
    positions = np.asarray(positions, dtype=float)
    on = ~np.isnan(positions)
    if on.sum() < 2:
        return None
    p, q, positions = p[..., on], q[..., on], positions[on]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = p / p.sum(axis=-1, keepdims=True)
        q = q / q.sum(axis=-1, keepdims=True)
    order = np.argsort(positions, kind="stable")
    return (
        np.cumsum(p[..., order], axis=-1)[..., :-1],
        np.cumsum(q[..., order], axis=-1)[..., :-1],
    )


def rps(p: np.ndarray, q: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Ranked probability score: the mean over the K − 1 thresholds of (G_k − F_k)².

    ``G`` is the observed cumulative share, ``F`` the predicted. Levels are treated as equally
    spaced (``positions`` only gives the order), and dividing by K − 1 puts items with different
    K on [0, 1].
    """
    c = _cumulative(p, q, positions)
    if c is None:
        return np.full(np.broadcast_shapes(p.shape, q.shape)[:-1], np.nan)
    g, f = c
    return ((g - f) ** 2).mean(axis=-1)


def rign(p: np.ndarray, q: np.ndarray, positions: np.ndarray, eps: float) -> np.ndarray:
    """Ranked ignorance score (ranked log score): the mean over the K − 1 thresholds of
    −[G_k log F_k + (1 − G_k) log(1 − F_k)], with F clipped to [eps, 1 − eps].

    Same options and normalization as ``rps``; the observed cumulative shares are soft targets.
    """
    c = _cumulative(p, q, positions)
    if c is None:
        return np.full(np.broadcast_shapes(p.shape, q.shape)[:-1], np.nan)
    g, f = c
    f = np.clip(f, eps, 1 - eps)
    return -(g * np.log(f) + (1 - g) * np.log(1 - f)).mean(axis=-1)
