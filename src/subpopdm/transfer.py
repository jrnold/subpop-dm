"""LLM-free baselines for group differences: predict a group's departure from the topline on a
target item from its departures on context items (JRN-599).

A cell's departure is the centered log-ratio of its substantive shares to the item's topline
(Overall) shares, ``d = log(p + eps) - log(top + eps)`` minus its mean over options, so a
departure sums to zero over options. A prediction adds the departure back:
``q = normalize(top * exp(d))``, which stays on the simplex, and ``d = 0`` is the topline.

Hold-out. To predict group g's target cells, g's target cells are hidden and the other groups'
cells, target and context, are used. That is the matrix-completion analogue of Ku et al. 2026's
random forest, which is trained on other respondents' answers to the target items. g's own
context cells are the only thing it sees about g. Two hold-outs:

- ``group``: only g is hidden. This leaks through the topline: the Overall shares include g, so
  with a two-level attribute (sex) the other level's target answer and the topline pin g's.
  No LLM sees other groups' target answers, so this is an oracle, kept to show the leak.
- ``attribute``: every group of g's attribute (all party groups, all sex groups, ...) is hidden
  on the target items. No group's answer is implied by the topline and the visible groups on
  its own attribute. This is the one to compare with the LLMs.

Two predictors:

- ``ridge``: for each target item, a multi-output ridge regression of the other groups'
  departures on that item on their departures on the context items (``anchors``: the item's
  same-topic context items; ``all``: every context item). Missing context cells count as no
  departure. The penalty is chosen per item by leave-one-out over the training groups, so it
  never sees the held-out group's target cells.
- ``lowrank``: a rank-r fit by alternating least squares to the groups x cells matrix of
  departures, with column means as intercepts. Rank and penalty are chosen by leave-one-group-out
  on pseudo-targets drawn from the context items, so no target cell chooses them.
"""

from collections.abc import Sequence

import numpy as np

EPS = 0.01
RIDGE_SCALES = (0.01, 0.1, 1.0, 10.0, 100.0)
RANKS = (1, 2, 3, 4)
LAMBDAS = (0.01, 0.1, 1.0, 10.0)


def departure(p: np.ndarray, top: np.ndarray, eps: float = EPS) -> np.ndarray:
    d = np.log(np.asarray(p, float) + eps) - np.log(np.asarray(top, float) + eps)
    return d - d.mean()


def add_back(top: np.ndarray, d: np.ndarray) -> np.ndarray:
    q = np.maximum(np.asarray(top, float), 1e-12) * np.exp(d - d.max())
    return q / q.sum()


def ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_new: np.ndarray,
    scales: Sequence[float] = RIDGE_SCALES,
) -> np.ndarray:
    """Multi-output ridge with an intercept; the penalty is a multiple (from ``scales``) of the
    mean diagonal of the Gram matrix, chosen by leave-one-out over the training rows."""
    n = len(x_train)
    if n == 0:
        return np.zeros(y_train.shape[1])
    if n < 3 or x_train.shape[1] == 0:
        return y_train.mean(0)
    xm, ym = x_train.mean(0), y_train.mean(0)
    xc, yc = x_train - xm, y_train - ym
    gram = xc @ xc.T
    scale = max(float(np.mean(np.diag(gram))), 1e-12)
    alpha, best_err = scales[0] * scale, np.inf
    for c in scales:
        a = c * scale
        hat = gram @ np.linalg.inv(gram + a * np.eye(n))
        h = np.diag(hat)
        loo = (hat @ yc - h[:, None] * yc) / (1 - h[:, None])
        err = float(((loo - yc) ** 2).sum())
        if err < best_err:
            alpha, best_err = a, err
    coef = np.linalg.solve(gram + alpha * np.eye(n), yc)
    return ym + (x_new - xm) @ xc.T @ coef


def complete_low_rank(
    m: np.ndarray, mask: np.ndarray, rank: int, lam: float, n_iter: int = 60, seed: int = 0
) -> np.ndarray:
    """Fill a matrix by rank-``rank`` alternating least squares on the observed entries
    (``mask``), with column means as intercepts. Returns the full reconstruction."""
    obs = mask.astype(float)
    colmean = (m * obs).sum(0) / np.maximum(obs.sum(0), 1)
    r = (m - colmean) * obs
    rng = np.random.default_rng(seed)
    n, k = m.shape
    u = rng.normal(scale=0.1, size=(n, rank))
    v = rng.normal(scale=0.1, size=(k, rank))
    eye = lam * np.eye(rank)
    for _ in range(n_iter):
        for i in range(n):
            w = obs[i] > 0
            vi = v[w]
            u[i] = np.linalg.solve(vi.T @ vi + eye, vi.T @ r[i, w])
        for j in range(k):
            w = obs[:, j] > 0
            if not w.any():
                v[j] = 0
                continue
            ui = u[w]
            v[j] = np.linalg.solve(ui.T @ ui + eye, ui.T @ r[w, j])
    return colmean + u @ v.T


def lowrank_loo(
    m: np.ndarray,
    mask: np.ndarray,
    hide_cols: np.ndarray,
    rank: int,
    lam: float,
    blocks: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Out-of-block predictions: for each block of rows (default: each row alone), hide the
    block's ``hide_cols`` cells, refit, and keep the block's reconstructed rows. With groups
    that share an attribute as a block, no group of the held-out group's attribute is seen
    on those columns."""
    out = np.zeros_like(m)
    if blocks is None:
        blocks = [np.array([i]) for i in range(len(m))]
    for rows in blocks:
        mk = mask.copy()
        mk[np.ix_(rows, hide_cols)] = False
        out[rows] = complete_low_rank(m, mk, rank, lam)[rows]
    return out


def choose_lowrank(
    m: np.ndarray,
    mask: np.ndarray,
    pseudo_cols: np.ndarray,
    ranks=RANKS,
    lams=LAMBDAS,
    blocks: Sequence[np.ndarray] | None = None,
) -> tuple[int, float, dict]:
    """Rank and penalty with the smallest leave-one-group-out squared error on pseudo-target
    columns (observed cells only)."""
    errs = {}
    for rank in ranks:
        for lam in lams:
            pred = lowrank_loo(m, mask, pseudo_cols, rank, lam, blocks)
            sel = np.zeros_like(mask)
            sel[:, pseudo_cols] = mask[:, pseudo_cols]
            errs[(rank, lam)] = float(((pred - m)[sel] ** 2).sum())
    (rank, lam) = min(errs, key=lambda k: errs[k])
    return rank, lam, errs
