"""Survey-weighted response shares per (item, group), with bootstrap noise floors.

The bootstrap resamples whole respondents within a wave (multinomial counts, one column per
replicate), so overlapping groups and items stay correlated across replicates. Survey weights
are reused as they are, not re-raked in each replicate, which understates variance somewhat.
The replicate counts are saved per wave so any cell's replicate shares can be rebuilt.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from subpopdm import metrics, options


@dataclass(frozen=True)
class ShareParams:
    seed: int
    n_boot: int
    min_n_store: int
    min_n_eff: int


def bootstrap_counts(n: int, n_boot: int, seed: int, stream: int) -> np.ndarray:
    """Multinomial resample counts, shape (n, n_boot), seeded per wave."""
    rng = np.random.default_rng([seed, stream])
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).T
    return counts.astype(np.uint8)


def _design(option_index: np.ndarray, G: sparse.csr_matrix, n_options: int) -> sparse.csr_matrix:
    """Sparse (respondent x option*group) indicator for answered respondents.

    ``option_index`` is -1 for respondents who weren't asked or gave no codable answer.
    """
    n, g = G.shape
    answered = option_index >= 0
    Ga = G[answered].tocsr()
    rows_answered = np.flatnonzero(answered)
    counts_per_row = np.diff(Ga.indptr)
    rows = np.repeat(rows_answered, counts_per_row)
    cols = np.repeat(option_index[answered], counts_per_row) * g + Ga.indices
    data = np.ones(len(rows), dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n_options * g))


@dataclass
class ItemCells:
    counts: np.ndarray  # (K, g) weighted counts
    n: np.ndarray  # (g,) unweighted respondents
    n_eff: np.ndarray  # (g,) Kish effective n
    replicates: np.ndarray  # (B, K, g) weighted counts per replicate


def item_cells(
    option_index: np.ndarray,
    n_options: int,
    weights: np.ndarray,
    G: sparse.csr_matrix,
    boot: np.ndarray,
) -> ItemCells:
    g = G.shape[1]
    Z = _design(option_index, G, n_options).T.tocsr()  # (K*g, n)
    w = np.nan_to_num(weights, nan=0.0)
    counts = (Z @ w).reshape(n_options, g)
    n = (Z @ (w > 0).astype(float)).reshape(n_options, g).sum(axis=0)
    w2 = (Z @ (w**2)).reshape(n_options, g).sum(axis=0)
    total = counts.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_eff = np.where(w2 > 0, total**2 / w2, 0.0)
    reps = np.asarray(Z @ (w[:, None] * boot)).T.reshape(boot.shape[1], n_options, g)
    return ItemCells(counts=counts, n=n, n_eff=n_eff, replicates=reps)


def _normalize(x: np.ndarray, axis: int) -> np.ndarray:
    total = x.sum(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, x / total, np.nan)


def cell_rows(
    cells: ItemCells,
    group_ids: list[str],
    kinds: list[str],
    positions: list[float],
    is_ordinal: bool,
    prm: ShareParams,
) -> list[dict]:
    """One output row per group with at least ``min_n_store`` respondents, with shares and
    noise floors. ``usable`` flags n_eff >= ``min_n_eff`` but filters nothing."""
    sub = np.array([k == options.SUBSTANTIVE for k in kinds])
    pos = np.asarray(positions, dtype=float)[sub]
    p = _normalize(cells.counts, axis=0)  # (K, g)
    r = _normalize(cells.replicates, axis=1)  # (B, K, g)
    p_sub = _normalize(cells.counts[sub], axis=0)
    r_sub = _normalize(cells.replicates[:, sub], axis=1)
    rows = []
    for j, gid in enumerate(group_ids):
        if cells.n[j] < prm.min_n_store:
            continue
        pj, rj = p[:, j], r[:, :, j]
        # In a tiny cell some replicates draw nobody from it; those are left out, and the
        # floors are NaN when fewer than two replicates remain.
        ok = ~np.isnan(rj).any(axis=1)
        enough = ok.sum() >= 2
        floor_tvd = float(metrics.tvd(rj[ok], pj).mean()) if enough else np.nan
        share_se = rj[ok].std(axis=0, ddof=1) if enough else np.full(len(pj), np.nan)
        psj, rsj = p_sub[:, j], r_sub[:, :, j]
        ok_sub = ~np.isnan(rsj).any(axis=1) & ~np.isnan(psj).any()
        enough_sub = ok_sub.sum() >= 2
        floor_tvd_sub = float(metrics.tvd(rsj[ok_sub], psj).mean()) if enough_sub else np.nan
        floor_wd_sub = np.nan
        if is_ordinal and enough_sub:
            # Replicates with no mass on the scale's options give NaN and are left out.
            w = metrics.wasserstein(rsj[ok_sub], psj, pos)
            w = w[~np.isnan(w)]
            floor_wd_sub = float(w.mean()) if len(w) >= 2 else np.nan
        rows.append(
            {
                "group_id": gid,
                "n": int(cells.n[j]),
                "n_eff": float(cells.n_eff[j]),
                "weight_sum": float(cells.counts[:, j].sum()),
                "shares": pj.tolist(),
                "shares_sub": psj.tolist(),
                "share_se": share_se.tolist(),
                "n_boot_nonempty": int(ok.sum()),
                "floor_tvd": floor_tvd,
                "floor_tvd_sub": floor_tvd_sub,
                "floor_wd_sub": floor_wd_sub,
                "usable": bool(cells.n_eff[j] >= prm.min_n_eff),
            }
        )
    return rows


def option_index(values: np.ndarray, codes: list[float]) -> np.ndarray:
    """Position of each response in ``codes``, or -1 if missing or not one of them."""
    lookup = {c: i for i, c in enumerate(codes)}
    out = np.full(len(values), -1, dtype=np.int64)
    for i, v in enumerate(values):
        idx = lookup.get(v)
        if idx is not None:
            out[i] = idx
    return out


def boot_frame(ids: np.ndarray, boot: np.ndarray) -> pd.DataFrame:
    cols = {f"r{b:03d}": boot[:, b] for b in range(boot.shape[1])}
    return pd.DataFrame({"respondent_id": ids, **cols})
