"""Stage `topline_swap`: score every model's group differences relative to the observed topline.

Each prediction keeps only the model's log-ratio gaps between groups, and those gaps are put on top
of the question's observed overall shares T (the topline):

    q'_g proportional to T (q_g / qbar)

with qbar the model's mean prediction over the scored groups. A model with no group information
gives q' = T for every group, which is the `topline` baseline (copying the topline). So the
difference in KL between a swapped model and `topline` is what its group information is worth once
the overall answer is known, with the same T for every model.

Also writes the unswapped KL, and paired differences between models. Intervals: 95%, from 2,000
resamples of questions, the same draws for every model. Cells are paired: every model is scored on
the cells all of them cover. Writes results/scores/topline_swap.csv: aggregates only.
"""

import group_decomposition as gd
import numpy as np
import pandas as pd
import yaml

from subpopdm import baselines, paths

B = 2000
OUT = paths.RESULTS / "scores" / "topline_swap.csv"
EPS = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["scores"]["kl_eps"]
MODELS = [
    "topline",
    "rung3_qwen4b_topline",
    "rung3_d3",
    "rung3_qwen27b",
    "rung3_qwen4b",
    "rung3_d3edge",
    "rung3_qwen0_8b",
    "d3_zeroshot",
    "d3edge_zeroshot",
    "qwen27b_zeroshot_logprobs",
    "qwen27b_zeroshot_verbalized",
    "uniform",
]
# (a, b): the KL of a minus the KL of b, both after the swap.
PAIRS = [
    ("rung3_d3", "d3_zeroshot"),
    ("rung3_d3edge", "d3edge_zeroshot"),
    ("rung3_qwen27b", "qwen27b_zeroshot_logprobs"),
    ("rung3_qwen27b", "qwen27b_zeroshot_verbalized"),
    ("rung3_d3", "rung3_qwen27b"),
    ("rung3_d3edge", "rung3_qwen0_8b"),
    ("d3_zeroshot", "qwen27b_zeroshot_logprobs"),
    ("d3_zeroshot", "qwen27b_zeroshot_verbalized"),
    ("rung3_d3", "qwen27b_zeroshot_verbalized"),
    ("rung3_qwen4b", "qwen27b_zeroshot_verbalized"),
    ("qwen27b_zeroshot_logprobs", "uniform"),
    ("rung3_qwen4b_topline", "rung3_qwen4b"),
    ("rung3_qwen4b_topline", "rung3_d3"),
    ("rung3_qwen4b_topline", "rung3_qwen27b"),
]


def smooth(q: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Predictions with eps added to every share, renormalized, as in `score.py`."""
    q = q / q.sum(-1, keepdims=True) + eps
    return q / q.sum(-1, keepdims=True)


def swap(q: np.ndarray, top: np.ndarray) -> np.ndarray:
    """The model's gaps between groups on top of the topline: q is (groups, K), top is (K,)."""
    out = top * q / q.mean(0)
    return out / out.sum(1, keepdims=True)


def kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) for each row, with 0 log 0 = 0."""
    ratio = np.divide(p, q, out=np.ones_like(p), where=p > 0)
    return (p * np.log(ratio)).sum(-1)


def table(df: pd.DataFrame, *, n_boot: int = B, seed: int = gd.SEED) -> pd.DataFrame:
    """Mean KL per model as is and after the swap, and paired differences."""
    models = [m for m in MODELS if m in set(df["model"])]
    items = sorted(df[baselines.ITEM].drop_duplicates().itertuples(index=False, name=None))
    index = {q: i for i, q in enumerate(items)}
    sums = np.zeros((len(items), len(models), 2))
    n = np.zeros(len(items))
    for key, d in df.groupby(baselines.ITEM):
        i = index[tuple(key)]
        by = {m: x.sort_values("group_id") for m, x in d.groupby("model")}
        top = smooth(np.stack(by["topline"]["pred"]).astype(float))[0]
        n[i] = len(by["topline"])
        for j, m in enumerate(models):
            p, q = np.stack(by[m]["p"]), smooth(np.stack(by[m]["pred"]).astype(float))
            assert list(by[m]["group_id"]) == list(by["topline"]["group_id"])  # noqa: S101
            sums[i, j] = kl(p, q).sum(), kl(p, swap(q, top)).sum()
    w = np.random.default_rng(seed).multinomial(
        len(items), np.full(len(items), 1 / len(items)), size=n_boot
    )
    draws = np.tensordot(w.astype(float), sums, axes=1) / (w @ n)[:, None, None]
    point = sums.sum(0) / n.sum()
    at = {m: j for j, m in enumerate(models)}
    cols = {
        **{(m, "", "kl"): (point[j, 0], draws[:, j, 0]) for m, j in at.items()},
        **{(m, "", "kl_swap"): (point[j, 1], draws[:, j, 1]) for m, j in at.items()},
        **{
            (m, "topline", "kl_swap_diff"): (
                point[j, 1] - point[at["topline"], 1],
                draws[:, j, 1] - draws[:, at["topline"], 1],
            )
            for m, j in at.items()
            if m != "topline"
        },
    }
    for a, b in PAIRS:
        if a in at and b in at:
            for k, name in enumerate(["kl_diff", "kl_swap_diff"]):
                cols[(a, b, name)] = (
                    point[at[a], k] - point[at[b], k],
                    draws[:, at[a], k] - draws[:, at[b], k],
                )
    rows = [
        (*key, est, *np.percentile(dr, [2.5, 97.5]), len(items), int(n.sum()))
        for key, (est, dr) in cols.items()
    ]
    names = ["model", "versus", "metric", "value", "lo", "hi", "n_questions", "n_cells"]
    return pd.DataFrame(rows, columns=names).round(6)


def main() -> None:
    df = gd.load()
    df = gd.restrict(df[df["model"].isin(MODELS)], models=MODELS, paired=True)
    res = table(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res.to_string())


if __name__ == "__main__":
    main()
