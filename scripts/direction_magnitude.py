"""Stage `direction_magnitude`: how fine-tuning changes the direction and size of group differences.

Uses the split in `group_decomposition.py`. For each model, over all scored groups and within each
grouping variable:

- `direction` r: the noise-corrected correlation of predicted and observed gaps between groups.
- `magnitude` m: the size of the predicted gaps relative to the true ones (1 = as large).

For each pair (model, versus) it adds `direction_diff`, the change in r, and `magnitude_ratio`, m of
the model over m of `versus`. Every model is scored on the cells all of them cover. Intervals: 95%,
from 2,000 resamples of questions, the same draws for every model, so the changes are paired.

Writes results/scores/direction_magnitude.csv: aggregates only.
"""

import group_decomposition as gd
import numpy as np
import pandas as pd

from subpopdm import baselines, paths

OUT = paths.RESULTS / "scores" / "direction_magnitude.csv"
MODELS = [
    "d3_zeroshot",
    "d3edge_zeroshot",
    "qwen27b_zeroshot_logprobs",
    "qwen27b_zeroshot_verbalized",
    "rung3_d3",
    "rung3_d3edge",
    "rung3_qwen27b",
    "rung3_qwen4b",
    "rung3_qwen0_8b",
]
# (a, b): the change from b to a.
PAIRS = [
    ("rung3_d3", "d3_zeroshot"),
    ("rung3_d3edge", "d3edge_zeroshot"),
    ("rung3_qwen27b", "qwen27b_zeroshot_logprobs"),
    ("rung3_qwen27b", "qwen27b_zeroshot_verbalized"),
    ("rung3_d3", "rung3_qwen27b"),
    ("rung3_d3edge", "rung3_qwen0_8b"),
    ("d3_zeroshot", "qwen27b_zeroshot_logprobs"),
    ("d3_zeroshot", "qwen27b_zeroshot_verbalized"),
]


def table(
    df: pd.DataFrame, pairs: list[tuple[str, str]], *, n_boot: int = gd.B, seed: int = gd.SEED
) -> pd.DataFrame:
    """Direction and magnitude per model, and their paired changes, for one set of groups."""
    models = sorted(df["model"].unique())
    # A question asked of one group has no differences between groups.
    df = df[df.groupby(["model", *baselines.ITEM])["group_id"].transform("size") >= 2]
    items = sorted(df[baselines.ITEM].drop_duplicates().itertuples(index=False, name=None))
    at = {q: i for i, q in enumerate(items)}
    sums = np.zeros((len(items), len(models), gd.NSUMS))
    for (model, *item), d in df.groupby(["model", *baselines.ITEM]):
        p = np.stack(d["pred"].map(lambda a: np.asarray(a, dtype=float)))
        sums[at[tuple(item)], models.index(model)] = gd.question_sums(
            p / p.sum(1, keepdims=True), np.stack(d["p"]), d["n_sub"].to_numpy()
        )
    n = len(items)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    # Row 0 is the estimate; the rest are the draws.
    m = gd.metrics(np.concatenate([sums.sum(0)[None], np.tensordot(w, sums, axes=1)]))
    r, size = m["diff_direction"], m["diff_magnitude"]
    cols = {}
    for j, model in enumerate(models):
        cols[(model, "", "direction")] = r[:, j]
        cols[(model, "", "magnitude")] = size[:, j]
    for a, b in pairs:
        i, j = models.index(a), models.index(b)
        cols[(a, b, "direction_diff")] = r[:, i] - r[:, j]
        cols[(a, b, "magnitude_ratio")] = size[:, i] / size[:, j]
    rows = [(*key, x[0], *np.percentile(x[1:], [2.5, 97.5]), n) for key, x in cols.items()]
    names = ["model", "versus", "metric", "value", "lo", "hi", "n_questions"]
    return pd.DataFrame(rows, columns=names).round(4)


def main() -> None:
    df = gd.restrict(gd.load(), models=MODELS, paired=True)
    variable = df["group_id"].str.split("=").str[0]
    out = [table(df, PAIRS).assign(groups="all")]
    for name in sorted(variable.unique()):
        d = df[variable == name]
        if d["group_id"].nunique() >= 2:
            out.append(table(d, PAIRS).assign(groups=name))
    res = pd.concat(out)
    res = res[["groups", *[c for c in res.columns if c != "groups"]]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res[res["groups"] == "all"].to_string())


if __name__ == "__main__":
    main()
