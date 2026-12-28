"""Stage `group_decomposition_ce`: the cross-entropy version of `group_decomposition`.

Cross-entropy is linear in the observed shares, so it splits exactly, as the Brier score does. For
a question with groups g = 1..G, observed shares p_g and predictions q_g (smoothed as in
`score.py`), with means pbar and qbar over groups:

    mean_g CE(p_g, q_g) = CE(pbar, qbar) - mean_g sum_k p_gk log(q_gk / qbar_k)
                          overall answer   gain from moving groups off the model's own average

Subtracting the entropy of the observed shares turns this into KL divergence:

    mean_g KL(p_g || q_g) = KL(pbar || qbar) + (J - gain),   J = mean_g KL(p_g || pbar)

J is the most any model can gain. Indices (100 = perfect after noise, 0 = baseline):

- `avg_index`  = 100 (1 - KL(pbar || qbar) / KL(pbar || uniform)), baseline a uniform guess.
- `diff_index` = 100 gain / J, baseline the model's own group-blind answer.
- `diff_resolution`: the index at the best single scale t for the model's log-ratio gaps,
  q_g(t) proportional to qbar (q_g / qbar)^t; `diff_miscal` = `diff_resolution` - `diff_index`;
  `diff_best_scale` = that t (below 1: the gaps are too big).
- `diff_share`: the share of a uniform guess's error that is group differences.

Sampling noise: the plug-in entropy of a share estimated from n respondents is too low by about
sum_k var(p_k) / (2 p_k) (Miller-Madow with the Kish n). The gain is linear in p, so it is unbiased.
`kl`, `avg_kl`, `diff_kl` are nats per cell with no noise correction, and `ce` adds the entropy.
Intervals: 95%, from resampling questions with the same draws for every model.

Writes results/scores/group_decomposition_ce.csv: aggregates only.
"""

import group_decomposition as gd
import numpy as np
import pandas as pd
import yaml
from group_difference_breakdown import MODELS, group_slices

from subpopdm import baselines, paths

B = 2000
GRID = np.round(np.arange(0, 3.0001, 0.02), 2)
ONE = int(np.flatnonzero(GRID == 1)[0])
NFIX = 7
OUT = paths.RESULTS / "scores" / "group_decomposition_ce.csv"
EPS = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["scores"]["kl_eps"]


def _xlogy(p: np.ndarray, num: np.ndarray, den: np.ndarray | float = 1.0) -> np.ndarray:
    """p log(num / den), with 0 where p is 0."""
    ratio = np.divide(num, den, out=np.ones_like(p), where=p > 0)
    return p * np.log(ratio)


def question_sums(p: np.ndarray, q: np.ndarray, n_sub: np.ndarray, eps: float) -> np.ndarray:
    """Sums for one question: p observed and q predicted, both (groups, K)."""
    g, k = p.shape
    q = q + eps
    q = q / q.sum(1, keepdims=True)
    pbar, qbar = p.mean(0), q.mean(0)
    v = p * (1 - p) / np.maximum(n_sub[:, None] - 1, 1)
    half = np.divide(v, 2 * p, out=np.zeros_like(p), where=p > 0).sum()
    half_bar = g * np.divide(v.sum(0) / g**2, 2 * pbar, out=np.zeros(k), where=pbar > 0).sum()
    lr = np.log(q / qbar)
    z = np.log(qbar) + GRID[:, None, None] * lr
    top = z.max(-1, keepdims=True)
    logq = z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))
    gain = (p * (logq - np.log(qbar))).sum((1, 2))
    fixed = [
        g,
        g * _xlogy(pbar, pbar, qbar).sum(),
        g * _xlogy(pbar, pbar, 1 / k).sum(),
        half_bar,
        _xlogy(p, p, np.broadcast_to(pbar, p.shape)).sum(),
        half - half_bar,
        -_xlogy(p, p).sum(),
    ]
    return np.concatenate([fixed, gain])


def metrics(s: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from summed question sums; the sums are on the trailing axis."""
    n, a, a_unif, a_noise, j, j_noise, h = np.moveaxis(s[..., :NFIX], -1, 0)
    gain = s[..., NFIX:]
    best = gain.argmax(-1)
    avg_true = np.maximum(a_unif - a_noise, 1e-12)
    diff_true = np.maximum(j - j_noise, 1e-12)
    avg = 100 * (1 - (a - a_noise) / avg_true)
    diff = 100 * gain[..., ONE] / diff_true
    res = 100 * gain.max(-1) / diff_true
    share = diff_true / (diff_true + avg_true)
    kl = (a + j - gain[..., ONE]) / n
    return {
        "avg_index": avg,
        "diff_index": diff,
        "diff_resolution": res,
        "diff_miscal": res - diff,
        "diff_best_scale": GRID[best],
        "diff_share": share,
        "ce_index": (1 - share) * avg + share * diff,
        "kl": kl,
        "avg_kl": a / n,
        "diff_kl": (j - gain[..., ONE]) / n,
        "ce": kl + h / n,
    }


def decompose(df: pd.DataFrame, *, n_boot: int = B, seed: int = gd.SEED) -> pd.DataFrame:
    """The metrics per model, with 95% intervals from resampling questions."""
    models = sorted(df["model"].unique())
    questions = sorted(df[baselines.ITEM].drop_duplicates().itertuples(index=False, name=None))
    qindex = {q: i for i, q in enumerate(questions)}
    sums = np.zeros((len(questions), len(models), NFIX + len(GRID)))
    for (model, *key), d in df.groupby(["model", *baselines.ITEM]):
        if len(d) < 2:
            continue
        pred = np.stack(d["pred"].map(lambda a: np.asarray(a, dtype=float)))
        pred = pred / pred.sum(1, keepdims=True)
        sums[qindex[tuple(key)], models.index(model)] = question_sums(
            np.stack(d["p"]), pred, d["n_sub"].to_numpy(), EPS
        )
    # Resampling questions with replacement is a multinomial weight on each question.
    nq = len(questions)
    w = np.random.default_rng(seed).multinomial(nq, np.full(nq, 1 / nq), size=n_boot)
    point = metrics(sums.sum(0))
    draws = metrics(np.tensordot(w.astype(float), sums, axes=1))
    rows = []
    for k, est in point.items():
        lo, hi = np.percentile(draws[k], [2.5, 97.5], axis=0)
        rows += [
            (m, k, round(float(est[i]), 4), round(float(lo[i]), 4), round(float(hi[i]), 4), nq)
            for i, m in enumerate(models)
        ]
    return pd.DataFrame(rows, columns=["model", "metric", "value", "lo", "hi", "n_questions"])


def main() -> None:
    df = gd.load()
    cover = df.groupby("model").size() / len(df[baselines.KEY].drop_duplicates())
    df = gd.restrict(df, models=sorted(cover[cover >= gd.MIN_COVERAGE].index))
    out = []
    for (kind, name), gs in group_slices(sorted(df["group_id"].unique())).items():
        if kind == "set":
            continue
        # Slices by attribute use the breakdown stage's models, paired on the same cells.
        d = df if kind == "all" else gd.restrict(df, groups=gs, models=MODELS, paired=True)
        d = d[d.groupby(["model", *baselines.ITEM])["group_id"].transform("nunique") >= 2]
        if not d.empty:
            out.append(decompose(d).assign(groups=name))
    res = pd.concat(out, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res[["groups", "model", "metric", "value", "lo", "hi", "n_questions"]].to_csv(OUT, index=False)
    print(res["groups"].value_counts().to_dict())


if __name__ == "__main__":
    main()
