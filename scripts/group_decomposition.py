"""Stage `group_decomposition`: split each model's GSS error into the average answer and the
differences between groups, and each part into direction and magnitude.

The decomposition is the one used in the decision-simbench replication
(`decision-simbench/scripts/group_resolution.py` on branch decision-simbench), applied to
protocol A's GSS test cells: SubPOP's 22 groups, usable cells, Overall left out (the cells of
the "A: SubPOP-Eval (test)" case in `summary.csv`).

For question j, model m, and the groups g it was scored on (G of them), write each answer as the
question's average across groups plus a deviation: p_g = pbar + x_g and q_g = qbar + y_g, over
the substantive options. Because the deviations sum to zero over groups, the squared (Brier)
distance splits with no cross term:

    sum_g |p_g - q_g|^2 = G |pbar - qbar|^2  +  sum_g |x_g - y_g|^2
                          (average answer)      (differences between groups)

Sampling noise in the observed shares splits the same way. A share's variance is taken as
v = q (1 - q) / (n_sub - 1), with n_sub = n_eff times the substantive share (Kish n_eff from
survey weights). Its expected contribution is N = sum_g v (1 - 1/G) in the differences and
A = sum_g v / G in the average.

Each part is then scored against a baseline that gets it wrong in the simplest way, as a skill
index (100 = perfect after noise, 0 = the baseline, below 0 = worse):

- Differences between groups. Baseline: a group-blind answer (every group gets the model's own
  average, x = 0), whose noise-corrected error is sum y^2 - N.
  `diff_index` = 100 (2 sum xy - sum x^2) / (sum y^2 - N).
- Average answer. Baseline: a uniform guess. With a = pbar - 1/K and b = qbar - 1/K, weighted by
  G, `avg_index` = 100 (2 sum G ab - sum G a^2) / (sum G b^2 - A).

Both have the same form, 100 (2 r s - s^2), with

- `*_direction` r = sum xy / sqrt(sum x^2 (sum y^2 - N)): the noise-corrected correlation, whether
  the model moves the right way (resolution). 0 for a model that doesn't move at all.
- `*_magnitude` s = sqrt(sum x^2 / (sum y^2 - N)): how far it moves relative to how far the true
  shares do (1 = as far).
- `*_slope` = sum xy / sum x^2: the calibration slope; below 1 means it moves too far.
- `*_resolution` = 100 max(r, 0)^2: the index after the best single rescaling of the model's
  deviations, so resolution alone; `*_miscal` = `*_resolution` - `*_index` = 100 (r - s)^2 when r > 0,
  the points lost to moving too far (s > r) or not far enough (s < r).

`diff_share` is the share of a uniform guess's noise-corrected error that lies in the differences
between groups, so `brier_index` = (1 - diff_share) avg_index + diff_share diff_index: the model's
noise-corrected Brier skill over uniform. The sums run over all questions (each question weighted
by its groups and options). Intervals: 95% percentile intervals from 2,000 resamples of
questions, the same draws for every model.

Writes results/scores/group_decomposition.csv (model, metric, value, lo, hi): aggregates only.
"""

import duckdb
import numpy as np
import pandas as pd

from subpopdm import baselines, cells, paths
from subpopdm.groups import OVERALL

B = 2000
SEED = 20261202
NSUMS = 8
MIN_COVERAGE = 0.99
OUT = paths.RESULTS / "scores" / "group_decomposition.csv"


def question_sums(p: np.ndarray, q: np.ndarray, n_sub: np.ndarray) -> np.ndarray:
    """Sums for one question: p and q are (groups, K), n_sub is (groups,)."""
    g, k = q.shape
    x = p - p.mean(0)
    y = q - q.mean(0)
    v = q * (1 - q) / np.maximum(n_sub[:, None] - 1, 1)
    a = p.mean(0) - 1 / k
    b = q.mean(0) - 1 / k
    return np.array(
        [
            (x * y).sum(),
            (x * x).sum(),
            (y * y).sum(),
            v.sum() * (1 - 1 / g),
            g * (a * b).sum(),
            g * (a * a).sum(),
            g * (b * b).sum(),
            v.sum() / g,
        ]
    )


def _parts(sxy, sxx, syy, noise, prefix):
    true = np.maximum(syy - noise, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sxx > 0, sxy / np.sqrt(sxx * true), 0.0)
        slope = np.where(sxx > 0, sxy / sxx, np.nan)
    index = 100 * (2 * sxy - sxx) / true
    res = 100 * np.maximum(r, 0) ** 2
    return {
        f"{prefix}_index": index,
        f"{prefix}_direction": r,
        f"{prefix}_magnitude": np.sqrt(sxx / true),
        f"{prefix}_slope": slope,
        f"{prefix}_resolution": res,
        f"{prefix}_miscal": res - index,
    }, true


def metrics(s: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from summed question sums; s has a trailing axis of NSUMS."""
    sxy, sxx, syy, noise, axy, axx, ayy, anoise = np.moveaxis(s, -1, 0)
    diff, diff_true = _parts(sxy, sxx, syy, noise, "diff")
    avg, avg_true = _parts(axy, axx, ayy, anoise, "avg")
    share = diff_true / (diff_true + avg_true)
    out = {**avg, **diff, "diff_share": share}
    out["brier_index"] = (1 - share) * avg["avg_index"] + share * diff["diff_index"]
    return out


def load() -> pd.DataFrame:
    """Predictions joined to the observed shares, for protocol A's GSS test cells."""
    obs = cells.load()
    obs = obs[
        (obs["protocol_a"] == "test")
        & obs["in_subpop22"]
        & obs["usable"]
        & (obs["group_id"] != OVERALL)
    ]
    obs = obs.assign(n_sub=obs["n_eff"] * (1 - obs["nonsub"]))[[*baselines.KEY, "p", "n_sub"]]
    keys = obs[baselines.KEY]  # noqa: F841 (used by DuckDB)
    preds = duckdb.sql(
        f"""
        select p.survey, p.wave, p.qkey, p.group_id, p.model, p.pred
        from '{paths.PROCESSED}/predictions/**/*.parquet' p
        semi join keys k using (survey, wave, qkey, group_id)
        where p.train_set in ('A', 'none')
        """
    ).df()
    return preds.merge(obs, on=baselines.KEY, validate="many_to_one")


def restrict(
    df: pd.DataFrame,
    *,
    items: set[str] | None = None,
    groups: set[str] | None = None,
    models: list[str] | None = None,
    paired: bool = False,
) -> pd.DataFrame:
    """Keep the given items (qkeys), groups and models. With ``paired``, keep only the cells
    that every remaining model predicts, so models are compared on the same cells."""
    if items is not None:
        df = df[df["qkey"].isin(items)]
    if groups is not None:
        df = df[df["group_id"].isin(groups)]
    if models is not None:
        df = df[df["model"].isin(models)]
    if paired:
        n_models = df["model"].nunique()
        n = df.groupby(baselines.KEY)["model"].transform("nunique")
        df = df[n == n_models]
    return df


def decompose(df: pd.DataFrame, *, n_boot: int = B, seed: int = SEED) -> pd.DataFrame:
    """The decomposition metrics per model, with 95% intervals from resampling questions
    (the same draws for every model). Columns: model, metric, value, lo, hi, plus
    ``n_questions``."""
    models = sorted(df["model"].unique())
    questions = sorted(df[["survey", "wave", "qkey"]].drop_duplicates().itertuples(index=False))
    qindex = {q: i for i, q in enumerate(questions)}
    sums = np.zeros((len(questions), len(models), NSUMS))
    for (model, survey, wave, qkey), d in df.groupby(["model", "survey", "wave", "qkey"]):
        if len(d) < 2:
            continue
        p = np.stack(d["pred"].map(lambda a: np.asarray(a, dtype=float)))
        p = p / p.sum(1, keepdims=True)
        q = np.stack(d["p"])
        sums[qindex[(survey, wave, qkey)], models.index(model)] = question_sums(
            p, q, d["n_sub"].to_numpy()
        )

    point = metrics(sums.sum(0))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        m = metrics(sums[rng.integers(0, len(questions), len(questions))].sum(0))
        for k, v in m.items():
            draws[k].append(v)
    rows = []
    for k, est in point.items():
        d = np.array(draws[k])
        lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
        for i, model in enumerate(models):
            rows.append(
                {
                    "model": model,
                    "metric": k,
                    "value": round(float(est[i]), 4),
                    "lo": round(float(lo[i]), 4),
                    "hi": round(float(hi[i]), 4),
                    "n_questions": len(questions),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    df = load()
    # Models that predict only part of the test cells (the transfer baselines, which cover the
    # target items) would be scored against all questions with zeros for the rest; they are
    # reported by `transfer_report.py` instead.
    cover = df.groupby("model").size() / len(df[baselines.KEY].drop_duplicates())
    df = restrict(df, models=sorted(cover[cover >= MIN_COVERAGE].index))
    out = decompose(df).drop(columns="n_questions")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    questions = df[["survey", "wave", "qkey"]].drop_duplicates()
    cells_per_model = df.groupby("model").size()
    print(f"{len(questions)} questions; cells per model: {cells_per_model.to_dict()}")


if __name__ == "__main__":
    main()
