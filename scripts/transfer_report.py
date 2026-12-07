"""Stage `transfer_report`: every model on the GSS target items of the context/target split,
paired on the same cells (JRN-599, JRN-600).

Writes `results/scores/transfer_target.csv` (model, metric, value, lo, hi; aggregates only):

- the group-decomposition metrics of `scripts/group_decomposition.py` on the target items
  (intervals: 2,000 resamples of questions);
- mean TVD, KL and WD on the same cells (intervals: 1.96 standard errors clustered by item).

Models that don't cover every target cell are left out of the pairing and listed in the log:
a model missing a cell would otherwise shrink everyone else's sample.
"""

import group_decomposition as gd
import numpy as np
import pandas as pd
import yaml
from group_decomposition import MIN_COVERAGE
from score import cluster_summary, score

from subpopdm import baselines, cells, paths
from subpopdm.groups import OVERALL

SPLIT = paths.ROOT / "gss_transfer_split.yaml"
OUT = paths.RESULTS / "scores" / "transfer_target.csv"


def main() -> None:
    targets = set(yaml.safe_load(SPLIT.read_text())["targets"])
    df = gd.restrict(gd.load(), items=targets)
    full = df[baselines.KEY].drop_duplicates()
    cover = df.groupby("model").size() / len(full)
    drop = cover[cover < MIN_COVERAGE]
    if len(drop):
        print("left out (coverage of target cells):", drop.round(3).to_dict())
    df = gd.restrict(df, models=sorted(cover[cover >= MIN_COVERAGE].index), paired=True)
    print(
        f"{df['qkey'].nunique()} target items, {len(df) // df['model'].nunique()} cells per model"
    )

    rows = gd.decompose(df).drop(columns="n_questions")

    obs = cells.load()
    obs = obs[obs["group_id"] != OVERALL]
    obs = obs.merge(df[baselines.KEY].drop_duplicates(), on=baselines.KEY)
    preds = df[[*baselines.KEY, "model", "pred"]].assign(pred_nonsub=np.nan, train_set="none")
    scored = score(obs, preds, kl_eps=_kl_eps())
    out = []
    for model, g in scored.groupby("model"):
        s = cluster_summary(g)
        for m in ("tvd", "kl", "wd"):
            if np.isnan(s[m]):
                continue
            out.append(
                {
                    "model": model,
                    "metric": f"mean_{m}",
                    "value": round(float(s[m]), 5),
                    "lo": round(float(s[m] - 1.96 * s[f"{m}_se"]), 5),
                    "hi": round(float(s[m] + 1.96 * s[f"{m}_se"]), 5),
                }
            )
    res = pd.concat([rows, pd.DataFrame(out)], ignore_index=True)
    res.to_csv(OUT, index=False)
    show = res[res["metric"].isin(["diff_index", "diff_direction", "diff_magnitude", "mean_kl"])]
    print(show.pivot_table(index="model", columns="metric", values="value").round(3).to_string())


def _kl_eps() -> float:
    return float(yaml.safe_load((paths.ROOT / "params.yaml").read_text())["scores"]["kl_eps"])


if __name__ == "__main__":
    main()
