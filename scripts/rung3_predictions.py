"""Stage `rung3_predictions`: turn one rung 3 run's GSS predictions into the scoring schema.

DecisionFormer answers each request (id ``survey:wave:qkey|group_id``) with probabilities keyed by
option label. This writes them as ``pred``, the substantive shares in questionnaire order (the
order of ``p`` in `cells.load`), to data/processed/predictions/rung3/<run>__A.parquet, where the
`scores` stage finds them. The model predicts substantive options only, so ``pred_nonsub`` is
missing. Topline runs have no Overall cells, so for them the Overall cells aren't expected.
"""

import argparse
import json

import numpy as np
import pandas as pd

from subpopdm import baselines, cells, io, paths
from subpopdm.groups import OVERALL

MODELS = {
    "small": "rung3_qwen0_8b",
    "medium": "rung3_qwen4b",
    "large": "rung3_qwen27b",
    "edge": "rung3_d3edge",
    "d3": "rung3_d3",
    "medium_topline": "rung3_qwen4b_topline",
}
# Topline runs leave out Overall cells (their answer would be in the prompt).
NO_OVERALL = {"medium_topline"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=sorted(MODELS), required=True)
    run = parser.parse_args().run
    src = paths.ROOT / "data" / "interim" / "rung3" / run / "gss-best.jsonl"
    answers = {}
    for line in src.open():
        rec = json.loads(line)
        answers[rec["id"]] = rec["answers"]["answer"]["probabilities"]

    obs = cells.load()
    obs = obs[obs["protocol_a"] == "test"]
    if run in NO_OVERALL:
        obs = obs[obs["group_id"] != OVERALL]
    ids = obs["survey"] + ":" + obs["wave"].astype(str) + ":" + obs["qkey"] + "|" + obs["group_id"]
    if set(ids) != set(answers):
        raise ValueError(
            f"{run}: {len(set(ids) - set(answers))} test cells without a prediction, "
            f"{len(set(answers) - set(ids))} predictions for unknown cells"
        )
    preds = []
    for cell_id, labels, kinds in zip(ids, obs["option_labels"], obs["option_kinds"], strict=True):
        sub = [lab for lab, k in zip(labels, kinds, strict=True) if k == "substantive"]
        probs = answers[cell_id]
        if set(probs) != set(sub):
            raise ValueError(f"{cell_id}: predicted labels {sorted(probs)} != options {sub}")
        q = np.array([probs[lab] for lab in sub], dtype=float)
        preds.append((q / q.sum()).tolist())

    out = obs[baselines.KEY].copy()
    out["pred"] = preds
    out["pred_nonsub"] = np.nan
    out["model"] = MODELS[run]
    out["train_set"] = "A"
    io.write_parquet(
        pd.DataFrame(out),
        paths.PROCESSED / "predictions" / "rung3" / f"{run}__A.parquet",
        keys=baselines.KEY,
    )
    print(f"{run}: {len(out)} cells, {obs['qkey'].nunique()} items")


if __name__ == "__main__":
    main()
