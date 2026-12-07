"""Stage `zeroshot_predictions`: zero-shot GSS predictions in the scoring schema.

Reads one JSONL of zero-shot answers for Protocol A test (GSS) cells and writes
data/processed/predictions/zeroshot/<model>__none.parquet, where the `scores` stage finds it.
``train_set`` is "none": nothing was trained, so the cells are scored in every case they belong
to. Two input layouts are accepted:

- `scripts/zeroshot_openrouter.py` output: ``probabilities`` keyed by option label.
- `decisionformer predict` output (the untouched d3 checkpoints): ``answers.answer.probabilities``.

Labels must match each item's substantive options exactly; predictions are renormalized. The
model predicts substantive options only, so ``pred_nonsub`` is missing. Cells may be a subset of
the test cells (the OpenRouter runs cover SubPOP's 22 groups only).
"""

import argparse
import json

import numpy as np
import pandas as pd

from subpopdm import baselines, cells, io, paths


def probabilities(rec: dict) -> dict[str, float]:
    if "probabilities" in rec:
        return rec["probabilities"]
    return rec["answers"]["answer"]["probabilities"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="JSONL of answers, relative to the root")
    parser.add_argument("--model", required=True, help="model name in the scores")
    args = parser.parse_args()
    answers = {}
    for line in (paths.ROOT / args.source).open():
        rec = json.loads(line)
        answers[rec["id"]] = probabilities(rec)

    obs = cells.load()
    obs = obs[obs["protocol_a"] == "test"]
    obs = obs.assign(
        cell_id=obs["survey"]
        + ":"
        + obs["wave"].astype(str)
        + ":"
        + obs["qkey"]
        + "|"
        + obs["group_id"]
    )
    unknown = set(answers) - set(obs["cell_id"])
    if unknown:
        raise ValueError(
            f"{len(unknown)} predictions for unknown cells, e.g. {sorted(unknown)[:3]}"
        )
    obs = obs[obs["cell_id"].isin(answers)]
    preds = []
    for cell_id, labels, kinds in zip(
        obs["cell_id"], obs["option_labels"], obs["option_kinds"], strict=True
    ):
        sub = [lab for lab, k in zip(labels, kinds, strict=True) if k == "substantive"]
        probs = answers[cell_id]
        if set(probs) != set(sub):
            raise ValueError(f"{cell_id}: predicted labels {sorted(probs)} != options {sub}")
        q = np.array([probs[lab] for lab in sub], dtype=float)
        if q.sum() <= 0:
            raise ValueError(f"{cell_id}: no probability on any option")
        preds.append((q / q.sum()).tolist())

    out = obs[baselines.KEY].copy()
    out["pred"] = preds
    out["pred_nonsub"] = np.nan
    out["model"] = args.model
    out["train_set"] = "none"
    io.write_parquet(
        pd.DataFrame(out),
        paths.PROCESSED / "predictions" / "zeroshot" / f"{args.model}__none.parquet",
        keys=baselines.KEY,
    )
    print(f"{args.model}: {len(out)} cells, {obs['qkey'].nunique()} items")


if __name__ == "__main__":
    main()
