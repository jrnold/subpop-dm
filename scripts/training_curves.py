"""Stage `training_curves`: held-out Pew cross-entropy during each rung 3 fine-tune.

Reads the `metrics.jsonl` log that `rung3_run` keeps for each run and writes the soft cross-entropy
and top-option accuracy on the `dev` cells at every evaluation. Three reference values on the same
cells (step 0, no accuracy) come from the topline bundle's `dev.jsonl.gz`:

- `topline`: every group gets the question's Overall shares, smoothed by `scores.kl_eps`;
- `uniform`: a uniform guess;
- `entropy`: the entropy of the observed shares, the lowest cross-entropy possible.

The Overall shares are read from the prompt, where they are rounded to 0.1 points: what the topline
run saw. Writes results/scores/dev_curves.csv: means over 2,632 cells only.
"""

import gzip
import json
import math
import re
from collections.abc import Iterable

import pandas as pd
import yaml

from subpopdm import paths

RUNS = {
    "small": "rung3_qwen0_8b",
    "edge": "rung3_d3edge",
    "medium": "rung3_qwen4b",
    "medium_topline": "rung3_qwen4b_topline",
    "large": "rung3_qwen27b",
    "d3": "rung3_d3",
}
LEAD = "Answers from all respondents to this survey: "
OUT = paths.RESULTS / "scores" / "dev_curves.csv"
EPS = yaml.safe_load((paths.ROOT / "params.yaml").read_text())["scores"]["kl_eps"]


def curve(lines: Iterable[str]) -> list[tuple[int, float, float]]:
    """(step, soft cross-entropy, accuracy) at each evaluation; the last of any repeated step."""
    evals = {}
    for line in lines:
        r = json.loads(line)
        if r["event"] == "eval":
            d = r["sets"]["dev"]["raw"]["overall"]
            evals[r["step"]] = (d["soft_nll"], d["accuracy"])
    return [(step, *evals[step]) for step in sorted(evals)]


def prompt_topline(instructions: str, labels: Iterable[str]) -> list[float]:
    """The Overall shares written at the end of a topline prompt, in the order of `labels`."""
    text = instructions.rsplit(LEAD, 1)[1]
    shares = []
    for label in labels:
        match = re.search(rf"(?:^|, ){re.escape(label)} (\d+\.\d)%", text)
        if match is None:
            raise ValueError("an option has no share in the topline prompt")
        shares.append(float(match[1]) / 100)
    return shares


def references(records: Iterable[dict], eps: float = EPS) -> dict[str, float]:
    """Mean cross-entropy of the topline, a uniform guess and the observed shares themselves."""
    total, n = {"topline": 0.0, "uniform": 0.0, "entropy": 0.0}, 0
    for r in records:
        target = r["targets"]["answer"]
        top = prompt_topline(r["questions"]["answer"]["instructions"], target)
        p_sum, q_sum = sum(target.values()), sum(t + eps for t in top)
        for p, t in zip(target.values(), top, strict=True):
            share = p / p_sum
            total["topline"] -= share * math.log((t + eps) / q_sum)
            total["entropy"] -= share * math.log(share) if share > 0 else 0.0
        total["uniform"] += math.log(len(target))
        n += 1
    return {k: v / n for k, v in total.items()}


def main() -> None:
    rows = []
    for run, model in RUNS.items():
        with (paths.ROOT / "data/interim/rung3" / run / "metrics.jsonl").open() as f:
            rows += [(model, *point) for point in curve(f)]
    bundle = paths.PROCESSED / "decisionformer" / "protocol_a_topline" / "dev.jsonl.gz"
    with gzip.open(bundle, "rt") as f:
        rows += [(k, 0, v, None) for k, v in references(map(json.loads, f)).items()]
    res = pd.DataFrame(rows, columns=["model", "step", "soft_ce", "accuracy"]).round(6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res.groupby("model")["soft_ce"].min().to_string())


if __name__ == "__main__":
    main()
