"""Stage `rung3_run` (frozen): bring one remote rung 3 DecisionFormer run into DVC.

The runs trained on Kaggle (small, medium, edge, medium_topline) and Colab (large, d3) with
`colab/rung3_smoke.py` at STAGE=full; the run log (not published) records how each was launched, what
it cost, and how its outputs were downloaded to ~/data/subpop/. Training again would take hours
of GPU time (64 Colab compute units for large), so the stage is frozen: `dvc repro` skips it and
its outputs come from the cache.

This copies the parts worth keeping out of the download:

- data/models/rung3/<run>/: the best checkpoint (LoRA adapter, code readout, tokenizer, decision
  config), loadable with `decisionformer.Decider.from_pretrained`. The last checkpoint is dropped.
- data/interim/rung3/<run>/: the GSS predictions (`gss-best.jsonl`), `metrics.jsonl`,
  `summary.json`, the configs and `timing.json`. Logs stay in ~/data/subpop/ (rule P2).

Holds Pew-derived predictions: private storage only (docs/notes/pew-license.md).
"""

import argparse
import shutil
from pathlib import Path

from subpopdm import paths

DOWNLOADS = Path.home() / "data" / "subpop"
SOURCES = {
    "small": DOWNLOADS / "kaggle/runs/full-small/runs/full-small",
    "medium": DOWNLOADS / "kaggle/runs/full-medium/runs/full-medium",
    "large": DOWNLOADS / "colab/runs/full-large",
    # Fine-tuned on top of Decision 3.0 (presets edge and d3).
    "edge": DOWNLOADS / "kaggle/runs/full-edge/runs/full-edge",
    "d3": DOWNLOADS / "colab/runs/full-d3",
    # Topline prompts (JRN-564), trained in two Kaggle sessions; this is the second's output,
    # which holds the whole run.
    "medium_topline": DOWNLOADS / "kaggle/runs/full-medium-topline/runs/full-medium-topline",
}
RUN_FILES = ["metrics.jsonl", "summary.json", "run.yaml", "config.yaml", "timing.json"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=sorted(SOURCES), required=True)
    run = parser.parse_args().run
    src = SOURCES[run]
    models = paths.ROOT / "data" / "models" / "rung3" / run
    interim = paths.ROOT / "data" / "interim" / "rung3" / run
    for out in (models, interim):
        shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src / "best", models)
    interim.mkdir(parents=True)
    for name in RUN_FILES:
        shutil.copy2(src / name, interim / name)
    shutil.copy2(src / "predictions" / "gss-best.jsonl", interim / "gss-best.jsonl")


if __name__ == "__main__":
    main()
