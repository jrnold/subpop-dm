"""Stage `zeroshot_d3` (frozen): bring the untouched Decision 3.0 models' GSS predictions into DVC.

The `edge` and `d3` presets of `colab/rung3_smoke.py` run `decisionformer predict` with the
published checkpoint before training (`predictions/gss-zeroshot.jsonl`): the off-the-shelf
decision model, no survey-share training. These come from the smoke tests (Kaggle for d3-edge,
Colab A100 for d3, the latter with the base loaded in 4-bit NF4); the run log logs
both. This copies each file to data/interim/zeroshot/<run>__zeroshot.jsonl.
"""

import argparse
import shutil
from pathlib import Path

from subpopdm import paths

DOWNLOADS = Path.home() / "data" / "subpop"
SOURCES = {
    "d3edge": DOWNLOADS / "kaggle/runs/smoke-edge/runs/smoke-edge/predictions/gss-zeroshot.jsonl",
    "d3": DOWNLOADS / "colab/runs/smoke-d3/predictions/gss-zeroshot.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=sorted(SOURCES), required=True)
    run = parser.parse_args().run
    out = paths.ROOT / "data" / "interim" / "zeroshot" / f"{run}__zeroshot.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCES[run], out)


if __name__ == "__main__":
    main()
