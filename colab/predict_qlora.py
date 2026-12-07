"""Run `decisionformer predict` on a QLoRA checkpoint with the base model loaded in 4-bit.

DecisionFormer 0.2.0's predict loads an adapter checkpoint's base model unquantized and merges
the adapter, which needs about 54 GB for Qwen3.8-27B and runs out of memory on a 40 GB A100.
This wrapper loads the base model in 4-bit NF4 with double quantization, as in training, and
keeps the LoRA adapter unmerged, so inference uses the same weights the run was evaluated with.

    colab exec -s full-large --env RUN=large --env STAGE=full --timeout 7200 \
        -f colab/predict_qlora.py

Reads /content/runs/<STAGE>-<RUN>/best and writes predictions/gss-best.jsonl and predict.log.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

NAME = f"{os.environ.get('STAGE', 'full')}-{os.environ.get('RUN', 'large')}"
OUT = Path("/content/runs") / NAME
REQUESTS = next(Path("/content/data/protocol_a").glob("predict.jsonl*"))
PREDICTIONS = OUT / "predictions" / "gss-best.jsonl"

CHILD = """
import sys
from types import SimpleNamespace

import decisionformer.api as api
from decisionformer.cli import main

QLORA = SimpleNamespace(
    mode="qlora",
    quantization=SimpleNamespace(bits=4, quant_type="nf4", double_quant=True),
)
load = api.load_backbone
api.load_backbone = lambda model_cfg, _finetune_cfg, **kw: load(model_cfg, QLORA, **kw)
# A 4-bit base can't take a merged adapter; keep it as trained.
pretrained = api.Decider.from_pretrained
api.Decider.from_pretrained = lambda *args, **kw: pretrained(*args, **{**kw, "merge": False})
main(sys.argv[1:])
"""

cmd = [sys.executable, "-c", CHILD, "predict", str(OUT / "best"), str(REQUESTS)]
cmd += ["--output", str(PREDICTIONS)]
with (OUT / "predict.log").open("a") as log:
    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
lines = sum(1 for _ in PREDICTIONS.open()) if PREDICTIONS.exists() else 0
print(SimpleNamespace(returncode=rc, predictions=lines))
