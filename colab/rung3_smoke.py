"""Rung 3 DecisionFormer smoke test, run on a Colab VM with the Colab CLI.

Times a few training steps of DecisionFormer 0.2.0 on the Protocol A bundle (the `decisionformer`
DVC stage) and writes the run to /content/runs/smoke-<RUN>/, including smoke_timing.json and
train.log. Driven from the laptop:

    colab new -s smoke --gpu L4
    colab ssh -s smoke -- mkdir -p /content/data/protocol_a   # or colab exec
    colab upload -s smoke data/processed/decisionformer/protocol_a/train.jsonl.gz \
        /content/data/protocol_a/train.jsonl.gz                # and dev.jsonl.gz
    colab install -s smoke "decisionformer[qlora,fla]==0.2.0"
    colab exec -s smoke --env RUN=small --timeout 1800 -f colab/rung3_smoke.py
    colab download -s smoke /content/runs/smoke-small/... ~/data/subpop/colab/...
    colab stop -s smoke

RUN=small is Qwen3.5-0.8B with LoRA (L4); RUN=large is Qwen3.8-27B with 4-bit QLoRA (A100).

On Kaggle (detected by KAGGLE_KERNEL_RUN_TYPE) the same file is the kernel's code: `kaggle/`
holds its kernel-metadata.json. There it installs DecisionFormer itself, reads the private dataset
`$KAGGLE_USER/subpop-protocol-a`, and writes to /kaggle/working/runs/, which `kaggle kernels output`
downloads. Kaggle can't pass environment variables, so `kaggle/push.sh` writes RUN and NGPU
into a copy of this file before pushing it.

NGPU (default: every visible GPU) above 1 launches DecisionFormer with torchrun (DDP). The global
batch stays the same, so the step count doesn't change; each GPU does part of every step.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Colab VMs also have an empty /kaggle/input, so check the variable Kaggle sets in kernels.
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
if KAGGLE:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "decisionformer[qlora,fla]==0.2.0"],
        check=True,
    )
# Colab and Kaggle preinstall torchao 0.10, which peft 0.21 rejects; DecisionFormer doesn't need it.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

import yaml  # noqa: E402

PRESETS = {
    "small": {"backbone": "Qwen/Qwen3.5-0.8B", "mode": "lora", "steps": 30},
    "medium": {"backbone": "Qwen/Qwen3.5-4B", "mode": "qlora", "steps": 20},
    "large": {"backbone": "Qwen/Qwen3.8-27B", "mode": "qlora", "steps": 10, "predict_4bit": True},
    # Fine-tunes on top of Decision 3.0 checkpoints. They keep d3's bidirectional attention and
    # start the answer readout from d3's own readout.safetensors (DecisionFormer would otherwise
    # start it from the LM head, which d3 doesn't ship for the 27B), so step 0 is d3 itself. They
    # also write zero-shot GSS predictions from the untouched d3 checkpoint.
    "edge": {
        "backbone": "vllm-sr/d3-edge",
        "mode": "lora",
        "steps": 30,
        "attention": "noncausal_full_attention",
        "init_readout": True,
    },
    "d3": {
        "backbone": "vllm-sr/d3",
        "mode": "qlora",
        "steps": 10,
        "attention": "noncausal_full_attention",
        "init_readout": True,
        "predict_4bit": True,
    },
}
RUN = os.environ.get("RUN", "small")
# STAGE=smoke: a few steps, no checkpoints, to time the setup. STAGE=full: the real run, 2 epochs
# with evaluations and resumable checkpoints, the best checkpoint picked by dev soft NLL (cross-
# entropy against the observed shares), then predictions for every GSS cell from it.
STAGE = os.environ.get("STAGE", "smoke")
FULL = STAGE == "full"
# VARIANT=topline: the bundle whose prompts end with the item's Overall shares (stage
# `decisionformer_topline`); on Kaggle, the dataset $KAGGLE_USER/subpop-protocol-a-topline.
VARIANT = os.environ.get("VARIANT", "")
P = PRESETS[RUN]
NAME = f"{STAGE}-{RUN}" + (f"-{VARIANT}" if VARIANT else "")
if KAGGLE:
    # Kaggle decompresses uploaded .gz files, so match train.jsonl as well.
    DATA = next(p.parent for p in Path("/kaggle/input").rglob("train.jsonl*"))
    OUT = Path("/kaggle/working/runs") / NAME
else:
    DATA = Path("/content/data") / ("protocol_a" + (f"_{VARIANT}" if VARIANT else ""))
    OUT = Path("/content/runs") / NAME
OUT.mkdir(parents=True, exist_ok=True)
# A run longer than Kaggle's 12-hour session goes in parts. STOP_AFTER=<step> pauses there with a
# resumable checkpoint (DecisionFormer's train.stop_after). RESUME=1, in a kernel that attaches
# the previous part's output (kaggle/push.sh sets both), copies that run folder (checkpoints,
# best/, metrics.jsonl) into place first, so resume=auto continues it exactly.
STOP_AFTER = int(os.environ["STOP_AFTER"]) if os.environ.get("STOP_AFTER") else None
if KAGGLE and os.environ.get("RESUME") == "1":
    import shutil

    previous = next(
        p for p in Path("/kaggle/input").rglob(NAME) if p.is_dir() and (p / "checkpoints").is_dir()
    )
    shutil.copytree(previous, OUT, dirs_exist_ok=True)
    print(f"resuming from {previous}", flush=True)

import torch  # noqa: E402

if not torch.cuda.is_available():
    sys.exit(f"{NAME}: no CUDA device on this VM")
NGPU = int(os.environ.get("NGPU", torch.cuda.device_count()))
props = torch.cuda.get_device_properties(0)
gpu = f"{NGPU}x {props.name}, {props.total_memory // 2**20} MiB"
# T4s (compute capability 7.5) have no native bf16, so 4-bit layers compute in fp16 there.
# torch.cuda.is_bf16_supported() says True on a T4 (emulated), so check the capability.
compute_dtype = "bfloat16" if props.major >= 8 else "float16"
print(NAME, P, gpu, compute_dtype, flush=True)

quant = {
    "quantization": {
        "bits": 4,
        "quant_type": "nf4",
        "double_quant": True,
        "compute_dtype": compute_dtype,
    }
}
# An epoch is 1,508 steps at global batch 32; evaluate and checkpoint about four times an epoch.
EVERY = 377
schedule = (
    {
        "epochs": 2,
        "log_every": 25,
        "eval_every": EVERY,
        "save_every": EVERY,
        "keep_last": 2,
        **({"stop_after": STOP_AFTER} if STOP_AFTER else {}),
    }
    if FULL
    else {"max_steps": P["steps"], "log_every": 5, "eval_every": None, "save_every": None}
)
cfg = {
    "model": {
        "backbone": P["backbone"],
        **({"attention": P["attention"]} if "attention" in P else {}),
        "head": {"type": "code_readout"},
    },
    "finetune": {
        "mode": P["mode"],
        "gradient_checkpointing": True,
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "all-linear"},
        "export": "adapter",
        **(quant if P["mode"] == "qlora" else {}),
    },
    "data": {
        "train": str(next(DATA.glob("train.jsonl*"))),
        "eval": {"dev": str(next(DATA.glob("dev.jsonl*")))},
        "max_length": 512,
    },
    "train": {
        "output_dir": str(OUT),
        "token_budget": 16384,
        "seed": 42,
        **schedule,
        # LoRA on all-linear also wraps layers a text-only batch never uses (likely the vision
        # tower), which DDP rejects unless told to look for unused parameters.
        "find_unused_parameters": NGPU > 1,
    },
    "eval": {
        "at_start": FULL,  # the step-0 (zero-shot) baseline
        "selection_set": "dev",
        "selection_metric": "soft_nll" if FULL else "nll",
        "selection_mode": "min",
        "use_calibrated": False,
    },
}
cfg_path = OUT / "run.yaml"
cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def run(cmd: list[str], log_name: str) -> int:
    """Run a command, echoing its output and appending it to OUT/log_name."""
    with (OUT / log_name).open("a") as log:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return proc.wait()


# DecisionFormer's CLI with two optional patches, switched on by environment variables:
# DF_INIT_READOUT=<checkpoint> starts the code readout from that checkpoint's readout.safetensors
# (rows matched by token id), and DF_PREDICT_4BIT=1 loads the base model in 4-bit NF4 with any
# adapter unmerged (DecisionFormer 0.2.0 loads it unquantized, too big for a 27B on 40 GB).
PATCHED_CLI = """
import json, os, sys
from types import SimpleNamespace
import decisionformer.api as api
import decisionformer.backbone as backbone
from decisionformer.cli import main

INIT = os.environ.get("DF_INIT_READOUT")
if INIT:
    from safetensors.torch import load_file
    from transformers.utils import cached_file

    lm_head_rows = backbone.output_rows

    def output_rows(model, source, revision, token_ids):
        if source != INIT:
            return lm_head_rows(model, source, revision, token_ids)
        config = json.loads(open(cached_file(INIT, "decision_config.json")).read())
        weight = load_file(cached_file(INIT, "readout.safetensors"))["weight"]
        index = {t: i for i, t in enumerate(config["token_ids"])}
        missing = [t for t in token_ids if t not in index]
        if missing:
            raise ValueError(f"{INIT}: readout has no rows for token ids {missing[:5]}")
        print(f"readout: {len(token_ids)} rows from {INIT}/readout.safetensors", flush=True)
        return weight[[index[t] for t in token_ids]].float()

    backbone.output_rows = output_rows

if os.environ.get("DF_PREDICT_4BIT") == "1":
    QLORA = SimpleNamespace(
        mode="qlora", quantization=SimpleNamespace(bits=4, quant_type="nf4", double_quant=True)
    )
    load = api.load_backbone
    api.load_backbone = lambda model_cfg, _finetune_cfg, **kw: load(model_cfg, QLORA, **kw)
    pretrained = api.Decider.from_pretrained
    api.Decider.from_pretrained = lambda *a, **kw: pretrained(*a, **{**kw, "merge": False})

main(sys.argv[1:])
"""
cli = OUT / "decisionformer_cli.py"
cli.write_text(PATCHED_CLI)
if P.get("init_readout"):
    os.environ["DF_INIT_READOUT"] = P["backbone"]
launcher = (
    ["torchrun", "--nproc-per-node", str(NGPU), str(cli)]
    if NGPU > 1
    else [sys.executable, str(cli)]
)


def predict(model: str, out_name: str) -> int:
    """Predict every GSS (SubPOP-Eval) cell; requests carry no targets, so scoring is local."""
    (OUT / "predictions").mkdir(exist_ok=True)
    request_file = str(next(DATA.glob("predict.jsonl*")))
    out_file = str(OUT / "predictions" / out_name)
    env = {**os.environ, "DF_PREDICT_4BIT": "1" if P.get("predict_4bit") else "0"}
    cmd = [sys.executable, str(cli), "predict", model, request_file, "--output", out_file]
    with (OUT / "predict.log").open("a") as log:
        proc = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT, env=env)
        return proc.returncode


t0 = time.time()
# The untouched d3 checkpoint, zero-shot: the vanilla decision-model reference case.
zeroshot_rc = predict(P["backbone"], "gss-zeroshot.jsonl") if P.get("init_readout") else None
rc = run([*launcher, "train", str(cfg_path)], "train.log")
train_seconds = round(time.time() - t0)
summary = OUT / "summary.json"
complete = summary.exists() and json.loads(summary.read_text()).get("complete", False)
# A paused part (STOP_AFTER) has no final best checkpoint yet, so predict only once complete.
predict_rc = predict(str(OUT / "best"), "gss-best.jsonl") if FULL and rc == 0 and complete else None
timing = {
    "name": NAME,
    **P,
    "stage": STAGE,
    "variant": VARIANT,
    "ngpu": NGPU,
    "gpu": gpu,
    "train_seconds": train_seconds,
    "seconds": round(time.time() - t0),
    "returncode": rc,
    "predict_returncode": predict_rc,
    "zeroshot_returncode": zeroshot_rc,
    "stop_after": STOP_AFTER,
    "complete": complete,
}
(OUT / "timing.json").write_text(json.dumps(timing, indent=1))
print(timing, flush=True)
