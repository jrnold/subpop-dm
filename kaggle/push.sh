#!/usr/bin/env bash
# Push colab/rung3_smoke.py as a private Kaggle kernel with a preset.
# Usage: KAGGLE_USER=<your Kaggle username> kaggle/push.sh RUN [STAGE] [NGPU]
#   RUN: small | medium; STAGE: smoke (default) | full; NGPU defaults to every visible GPU.
#   VARIANT=topline (environment) uses the topline bundle, dataset your-kaggle-user/subpop-protocol-a-topline.
#   STOP_AFTER=<step> pauses the run there with a resumable checkpoint (for runs over 12 hours).
#   RESUME_FROM=<kernel slug> continues that kernel's paused run in a new kernel, <slug>-cont,
#   which attaches the earlier kernel's output.
# Smoke runs reuse your-kaggle-user/subpop-rung3-smoke; each full run gets its own kernel,
# your-kaggle-user/subpop-rung3-full-RUN, so runs can go at the same time.
# Kaggle can't pass environment variables, so this writes them into a copy of the script.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
user="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
run="${1:?RUN required}"
stage="${2:-smoke}"
variant="${VARIANT:-}"
dataset="${user}/subpop-protocol-a${variant:+-${variant}}"
slug="subpop-rung3-smoke"
[[ "$stage" != smoke ]] && slug="subpop-rung3-${stage}-${run}"
slug="${slug}${variant:+-${variant}}"
resume_from="${RESUME_FROM:-}"
[[ -n "$resume_from" ]] && slug="${resume_from}-cont"
build="${HOME}/data/subpop/kaggle/build/${slug}"
mkdir -p "$build"
{
  echo "import os"
  echo "os.environ.setdefault('RUN', '${run}')"
  echo "os.environ.setdefault('STAGE', '${stage}')"
  echo "os.environ.setdefault('VARIANT', '${variant}')"
  [[ -n "${STOP_AFTER:-}" ]] && echo "os.environ.setdefault('STOP_AFTER', '${STOP_AFTER}')"
  [[ -n "$resume_from" ]] && echo "os.environ.setdefault('RESUME', '1')"
  [[ -n "${3:-}" ]] && echo "os.environ.setdefault('NGPU', '${3}')"
  cat "$here/../colab/rung3_smoke.py"
} >"$build/rung3_smoke.py"
sed -e 's|"../colab/rung3_smoke.py"|"rung3_smoke.py"|' \
  -e "s|KAGGLE_USER/subpop-rung3-smoke|${user}/${slug}|" \
  -e "s|\"title\": \"subpop-rung3-smoke\"|\"title\": \"${slug}\"|" \
  -e "s|\"KAGGLE_USER/subpop-protocol-a\"|\"${dataset}\"|" \
  -e "s|\"kernel_sources\": \[\]|\"kernel_sources\": [${resume_from:+\"${user}/${resume_from}\"}]|" \
  "$here/kernel-metadata.json" >"$build/kernel-metadata.json"
kaggle kernels push -p "$build" --accelerator NvidiaTeslaT4
echo "kernel: ${user}/${slug}"
