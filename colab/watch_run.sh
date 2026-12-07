#!/usr/bin/env bash
# Watch a detached Colab run (colab/launch_detached.py); when it ends, download it and stop the VM.
# Usage: colab/watch_run.sh SESSION RUN STAGE [INTERVAL_SECONDS]
# Each poll has a hard timeout, so a dropped connection can't hang the loop (on 2026-11-30 one did,
# and the A100 sat idle for about 6 hours). Writes ~/data/subpop/colab/runs/<STAGE>-<RUN>.poll.log
# and the run to ~/data/subpop/colab/runs/<STAGE>-<RUN>/.
set -uo pipefail
session="${1:?SESSION required}" run="${2:?RUN required}" stage="${3:?STAGE required}"
interval="${4:-600}"
here="$(cd "$(dirname "$0")" && pwd)"
name="${stage}-${run}"
dest="${HOME}/data/subpop/colab/runs"
log="${dest}/${name}.poll.log"
mkdir -p "$dest"
tar_script="$(mktemp)"
cat >"$tar_script" <<PY
import subprocess
cmd = "cd /content/runs && tar czf /content/${name}.tgz ${name} ${name}.console.log"
print(subprocess.run(cmd, shell=True, capture_output=True, text=True))
PY
failures=0
while true; do
  out="$(timeout 300 colab exec -s "$session" --env "RUN=$run" --env "STAGE=$stage" \
    --timeout 120 -f "$here/poll_run.py" 2>&1)"
  status=$?
  { echo "== $(date +%T) exit $status"; echo "$out" | tail -5; } >>"$log"
  if [[ $status -ne 0 ]]; then
    failures=$((failures + 1))
    # Ten failed polls in a row: stop polling but leave the VM up for a person to check.
    [[ $failures -ge 10 ]] && { echo "== giving up after $failures failed polls" >>"$log"; exit 1; }
  else
    failures=0
    case "$out" in *DONE*|*alive=False*) break ;; esac
  fi
  sleep "$interval"
done
timeout 1800 colab exec -s "$session" --timeout 1500 -f "$tar_script" >>"$log" 2>&1
if timeout 3600 colab download -s "$session" "/content/${name}.tgz" "${dest}/${name}.tgz" >>"$log" 2>&1 &&
  tar xzf "${dest}/${name}.tgz" -C "$dest"; then
  colab stop -s "$session" >>"$log" 2>&1
  echo "== downloaded to ${dest}/${name}; session ${session} stopped" >>"$log"
else
  echo "== download failed; session ${session} left running" >>"$log"
  exit 1
fi
