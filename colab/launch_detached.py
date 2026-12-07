"""Start colab/rung3_smoke.py on a Colab VM as a detached process, then return.

Run with `colab exec -s SESSION --env RUN=large --env STAGE=full -f colab/launch_detached.py`
after uploading rung3_smoke.py to /content. The run keeps going if the laptop's connection drops;
`colab/poll_run.py` reports on it and keeps the runtime from looking idle.
"""

import os
import subprocess
import sys
from pathlib import Path

name = f"{os.environ['STAGE']}-{os.environ['RUN']}"
log = Path("/content/runs") / f"{name}.console.log"
log.parent.mkdir(parents=True, exist_ok=True)
proc = subprocess.Popen(
    [sys.executable, "/content/rung3_smoke.py"],
    stdout=log.open("a"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env=os.environ.copy(),
)
Path(f"/content/runs/{name}.pid").write_text(str(proc.pid))
print(f"started {name} pid {proc.pid}, log {log}")
