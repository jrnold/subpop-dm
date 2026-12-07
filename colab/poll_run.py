"""Report on a detached run started by colab/launch_detached.py (STAGE and RUN as env vars).

Prints whether the process is alive, the last training and evaluation lines, and the timing file
once it exists. Each poll is also activity on the runtime.
"""

import os
from pathlib import Path

name = f"{os.environ['STAGE']}-{os.environ['RUN']}"
runs = Path("/content/runs")
pid = int((runs / f"{name}.pid").read_text())
alive = Path(f"/proc/{pid}").exists()
lines = (runs / f"{name}.console.log").read_text(errors="replace").splitlines()
keep = [ln for ln in lines if "INFO decisionformer" in ln or "Error" in ln]
print(f"{name} pid {pid} alive={alive}")
print("\n".join(keep[-4:] or lines[-5:]))
timing = runs / name / "timing.json"
if timing.exists():
    print("DONE", timing.read_text())
