"""Keep native training patches; skip them only in Ray control-plane services."""
import runpy
import sys
from pathlib import Path
entry = str(Path(sys.argv[0]).resolve()).replace("\\", "/")
control_plane = any(part in entry for part in (
    "/ray/dashboard/", "/ray/_private/runtime_env/agent/", "/ray/autoscaler/",
))
if not control_plane:
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'patches.py'))
