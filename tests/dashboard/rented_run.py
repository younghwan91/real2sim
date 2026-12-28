"""`r2s run` as it is, but whatever it rents is this computer: python rented_run.py run RECIPE --into NAME. What it costs is written by a
copy of the log of spending, which lies beside the runs."""

import os
import sys
from concurrent.futures import Future
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "core"))
from test_core_remote import Function

from real2sim.cli import main
from real2sim.core import remote

beside = Path(os.environ["R2S_RUNS"]).parent
app: Future = Future()
app.set_result((None, {name: Function(remote.step) for name in ("step", "item")}))
remote.start = lambda runtime, python: app
remote.SPEND = beside / "scripts" / "research" / "spend.py"
remote.UNPACKED = beside / "unpacked"
os.environ["MODAL_TASK_ID"] = "ta-1"
sys.exit(main())
