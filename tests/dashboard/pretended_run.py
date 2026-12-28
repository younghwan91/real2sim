"""Stands in for `r2s run`: python pretended_run.py RUN_FOLDER SECONDS. One step that spends 0.10 USD every tenth of a second and ends
when it is told to, as the runner does."""

import json
import os
import signal
import sys
import time
from pathlib import Path

folder, seconds = Path(sys.argv[1]), float(sys.argv[2])
asked = []
signal.signal(signal.SIGTERM, lambda *_: asked.append(1))


def write(status: str, step: str, usd: float) -> None:
    record = {
        "recipe": folder.name.rpartition("-")[0],
        "started": "2026-12-28T01:02:03+00:00",
        "status": status,
        "seconds": 0.0,
        "cost_usd": usd,
        "sources": {},
        "steps": {
            "film": {
                "module": "ingest.clip",
                "status": step,
                "inputs": {},
                "terms": [],
                "seconds": 0.0,
                "cost_usd": usd,
            }
        },
    }
    (folder / ".part").write_text(json.dumps(record))
    os.replace(folder / ".part", folder / "run.json")


print("it begins", flush=True)
for tenth in range(int(seconds * 10)):
    write("running", "running", tenth / 10)
    time.sleep(0.1)
    if asked:
        write("incomplete", "stopped", tenth / 10)
        sys.exit(130)
write("done", "done", seconds)
