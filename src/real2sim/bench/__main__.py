"""An engine beside Isaac Sim, Genesis and Newton with nothing fitted: the first table of `bench.compare`, on this computer.

    uv run python -m real2sim.bench                              the adapter `mujoco` of this copy of the project
    uv run python -m real2sim.bench mujoco <run>/table.json      the same, with a column for an earlier table

One rollout for each of the 27 events with the measured mass, friction and restitution, from the paper's start, by the paper's
score, and at 1/960 s a step whatever the adapter would take by itself: two adapters differ in nothing else. This is an exam.
Run it when an adapter is finished; whoever chooses a setting by it has measured nothing.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from . import compare, data
from .published import TABLE
from .table import beside

SETTINGS = {"dt": 1 / 960, "threads": 1}


def main(engine: str = "mujoco", before: str | None = None, events: Sequence[str] = tuple(TABLE)) -> str:
    earlier = None
    if before:
        metrics = json.loads(Path(before).read_text())["metrics"]
        earlier = {name: {f"paper/{k}": metrics[f"{name}/paper/{k}"] for k in ("rmse", "dtw")} for name in events}
    with tempfile.TemporaryDirectory() as folder:
        places = {name: Path(folder) / name for name in events}
        numbers = {n: compare.unfitted(data.load(n, place), engine, SETTINGS, place) for n, place in places.items()}
    return beside(numbers, engine, earlier)


if __name__ == "__main__":
    print(main(*sys.argv[1:3]))
