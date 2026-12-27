"""The runner: composes modules into a pipeline, caches their results, runs them here or on Modal."""

from __future__ import annotations

import os
from pathlib import Path

# A step runs on a copy of this package, which lies elsewhere: whoever starts it says where the project is
PROJECT = Path(os.environ.get("R2S_PROJECT") or Path(__file__).resolve().parents[3])


def runs() -> Path:
    """Where run folders and `stage/` go: `$R2S_RUNS`, or `runs/` of this copy of the project."""
    return Path(os.environ.get("R2S_RUNS") or PROJECT / "runs")
