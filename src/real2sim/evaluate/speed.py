"""How fast an engine computes one scene."""

from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np

from ..contract import Params, Refused, Scene, load_engine


def one_scene(engine: str, scene: Scene, params: Params, repeats: int) -> tuple[str, float, float]:
    """The engine's full name, and the seconds it takes to load the scene and to run it once, by the wall clock: the median
    of `repeats` after one that does not count, because the first call also loads the library."""
    took = []
    for _ in range(repeats + 1):
        began = time.perf_counter()
        simulator = load_engine(engine, scene, params)
        loaded = time.perf_counter()
        if simulator.run([{}])[0] is None:
            raise Refused("blew_up", f"{engine} loses this scene, and the speed of a broken run means nothing")
        took.append((loaded - began, time.perf_counter() - loaded))
    load, run = np.median(took[1:], axis=0)
    return simulator.engine, float(load), float(run)


def machine() -> str:
    """The processor's name, because a speed means little without it."""
    file = Path("/proc/cpuinfo")
    lines = file.read_text().splitlines() if file.exists() else []
    names = [line.partition(":")[2].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.machine()
