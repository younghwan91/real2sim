"""`engines.superdex.rollout`: the scene, run once from its first state to its end."""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from ...contract import Job, Params, Refused, Rollout, Runtime, Scene, load_engine, module
from . import Settings


@module(
    "engines.superdex.rollout",
    inputs={"scene": Scene, "params": Params},
    outputs={"rollout": Rollout},
    params=dataclasses.asdict(Settings()),
    runtime=Runtime(where="modal", image="engines.superdex", cpu=1, memory_gb=4, timeout_s=1500),
)
def rollout(job: Job) -> None:
    scene, params = job.load("scene"), job.load("params")
    start = time.perf_counter()
    made = load_engine("superdex", scene, params, **job.params).run([{}])[0]
    if made is None:
        raise Refused("blew_up", "the solver diverged, see the log")
    seconds = time.perf_counter() - start
    job.save("rollout", made)
    job.note(
        real_time_factor=round(scene.duration / seconds, 3),  # with loading and the search for the start
        overlap_mm=round(float(made.overlap.max()) * 1e3, 3),
        smallest_squeeze=round(float(made.squeeze.min()), 4),
        start_beside_mm=made.settings["start_beside_mm"],  # how far the engine's own rest is from the seen shape
        moves_before_the_touch_mm=round(1e3 * _early(made), 3),
    )


def _early(made: Rollout) -> float:
    """m, the most that any node of a filling or a cloth moves before a rigid thing touches one."""
    early = made.soft_t < min((c["t"] for c in made.contacts), default=np.inf)
    tables = [*made.soft.values(), *made.cover.values()]
    return max((float(np.linalg.norm(x[early] - x[0], axis=2).max()) for x in tables if early.any()), default=0.0)
