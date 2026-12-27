"""`engines.mujoco.rollout`: the scene, run once from its first state to its end."""

from __future__ import annotations

import time

import numpy as np

from ...contract import Job, Params, Refused, Rollout, Scene, load_engine, module


@module(
    "engines.mujoco.rollout",
    inputs={"scene": Scene, "params": Params},
    outputs={"rollout": Rollout},
)
def rollout(job: Job) -> None:
    scene, params = job.load("scene"), job.load("params")
    start = time.perf_counter()
    made = load_engine("mujoco", scene, params).run([{}])[0]
    if made is None:
        raise Refused("blew_up", "the simulation left the finite numbers, or was given up for the reason in the log")
    seconds = time.perf_counter() - start
    job.save("rollout", made)
    deep = np.diff(np.flatnonzero(np.diff(np.concatenate([[False], made.overlap > 1e-3, [False]]))))[::2]
    job.note(
        real_time_factor=round(scene.duration / seconds, 1),
        overlap_mm=round(float(made.overlap.max()) * 1e3, 3),
        overlap_above_1mm_ms=round(float(deep.max(initial=0)) / scene.record_hz * 1e3, 1),
        overlap_at_start_mm=round(float(made.overlap[0]) * 1e3, 3),
        **({"smallest_squeeze": round(float(made.squeeze.min()), 3)} if made.soft else {}),
        **{f"{i}_off_at_start_mm": _off(made.soft[i][0], scene.soft0[i]) for i in made.soft},
    )


def _off(there: np.ndarray, wanted: np.ndarray) -> float:
    return round(float(np.linalg.norm(there - wanted, axis=1).max()) * 1e3, 3)
