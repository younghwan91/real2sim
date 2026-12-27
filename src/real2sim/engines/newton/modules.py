"""`engines.newton.rollout`: the scene, run once from its first state to its end."""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from ...contract import Assets, Job, Params, Refused, Rollout, Runtime, Scene, load_engine, module
from . import Settings


@module(
    "engines.newton.rollout",
    inputs={"scene": Scene, "params": Params, "assets": Assets},
    outputs={"rollout": Rollout},
    optional=("assets",),
    params=dataclasses.asdict(Settings()),
    runtime=Runtime(where="modal", image="engines.newton", gpu="L4", cpu=4, memory_gb=8, timeout_s=600),
)
def rollout(job: Job) -> None:
    """With `assets` the drawn mesh hangs on the cloth that was simulated, which is finer than the scene's:
    `Rollout.drawn`."""
    from .geometry import draw

    scene, params, assets = (job.load(k) for k in ("scene", "params", "assets"))
    start = time.perf_counter()
    simulator = load_engine("newton", scene, params, **job.params)
    made = simulator.run([{}])[0]
    if made is None:
        raise Refused("blew_up", "the simulation left the finite numbers, see the log")
    seconds = time.perf_counter() - start
    if assets:
        made.drawn = {i: draw(assets, i, made.surface(assets, i, scene.t0), *x) for i, x in simulator.drawn.items()}
    job.save("rollout", made)
    job.note(
        real_time_factor=round(scene.duration / seconds, 3),  # with loading and the search for the unloaded shape
        overlap_mm=round(float(made.overlap.max()) * 1e3, 3),
        smallest_squeeze=round(float(made.squeeze.min()), 3),
        **{f"{i}_off_at_start_mm": _off(made.soft[i][0], scene.soft0[i]) for i in made.soft},
    )


def _off(there: np.ndarray, wanted: np.ndarray) -> float:
    return round(1e3 * float(np.linalg.norm(there - wanted, axis=1).max()), 3)
