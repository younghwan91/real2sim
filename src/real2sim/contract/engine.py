"""The one call that the final rollout, the fit and the speed test share.

Each engine is a package `real2sim.engines.<name>` with a function `load(scene, params, **settings) -> Simulator`. Its
rollout module is `load(scene, params).run([{}])[0]`.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from . import geom, mesh
from .artifacts import Params, Rollout, Scene


class Simulator(Protocol):
    engine: str  # "mujoco@4.2.0"

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        """One rollout per candidate, in order, each from the scene's first state.

        A candidate overrides values of the params given to `load`; {} overrides nothing. None: that run blew up.
        """


def load_engine(name: str, scene: Scene, params: Params, **settings: object) -> Simulator:
    return importlib.import_module(f"real2sim.engines.{name}").load(scene, params, **settings)


def placed(scene: Scene, values: Mapping[str, float]) -> Scene:
    """The scene with the values that belong to one take applied: start offsets, driver delays, the hands on the ropes.

    Every engine adapter calls this, so that they all mean the same by it. Other names in `values` are left alone. A soft
    thing turns about the vertical through its centre of mass, as a rigid one does; a rope moves with the thing on it.
    """
    pos0, quat0, soft0, driver_t = dict(scene.pos0), dict(scene.quat0), dict(scene.soft0), dict(scene.driver_t)
    told = ({k: values.get(f"/ropes/{r.id}:{k}", getattr(r, k)) for k in ("let_go", "stretch")} for r in scene.ropes)
    ropes = [dataclasses.replace(r, **numbers) for r, numbers in zip(scene.ropes, told)]
    for i in [*scene.pos0, *scene.soft0]:
        dx, dy, yaw = (values.get(f"/objects/{i}:{k}", 0.0) for k in ("dx", "dy", "dyaw"))
        turn = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        if i in scene.pos0:
            centre = scene.pos0[i]
            pos0[i] = scene.pos0[i] + [dx, dy, 0.0]
            quat0[i] = geom.quat_mul(turn, scene.quat0[i])
        else:
            centre = mesh.middle(scene.soft0[i], scene.cells[i])
        if dx or dy or yaw:
            moved = lambda x: (np.asarray(x) - centre) @ geom.quat_to_mat(turn).T + centre + [dx, dy, 0.0]  # noqa: B023
            if i in scene.soft0:
                soft0[i] = moved(scene.soft0[i])
            for r in ropes:
                if r.body == i:
                    r.top, r.path = moved(r.top).tolist(), [[t, *moved(place)] for t, *place in r.path]
    for i in scene.driver_t:
        driver_t[i] = scene.driver_t[i] + values.get(f"/drivers/{i}:delay", 0.0)
    return dataclasses.replace(scene, pos0=pos0, quat0=quat0, soft0=soft0, driver_t=driver_t, ropes=ropes)
