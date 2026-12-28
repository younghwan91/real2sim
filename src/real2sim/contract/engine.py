"""The one call that the final rollout, the fit and the speed test share.

Each engine is a package `real2sim.engines.<name>` with a function `load(scene, params, **settings) -> Simulator`. Its
rollout module is `load(scene, params).run([{}])[0]`.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Container, Mapping, Sequence
from typing import Protocol

import numpy as np

from . import geom, mesh
from .artifacts import Params, Rollout, Scene
from .module import Refused

SAME_AS_ABSENT = {"restitution": 0.0, "rolling": 0.0, "loss": 0.0, "cover": 0.0, "slack": 0.0, "tension": 1.0}
SAME_AS_ABSENT |= {"fluffed": 0.0, "fluffed_share": 1.0, "leads": 0.0, "lean_x": 0.0, "lean_y": 0.0}
EDGE = 0.01  # m, over which the loose top of a filling goes over into the rest
PLACED = {"dx", "dy", "dyaw", "delay", "let_go", "stretch"}  # names that `placed` applies for every engine


class Simulator(Protocol):
    engine: str  # "mujoco@4.2.0"

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        """One rollout per candidate, in order, each from the scene's first state.

        A candidate overrides values of the params given to `load`; {} overrides nothing. None: that run blew up.
        """


def load_engine(name: str, scene: Scene, params: Params, **settings: object) -> Simulator:
    return importlib.import_module(f"real2sim.engines.{name}").load(scene, params, **settings)


def only_simulated(scene: Scene, values: Mapping[str, float], reads: Container[str], loose: bool = False) -> None:
    """Refuses a scene or a number that an engine would pass over in silence. Every adapter calls it for every candidate.

    `reads`: the ends of the names (`young`, `friction`) that it computes with, or that it names in `Rollout.settings` as left
    out; and `twist` when it turns things with `Rope.twist`. A value that means the same as none passes. `loose`: whether it can
    do a cover that only touches its filling.
    """
    if "twist" not in reads and (wide := sorted(r.id for r in scene.ropes if r.width)):
        raise Refused("not_simulated", f"this engine lets things turn freely on a rope; {', '.join(wide)} resists")
    for name, value in values.items():
        end = name.rpartition(":")[2]
        if end not in reads and end not in PLACED and value != SAME_AS_ABSENT.get(end):
            raise Refused("not_simulated", f"this engine does nothing with {name} = {value:g}")
    for i, s in scene.soft.items():
        if f"/materials/{s.material}:cover_shear" in values and i not in scene.cover_flat:
            raise Refused(
                "no_yarns",
                f"nobody says how the yarns run in the cover of {i}: only a loose one with cover_flat is woven",
            )
    if not loose and (covers := sorted(i for i, s in scene.soft.items() if s.cover == "loose")):
        raise Refused(
            "not_simulated", f"this engine ties covers to their filling; loose is that of {', '.join(covers)}"
        )


def firmness(scene: Scene, values: Mapping[str, float], object_id: str) -> np.ndarray:
    """(C,) what `young` of every cell of a solid is multiplied by. It is 1, but less in a loose top: `fluffed_share` in cells whose
    middle lies less than `fluffed` straight below the upper surface of the solid at t0, and in between over 1 cm."""
    cells, nodes = scene.cells[object_id], scene.soft0[object_id]
    deep, share = (
        values.get(f"/objects/{object_id}:{k}", absent) for k, absent in (("fluffed", 0.0), ("fluffed_share", 1.0))
    )
    if not deep > 0:
        return np.ones(len(cells))
    firm = np.clip((mesh.below(nodes[cells].mean(1), nodes, mesh.surface(cells)) - deep) / EDGE + 0.5, 0, 1)
    return share + (1 - share) * firm * firm * (3 - 2 * firm)


def placed(scene: Scene, values: Mapping[str, float]) -> Scene:
    """The scene with the values that belong to one take applied: start offsets, driver delays, the hands on the ropes.

    Every engine adapter calls this, so that they all mean the same by it. Other names in `values` are left alone. A soft
    thing turns about the vertical through its centre of mass, as a rigid one does; a rope moves with the thing on it.
    """
    pos0, quat0, soft0, driver_t = dict(scene.pos0), dict(scene.quat0), dict(scene.soft0), dict(scene.driver_t)
    cover0 = dict(scene.cover0)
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
            if i in scene.cover0:
                cover0[i] = moved(scene.cover0[i])
            for r in ropes:
                if r.body == i:
                    r.top, r.path = moved(r.top).tolist(), [[t, *moved(place)] for t, *place in r.path]
    for i in scene.driver_t:
        driver_t[i] = scene.driver_t[i] + values.get(f"/drivers/{i}:delay", 0.0)
    return dataclasses.replace(
        scene, pos0=pos0, quat0=quat0, soft0=soft0, cover0=cover0, driver_t=driver_t, ropes=ropes
    )
