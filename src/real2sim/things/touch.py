"""How near things are to each other and to the table, by the very shapes that the engine will let collide."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..contract import Assets, geom
from ..scene.mjcf import write
from ..track.outline import Pose

TABLE = "support"  # its name in the scene's file
FAR = 10.0  # m


@dataclass(frozen=True)
class Gap:
    """The shortest way from one thing to another."""

    wide: float  # m, below 0 when they are in each other
    way: np.ndarray  # unit, from the first to the second
    place: np.ndarray  # (3,) m, where it ends on the second


class Touch:
    def __init__(self, assets: Assets, folder: Path) -> None:
        origin = np.zeros(3), np.array([1.0, 0, 0, 0])
        file = write(folder, assets, {a.id: origin for a in assets.items})
        self.model = mujoco.MjModel.from_xml_path(str(file))
        self.data = mujoco.MjData(self.model)
        owner = [self.model.body(b).name for b in self.model.geom_bodyid]
        self.parts = {i: [g for g, body in enumerate(owner) if body == i] for i in set(owner) - {"world"}}
        self.parts[TABLE] = [self.model.geom(TABLE).id]
        self._put(TABLE, origin)

    def gap(self, one: str, a: Pose, other: str, b: Pose | None = None) -> Gap:
        """Between two things at these poses; `b` is left out for the table."""
        self._put(one, a)
        if b is not None:
            self._put(other, b)
        nearest, ends = FAR, np.zeros(6)
        for g in self.parts[one]:
            for h in self.parts[other]:
                line = np.zeros(6)
                wide = mujoco.mj_geomDistance(self.model, self.data, h, g, FAR, line)
                if wide < nearest:
                    nearest, ends = wide, line
        way = ends[:3] - ends[3:]
        return Gap(nearest, np.sign(nearest) * way / max(np.linalg.norm(way), 1e-12), ends[:3])

    def _put(self, i: str, pose: Pose) -> None:
        turn = geom.quat_to_mat(pose[1])
        for g in self.parts[i]:
            self.data.geom_xpos[g] = pose[0] + turn @ self.model.geom_pos[g]
            self.data.geom_xmat[g] = (turn @ geom.quat_to_mat(self.model.geom_quat[g])).ravel()
