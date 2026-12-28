"""What is unknown when a camera that stands still films a car that rolls past, and where that puts a point of the car in every picture.

Everything is told in the car's own frame as it lies in the reference picture, whose time is 0. The camera is an OpenCV one with k1 and k2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...contract import Camera, geom

# Each unknown with the size of a step that is small and yet shows
STEPS = {
    "f": 1e-2, "cx": 1e-2, "cy": 1e-2, "k1": 1e-5, "k2": 1e-5,  # px, px, px, 1, 1
    "turn_x": 1e-6, "turn_y": 1e-6, "turn_z": 1e-6,  # rad, of the camera about its own axes, away from `facing`
    "x": 1e-5, "y": 1e-5, "z": 1e-5,  # m, where the camera stands
    "speed": 1e-3, "aside": 1e-5, "down": 1e-5,  # m/s; m to the left, and up, for every metre ahead
    "roll": 1e-4, "pitch": 1e-4, "yaw": 1e-4,  # rad/s, of the body on its springs, about +x, +y, +z
}  # fmt: skip
NAMES = tuple(STEPS)


@dataclass(frozen=True)
class View:
    size: tuple[int, int]
    facing: np.ndarray  # (3, 3) the camera's axes, as columns
    pivot: np.ndarray  # (3,) m, about this point of the car it turns on its springs
    values: np.ndarray  # one for each of NAMES

    def __getitem__(self, name: str) -> float:
        return float(self.values[NAMES.index(name)])

    def but(self, **values: float) -> View:
        new = self.values.copy()
        for name, value in values.items():
            new[NAMES.index(name)] = value
        return replace(self, values=new)

    @property
    def way(self) -> np.ndarray:
        """(3,) unit: the direction in which the car drives."""
        ahead = np.array([1.0, self["aside"], self["down"]])
        return ahead / np.linalg.norm(ahead)

    def _place(self) -> tuple[np.ndarray, np.ndarray]:
        turn = geom.quat_to_mat(geom.rotvec_to_quat(self.values[5:8]))
        return self.facing @ turn, self.values[8:11]

    def body(self, t: float) -> np.ndarray:
        """(4, 4) how the car has moved from the reference picture to the time t."""
        T = np.eye(4)
        T[:3, :3] = geom.quat_to_mat(geom.rotvec_to_quat(self.values[14:17] * t))
        T[:3, 3] = self.pivot - T[:3, :3] @ self.pivot + self["speed"] * t * self.way
        return T

    def camera(self, t: float = 0.0) -> Camera:
        """The camera at the time t, in the frame of the car as it lies then."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self._place()
        f, cx, cy, k1, k2 = self.values[:5]
        return Camera(
            size=self.size, K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), T_world_cam=geom.invert(self.body(t)) @ T,
            t=np.zeros(1), dist=np.array([k1, k2, 0, 0, 0]),
        )  # fmt: skip

    def pixels(self, points: np.ndarray, t: np.ndarray | float) -> np.ndarray:
        """(N, 2) px of points (N, 3) of the car, each at a time of its own."""
        t = np.broadcast_to(np.asarray(t, float), len(points))
        axes, place = self._place()
        turned = np.cross(
            t[:, None] * self.values[14:17], points - self.pivot
        )  # some 1e-4 rad: the first order is enough
        inside = (points + turned + (self["speed"] * t)[:, None] * self.way - place) @ axes
        f, cx, cy, k1, k2 = self.values[:5]
        flat = inside[:, :2] / inside[:, 2:]
        far = (flat**2).sum(1, keepdims=True)
        return f * flat * (1 + far * (k1 + far * k2)) + [cx, cy]


def looking(
    size: tuple[int, int], f: float, place: np.ndarray, target: np.ndarray, pivot: np.ndarray, speed: float
) -> View:
    """A camera without distortion that stands at `place` and looks at `target`; the car drives along its own +x. Upright in the picture is what is
    upright in the hall, and for a camera that looks up or down the car's left."""
    values = np.zeros(len(NAMES))
    values[:3] = f, size[0] / 2, size[1] / 2
    values[8:11], values[NAMES.index("speed")] = place, speed
    way = (np.asarray(target, float) - place) / np.linalg.norm(np.asarray(target, float) - place)
    up = (0.0, 1.0, 0.0) if abs(way[2]) > 0.9 else (0.0, 0.0, 1.0)
    return View(size, geom.look_at(place, target, up)[:3, :3], np.asarray(pivot, float), values)
