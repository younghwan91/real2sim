"""A crash whose truth is known: where the car, the wall and the camera of a drawn film are.

They stand as in the film of a real test: the camera to the car's right, nose and springs as a loaded car has them, the first touch between two
pictures.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contract import Camera, Impact, Load, Obstacle, Quantity, Stance, Structure, geom

EYE = [0.0, 0.0, 1.47]  # m, world
TARGET = [0.2, 6.0, 0.98]
FOCAL, BEND = 1.21, -0.0986  # over the width of the picture; k1 of the lens
AWAY = 6.05  # m, from the camera to the middle of the car
# What the tested car weighed beyond the deck with its two dummies and its payload: 1270.6 and not 1253.3 kg
LOAD = [
    Load("driver", 1.95, [-1.8, 0.35, 0.6]),
    Load("passenger", 1.95, [-1.8, -0.35, 0.6]),
    Load("cargo", 13.4, [-3.6, 0.0, 0.4]),
]
SINK, FLAT = (0.024, 0.051), (0.024, 0.017)  # m, front and rear axle


def camera(size: tuple[int, int], pictures: int, rate_hz: float) -> Camera:
    width, height = size
    K = np.array(
        [[FOCAL * width, 0, width / 2 + 0.018 * width], [0, FOCAL * width, height / 2 - 0.026 * height], [0, 0, 1.0]]
    )
    clock, lens = np.arange(pictures) / rate_hz, np.array([BEND, 0, 0, 0, 0])
    return Camera(size, K, geom.look_at(EYE, TARGET), clock, lens, True, 0.0, "model", 0.0)


def impact(car: Structure, speed: float, touch_s: float, end_s: float, wall_m: list[float]) -> Impact:
    """The wall stands where the foremost point of the car is at `touch_s`."""
    fore, *_, rear = (axle.place[0] for axle in car.axles)
    nose_up = (SINK[1] - SINK[0]) / (fore - rear)
    at = geom.pose_to_mat([1.56, AWAY, 0.0], geom.rotvec_to_quat([0.0, -np.arctan(nose_up), 0.0]))
    at[2, 3] = -SINK[0] - at[2, 0] * fore  # the body is so much lower above the front axle
    stance = Stance([_true(x, "m", 0, 0.2) for x in SINK], [_true(x, "m", 0, 0.2) for x in FLAT])
    face = Obstacle("wall", np.eye(4).tolist(), wall_m, 0.6)
    told = Impact(
        _true(speed, "m/s", 0, 50), at, face, LOAD, end_s, stance=stance,
        touch_s=_true(touch_s, "s", 0, 1),
    )  # fmt: skip
    front = np.eye(4)
    front[:3, 3] = [told.before(car, 0.0)[:, 0].max(), AWAY, 0.0]
    return replace(told, obstacle=replace(face, T_world=front.tolist()))


def _true(value: float, unit: str, low: float, high: float) -> Quantity:
    return Quantity(value, unit, 0.0, low, high, "truth", "crash.staged", identifiable=True)
