"""How the two sit: from what the laboratory measured on them before the test (its data sheet 5) and from the pictures before the first touch.

Everything here is in the own frame of the car.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hybrid3 import JOINTS, assemble, turn

Placed = dict[str, tuple[np.ndarray, np.ndarray]]  # body -> its rotation (3, 3) and centre (3,)


@dataclass(frozen=True)
class Seated:
    """Angles in degrees, forwards is positive for the trunk; m."""

    hip: tuple[float, float, float]  # between the two hips
    pelvis: float  # lean, "pelvic angle"
    chest: float
    neck: float
    thigh: float  # above level
    shin: float  # below level, "tibia angle"
    knees: float  # between the outer sides, "knee to knee"
    ankles: float
    foot: float  # toes above level
    hands: (
        tuple[np.ndarray, np.ndarray] | None
    )  # where the right and the left one hold on to something, (3,) each; None: on the thighs
    room: float = np.inf  # from the middle of the car to the door beside him


def posture(s: Seated) -> Placed:
    lean = {"pelvis": -s.pelvis, "abdomen": (s.chest - s.pelvis) / 2, "chest": s.chest, "neck": s.neck}
    turns = {name: turn("y", np.radians(angle)) for name, angle in lean.items()}
    for side, sign in (("r", -1.0), ("l", 1.0)):
        turns |= _leg(s, side, sign)
    placed = assemble(turns, np.array(s.hip))
    for k, (side, sign) in enumerate((("r", -1.0), ("l", 1.0))):
        room = s.room if sign * s.hip[1] > 0 else np.inf
        turns |= _arm(placed, side, sign, None if s.hands is None else s.hands[k], room)
    return assemble(turns, np.array(s.hip))


def _leg(s: Seated, side: str, sign: float) -> dict[str, np.ndarray]:
    length = np.linalg.norm(JOINTS["hip_r"].in_child - JOINTS["knee_r"].in_parent)
    calf = np.linalg.norm(JOINTS["knee_r"].in_child - JOINTS["ankle_r"].in_parent)
    knee = s.knees / 2 - 0.069  # its middle: the report's outer condyle lies 2.7 in beside it
    out = np.arcsin((knee - abs(JOINTS["hip_r"].in_parent[1])) / length)
    down = np.arcsin(np.clip((s.ankles / 2 - knee) / calf, -0.5, 0.5))
    return {
        f"thigh_{side}": turn("z", sign * out) @ turn("y", -np.radians(90 + s.thigh)),
        f"shin_{side}": _along(np.radians(s.shin), sign * down),
        f"foot_{side}": turn("z", sign * np.radians(8)) @ turn("y", -np.radians(s.foot)),
    }


def _along(below: float, out: float) -> np.ndarray:
    """A limb that hangs, now pointing ahead and `below` the horizon and `out` to the left."""
    way = np.array([np.cos(below) * np.cos(out), np.sin(out), -np.sin(below) * np.cos(out)])
    return _frame(-way, np.array([0.0, 0.0, 1.0]))


def _frame(z: np.ndarray, x_near: np.ndarray) -> np.ndarray:
    """The rotation whose third column is z and whose first lies as near as it can to `x_near`."""
    z = z / np.linalg.norm(z)
    x = x_near - (x_near @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


ELBOW = 0.065  # m from its middle to the door: the arm is 0.048 thick, and the engine feels a door 0.012 before it
GRIP = np.array([0.028, 0.0, -0.052])  # m, own frame of a hand: the middle of a rim that lies in it


def _arm(placed: Placed, side: str, sign: float, hold: np.ndarray | None, room: float) -> dict[str, np.ndarray]:
    """Two sticks from the shoulder to the wrist, the elbow low and as far out as in the pictures, if there is `room` for it."""
    R, p = placed["chest"]
    shoulder = p + R @ JOINTS[f"shoulder_{side}"].in_parent
    upper = np.linalg.norm(JOINTS["shoulder_r"].in_child - JOINTS["elbow_r"].in_parent)
    lower = np.linalg.norm(JOINTS["elbow_r"].in_child - JOINTS["wrist_r"].in_parent)
    wrist_own = JOINTS[f"wrist_{side}"].in_child
    if (
        hold is None
    ):  # as in the photograph: the upper arm 19 degrees ahead, the forearm 14 below level, the palm at the outer side of the thigh
        elbow = shoulder + upper * _unit([np.sin(np.radians(19)), sign * 0.10, -np.cos(np.radians(19))])
        wrist = elbow + lower * _unit([np.cos(np.radians(14)), sign * 0.05, -np.sin(np.radians(14))])
        hand = _frame(-_unit([0.95, sign * 0.03, -0.32]), np.array([0.0, -sign, -0.15]))
    else:
        hand = _frame(
            -_unit([0.97, sign * 0.05, -0.12]), np.array([0.10, -sign, -0.10])
        )  # the fingers level around the rim
        wrist = hold - hand @ GRIP + hand @ wrist_own
        for out in np.arange(1.5, -0.6, -0.1):
            elbow = _bent(shoulder, wrist, upper, lower, np.array([-0.1, sign * out, -0.95]))
            if sign * elbow[1] + ELBOW <= room:
                break
    along = _unit(wrist - elbow)
    return {
        f"arm_{side}": _frame(_unit(shoulder - elbow), along),
        f"forearm_{side}": _frame(-along, hand[:, 0]),
        f"hand_{side}": hand,
    }


def _bent(a: np.ndarray, b: np.ndarray, first: float, second: float, towards: np.ndarray) -> np.ndarray:
    """The joint between two sticks from a to b, on the side of `towards`."""
    way = b - a
    far = min(np.linalg.norm(way), 0.999 * (first + second))
    way = way / np.linalg.norm(way)
    along = (far**2 + first**2 - second**2) / (2 * far)
    side = towards - (towards @ way) * way
    return a + along * way + np.sqrt(max(first**2 - along**2, 0.0)) * side / np.linalg.norm(side)


def _unit(v: list[float] | np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)
