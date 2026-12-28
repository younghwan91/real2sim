"""The Hybrid III, a man of the 50th percentile, as the US Air Force took one apart and measured it: what weighs how much, what turns about
what, and how hard it turns.

Source: I. Kaleps, R. P. White, R. M. Beecher, J. Whitestone, L. A. Obergefell, "Measurement of Hybrid III Dummy Properties and Analytical
Simulation Data Base Development", AAMRL-TR-88-005, 1988 (DTIC ADA205205, "approved for public release, distribution unlimited"),
tables 33 to 45, the seated dummy.

What a real dummy of this kind has to show before it may be used in a crash is written in 49 CFR 572 subpart E. The nodding of the neck and the
lifting of a thigh are set so that both pass; with the numbers of the report they do not. Its neck was measured again by E. K. Spittle, D. J. Miller,
B. W. Shipley, I. Kaleps, "Hybrid II and Hybrid III Dummy Neck Properties for Computer Modeling", AL-TR-1992-0049 (DTIC ADA255544, public release),
which found the same.

The own frame of a body has its origin in the centre of mass, +x ahead, +y to the dummy's left and +z up while it stands with its arms hanging, so
an arm or a leg runs along -z. Turning by a positive angle about +y leans a trunk forwards, bends a knee, and swings an arm back.
(The report has +y to the right and +z down.)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..contract.geom import GRAVITY

INCH, POUND = 0.0254, 0.45359237
IN_LB = 0.1129848  # N m
IN_LB_S2 = 0.1129848  # kg m^2
OWN = np.array([1.0, -1.0, -1.0])  # the report's axes in ours


@dataclass(frozen=True)
class Body:
    kg: float
    inertia: np.ndarray  # (3, 3) kg m^2, about the origin
    half: np.ndarray  # (3,) m, half axes of the ellipsoid that stands for its surface
    centre: np.ndarray  # (3,) m, of that ellipsoid


@dataclass(frozen=True)
class Joint:
    """Two bodies share a point. `laws` gives the moment on the child about an axis of the parent, "x", "y" or "z", from the angle by which the
    child is turned against the parent, both in radians and N m; an axis without a law is free."""

    parent: str
    child: str
    in_parent: np.ndarray  # (3,) m
    in_child: np.ndarray
    laws: dict[str, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)
    rub: float = 0.0  # N m, friction: the joints of the limbs are set to hold 1 g

    def torque(self, axis: str, angle: float | np.ndarray) -> np.ndarray:
        law = self.laws.get(axis)
        return law(np.asarray(angle, float)) if law else np.zeros(np.shape(angle))


def turn(axis: str, angle: float) -> np.ndarray:
    """(3, 3) by an angle in radians about "x", "y" or "z"."""
    c, s, i = np.cos(angle), np.sin(angle), "xyz".index(axis)
    R, (j, k) = np.eye(3), ((i + 1) % 3, (i + 2) % 3)
    R[j, j], R[j, k], R[k, j], R[k, k] = c, -s, s, c
    return R


# Table 33: weight, lb; main moments of inertia, lb s^2 in; yaw, pitch and roll of their axes, degrees. Table 34: half axes and centre, in
_BODIES = {
    "pelvis": (44.460, (2.4575, 1.2969, 1.2080), (-1.05, 52.68, 180.0), (5.0, 7.185, 4.8), (-1.0, 0.0, 0.0)),
    "abdomen": (4.890, (0.0612, 0.0593, 0.0205), (-11.08, 4.22, 180.0), (4.775, 6.5, 4.0), (1.0, 0.0, -1.0)),
    "chest": (38.630, (2.6203, 2.0517, 1.7336), (0.0, 4.99, 180.0), (4.825, 6.5, 7.785), (0.0, 0.0, 0.0)),
    "neck": (2.680, (0.0254, 0.0257, 0.0084), (0.0, 0.0, 180.0), (1.675, 1.675, 3.0), (0.0, 0.0, 0.0)),
    "head": (9.921, (0.1408, 0.2128, 0.1956), (0.0, -26.58, 180.0), (4.25, 2.875, 4.0), (0.0, 0.0, 0.0)),
    "thigh_r": (13.713, (0.6086, 0.5934, 0.1068), (0.0, 4.13, 180.0), (2.95, 3.05, 7.285), (0.0, 0.0, 0.0)),
    "shin_r": (7.237, (0.6708, 0.6745, 0.0397), (0.0, -1.90, 180.0), (2.165, 2.05, 9.75), (0.0, 0.0, 2.0)),
    "foot_r": (2.756, (0.0067, 0.0524, 0.0491), (-2.69, -9.23, -158.0), (4.9, 1.675, 1.675), (0.0, 0.0, 0.0)),
    "arm_r": (4.597, (0.1025, 0.0997, 0.0110), (0.0, -1.31, 180.0), (1.9, 1.8, 6.0), (0.0, 0.0, -1.0)),
    "forearm_r": (3.800, (0.1191, 0.1128, 0.0069), (0.0, 1.31, 180.0), (1.775, 1.775, 5.8), (0.0, 0.0, 0.0)),
    "hand_r": (1.290, (0.0115, 0.0093, 0.0036), (-2.35, -31.09, -175.60), (1.0, 1.87, 3.65), (0.0, 0.0, 0.0)),
}

# Table 35: the place of the joint in the parent and in the child, in
_JOINTS = {
    "lower_back": ("pelvis", "abdomen", (-2.15, 0.0, -1.66), (-0.35, 0.0, 2.56)),
    "upper_back": ("abdomen", "chest", (-0.35, 0.0, -2.56), (-0.89, 0.0, 5.85)),
    "neck": ("chest", "neck", (0.0, 0.0, -5.96), (0.0, 0.0, 2.76)),
    "head": ("neck", "head", (0.0, 0.0, -2.84), (-0.55, 0.0, 2.0)),
    "hip_r": ("pelvis", "thigh_r", (-0.11, 3.15, 1.24), (0.0, 0.0, -9.96)),
    "knee_r": ("thigh_r", "shin_r", (0.0, 0.0, 6.56), (-0.2, 0.0, -6.74)),
    "ankle_r": ("shin_r", "foot_r", (-0.2, 0.0, 9.65), (-2.12, 0.0, -1.54)),
    "shoulder_r": ("chest", "arm_r", (-0.88, 7.38, -2.66), (0.0, 0.0, -5.43)),
    "elbow_r": ("arm_r", "forearm_r", (0.0, 0.0, 4.94), (0.0, 0.0, -3.67)),
    "wrist_r": ("forearm_r", "hand_r", (0.0, 0.0, 6.07), (-0.3, 0.0, -2.13)),
}


def _spring(ahead: float, back: float, hard: float) -> Callable:
    """So many in lb per degree one way and the other. Beyond `hard` degrees every ten degrees add twice as much as the ten before."""
    end = np.arange(0.0, 181.0, 10.0)
    steps = np.where(end[1:] <= hard, 1.0, 2.0 ** ((end[1:] - hard) / 10))
    bent = np.concatenate([[0.0], np.cumsum(10.0 * steps)])
    return _law(np.r_[-end[:0:-1], end], np.r_[-back * bent[:0:-1], ahead * bent])


def _bends(ahead: tuple[float, float], back: tuple[float, float]) -> Callable:
    """So many N m per radian and per cube of it, one way and the other."""
    a = np.radians(np.arange(-180.0, 181.0, 4.0))
    moment = np.where(a > 0, ahead[0] * a + ahead[1] * a**3, back[0] * a + back[1] * a**3)
    return _law(np.degrees(a), moment / IN_LB)


def _stops(low: float, high: float, square: float, cube: float = 0.0, linear: float = 0.0) -> Callable:
    """Free from `low` to `high` degrees, then a polynomial of the way beyond."""
    over = np.linspace(0.0, 60.0, 61)
    moment = linear * over + square * over**2 + cube * over**3
    return _law(np.r_[low - over[::-1], high + over], np.r_[-moment[::-1], moment])


def _law(degrees: np.ndarray, in_lb: np.ndarray) -> Callable:
    angle, moment = np.radians(degrees), in_lb * IN_LB
    return lambda a: -np.interp(a, angle, moment)


# Table 45, the seated hip: from straight ahead, in lb at every ten degrees up, down, inwards and outwards. Upwards it is the later hip, whose
# thigh meets a stop: a cube through the 150 lb ft that 49 CFR 572.35(c) wants at 45 degrees
_HIP = {
    "up": tuple(1800 * (degrees / 45) ** 3 for degrees in range(0, 120, 10)),
    "down": (0, 7, 22, 52, 112, 232, 472, 952, 1910, 3830, 7670, 15400),
    "in": (0, 17, 51, 119, 255, 527, 1070, 2160, 4340, 8690, 17400, 34900),
    "out": (0, 7, 13, 18, 23, 33, 53, 93, 173, 333, 653, 1290),
}


def _hip(minus: str, plus: str, middle: float) -> Callable:
    end = np.arange(0.0, 111.0, 10.0)
    return _law(np.r_[-end[:0:-1], end] + middle, np.r_[-np.array(_HIP[minus][:0:-1], float), _HIP[plus]])


# Tables 38 to 45. The shoulder's polynomials are in in lb per radian there. The report has the bending of neck and spine twice as stiff as it was
# measured, because it makes two joints out of one piece of rubber. But a cable pulled at the top, and the moment is that at the base: this bends
# only the lower joint, so each of the two is as stiff as measured. What twists goes through both. The head's joint nods as the pendulum of
# 49 CFR 572.33 wants it, which the later report shows as well, and the neck's back as that measured it
_RAD = np.pi / 180
_LAWS = {
    "lower_back": {"y": _spring(230, 150, 90), "x": _spring(340, 340, 90), "z": _spring(34.38, 34.38, 180)},
    "upper_back": {"y": _spring(230, 150, 90), "x": _spring(340, 340, 90), "z": _spring(34.38, 34.38, 180)},
    "neck": {"y": _spring(35, 20, 120), "x": _spring(30, 30, 120), "z": _spring(15, 15, 180)},
    "head": {"y": _bends((34.0, 215.0), (30.0, 28.0)), "x": _spring(30, 30, 120), "z": _spring(15, 15, 180)},
    "hip_r": {"y": _hip("up", "down", -90.0), "z": _hip("out", "in", 0.0), "x": _stops(-55, 55, 75, 75, 7.5)},
    "knee_r": {"y": _stops(55 - 48.9, 55 + 48.9, 2.32)},
    "ankle_r": {"y": _stops(10 - 30, 10 + 30, 6.69), "z": _stops(-27, 27, 10, 10, 1)},
    "shoulder_r": {
        "y": _stops(-90 - 68, -90 + 151, 87900 * _RAD**2),
        "z": _stops(-111, 0, 2470 * _RAD**2, 17600 * _RAD**3),
        "x": _stops(-125, 125, 100, 100),
    },
    "elbow_r": {"y": _stops(-62.5 - 65.3, -62.5 + 65.3, 4.65), "z": _stops(-52, 52, 20, 20)},
    "wrist_r": {"y": _stops(-15 - 55.5, -15 + 55.5, 4.32, 0.143)},
}


def _body(row: tuple, side: float) -> Body:
    pounds, moments, axes, half, centre = row
    yaw, pitch, roll = np.radians(axes)
    main = turn("z", yaw) @ turn("y", pitch) @ turn("x", roll)
    mirror = OWN * [1.0, side, 1.0]
    inertia = mirror[:, None] * (main * moments @ main.T) * mirror * IN_LB_S2
    return Body(pounds * POUND, inertia, np.array(half) * INCH, np.array(centre) * mirror * INCH)


def _mirrored(laws: dict[str, Callable]) -> dict[str, Callable]:
    """Of a left limb: the turns about x and z go the other way."""
    return {axis: law if axis == "y" else (lambda a, law=law: -law(-a)) for axis, law in laws.items()}


def _both(name: str) -> list[tuple[str, float]]:
    return [(name, 1.0), (name[:-1] + "l", -1.0)] if name.endswith("_r") else [(name, 1.0)]


BODIES: dict[str, Body] = {n: _body(row, side) for name, row in _BODIES.items() for n, side in _both(name)}


def _rub(name: str) -> float:
    """What the limb below this joint pulls on it when it is stretched out level."""
    moment, reach = 0.0, 0.0
    for joint in _LIMBS[_LIMBS.index(name) :]:
        _, child, there, here = _JOINTS[joint]
        reach += abs(here[2]) * INCH if joint == name else (abs(there[2]) + abs(here[2])) * INCH
        moment += BODIES[child].kg * GRAVITY * reach
        if joint in ("ankle_r", "wrist_r"):
            return moment
    raise KeyError(name)


def _joint(name: str, side: float) -> Joint:
    parent, child, there, here = _JOINTS[name]
    if side < 0:
        parent, child = (body[:-1] + "l" if body.endswith("_r") else body for body in (parent, child))
    mirror = OWN * [1.0, side, 1.0] * INCH
    laws = _LAWS[name] if side > 0 else _mirrored(_LAWS[name])
    rub = _rub(name) if name in _LIMBS else 0.0
    return Joint(parent, child, np.array(there) * mirror, np.array(here) * mirror, laws, rub)


_LIMBS = ["hip_r", "knee_r", "ankle_r", "shoulder_r", "elbow_r", "wrist_r"]
JOINTS: dict[str, Joint] = {n: _joint(name, side) for name in _JOINTS for n, side in _both(name)}

# Of critical damping: the neck with a weight on it swung out like that when it was bent to any side (table 8, 0.20 to 0.22). The spine is of rubber
# as well, and nobody measured it: it is taken like the neck. What the neck loses when it nods is that of the pendulum, N m s/rad
RUBBER = 0.20
_NODS = {"neck": 5.6, "head": 0.25}
_COLUMNS = (("lower_back", "upper_back"), ("neck", "head"))

HIP = JOINTS["hip_r"].in_parent * [1.0, 0.0, 1.0]  # m, between the two hips, in the frame of the pelvis


def assemble(turns: dict[str, np.ndarray], hip: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Where every body is, as (3, 3) and (3,), from how each one is turned in the room and from the place between the hips.
    A body that is not named is not turned."""
    pelvis = np.asarray(turns.get("pelvis", np.eye(3)))
    placed = {"pelvis": (pelvis, np.asarray(hip, float) - pelvis @ HIP)}
    for joint in JOINTS.values():
        R, p = placed[joint.parent]
        own = np.asarray(turns.get(joint.child, np.eye(3)))
        placed[joint.child] = (own, p + R @ joint.in_parent - own @ joint.in_child)
    return placed


def losses(name: str) -> dict[str, float]:
    """N m s/rad about each axis of a joint in the spine or the neck. Two joints in a row carry what stands on them, and swing out as measured."""
    column = next(both for both in _COLUMNS if name in both)
    placed, first = assemble({}, np.zeros(3)), JOINTS[column[0]]
    base, above = placed[first.parent][1] + first.in_parent, {first.child}
    for joint in JOINTS.values():  # a parent comes before its children
        if joint.parent in above:
            above.add(joint.child)
    made = {}
    for k, axis in enumerate("xyz"):
        weight = 0.0
        for body in above:
            r = placed[body][1] - base
            weight += BODIES[body].inertia[k, k] + BODIES[body].kg * (r @ r - r[k] ** 2)
        both = 1 / sum(1 / _stiff(JOINTS[joint], axis) for joint in column)
        made[axis] = 2 * RUBBER * float(np.sqrt(weight / both)) * _stiff(JOINTS[name], axis)
    return made | ({"y": _NODS[name]} if name in _NODS else {})


def _stiff(joint: Joint, axis: str, reach: float = 0.05) -> float:
    """N m/rad near its rest, the mean of both ways."""
    return float(joint.torque(axis, -reach) - joint.torque(axis, reach)) / (2 * reach)
