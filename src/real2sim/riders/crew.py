"""Who sits where in this car, how their belts run and where the bags wait: everything before the first touch, in the own frame of the car."""

from __future__ import annotations

import re
from dataclasses import dataclass, fields, replace

import numpy as np

from ..contract import Refused, Structure
from . import belt, model
from .bag import Sewn, driver_bag, passenger_bag
from .cabin import rows
from .dressed import DRIVER, PASSENGER, Outfit
from .hybrid3 import JOINTS
from .numbers import Numbers
from .seating import Placed, Seated, posture

STEP = 0.012  # m, edges of the cloth of the bags
REEL = 0.06  # m of the belt at its ring that are a spring
BESIDE = 0.12  # m around an elbow, ahead and up, where the door may be in its way
RIM = 72.0  # degrees from the top of the wheel to either hand, as the pictures before the touch and the photographs show them


@dataclass
class Member:
    name: str  # "driver" or "passenger"
    side: int  # +1 left, -1 right
    at: Placed
    outfit: Outfit
    shoulder: belt.Strip  # from the ring at the pillar to the buckle; the first 6 cm are the reel's
    lap: belt.Strip  # and from there to the outer anchor
    bag: Sewn
    bag_place: np.ndarray  # (4, 4) from the bag's own frame to the car's
    bag_piece: str  # what of the cabin holds it
    cell: np.ndarray  # (2, 3) m, both ends of the load cell that sits on the shoulder belt
    roof: np.ndarray  # (3,) m, where the tape that holds it up sticks to the roof
    holds: dict[str, np.ndarray]  # hand -> (3,) m, the middle of the rim that lies in it

    def ends(self) -> np.ndarray:
        """(2,) the corners of the shoulder belt nearest to both ends of its load cell."""
        return np.linalg.norm(self.shoulder.x[:, None] - self.cell, axis=2).argmin(0)


def crew(car: Structure, seated: dict[str, dict], numbers: Numbers) -> list[Member]:
    """`seated`: for "driver" and "passenger" what `Seated` asks, but for the hands; and of the load cell on the shoulder belt `cell`, m from the
    ring along the belt, `axis`, (3,) towards its front end, and `roof`, (3,) m, where the tape sticks that holds it up."""
    asked = {field.name for field in fields(Seated)} - {"hands", "room"} | {"cell", "axis", "roof"}
    for name in ("driver", "passenger"):
        if missing := asked - set(seated.get(name, ())):
            raise Refused(
                "not_seated", f"the recipe has to say of the {name} before the touch: {', '.join(sorted(missing))}"
            )
    wheel = steering_wheel(car)
    members = []
    for name, side, outfit in (("driver", 1, DRIVER), ("passenger", -1, PASSENGER)):
        hands = tuple(wheel.on_rim(side_ * RIM) for side_ in (-1, 1)) if name == "driver" else None
        holds = {} if hands is None else dict(zip(("hand_r", "hand_l"), hands))
        its = seated[name]
        sits = Seated(**{k: v for k, v in its.items() if k not in ("cell", "axis", "roof")}, hands=hands)
        at = posture(replace(sits, room=_room(car, posture(sits), side)))
        hip = np.array(its["hip"])
        chest_turn, chest = at["chest"]
        solid = model.body_solid(at)
        ring = _middle(car, r"seatbeltbpillarbrktslide", side) + [0.012, -0.028 * side, 0.0]
        buckle, anchor = hip + [-0.045, -0.215 * side, -0.055], hip + [-0.20, 0.235 * side, -0.17]
        over = [chest + chest_turn @ np.array(p) for p in ([0.03, 0.10 * side, 0.20], [0.16, 0, 0])]
        around = [hip + [0.12, -0.10 * side, 0.06], hip + [0.14, 0, 0.07], hip + [0.12, 0.10 * side, 0.06]]
        shoulder = belt.taut(solid, [ring, *over, buckle], 0.004, 90)
        lap = belt.taut(solid, [buckle, *around, anchor], 0.004, 84)
        bag, place = (
            (_in_wheel(car, wheel, numbers), "wheel") if name == "driver" else (_in_dash(car, numbers), "dashboard")
        )
        belts = belt.strip(solid, shoulder, model.LIES, REEL), belt.strip(solid, lap, model.LIES)
        middles = belts[0].x.reshape(-1, 5, 3).mean(1)
        row = int(np.argmin(np.abs(np.linalg.norm(middles - ring, axis=1) - its["cell"])))
        axis = np.array(its["axis"], float) / np.linalg.norm(its["axis"])
        cell = (
            middles[row] + model.CELL_RADIUS * _up(belts[0], row, chest) + np.outer([0.5, -0.5], model.CELL_LONG * axis)
        )
        members.append(Member(name, side, at, outfit, *belts, *bag, place, cell, np.array(its["roof"], float), holds))
    return members


def _room(car: Structure, at: Placed, side: int) -> float:
    """m from the middle of the car to the trim of the door beside the outer elbow."""
    R, p = at["arm_l" if side > 0 else "arm_r"]
    elbow = p + R @ JOINTS["elbow_l" if side > 0 else "elbow_r"].in_parent
    x = car.nodes[np.unique(car.shells[rows(car, "door left" if side > 0 else "door right")])]
    near = np.abs(x[:, [0, 2]] - elbow[[0, 2]]).max(1) < BESIDE
    return float(np.abs(x[near, 1]).min(initial=np.inf))


@dataclass(frozen=True)
class Wheel:
    centre: np.ndarray
    up: np.ndarray  # towards the top of the rim
    ahead: np.ndarray  # along the column, away from the driver
    radius: float

    def on_rim(self, degrees: float) -> np.ndarray:
        """From the top, positive to the driver's left."""
        a = np.radians(degrees)
        return self.centre + self.radius * (np.cos(a) * self.up + np.sin(a) * np.array([0, 1.0, 0]))


def steering_wheel(car: Structure) -> Wheel:
    """A circle through the rim of the wheel."""
    x = car.nodes[np.unique(car.shells[rows(car, "wheel")])].astype(float)
    if not len(x):
        raise Refused("no_wheel", "this car has no steering wheel by a name that is known")
    centre, ahead = x.mean(0), np.array([0.92, 0.0, -0.38])
    for _ in range(10):
        up = np.cross(ahead, [0, 1.0, 0])
        up *= np.sign(up[2]) / np.linalg.norm(up)
        flat = np.stack([(x - centre) @ up, x[:, 1] - centre[1]], 1)
        out = np.hypot(*flat.T)
        rim = out > 0.155
        fit = np.linalg.lstsq(np.c_[2 * flat[rim], np.ones(rim.sum())], (flat[rim] ** 2).sum(1), rcond=None)[0]
        centre = centre + fit[0] * up + fit[1] * np.array([0, 1.0, 0])
        ring = x[rim]
        ahead = np.linalg.svd(ring - ring.mean(0))[2][2]
        ahead *= np.sign(ahead[0])
        centre = centre + ahead * ((ring.mean(0) - centre) @ ahead)
    up = np.cross(ahead, [0, 1.0, 0])
    return Wheel(
        centre, up * np.sign(up[2]) / np.linalg.norm(up), ahead, float(np.sqrt(fit[2] + fit[0] ** 2 + fit[1] ** 2))
    )


def _in_wheel(car: Structure, wheel: Wheel, numbers: Numbers) -> tuple[Sewn, np.ndarray]:
    """On the hub, facing the driver."""
    hub = car.nodes[np.unique(car.shells[_named(car, r"steeringcolmairbagcover")])].astype(float)
    lift = float(((hub - wheel.centre) @ -wheel.ahead).max()) + 0.004
    place = np.eye(4)
    place[:3, :3] = np.stack([np.cross(wheel.up, -wheel.ahead), wheel.up, -wheel.ahead], 1)
    place[:3, 3] = wheel.centre - lift * wheel.ahead
    return driver_bag(numbers.driver_litres, STEP), place


def _in_dash(car: Structure, numbers: Numbers) -> tuple[Sewn, np.ndarray]:
    """On the lid in the top of the dashboard, 4 cm back from its middle, where it does not touch the windscreen. The bag's x runs towards the
    passenger."""
    lid = car.nodes[np.unique(car.shells[_named(car, r"dashairbagframe")])].astype(float)
    under = car.nodes[np.unique(car.shells[_named(car, r"dash(uppermain|main)")])].astype(float)
    middle = lid.mean(0) - [0.04, 0, 0]
    near = under[np.hypot(under[:, 0] - middle[0], under[:, 1] - middle[1]) < 0.17]
    place = np.eye(4)
    place[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    place[:3, 3] = [middle[0], middle[1], max(near[:, 2].max(), lid[:, 2].max()) + 0.004]
    return passenger_bag(numbers.passenger_width, STEP), place


def _up(strip: belt.Strip, row: int, inside: np.ndarray) -> np.ndarray:
    """The way off the belt that leads away from a place inside of the body."""
    corners = strip.x.reshape(-1, 5, 3)
    out = np.cross(corners[row, 4] - corners[row, 0], corners[row + 1, 2] - corners[row, 2])
    return out * np.sign(out @ (corners[row, 2] - inside)) / np.linalg.norm(out)


def _named(car: Structure, pattern: str) -> np.ndarray:
    fits = np.array([bool(re.fullmatch(pattern, part.name)) for part in car.parts])
    its = np.flatnonzero(fits[car.shell_part])
    if not len(its):
        raise Refused("no_such_part", f"this car has no part that is called {pattern}")
    return its


def _middle(car: Structure, pattern: str, side: int) -> np.ndarray:
    x = car.nodes[np.unique(car.shells[_named(car, pattern)])].astype(float)
    x = x[x[:, 1] * side > 0]
    return (x.min(0) + x.max(0)) / 2
