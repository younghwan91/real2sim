"""What holds a rider before anything happens, so that he stays where he was seated: the cushion, the back rest that he leans on, and his spine.

Each part of a seat is a layer of foam in which he lies equally deep everywhere. How hard the two are, and how much the cushion holds him back by rubbing,
follow from three balances: up and down, along the car, and about its left. Nobody has to choose them. Neck and spine then give at rest what the bodies
above each joint ask of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Refused
from ..contract.geom import GRAVITY
from .hybrid3 import BODIES, JOINTS
from .layer import pushes
from .seating import Placed

SPINE = ("lower_back", "upper_back", "neck", "head")
RUBS = 0.4  # N per N, cloth on the cover of a seat
Shape = tuple[np.ndarray, np.ndarray]  # corners (N, 3) in m, and facets (F, 4)


@dataclass(frozen=True)
class Rest:
    cushion: float  # N/m of each facet of the cushion at first, see `layer`
    back: float
    rubbing: float  # N along the car, from the cushion
    holds: dict[str, float]  # joint of neck or spine -> N m about y with which it turns what it carries


def at_rest(at: Placed, corners: dict[str, np.ndarray], cushion: Shape, back: Shape, deep: float) -> Rest:
    """`corners`: per body the places (N, 3) that may lie in the foam, `deep` m thick."""
    loads = [{body: pushes(x, *part, deep) for body, x in corners.items()} for part in (cushion, back)]
    sums = np.array([_whole(corners, load) for load in loads])
    under = np.concatenate([load[:, 2] for load in loads[0].values()])
    height = float(under @ np.concatenate([x[:, 2] for x in corners.values()]) / max(under.sum(), 1e-9))
    kg = sum(body.kg for body in BODIES.values())
    weight = np.array([0.0, -kg * GRAVITY, sum(body.kg * at[name][1][0] for name, body in BODIES.items()) * GRAVITY])
    asks = np.stack([*sums, [1.0, 0.0, height]], 1)
    if abs(np.linalg.det(asks)) < 1e-9:
        raise Refused("not_seated", "a rider does not touch both the cushion and the back rest of the seat")
    hard, soft, rubbing = np.linalg.solve(asks, -weight)
    if min(hard, soft) <= 0 or abs(rubbing) > RUBS * hard * sums[0, 1]:
        raise Refused(
            "not_seated",
            f"nothing holds this rider: cushion {hard:.2f}, back rest {soft:.2f} N/m of each facet, rubbing {rubbing:.0f} N",
        )
    holds = {}
    for name in SPINE:
        joint, turns = JOINTS[name], 0.0
        R, p = at[joint.parent]
        place = p + R @ joint.in_parent
        for body in _above(joint.child):
            turns += BODIES[body].kg * GRAVITY * (at[body][1] - place)[0]
            for share, load in zip((hard, soft), loads):
                if body in load:
                    turns += share * _about(corners[body] - place, load[body])
        holds[name] = -float(turns)
    return Rest(float(hard), float(soft), float(rubbing), holds)


def _whole(corners: dict[str, np.ndarray], load: dict[str, np.ndarray]) -> np.ndarray:
    """N along x and up, and N m about y."""
    force = sum(its.sum(0) for its in load.values())
    return np.array([force[0], force[2], sum(_about(corners[body], its) for body, its in load.items())])


def _about(places: np.ndarray, forces: np.ndarray) -> float:
    return float((places[:, 2] * forces[:, 0] - places[:, 0] * forces[:, 2]).sum())


def _above(child: str) -> list[str]:
    """It and all that hangs on it."""
    its = [child]
    for joint in JOINTS.values():  # a parent comes before its children
        if joint.parent in its:
            its.append(joint.child)
    return its
