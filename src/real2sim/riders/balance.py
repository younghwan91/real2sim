"""What holds a rider before anything happens, so that he stays where he was seated: the cushion, the back rest that he leans on, and his spine.

A seat is a layer of one foam. How hard that is, how deep he leans into the back rest, and how much the cushion holds him back by rubbing, follow from three
balances: up and down, along the car, and about its left. Nobody has to choose them. Neck and spine then give at rest what the bodies above each joint ask of
it.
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
TRIES = 16  # halvings of how deep he leans
Shape = tuple[np.ndarray, np.ndarray]  # corners (N, 3) in m, and facets (F, 4)


@dataclass(frozen=True)
class Rest:
    foam: float  # N/m of each facet of the seat at first, see `layer`
    back: float  # m, how thick the layer before the back rest is, so that he leans on it as hard as he has to
    rubbing: float  # N along the car, from the cushion
    holds: dict[str, float]  # joint of neck or spine -> N m about y with which it turns what it carries


def at_rest(at: Placed, corners: dict[str, np.ndarray], cushion: Shape, back: Shape, deep: float) -> Rest:
    """`corners`: per body the places (N, 3) that may lie in the foam, `deep` m thick."""
    under = _loads(corners, cushion, deep)
    lifts = np.concatenate([load[:, 2] for load in under.values()])
    height = float(lifts @ np.concatenate([x[:, 2] for x in corners.values()]) / max(lifts.sum(), 1e-9))
    kg = sum(body.kg for body in BODIES.values())
    weighs = GRAVITY * np.array([0.0, -kg, sum(body.kg * at[name][1][0] for name, body in BODIES.items())])

    def leaning(thick: float) -> tuple[float, float, float, dict[str, np.ndarray]]:
        """Foam and rubbing that balance all but the turning, by how much this is off, and how the back rest pushes at 1 N/m."""
        behind = _loads(corners, back, thick)
        x, z, turns = _whole(corners, under) + _whole(corners, behind)
        foam = -weighs[1] / z if z > 0 else np.inf
        return foam, -foam * x, foam * turns - foam * x * height + weighs[2], behind

    thin, thick = 0.0, deep
    if lifts.sum() <= 0 or leaning(thin)[2] * leaning(thick)[2] >= 0:
        raise Refused(
            "not_seated", "a rider does not rest on the cushion and the back rest of his seat, or falls off them"
        )
    falls = np.sign(leaning(thin)[2])
    for _ in range(TRIES):
        middle = (thin + thick) / 2
        if np.sign(leaning(middle)[2]) == falls:
            thin = middle
        else:
            thick = middle
    foam, rubbing, _, behind = leaning(thick)
    if abs(rubbing) > RUBS * foam * _whole(corners, under)[1]:
        raise Refused("not_seated", f"a rider slides off his seat: it would have to hold him with {abs(rubbing):.0f} N")
    holds = {}
    for name in SPINE:
        joint, turns = JOINTS[name], 0.0
        R, p = at[joint.parent]
        place = p + R @ joint.in_parent
        for body in _above(joint.child):
            turns += BODIES[body].kg * GRAVITY * (at[body][1] - place)[0]
            for load in (under, behind):
                if body in load:
                    turns += foam * _about(corners[body] - place, load[body])
        holds[name] = -float(turns)
    return Rest(float(foam), float(thick), float(rubbing), holds)


def _loads(corners: dict[str, np.ndarray], part: Shape, thick: float) -> dict[str, np.ndarray]:
    return {body: pushes(x, *part, thick) if thick > 0 else np.zeros_like(x) for body, x in corners.items()}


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
