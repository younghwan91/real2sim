"""What happens in the drawn example, from what is known about the drawing: nobody has to find it, so it is the same on every computer."""

from __future__ import annotations

import cv2
import numpy as np

from ...contract import Poses, geom
from ...intake.event import Event, Thing
from ...intake.film import Film
from ...synth.truth import Truth

MOVES_M, TURNS = 0.0005, 0.005  # a thing that is so far from where it was, or turned by so many radians, has moved
MARGIN = 1  # pictures between any motion and those that are called still


def event(truth: Truth, seen: Film) -> Event:
    """As the finder would say it if it always found everything."""
    masks, poses, assets = (truth.load(name) for name in ("masks", "poses", "assets"))
    height, width = seen.small.shape[1:3]
    count, things = len(seen.small), []
    for asset in assets.items:
        if asset.role not in ("dynamic", "driver"):
            continue
        shown = (
            cv2.resize(masks.mask(asset.id)[0].astype(np.float32), (width, height), interpolation=cv2.INTER_AREA) > 0.5
        )
        colour = np.median(seen.small[0][shown], 0)
        first, last = _moves(poses, asset.id) if asset.role == "dynamic" else (0, count)
        things.append(Thing(asset.role, colour, 0, shown, first, last, "rests", paints=[colour]))
    things.sort(key=lambda thing: (thing.role != "driver", thing.first))
    pushed = [thing for thing in things if thing.role == "dynamic"]
    begin, end = min(thing.first for thing in pushed), max(thing.last for thing in pushed)
    return Event(things, still=(0, begin - MARGIN), end=end, count=count, rest=(end + MARGIN, count), left_out=[])


def known_size(truth: Truth) -> list[float]:
    """Of each of the blocks: nobody can measure what was drawn."""
    return next(asset.collision[0].size for asset in truth.load("assets").items if asset.role == "dynamic")


def _moves(poses: Poses, name: str) -> tuple[int, int]:
    """The first picture in which it is not where it was at first, and the one from which on it is where it is at last."""
    pos, quat = poses.pos[name], poses.quat[name]

    def away(other: int) -> np.ndarray:
        far = np.linalg.norm(pos - pos[other], axis=1) > MOVES_M
        return np.flatnonzero(far | (geom.quat_angle(quat, quat[other]) > TURNS))

    return int(away(0)[0]), int(away(-1)[-1]) + 1
