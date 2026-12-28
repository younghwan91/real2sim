"""Where the film shows the car: up to the first touch from its model, later from the way its undamaged tail takes through the pictures.

Nothing of this reaches an engine. It only says which pixels show the hall. The car drives to the right in the picture.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ...contract import Camera, Impact, Refused, Structure, geom
from ...softshape import raster

MARGIN = 5  # px that the car's outline is grown by: it is a pixel or two off, and its edge is blurred
TAIL = 0.45  # share of the car's length, from its rear end, that no frontal crash bends
STEP = 1.5  # px by which a followed point may miss the common motion
AWRY = 2.5  # px by which a mark's own way may differ from that of the whole car: it is nearer or farther
ROOF = 0.2  # m below its highest point to which a car's roof reaches
CRUSH = 0.7  # m, how far the front end can be pushed back; there the car may be anywhere
WHEEL = 0.2, 0.15  # m: up to this height there are only wheels, and they are pushed back by less than this


def view(camera: Camera, vertices: np.ndarray, faces: np.ndarray) -> raster.Seen:
    """What each pixel shows of a mesh. The lens may bend: what it bends is put into the places of the vertices."""
    inside = geom.transform(geom.invert(camera.T()), vertices)
    flat = geom.distort(inside[:, :2] / inside[:, 2:], camera.dist)
    straight = replace(camera, dist=np.zeros(5), T_world_cam=np.eye(4))
    return raster.look(np.column_stack([flat * inside[:, 2:], inside[:, 2]]), faces, straight)


@dataclass(frozen=True)
class Hull:
    """The parts of a car that are seen from outside, as triangles."""

    nodes: np.ndarray  # (N,) rows of `Structure.nodes`
    faces: np.ndarray  # (F, 3) rows of `nodes`
    part: np.ndarray  # (F,) rows of `Structure.parts`

    @classmethod
    def of(cls, structure: Structure, gone: Sequence[str] = ()) -> Hull:
        """`gone`: names of parts that the model has and the filmed car does not show, such as a window that is lowered."""
        rows = [i for i, part in enumerate(structure.parts) if part.outside and part.name not in gone]
        corners, owner = structure.faces(rows)
        faces = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])
        part = np.concatenate([owner, owner])
        whole = (faces != np.roll(faces, 1, axis=1)).all(1)
        nodes, faces = np.unique(faces[whole], return_inverse=True)
        return cls(nodes, faces.reshape(-1, 3), part[whole])


@dataclass(frozen=True)
class Outline:
    car: np.ndarray  # (H, W) the pixels that show the car, grown by MARGIN and by what is fixed on its roof
    tail_end: int  # px, the column where its undamaged rear part ends
    metre: float  # px of a metre at its distance

    @classmethod
    def at(cls, camera: Camera, structure: Structure, impact: Impact, hull: Hull, t: float, above_m: float) -> Outline:
        """At a clip time up to the first touch. `above_m`: so high over its roof something is fixed on it."""
        shown = view(camera, impact.before(structure, float(impact.since(t)))[hull.nodes], hull.faces)
        on = _without_holes(shown.face >= 0)
        if not on.any():
            raise Refused("no_car", f"the camera does not see the car at {t:.3f} s")
        metre = camera.K[0, 0] / float(np.median(shown.depth[shown.face >= 0]))
        high = structure.nodes[hull.nodes, 2]
        roof = (shown.face >= 0) & (high > high.max() - ROOF)[hull.faces].all(1)[shown.face]
        load = cv2.dilate(roof.astype(np.uint8), np.ones((round(above_m * metre) + 1, 1), np.uint8), anchor=(0, 0))
        car = cv2.dilate(load | on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MARGIN + 1,) * 2)) > 0
        own = structure.nodes[hull.nodes, 0]
        behind = (own < own.min() + TAIL * np.ptp(own))[hull.faces].all(1)
        columns = np.flatnonzero(((shown.face >= 0) & behind[shown.face]).any(0))
        return cls(car, int(columns.max()) if len(columns) else 0, metre)

    def before(self, metres: float) -> np.ndarray:
        """(H, W) the pixels that showed the car when it still had to go so far."""
        back = np.float32([[1, 0, -metres * self.metre], [0, 1, 0]])
        return (
            cv2.warpAffine(self.car.astype(np.uint8), back, self.car.shape[::-1], borderMode=cv2.BORDER_REPLICATE) > 0
        )

    def tail(self) -> np.ndarray:
        return self.car & (np.arange(self.car.shape[1]) <= self.tail_end)

    def passed(self, maps: Sequence[np.ndarray]) -> np.ndarray:
        """(H, W) what all pictures with these maps from the first touch, see `way`, show of the hall: behind the tail, under the car and
        before it. Above it there is smoke by then."""
        height, width = self.car.shape
        front = self.car & ~self.tail()
        low = np.arange(height)[:, None] > np.nonzero(self.car)[0].max() - WHEEL[0] * self.metre
        reach = _to_the_left(front & ~low, CRUSH * self.metre) | _to_the_left(front & low, WHEEL[1] * self.metre)
        free = np.ones_like(self.car)
        for to in maps:
            car = cv2.warpAffine((self.car | reach).astype(np.uint8), to, (width, height)) > 0
            rows = np.nonzero(car)[0]
            down = np.arange(height)[:, None]
            behind = ~np.maximum.accumulate(car, axis=1) & (down >= rows.min())
            free &= behind | (~car & (down > np.median(rows)))
        return free


def _without_holes(mask: np.ndarray) -> np.ndarray:
    """Through a window that is down one sees the cabin, and in it dummies, bags and a wheel that the model does not have."""
    rim, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros(mask.shape, np.uint8), rim, -1, 1, cv2.FILLED) > 0


def _to_the_left(mask: np.ndarray, pixels: float) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((1, round(pixels) + 1), np.uint8), anchor=(0, 0)) > 0


def marks(film: np.ndarray, mask: np.ndarray, f: int, before: int, ran: float) -> np.ndarray:
    """(N, 1, 2) px: marks on the car in the picture f, inside `mask` (H, W). The mirror image of a lamp in a flat pane stands out more, but it
    stays where it is; so only what has run as the car had to since the picture `before` counts: by `ran` px to the right."""
    first, now = (cv2.cvtColor(np.asarray(film[k]), cv2.COLOR_RGB2GRAY) for k in (before, f))
    inside = cv2.erode(mask.astype(np.uint8), np.ones((19, 19)))
    found = cv2.goodFeaturesToTrack(now, 2000, 0.01, 7, mask=inside)
    if found is None:
        raise Refused("nothing_to_follow", f"the car's tail has no marks in picture {f}")
    then, seen = _tracked(now, first, found, found - np.float32([ran, 0]))
    along = (found - then)[:, 0] - [ran, 0]
    found = found[seen & (np.abs(along) < AWRY).all(1)][:600]
    if len(found) < 12:
        raise Refused("nothing_to_follow", f"{len(found)} marks on the car's tail go with it up to picture {f}")
    return found


def way(film: np.ndarray, start: np.ndarray, first: int, last: int) -> np.ndarray:
    """(|last - first| + 1, 2, 3) similarity maps from the picture `first` to every one up to `last`, which may come before it, of what has the
    `marks` `start` there. Mirror images of lamps slide over the paint while the car goes; stickers do not, and most of the marks agree."""
    grey = lambda f: cv2.cvtColor(np.asarray(film[f]), cv2.COLOR_RGB2GRAY)
    begin = grey(first)
    maps = [np.eye(2, 3), np.eye(2, 3)]
    step = 1 if last >= first else -1
    for f in range(first + step, last + step, step):
        guess = cv2.transform(start, 2 * maps[-1] - maps[-2]).astype(np.float32)  # it goes on as in the last step
        at, kept = _tracked(begin, grey(f), start, guess)
        fit, agrees = cv2.estimateAffinePartial2D(start[kept], at[kept], ransacReprojThreshold=STEP)
        if fit is None or agrees.sum() < 8:
            raise Refused("lost_the_car", f"its tail cannot be followed from picture {f - step} to the next")
        maps.append(fit)
    return np.stack(maps[1:])


def _tracked(begin: np.ndarray, end: np.ndarray, start: np.ndarray, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(N, 1, 2) where these places of one picture are in another, and (N,) whether they were found."""
    flags = {"flags": cv2.OPTFLOW_USE_INITIAL_FLOW, "winSize": (21, 21), "maxLevel": 2}
    at, found, _ = cv2.calcOpticalFlowPyrLK(begin, end, start, guess.astype(np.float32), **flags)
    return at, found[:, 0] > 0
