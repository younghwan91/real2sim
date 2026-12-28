"""The car's upper edge against the hall behind it, real and computed: how the bonnet folds, which no target shows, and how the whole car lies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from ...contract import Appearance, Camera, Course, Structure
from .film import carried
from .places import Seen
from .score import Given

Pictures = Callable[[int], np.ndarray]  # (H, W, 3) uint8, picture k of the clip

# levels by which a picture has to differ from the hall: smoke and shadows change the light by less, and no colour
LIGHT, COLOUR = 60, 14
CLEAR = 0.1  # m: so far ahead of the windscreen's foot the edge begins, and so far before the wall it ends
BOX = 0.1  # m to both sides of a target on the roof: the box that it stands on, which the computed car does not have


@dataclass(frozen=True)
class Edges:
    """The upper edge at the moments of `Rules.bonnet_s`, or at those of them that film and course both have."""

    rows: list[int] = field(default_factory=list)  # pictures of the clip
    real: np.ndarray | None = None  # (P, W) px from the top, NaN outside of the columns that are compared
    made: np.ndarray | None = None  # (P, W)
    numbers: dict[str, float | None] = field(default_factory=dict)


def compare(given: Given, seen: Seen, picture: Pictures) -> Edges:
    """How the bonnet folds. The hall behind it is what the first picture shows, before the car has come there."""
    rows, hall = _rows(given, seen), picture(0)
    real, made = np.full((2, len(rows), given.camera.size[0]), np.nan)
    off = []
    for n, k in enumerate(rows):
        t, columns, on_car = float(seen.t[k]), _span(given, seen, k), _on_car(seen, k)
        real[n, columns] = _edge(_differs(picture(k), hall, on_car))[columns]
        made[n, columns] = _edge(silhouette(given.car, given.course, t, given.camera, on_car[1]))[columns]
        off.append((made[n, columns] - real[n, columns]) * _metre(given, t, given.car.rows("hood")))
    return Edges(
        rows, real, made, {"film/bonnet_rms_mm": _rms(off) if len(rows) == len(given.rules.bonnet_s) else None}
    )


def whole(given: Given, seen: Seen, picture: Pictures, empty: Appearance | None) -> dict[str, float | None]:
    """How the whole upper edge lies, from the rear end to the wall, before the `empty` hall: in the last picture before the touch, which is
    the shape of the model and where it was put, and at the moments of the bonnet. Nobody knows without the hall."""
    names = "film/outline_before_mm", "film/outline_rms_mm"
    if empty is None or empty.plate is None:
        return dict.fromkeys(names)
    hall = np.round(empty.camera.to_display(empty.plate) * 255).astype(np.uint8)
    outside = [row for row, part in enumerate(given.car.parts) if part.outside]

    def off(k: int) -> np.ndarray:
        t, on_car = float(seen.t[k]), _on_car(seen, k)
        real = _edge(_differs(picture(k), hall, on_car))
        made = _edge(silhouette(given.car, given.course, t, given.camera, on_car[1]))
        real, made = np.minimum(real, on_car[1]), np.minimum(made, on_car[1])  # beside the car both end there
        metre = _metre(given, t, outside)
        columns = np.arange(len(real))
        there = (np.minimum(real, made) < on_car[1]) & (columns < _span(given, seen, k).stop)
        for x in seen.real_px[k, ~seen.on_side, 0]:
            there &= ~(np.abs(columns - x) < BOX / metre)
        return (made - real)[there] * metre

    before, then = off(np.flatnonzero(seen.t < 0)[-1]), [off(k) for k in _rows(given, seen)]
    return dict(zip(names, (_rms([before]), _rms(then) if len(then) == len(given.rules.bonnet_s) else None)))


def _rows(given: Given, seen: Seen) -> list[int]:
    last = min(seen.t[-1], given.course.t[-1])
    return [int(np.argmin(np.abs(seen.t - t))) for t in given.rules.bonnet_s if t <= last]


def _rms(off: list[np.ndarray]) -> float:
    return float(np.sqrt(np.mean(np.concatenate(off) ** 2))) * 1e3


def _on_car(seen: Seen, k: int) -> np.ndarray:
    """(x, y) px of a place that is the car for certain: the foremost target of the cabin."""
    its = seen.of("cabin")
    its = its[np.isfinite(seen.real_px[k, its, 0])]
    return np.floor(seen.real_px[k, its[seen.start[its, 0].argmax()]]).astype(int)


def silhouette(car: Structure, course: Course, t: float, camera: Camera, down_to: int) -> np.ndarray:
    """(H, W) bool: what the computed car hides of the hall, and all below the row `down_to` where it is."""
    faces, _ = car.faces([row for row, part in enumerate(car.parts) if part.outside])
    held = np.zeros(len(car.nodes), bool)
    held[car.shells[course.gone > t]], held[car.solids] = True, True
    faces = faces[held[faces].all(1)]
    uv = camera.project(course.nodes(t).astype(float))[0][faces]
    uv = uv[np.isfinite(uv).all((1, 2))]
    canvas = np.zeros(camera.size[::-1], np.uint8)
    for corners in np.round((uv - 0.5) * 16).astype(np.int32):
        cv2.fillConvexPoly(canvas, corners, 1, cv2.LINE_8, 4)
    canvas[down_to:] |= canvas[down_to:].any(0)
    return canvas > 0


def _metre(given: Given, t: float, parts: list[int]) -> float:
    """m that one pixel is wide at the middle of these parts."""
    nodes = given.course.nodes(t, given.car.nodes_of(parts)).astype(float)
    return float(np.median(given.camera.project(nodes)[1]) / given.camera.K[1, 1])


def _differs(picture: np.ndarray, hall: np.ndarray, on_car: np.ndarray) -> np.ndarray:
    """(H, W) bool: where a picture shows something before the hall that hangs together with the pixel `on_car` (x, y)."""
    a, b = (cv2.cvtColor(cv2.GaussianBlur(p, (5, 5), 0), cv2.COLOR_RGB2YCrCb).astype(int) for p in (picture, hall))
    off = np.abs(a - b)
    there = ((off[..., 0] > LIGHT) | (off[..., 1:].max(-1) > COLOUR)).astype(np.uint8)
    there[on_car[1] :] = 1  # below that row the car stands before itself or before the floor
    there = cv2.morphologyEx(there, cv2.MORPH_CLOSE, np.ones((11, 11)))
    there = cv2.morphologyEx(there, cv2.MORPH_OPEN, np.ones((9, 9)))
    pieces = cv2.connectedComponents(there)[1]
    return pieces == pieces[on_car[1] + 5, on_car[0]]


def _edge(there: np.ndarray) -> np.ndarray:
    """(W,) px: the upper end of what is there in each column, the lower end of the picture where there is nothing."""
    return np.where(there.any(0), there.argmax(0), len(there)).astype(float)


def _span(given: Given, seen: Seen, k: int) -> slice:
    """The columns between the real foot of the windscreen and the wall beside the near edge of the bonnet."""
    car, course, impact, camera = given.car, given.course, given.impact, given.camera
    ahead, up = impact.ahead(), np.array([0.0, 0.0, 1.0])
    across = np.cross(up, ahead)
    at_touch = lambda name: course.nodes(0.0, car.nodes_of(car.rows(name))).astype(float)
    glass, hood = at_touch("windshield"), at_touch("hood")
    middle = np.abs((glass - glass.mean(0)) @ across) < 0.1
    foot = glass[middle][(glass[middle] @ ahead).argmax()]
    its = seen.of("cabin")
    R, now = carried(seen, seen.real)
    along, high = now[k] + R[k] @ (np.array([foot @ ahead, foot @ up]) - seen.start[its].mean(0))
    foot = foot + (along - foot @ ahead + CLEAR) * ahead + (high - foot @ up) * up
    near = hood[np.linalg.norm((hood - camera.T()[:3, 3]) * [1, 1, 0], axis=1).argmin()]
    face = np.asarray(impact.obstacle.T_world)
    wall = near + ((face[:3, 3] - near) @ face[:3, 0] - CLEAR) * face[:3, 0]
    first, last = camera.project(np.stack([foot, wall]))[0][:, 0]
    return slice(int(np.clip(first, 0, camera.size[0] - 1)), int(np.clip(last, 1, camera.size[0])))
