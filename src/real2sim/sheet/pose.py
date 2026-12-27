"""How a flat sheet stands in space and how a hand moves it, from its outline in the pictures of one camera, up to its distance.

A flat thing that moves gives a projective change of its picture, eight numbers. Six are its motion. The other two say how the sheet is
turned against the picture, the same in every frame: when it goes down by 40 mm at a distance of 85 cm, its height and its width shrink by
other shares unless it is parallel to the picture. 50 px of way give the tilt to about 3 degrees. The turn about the vertical axis is told by a
skew that a slight twist of the sheet makes as well, so it is known to 5 to 10 degrees only.

Two steps, both by least squares: `change` finds the eight numbers of a frame, side by side with the outline of the still picture, torn
edges against themselves; `solve` finds the one tilt and the motion that explain all of them. Rows are exposed one after the other
(`readout`): a sheet that goes down is seen longer than it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..contract import Camera, Refused, geom
from .outline import Outline

EDGE = {
    "left": 0.12,
    "right": 0.25,
    "upper": 0.12,
    "lower": 0.25,
}  # px of the clip's grid, how well a place on a side is known
HAND = (1e-3, np.radians(0.3))  # by how much the motion changes from one frame to the next, m and rad
ENDS = 8.0  # px; so close to a corner a side is not used
FEW = 60  # places on the outline that a frame must show


@dataclass
class Hanging:
    """A flat sheet that moves as one piece."""

    normal: np.ndarray  # (3,) world, away from the camera, in the still picture
    tilt: float  # rad, its lower side towards the camera
    turn: float  # rad, about the vertical, its right side towards the camera
    sigma: tuple[float, float]  # rad, of tilt and turn, what the noise of the pictures leaves open
    frames: np.ndarray  # (F,)
    shift: np.ndarray  # (F, 3) m, world, of the middle of the sheet against the still picture, at the given distance
    rotation: np.ndarray  # (F, 3) rad, world, against the still picture
    residual_px: float


def change(
    still: Outline, now: Outline, camera: Camera, drift: np.ndarray | None, readout: float
) -> tuple[np.ndarray, np.ndarray]:
    """(8,) and (8, 8): the projective change from the still picture to this one, on rays (x / z, y / z), and its information. `drift`:
    (3, 3) the change from one frame to the next, readout in frames."""
    points, side = _places(still)
    rays = _rays(points, camera)
    lines = now.sides()
    names, middle = list(lines), camera.size[1] / 2

    def off(h: np.ndarray) -> np.ndarray:
        there = _apply(np.eye(3) + _matrix(h), rays)
        if drift is not None:  # the row in which a place is seen is read a little before or after the middle one
            late = readout * (_pixels(there, camera)[:, 1] - middle) / camera.size[1]
            there = there + late[:, None] * (_apply(drift, there) - there)
        seen = _pixels(there, camera)
        out = np.zeros(len(seen))
        for n, name in enumerate(names):
            here = side == n
            along, across = (seen[here, 1], seen[here, 0]) if n < 2 else (seen[here, 0], seen[here, 1])
            out[here] = (across - _at(along, *lines[name])) / EDGE[name]
        return np.where(np.isfinite(out), out, 0.0)

    start = np.zeros(8)
    start[[2, 5]] = (centre(now) - centre(still)) / np.diag(camera.K)[:2]
    made = least_squares(off, start, loss="soft_l1", f_scale=2.0, x_scale=[1, 1, 0.1, 1, 1, 0.1, 5, 5])
    if (off(made.x) != 0).sum() < FEW:
        raise Refused("sheet_not_seen", "too little of the outline of the sheet is seen in a frame")
    return made.x, made.jac.T @ made.jac


def solve(
    outlines: dict[int, Outline], camera: Camera, distance: float, readout: float, turned: float = 0.35
) -> Hanging:
    """`outlines` by frame, the first one of the picture in which the sheet hangs still, the others without a gap; `distance`: m, along the
    view to the middle of the sheet. `readout`: share of a frame's time in which the rows are read. `turned`: rad, how far a sheet may well
    be turned about the vertical against the picture."""
    first, *frames = outlines
    if len(frames) < 8:
        raise Refused("too_few_frames", f"{len(frames)} frames of the sheet in motion do not tell how it stands")
    steps: dict[int, np.ndarray] = {}
    for _ in range(3):
        found = {}
        for n, k in enumerate(frames):
            found[k] = change(outlines[first], outlines[k], camera, steps.get(k), readout)
        whole = [np.eye(3)] + [np.eye(3) + _matrix(found[k][0]) for k in frames]
        for n, k in enumerate(frames, start=1):
            after = min(n + 1, len(frames))
            both = whole[after] @ np.linalg.inv(whole[n - 1])
            steps[k] = np.eye(3) + (both / both[2, 2] - np.eye(3)) / (after - n + 1)

    middle = _rays(centre(outlines[first])[None], camera)[0]
    measured = np.array([found[k][0] for k in frames])
    roots = np.array([np.linalg.cholesky(found[k][1] + 1e-9 * np.eye(8)).T for k in frames])
    hub = distance * np.append(middle, 1)

    def unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        slope, motion = p[:2], np.concatenate([np.zeros((1, 6)), p[2:].reshape(-1, 6)])
        plane = np.append(slope, 1 - slope @ middle) / distance  # plane @ X = 1 for every place X of the sheet
        return plane, motion[:, :3], motion[:, 3:]

    def off(p: np.ndarray) -> np.ndarray:
        plane, turns, shifts = unpack(p)
        rotation = geom.quat_to_mat(geom.rotvec_to_quat(turns[1:]))
        moved = rotation + (shifts[1:] + hub - rotation @ hub)[..., None] * plane
        moved = (moved / moved[:, 2:, 2:] - np.eye(3)).reshape(-1, 9)[:, :8]
        jerks = [np.diff(shifts, 2, axis=0).ravel() / HAND[0], np.diff(turns, 2, axis=0).ravel() / HAND[1]]
        return np.concatenate([np.einsum("fij,fj->fi", roots, moved - measured).ravel(), *jerks, p[:2] / [turned, 0.6]])

    start = np.zeros(2 + 6 * len(frames))
    start[2:].reshape(-1, 6)[:, 3:5] = measured[:, [2, 5]] * distance
    made = least_squares(off, start, x_scale="jac", loss="soft_l1", f_scale=3.0)
    plane, turns, shifts = unpack(made.x)
    spread = np.sqrt(np.diag(np.linalg.inv(made.jac.T @ made.jac))[:2])
    world = camera.T()[:3, :3]
    normal = world @ (plane / np.linalg.norm(plane))
    size = off(made.x)[: 8 * len(frames)]
    return Hanging(
        normal, float(np.arcsin(-normal[2])), float(np.arctan2(normal[0], normal[1])), (float(spread[1]), float(spread[0])),
        np.array(frames), shifts[1:] @ world.T, turns[1:] @ world.T, float(np.sqrt(np.mean(size**2))),
    )  # fmt: skip


def _places(outline: Outline, count: int = 90) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) px on the outline and (N,) the number of the side each lies on."""
    points, side = [], []
    for n, (along, across) in enumerate(outline.sides().values()):
        good = np.isfinite(across) & (along > along[0] + ENDS) & (along < along[-1] - ENDS)
        pick = np.flatnonzero(good)[:: max(1, good.sum() // count)]
        pair = along[pick], across[pick]
        points.append(np.stack(pair[::-1] if n < 2 else pair, 1))
        side.append(np.full(len(pick), n))
    return np.concatenate(points), np.concatenate(side)


def _at(places: np.ndarray, along: np.ndarray, across: np.ndarray) -> np.ndarray:
    """The side at these places, NaN where it was not measured close by."""
    good = np.isfinite(across)
    if good.sum() < 2:
        return np.full(len(places), np.nan)
    known = along[good]
    near = known[np.clip(np.searchsorted(known, places), 0, len(known) - 1)]
    out = np.interp(places, known, across[good], left=np.nan, right=np.nan)
    return np.where(np.abs(near - places) < 1.0, out, np.nan)


def centre(outline: Outline) -> np.ndarray:
    """(2,) px, the middle of its picture."""
    return np.array([np.nanmean([np.nanmedian(outline.left), np.nanmedian(outline.right)]),
                     np.nanmean([np.nanmedian(outline.upper), np.nanmedian(outline.lower)])])  # fmt: skip


def _matrix(h: np.ndarray) -> np.ndarray:
    return np.append(h, 0.0).reshape(3, 3)


def _apply(change: np.ndarray, rays: np.ndarray) -> np.ndarray:
    moved = np.column_stack([rays, np.ones(len(rays))]) @ change.T
    return moved[:, :2] / moved[:, 2:]


def _rays(pixels: np.ndarray, camera: Camera) -> np.ndarray:
    return (pixels - camera.K[:2, 2]) / np.diag(camera.K)[:2]


def _pixels(rays: np.ndarray, camera: Camera) -> np.ndarray:
    return rays * np.diag(camera.K)[:2] + camera.K[:2, 2]
