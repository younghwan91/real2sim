"""One motion, seen through a camera, and what happens in it: who starts when, who falls when, how it all ends up.

A simulation and a filmed take both become a `Motion`, and one set of detectors reads both, so that a weakness of a
detector hits both sides alike. Pixels are those of a picture 640 px wide; times are frame numbers of the scored clip,
with a fraction where a line between two frames gives it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation, RotationSpline

from ..contract import Asset, Assets, Camera, Poses, Refused, Rollout, Shape, geom, mesh

WIDTH = 640
TIPS, FALLEN, FLAT = 3.0, 30.0, 85.0  # deg of lean
STILL = 1.0  # px; less than this is standing still
END = 0.2  # s at the end of a clip that give the resting places
GAP = 0.1  # s without a measured pose around an event; across a longer one its time would be a guess
OUT_OF_FRAME = 2  # in `Poses.state`


@dataclass(frozen=True, eq=False)
class Form:
    """The shape of a body: what touches others, and which of its turns nobody can see."""

    pieces: tuple[np.ndarray, ...]  # (P, 3) m each, in the body's frame; their convex hulls make up the body
    axis: np.ndarray | None = None  # (3,) of a round body: a turn about it does not show
    ball: bool = False  # no turn shows

    def lean(self, turned: np.ndarray, first: np.ndarray) -> np.ndarray:
        """(...) rad from the orientation (3, 3) before the body started to move to these (..., 3, 3), without what
        does not show."""
        if self.ball:
            return np.zeros(turned.shape[:-2])
        if self.axis is None:
            return np.arccos(np.clip((turned @ first.T)[..., 2, 2], -1, 1))
        now, before = turned @ self.axis, first @ self.axis
        if abs(before[2]) > 0.7:  # it stood: how far its axis has swung
            return np.arccos(np.clip(now @ before, -1, 1))
        return np.abs(
            np.arcsin(np.clip(now[..., 2], -1, 1)) - np.arcsin(before[2])
        )  # it lay: how far one end has risen


@dataclass(frozen=True, eq=False)
class Motion:
    """The dynamic bodies at F frames of a clip; NaN where a body was not seen. Never changed, so each event is looked
    for once."""

    ids: tuple[str, ...]
    frame: np.ndarray  # (F,) numbers of the frames
    t: np.ndarray  # (F,) s
    pos: np.ndarray  # (F, N, 3) m
    quat: np.ndarray  # (F, N, 4)
    box: np.ndarray  # (N, 8, 3) m, corners of each body's bounding box in its own frame
    forms: tuple[Form, ...]
    camera: Camera
    left: np.ndarray  # (N,) bool: out of the picture at the end

    @property
    def corners(self) -> np.ndarray:
        """(F, N, 8, 3) m, in the world."""
        return np.einsum("fnij,nkj->fnki", geom.quat_to_mat(self.quat), self.box) + self.pos[:, :, None]

    @property
    def size(self) -> np.ndarray:
        """(N,) m, the longest side of each body."""
        return np.ptp(self.box, axis=1).max(-1)

    def seen(self, points: np.ndarray) -> np.ndarray:
        """World points in pixels of a picture `WIDTH` wide."""
        return self.camera.project(points)[0] * (WIDTH / self.camera.size[0])


once = lru_cache(maxsize=512)


def film(source: Rollout | Poses, assets: Assets, camera: Camera, frame: np.ndarray, t: np.ndarray) -> Motion:
    """The motion as the camera sees it in the frames taken at the clip times t."""
    if camera.T_world_cam.ndim != 2:
        raise Refused("moving_camera", "places in the picture can only be compared through a camera that stands still")
    ids = tuple(a.id for a in assets.items if a.role == "dynamic" and not a.soft)  # a soft thing has no pose
    missing = sorted(set(ids) - set(source.pos))
    if missing or not ids:
        raise Refused("missing_body", f"no motion for {', '.join(missing) or 'anything: no body is dynamic'}")
    if isinstance(source, Poses) and len(source.t) == len(t) and np.allclose(source.t, t, atol=1e-4):
        both = [(source.pos[i], source.quat[i]) for i in ids]  # as measured: `at` also blanks the row before a gap
    else:
        both = [source.at(i, t) for i in ids]
    pos, quat = (np.stack(x, 1) for x in zip(*both))
    vertices = [mesh.read_obj(assets.visual_path(i)).vertices for i in ids]
    box = np.stack([list(itertools.product(*zip(v.min(0), v.max(0)))) for v in vertices])
    forms = tuple(_form(assets, assets.get(i), corners) for i, corners in zip(ids, box))
    motion = Motion(ids, frame, t, pos, quat, box, forms, camera, np.zeros(len(ids), bool))
    end = motion.seen(motion.corners[-1])
    inside = (end > 0) & (end < (WIDTH, WIDTH * camera.size[1] / camera.size[0]))
    left = ~inside.all(-1).any(-1) & np.isfinite(end).all((1, 2))
    if isinstance(source, Poses):
        left |= np.array([source.state[i][-1] == OUT_OF_FRAME for i in ids])
    return replace(motion, left=left)


def closed(motion: Motion, longest: int = 4) -> Motion:
    """The same motion with a smooth curve over the holes that a tracker left, where they are no longer than this. In
    a fall it is a few pixels off: enough to look for a thing in the picture, never to score it."""
    pos, quat = motion.pos.copy(), motion.quat.copy()
    for n in range(len(motion.ids)):
        rows = np.flatnonzero(np.isfinite(motion.pos[:, n, 0]))
        for k in np.flatnonzero((np.diff(rows) > 1) & (np.diff(rows) <= longest + 1)):
            near, hole = rows[max(0, k - 1) : k + 3], np.arange(rows[k] + 1, rows[k + 1])
            turns = Rotation.from_quat(motion.quat[near, n], scalar_first=True)
            pos[hole, n] = CubicSpline(near, motion.pos[near, n])(hole)
            quat[hole, n] = RotationSpline(near, turns)(hole).as_quat(scalar_first=True)
    return replace(motion, pos=pos, quat=quat)


def _form(assets: Assets, asset: Asset, corners: np.ndarray) -> Form:
    """From the collision shapes: a pattern on a ball changes how it looks and not how it lies."""
    pieces = solids(assets, asset)
    only = asset.collision[0] if len(asset.collision) == 1 else None
    if asset.symmetry == "sphere" or only and only.kind == "sphere":
        return Form(tuple(pieces) or (corners,), ball=True)
    axis = geom.quat_to_mat(np.array(only.quat))[:, 2] if only and only.kind in ("cylinder", "capsule") else None
    axis = np.array([0.0, 0, 1]) if axis is None and asset.symmetry == "axis_z" else axis
    return Form(tuple(pieces) or (corners,), axis)


def solids(assets: Assets, asset: Asset) -> list[np.ndarray]:
    """(P, 3) m for each collision shape, in the body's frame: points whose hull it is."""
    return [_points(assets, s) @ geom.quat_to_mat(np.array(s.quat)).T + s.pos for s in asset.collision]


def soft_tables(rollout: Rollout) -> list[tuple[str, str, np.ndarray]]:
    """Everything that moves of the soft things: id, name of the table in the rollout, and places (S, N, 3). A filling, the cloth of a
    loose cover, and the drawn vertices of an engine that solves them one by one."""
    return [(i, name, x) for name in ("soft", "cover", "drawn") for i, x in getattr(rollout, name).items()]


def _points(assets: Assets, shape: Shape) -> np.ndarray:
    """(P, 3) whose hull is the shape, in the shape's own frame."""
    if shape.kind == "convex":
        return mesh.hull(mesh.read_obj(Path(assets.meshes) / shape.mesh).vertices).vertices
    if shape.kind == "box":
        return np.array(list(itertools.product((-0.5, 0.5), repeat=3))) * shape.size
    if shape.kind == "sphere":
        return mesh.sphere(shape.size[0], 60).vertices
    radius, length = shape.size
    if shape.kind == "cylinder":
        return mesh.cylinder(radius, length, 16).vertices
    return np.concatenate([mesh.sphere(radius, 60).vertices + [0, 0, end] for end in (-length / 2, length / 2)])


def standing_still(motion: Motion) -> Motion:
    """The same scene in which nothing ever moves: what a score is worth when no physics happens at all."""
    pos, quat = (np.repeat(x[None], len(motion.t), 0) for x in place(motion, slice(1)))
    return replace(motion, pos=pos, quat=quat, left=np.zeros_like(motion.left))


def place(motion: Motion, rows: slice) -> tuple[np.ndarray, np.ndarray]:
    """Mean position and orientation of each body over these of the rows that show it."""
    pos, quat = np.full((len(motion.ids), 3), np.nan), np.full((len(motion.ids), 4), np.nan)
    for n in range(len(motion.ids)):
        use = np.flatnonzero(np.isfinite(motion.pos[:, n, 0]))[rows]
        if len(use):
            q = motion.quat[use, n]
            q = (q * np.sign(q @ q[0])[:, None]).mean(0)
            pos[n], quat[n] = motion.pos[use, n].mean(0), q / np.linalg.norm(q)
    return pos, quat


@once
def end(motion: Motion) -> tuple[np.ndarray, np.ndarray]:
    """Where each body ends: its mean place over the last moments in which it is seen."""
    return place(motion, slice(-_last(motion), None))


def _last(motion: Motion) -> int:
    return max(1, int((motion.t > motion.t[-1] - END).sum()))


@once
def starts(motion: Motion) -> np.ndarray:
    """(N,) row in which each body begins to move: the first of three that are away from where it was; F: it never
    does."""
    moved = _away(motion, place(motion, slice(1))[0]) > STILL
    three = moved[:-2] & moved[1:-1] & moved[2:]
    return np.where(three.any(0), three.argmax(0), len(moved))


@once
def rests(motion: Motion) -> np.ndarray:
    """(N,) frame from which each body stays where it ends; NaN for one that leaves the picture or still moves at the
    end."""
    moving = _away(motion, end(motion)[0]) > STILL
    row = np.where(moving.any(0), len(moving) - moving[::-1].argmax(0), 0)
    never = motion.left | (row > len(moving) - _last(motion))
    return np.where(never, np.nan, motion.frame[np.minimum(row, len(moving) - 1)])


def _away(motion: Motion, pos: np.ndarray) -> np.ndarray:
    """(F, N) px: how far the centre of each body is from where it is in this place; 0 where it is not seen."""
    return np.nan_to_num(np.linalg.norm(motion.seen(motion.pos) - motion.seen(pos), axis=-1))


def lean(motion: Motion) -> np.ndarray:
    """(F, N) deg between upright and the body's axis that is upright before it starts to move. A ball has none, and
    what a round body does about its own axis is no lean.

    Measured from the body's own start, because a calibration may show a standing block a few degrees off."""
    return _leans(motion, motion.quat)


def _leans(motion: Motion, quat: np.ndarray) -> np.ndarray:
    """(..., N) deg, the same for any orientations of the motion's bodies."""
    first = [place(motion, slice(max(1, int(row))))[1][n] for n, row in enumerate(starts(motion))]
    turned, before = geom.quat_to_mat(quat), geom.quat_to_mat(np.stack(first))
    return np.degrees(np.stack([f.lean(turned[..., n, :, :], before[n]) for n, f in enumerate(motion.forms)], -1))


@once
def passes(motion: Motion, limit: float) -> np.ndarray:
    """(N,) frame at which each body's lean rises through `limit`; NaN: it never falls. A tilt that comes back does
    not count: it is the last time before the body has clearly fallen, or, for a limit beyond that, the last time at
    all."""
    angles, out = lean(motion), np.full(len(motion.ids), np.nan)
    for n in range(len(motion.ids)):
        rows = np.flatnonzero(np.isfinite(angles[:, n]))
        a, f = angles[rows, n], motion.frame[rows]
        if not (a > FALLEN).any():
            continue
        last = (a > FALLEN).argmax() + 1 if limit <= FALLEN else len(a)
        up = np.flatnonzero((a[: last - 1] <= limit) & (a[1:last] > limit))
        if len(up) and a[last - 1] > limit:
            out[n] = _crosses(f, a, up[-1], limit)
    return out


def _crosses(frame: np.ndarray, angle: np.ndarray, k: int, limit: float) -> float:
    """Where the angle reaches `limit` between two measured rows. Neighbours are joined by a line; over a gap the line
    would be up to 1.6 frames late, because a fall speeds up, so there a curve through the rows around it is taken."""
    if frame[k + 1] - frame[k] == 1:
        return frame[k] + (limit - angle[k]) / (angle[k + 1] - angle[k])
    near = slice(max(0, k - 2), k + 4)
    roots = PchipInterpolator(frame[near], angle[near]).solve(limit, extrapolate=False)
    return float(roots[(roots >= frame[k]) & (roots <= frame[k + 1])][-1])


def untracked(motion: Motion) -> dict[str, tuple[int, int]]:
    """Bodies that nobody measured while they began to move or to fall: the frames before and after the gap."""
    out, begin, tips = {}, starts(motion), passes(motion, TIPS)
    for n, body in enumerate(motion.ids):
        rows = np.flatnonzero(np.isfinite(motion.pos[:, n, 0]))
        events = [begin[n], np.searchsorted(motion.frame, tips[n]) if np.isfinite(tips[n]) else len(motion.t)]
        for row in events:
            k = np.searchsorted(rows, row)
            if 0 < k < len(rows) and motion.t[rows[k]] - motion.t[rows[k - 1]] > GAP + 1e-6:
                out[body] = int(motion.frame[rows[k - 1]]), int(motion.frame[rows[k]])
    return out


@once
def arrangement(motion: Motion) -> dict[str, str]:
    """How each body lies at the end, and on what: `leaning on green`, `flat on the table`, `gone`."""
    pos, quat = end(motion)
    leans = _leans(motion, quat)
    slack = 0.03 * motion.size  # m; how far a measured place may be off
    turned = geom.quat_to_mat(quat)
    cores = [[_shrunk(p, slack[n]) @ turned[n].T + pos[n] for p in f.pieces] for n, f in enumerate(motion.forms)]
    here = np.isfinite(pos).all(-1) & ~motion.left
    out = {}
    for a, name in enumerate(motion.ids):
        under = []
        for b, other in enumerate(motion.ids):
            if a != b and here[a] and here[b]:
                apart = min((_nearest(p, q) for p in cores[a] for q in cores[b]), key=np.linalg.norm)
                size = np.linalg.norm(apart)
                if size < 1.5 * (slack[a] + slack[b]) and apart[2] > 0.5 * size:
                    under.append(other)
        posture = "flat" if leans[a] > FLAT else "leaning" if leans[a] > TIPS else "standing"
        posture = "resting" if motion.forms[a].ball else posture
        out[name] = "gone" if motion.left[a] else f"{posture} on {' and '.join(sorted(under)) or 'the table'}"
    return out


def _shrunk(points: np.ndarray, slack: float) -> np.ndarray:
    """The hull of these points with every side moved in by `slack`, so that things that touch do not overlap."""
    middle = (points.min(0) + points.max(0)) / 2
    off = points - middle
    return middle + np.sign(off) * np.maximum(np.abs(off) - slack, 0.2 * np.abs(off))


def _nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """From the nearest point of the convex hull of b to that of a: a least-squares mix of the corners, weights
    summing to 1."""
    middle = (a.mean(0) + b.mean(0)) / 2
    rows = np.vstack([np.hstack([(a - middle).T, -(b - middle).T]), np.eye(2).repeat([len(a), len(b)], 1)])
    return rows[:3] @ nnls(rows, np.array([0.0, 0, 0, 1, 1]))[0]


def all_rest(motion: Motion) -> float:
    """The frame from which nothing in the picture moves any more; NaN: something still does at the end."""
    stays = rests(motion)[~motion.left]
    return float(stays.max()) if len(stays) else np.nan


def window(real: Motion) -> slice:
    """The rows in which the filmed scene moves, from the first body that starts until all are at rest."""
    begin = int(starts(real).min())
    if begin >= len(real.t):
        raise Refused("nothing_moves", "no body moves in the real take, so there is no motion to compare")
    last = all_rest(real)
    return slice(begin, len(real.t) if np.isnan(last) else max(begin + 1, int(np.searchsorted(real.frame, last)) + 1))
