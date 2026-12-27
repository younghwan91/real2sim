"""The driver: a straight square stick with a tapered end that turns about a fixed vertical axis at a constant rate.

Its motion is two numbers per take, the angle at the first frame and the rate, fitted on the frames before it touches
anything and carried on from there. Its form is shared by all takes: where the axis stands, how high and how steep the
stick lies on it, how far it passes beside the axis, its thickness, how far it reaches and how long its taper is.

The picture of a turning stick alone cannot tell its distance: `lies_on`, the disc below it, can. And the first frames
show too short an arc to tell a fast flat stick from a slow steep one, so the form is fitted on the frames after
everything has come to rest as well. Those get an angle and a rate of their own, which are compared with
the first ones and then thrown away: the contact must not leak into the driver's motion.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..contract import Camera, Clip, Poses, Refused, geom, mesh
from .disc import Disc
from .fit import Picture, convex, draw, search, slopes, weights

TIP = 0.3  # thickness of the blunt end of the taper, as a share of the stick's thickness
FORM = 9  # numbers of a `Form`; behind them come the angle and the rate of each group
# Starts. A short arc cannot tell a steep slow stick from a flat fast one, and has several optima beside the axis.
ASIDE, SLOPE = np.array([0, -0.008, 0.008, -0.016, 0.016]), np.radians([0, 2, 4])


@dataclass(frozen=True)
class Form:
    """Metres and radians. `s` runs along the stick's centre line, outwards, and is 0 beside the axis."""

    x: float  # of the axis in the world
    y: float
    z: float  # height of the centre line beside the axis
    slope: float  # rise of the centre line outwards
    aside: float  # distance at which the centre line passes the axis, to the left seen along the stick
    wide: float
    high: float
    tip: float  # s of the outer end
    taper: float  # length of the tapered part

    def points(self) -> np.ndarray:
        """(12, 3) corners: x along the stick from the axis, y to its left, z up out of its top."""
        inner = -0.12 * self.tip  # under the tape, nobody sees where it ends
        rings = [(inner, 1.0), (self.tip - self.taper, 1.0), (self.tip, TIP)]
        half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [self.wide / 2, self.high / 2]
        return np.array([[s, *(k * yz)] for s, k in rings for yz in half])

    def place(self, angle: float) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the frame of `points` when the stick points to `angle` (about +Z, 0 along +X)."""
        c, s = np.cos(angle), np.sin(angle)
        turn = geom.quat_mul(geom.rotvec_to_quat([0, 0, angle]), geom.rotvec_to_quat([0, -self.slope, 0]))
        return np.array([self.x - s * self.aside, self.y + c * self.aside, self.z]), turn

    def body(self) -> tuple[mesh.Mesh, np.ndarray]:
        """The asset: a closed mesh about its centre of mass, with axes parallel to the world's when the stick points to
        +X, so that all its poses are turns about +Z. And that centre, seen from the point (x, y, 0) of the axis."""
        pos, quat = self.place(0.0)
        made = mesh.hull(self.points() @ geom.quat_to_mat(quat).T + pos - [self.x, self.y, 0])
        center = mesh.solid(made)[1]
        return replace(made, vertices=made.vertices - center), center

    def outer(self, angle: float) -> np.ndarray:
        """(3,) m: a point on the outer half of the stick."""
        pos, quat = self.place(angle)
        return pos + geom.quat_to_mat(quat)[:, 0] * 0.7 * self.tip


@dataclass
class Turning:
    form: Form
    angle: float  # rad at t = 0
    rate: float  # rad/s
    sigma: np.ndarray  # (11,) of the form's nine numbers, the angle and the rate
    rms_px: float
    coverage: float
    late: tuple[float, float] | None  # rad, rad/s: how far the frames after the contact are off the motion before it

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(F, 3) and (F, 4): poses of the asset, see `Form.body`."""
        angle, (_, center) = self.angle + self.rate * t, self.form.body()
        quat = geom.rotvec_to_quat(angle[:, None] * [0, 0, 1])
        return np.einsum("fij,j->fi", geom.quat_to_mat(quat), center) + [self.form.x, self.form.y, 0], quat


@dataclass
class Sight:
    """The stick in one frame."""

    t: float
    group: int  # 0: before the contact, 1: after everything rests
    photo: Picture
    ends: np.ndarray  # (2, 2) px of the bright bar, NaN where none was seen


def sights(clip: Clip, frames: np.ndarray, near: np.ndarray, group: int, scale: int) -> list[Sight]:
    """`frames` evenly spaced; `near` (H, W) bool: where the stick can be. The bar is what is bright in one frame and
    not in the median of them all."""
    if not near.any() or len(frames) < 5:
        return []
    rows, columns = np.flatnonzero(near.any(1)), np.flatnonzero(near.any(0))
    x0, x1, y0, y1 = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
    step = int(frames[1] - frames[0])
    size = (clip.size[0] * scale, clip.size[1] * scale)
    part = np.s_[:, y0 * scale : y1 * scale, x0 * scale : x1 * scale]
    photos = np.array(clip.read(int(frames[0]), int(frames[-1]) + 1, step, size=size)[part])
    out = []
    small = [cv2.resize(geom.srgb_to_linear(p / 255), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) for p in photos]
    still = np.median(small, 0)
    for f, photo, image in zip(frames, photos, small):
        gain = np.clip(image - still, 0, None).sum(-1) * near[y0:y1, x0:x1]
        ends = _bright_bar(gain, 2e-5 * clip.size[0] ** 2) + [x0, y0]
        out.append(Sight(float(clip.t[f]), group, Picture(photo, clip.size, (x0, y0), scale), ends))
    return out


def _bright_bar(gain: np.ndarray, least: float) -> np.ndarray:
    count, label, stats, _ = cv2.connectedComponentsWithStats((gain > 0.35 * np.percentile(gain, 99.8)).astype("u1"))
    nothing = np.full((2, 2), np.nan)
    if count < 2:
        return nothing
    y, x = np.nonzero(label == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = np.stack([x, y], -1) + 0.5
    middle = points.mean(0)
    spread, way = np.linalg.eigh(np.cov((points - middle).T))
    if len(x) < least or spread[1] < 16 * spread[0]:
        return nothing
    along = (points - middle) @ way[:, 1]
    return middle + np.percentile(along, [2, 98])[:, None] * way[:, 1]


def _bar(p: np.ndarray, angle: np.ndarray, camera: Camera) -> np.ndarray:
    """(F, 2, 2) px: the centre line at s = 30 and 90 mm; p = x, y, z, slope, aside."""
    c, s = np.cos(angle), np.sin(angle)
    base = np.stack([p[0] - s * p[4], p[1] + c * p[4], np.full_like(c, p[2])], -1)
    way = np.stack([c * np.cos(p[3]), s * np.cos(p[3]), np.full_like(c, np.sin(p[3]))], -1)
    return camera.project(np.stack([base + 0.03 * way, base + 0.09 * way], 1))[0]


def crossing(seen: list[Sight]) -> np.ndarray:
    """(2,) px where the bars of all frames cross: the axis."""
    ends = np.stack([s.ends for s in seen if np.isfinite(s.ends).all()] or [np.zeros((2, 2))])
    if len(ends) < 5:
        raise Refused("driver_not_found", "no bright bar turns against the still picture")
    way = ends[:, 1] - ends[:, 0]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    across = np.eye(2) - way[:, :, None] * way[:, None]
    return np.linalg.solve(across.sum(0), np.einsum("fij,fj->i", across, ends[:, 0]))


def _expected(lies_on: Disc) -> tuple[np.ndarray, np.ndarray]:
    """Axis, height of the centre line beside it, slope and distance from the axis, and how far they may be off. A stick
    that is taped on a flat lid rises by a few degrees at most, but it may lie well beside the axis."""
    return np.array([lies_on.x, lies_on.y, lies_on.height + 0.002, 0, 0]), np.array([1.5e-3, 4e-3, 1.5e-3, 0.04, 0.01])


def guesses(seen: list[Sight], camera: Camera, expected: np.ndarray, sigma: np.ndarray, keep: int = 6) -> np.ndarray:
    """(K, 7 or 9): x, y, z, slope, aside, then angle and rate of each group (0, or 0 and 1), from the bars alone; the best
    `keep` answers that differ."""
    seen = [s for s in seen if np.isfinite(s.ends).all()]
    groups = sorted({s.group for s in seen})
    ends, t = np.stack([s.ends for s in seen]), np.array([s.t for s in seen])
    column = 5 + 2 * np.array([s.group for s in seen])
    T = camera.T()
    rays = np.concatenate([(ends - camera.K[:2, 2]) / camera.K[0, 0], np.ones((*ends.shape[:-1], 1))], -1) @ T[:3, :3].T
    flat = (T[:3, 3] + rays * ((expected[2] - T[2, 3]) / rays[..., 2:]))[..., :2]
    far = np.linalg.norm(flat - expected[:2], axis=2).argmax(1)
    way = flat[np.arange(len(t)), far] - flat[np.arange(len(t)), 1 - far]
    angle = np.arctan2(way[:, 1], way[:, 0])
    motion = [np.polyfit(t[column == 5 + 2 * g], np.unwrap(angle[column == 5 + 2 * g]), 1)[::-1]
              for g in range(len(groups))]  # fmt: skip

    def miss(p: np.ndarray, slope: float) -> np.ndarray:
        line = _bar(p, p[column] + p[column + 1] * t, camera)
        d = line[:, 1] - line[:, 0]
        n = np.stack([-d[:, 1], d[:, 0]], -1) / np.linalg.norm(d, axis=1, keepdims=True)
        away = np.einsum("fej,fj->fe", ends - line[:, :1], n).ravel()
        return np.r_[np.nan_to_num(away, nan=1e3), (p[:5] - expected) / sigma, (p[3] - slope) / 1e-4]

    scale = np.r_[0.02, 0.02, 0.01, 0.05, 0.003, np.tile([0.05, 0.05], len(groups))]
    known = sigma[4] < 1e-4
    found = [least_squares(miss, np.r_[expected[:3], slope, expected[4] + aside, np.ravel(motion)], loss="soft_l1",
                           x_scale=scale, args=(slope,))
             for slope in ([expected[3]] if known else SLOPE) for aside in ([0] if known else ASIDE)]  # fmt: skip
    kept: list[np.ndarray] = []
    for f in sorted(found, key=lambda f: f.cost):
        if all(abs(f.x[4] - k[4]) > 0.002 or abs(f.x[3] - k[3]) > 0.01 for k in kept):
            kept.append(f.x)
    return np.array(kept[:keep])


def turning(
    seen: list[Sight], camera: Camera, lies_on: Disc | None = None, known: Form | None = None, readout_s: float = 0.0
) -> Turning:
    """Fit the stick on its edges. Give the disc it lies on, or `known`, its form from another take: then only angle and
    rate are free. `readout_s`: rolling shutter from the first to the last row; its tip moves up to 2 px in that time."""
    bars = [sum(np.isfinite(s.ends).all() for s in seen if s.group == g) for g in (0, 1)]
    if bars[0] < 5:
        raise Refused("driver_not_found", f"the turning stick shows in only {bars[0]} frames before the contact")
    seen = [s for s in seen if bars[s.group] >= 5]
    if known is None:
        expected, sigma = _expected(lies_on)
    else:
        expected, sigma = np.array([getattr(known, k) for k in ("x", "y", "z", "slope", "aside")]), np.full(5, 1e-6)
    starts = guesses(seen, camera, expected, sigma)
    few = [s for g in (0, 1) for s in [s for s in seen if s.group == g][::4]]
    if len(starts) > 1:
        tried = [_refined(few, camera, s, known, expected, sigma, readout_s, (3.0, 1.5)) for s in starts]
        good = [t.coverage - 0.2 * t.rms_px for t in tried]
        starts = [starts[int(np.argmax(good))]]
    best = _refined(seen, camera, starts[0], known, expected, sigma, readout_s, (3.0, 1.5, 1.5))
    if best.coverage < 0.5:
        raise Refused("driver_not_found", f"only {best.coverage:.0%} of the samples on the stick found an edge")
    if known is None and abs(best.form.slope) > 3 * sigma[3]:
        raise Refused("driver_not_found", f"the best fit rises by {np.degrees(best.form.slope):.0f} degrees; no stick on a "
                      "flat lid does")  # fmt: skip
    return best


def _refined(seen, camera, guess, known, expected, sigma, readout_s, reaches) -> Turning:
    """The stick on its edges, from one guess."""
    count = (len(guess) - 5) // 2  # groups
    form = known
    if form is None:
        form = Form(*guess[:5], wide=0.004, high=0.003, tip=_length(seen, guess, camera), taper=0.012)
    values = np.r_[[getattr(form, k) for k in Form.__dataclass_fields__], guess[5:]]
    anchor, unknown = values.copy(), len(values)
    anchor[:5] = expected
    free = np.arange(unknown) if known is None else np.arange(FORM, unknown)
    loose = np.r_[sigma, 0.001, 0.001, 0.03, 0.006, np.ones(2 * count)]  # sigma about `anchor`

    def late_by(row: np.ndarray) -> np.ndarray:
        return geom.row_time(0.0, row, camera.size[1], readout_s)

    def look(values: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Normal equations over all frames, the offsets found, and how many samples were looked at."""
        H, g, offsets, looked = np.diag(1 / loose**2), (anchor - values) / loose**2, [np.zeros(0)], 0
        form = Form(*values[:FORM])
        solid = convex(form.points())
        for s in seen:
            own = FORM + 2 * s.group
            t = late_by(camera.project(form.outer(values[own] + values[own + 1] * s.t))[0][1]) + s.t
            pos, quat = form.place(values[own] + values[own + 1] * t)
            lines = draw(solid, camera, pos, quat)
            lines = lines[
                (lines.local[:, 0] > 0.45 * form.tip) & (lines.room > 1.5 * reach)
            ]  # further in lies the tape
            if not len(lines):
                continue
            found = search(s.photo, lines, reach)
            w = weights(lines, found)
            grad = slopes(camera, lines.local @ geom.quat_to_mat(quat).T + pos, lines.normal)
            J = np.zeros((len(lines), unknown))
            for k in (*range(FORM), own):
                h = np.zeros(unknown)
                h[k] = 1e-5
                there, back = (_moved(lines.local, form, values + d, own, t) for d in (h, -h))
                J[:, k] = (grad * (there - back)).sum(1) / 2e-5
            row_t = s.t + late_by(lines.pixel[:, 1])
            J[:, own + 1] = J[:, own] * row_t
            offset = found.offset - J[:, own] * values[own + 1] * (row_t - t)
            H, g = H + J.T @ (J * w[:, None]), g + J.T @ (w * np.nan_to_num(offset))
            offsets.append(offset[found.ok])
            looked += len(lines)
        return H[np.ix_(free, free)], g[free], np.concatenate(offsets), looked

    for reach in reaches:
        for _ in range(5):
            H, g, _, _ = look(values, reach)
            size = np.sqrt(np.diag(H))
            values = values.copy()
            values[free] += np.linalg.solve(H / size / size[:, None] + 1e-6 * np.eye(len(free)), g / size) / size
            values[5:9] = np.clip(values[5:9], [0.001, 0.001, 0.03, 0.002], [0.02, 0.02, 0.5, 0.05])
    H, _, offsets, looked = look(values, 1.5)
    sigma = np.zeros(unknown)
    sigma[free] = np.sqrt(np.diag(np.linalg.inv(H)))
    late = None
    angle, rate = values[FORM], values[FORM + 1]
    if count > 1:
        middle = np.mean([s.t for s in seen if s.group == 1])
        turn = values[FORM + 2] - angle + (values[FORM + 3] - rate) * middle
        late = float((turn + np.pi) % (2 * np.pi) - np.pi), float(values[FORM + 3] - rate)
    rms = float(np.sqrt(np.mean(offsets**2))) if len(offsets) else np.inf
    return Turning(Form(*map(float, values[:FORM])), float(angle), float(rate), sigma[: FORM + 2], rms,
                   len(offsets) / max(looked, 1), late)  # fmt: skip


def _length(seen: list[Sight], guess: np.ndarray, camera: Camera) -> float:
    """s of the outer end, from the frames that show both ends of the bar."""
    size, found = np.array(camera.size), []
    for s in seen:
        if ((s.ends > 4) & (s.ends < size - 4)).all():
            angle = guess[5 + 2 * s.group] + guess[6 + 2 * s.group] * s.t
            line = _bar(guess, np.array([angle]), camera)[0]
            way = line[1] - line[0]
            found.append(0.03 + 0.06 * ((s.ends - line[0]) @ way).max() / (way @ way))
    if not found:
        raise Refused("driver_not_found", "the end of the stick never comes into the picture")
    return float(np.median(found))


def _moved(local: np.ndarray, old: Form, values: np.ndarray, own: int, t: float) -> np.ndarray:
    """World places at time `t` of points on the stick after its form and motion changed to `values`."""
    new = Form(*values[:FORM])
    start = old.tip - old.taper
    part = np.clip((local[:, 0] - start) / old.taper, 0, None)
    along = np.where(part > 0, new.tip - new.taper + part * new.taper, local[:, 0] * (new.tip - new.taper) / start)
    pos, quat = new.place(values[own] + values[own + 1] * t)
    points = np.c_[along, local[:, 1:] * [new.wide / old.wide, new.high / old.high]]
    return points @ geom.quat_to_mat(quat).T + pos


def form_of(body: mesh.Mesh, poses: Poses, object_id: str) -> Form:
    """The form again from what `body` and the motion of another take say: where the axis is, and the stick around it."""
    quat, pos = poses.quat[object_id], poses.pos[object_id]
    ok = np.isfinite(quat).all(1)
    if ok.sum() < 2 or np.abs(quat[ok, 1:3]).max() > 1e-6:
        raise Refused("driver_not_found", f"{object_id} does not turn about a vertical axis in the poses given")
    angle = 2 * np.arctan2(quat[ok, 3], quat[ok, 0])
    c, s, one, zero = np.cos(angle), np.sin(angle), np.ones(ok.sum()), np.zeros(ok.sum())
    rows = np.concatenate([np.stack([one, zero, c, -s], 1), np.stack([zero, one, s, c], 1)])
    x, y, *arm = np.linalg.lstsq(rows, pos[ok, :2].T.ravel(), rcond=None)[0]
    corners = body.vertices + [*arm, pos[ok, 2].mean()]  # about the axis, at angle 0
    middle = corners.mean(0)
    way = np.linalg.svd(corners - middle)[2][0]  # its cross-section is square, so the longest spread is the centre line
    way = way * np.sign(way @ middle)
    flat = way[:2] / np.linalg.norm(way[:2])
    beside = middle - way * (middle[:2] @ flat) / (way[:2] @ flat)
    along = (corners - beside) @ way
    left = (corners - beside)[:, :2] @ [-flat[1], flat[0]]
    top = (corners - beside) @ np.cross(way, [-flat[1], flat[0], 0])
    full = np.abs(left) > 0.99 * np.abs(left).max()
    return Form(float(x), float(y), float(beside[2]), float(np.arcsin(way[2])), float(beside[:2] @ [-flat[1], flat[0]]),
                float(2 * np.abs(left).max()), float(2 * np.abs(top).max()), float(along.max()),
                float(along.max() - along[full].max()))  # fmt: skip
