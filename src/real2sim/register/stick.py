"""The driver: a straight square stick, pointed or cut off square, that turns about a fixed vertical axis at a constant rate.

Its motion is two numbers per take, the angle at the first frame and the rate, fitted on the frames before it touches
anything and carried on from there. Its form is shared by all takes: where the axis stands, how high and how steep the
stick lies on it, how far it passes beside the axis, its thickness, how far it reaches and how long its taper is.

The picture of a turning stick alone cannot tell its distance: `lies_on`, the disc below it, can. The axis is the disc's
middle, and the stick lies on its lid. And the first frames
show too short an arc to tell a fast flat stick from a slow steep one, so the form is fitted on the frames after
everything has come to rest as well. Those get an angle and a rate of their own, which are compared with
the first ones and then thrown away: the contact must not leak into the driver's motion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..contract import Camera, Clip, Poses, Refused, geom, mesh
from .disc import Disc
from .fit import LINE_SIGMA, Picture, Solid, convex, draw, search, slopes, weights

TIP = 0.3  # thickness of the blunt end of the taper, as a share of the stick's thickness
SQUARE = 0.0002  # m, the shortest taper: that of a stick which was cut off square
END = 0.001  # m from the tip, within which the edges are those of the end: of the point, or of the whole square
FORM = 9  # numbers of a `Form`; behind them come the angle and the rate of each group
END_SIGMA = 0.5  # px; how far the end of the stick lies off its true place in one frame
END_REACH = (
    2.0  # the end is looked for this much further than the long edges: nothing else is near, and it tells the most
)
GAP = 0.0002  # m, between the lid and the underside of the stick near the lid's rim
# m: how far axis and lid's middle may be apart, in x and in y; how exact `GAP` is
ON_LID = np.array([0.0005, 0.0005, 0.0003])
STEADY = np.radians([0.3, 0.1])  # rad, rad/s: how far the driver's motion may differ before and after the event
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
    # rad, rad/s: how far the frames after the contact are off the motion before it; rad: sigma of the first
    late: tuple[float, float, float] | None
    numbers: np.ndarray  # those of the form, then the angle and the rate of each group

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
    return np.array([lies_on.x, lies_on.y, lies_on.height + 0.002, 0, 0]), np.array([*ON_LID[:2], 1.5e-3, 0.04, 0.01])


def on_lid(values: np.ndarray, lid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(3,) m: how far the axis is from the lid's middle, in x and in y, and by how much the gap below the stick near the rim
    is off `GAP`. And (3, 16): how that changes with the numbers of the form and with the seven of the disc `lid`."""
    out = 0.8 * lid[2]
    miss = [values[0] - lid[0], values[1] - lid[1], values[2] + out * values[3] - values[6] / 2 - lid[3] - GAP]
    rows = np.zeros((3, FORM + 7))
    rows[[0, 1], [0, 1]], rows[[0, 1], [FORM, FORM + 1]] = 1, -1
    rows[2, [2, 3, 6, FORM + 2, FORM + 3]] = 1, out, -0.5, 0.8 * values[3], -1
    return np.array(miss), rows


def loose(values: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What else is known of a stick: information of its numbers and motion, and that times the gap to `anchor`."""
    free = len(values) - FORM
    info = np.r_[0, 0, 0, 1 / np.array([0.04, 0.01, 0.001, 0.001, 0.03, 0.006]) ** 2, np.ones(free)]
    return np.diag(info), info * (anchor - values)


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
    seen: list[Sight], camera: Camera, lies_on: Disc | None = None, known: Form | None = None, readout_s: float = 0.0,
    start: np.ndarray | None = None
) -> Turning:  # fmt: skip
    """Fit the stick on its edges. Give the disc it lies on, or `known`, its form from another take: then only angle and
    rate are free. `readout_s`: rolling shutter from the first to the last row; its tip moves up to 2 px in that time.
    `start`: `Turning.numbers` of an earlier fit."""
    bars = [sum(np.isfinite(s.ends).all() for s in seen if s.group == g) for g in (0, 1)]
    if bars[0] < 5:
        raise Refused("driver_not_found", f"the turning stick shows in only {bars[0]} frames before the contact")
    seen = [s for s in seen if bars[s.group] >= 5]
    if known is None:
        expected, sigma = _expected(lies_on)
    else:
        expected, sigma = np.array([getattr(known, k) for k in ("x", "y", "z", "slope", "aside")]), np.full(5, 1e-6)
    starts = [start]
    if start is None:
        few = [s for g in (0, 1) for s in [s for s in seen if s.group == g][::4]]

        def tried(start: np.ndarray) -> Turning:
            return _refined(few, camera, start, known, lies_on, readout_s, (3.0, 1.5))

        best = max(map(tried, guesses(seen, camera, expected, sigma)), key=_lock)
        line = best.form.wide / 2 / (0.7 * best.form.tip)  # rad, about from one line of the stick to the next
        for column in range(FORM, len(best.numbers), 2):
            for way in (
                -line,
                line,
            ):  # its crease taken for its outline fits well too, but the other outline is missing
                best = max(best, tried(best.numbers + way * np.eye(len(best.numbers))[column]), key=_lock)
        starts = [best.numbers]
        # It may be cut off where the taper began: a point that is not there is found on any line of the table behind the end
        if known is None:
            square = best.numbers.copy()
            square[FORM - 2 : FORM] = best.form.tip - best.form.taper + SQUARE, SQUARE
            starts.append(square)
    forms = [_refined(seen, camera, numbers, known, lies_on, readout_s, (3.0, 1.5, 1.5)) for numbers in starts]
    best = max(forms, key=_lock)
    if best.coverage < 0.5:
        raise Refused("driver_not_found", f"only {best.coverage:.0%} of the samples on the stick found an edge")
    if known is None and abs(best.form.slope) > 3 * sigma[3]:
        raise Refused("driver_not_found", f"the best fit rises by {np.degrees(best.form.slope):.0f} degrees; no stick on a "
                      "flat lid does")  # fmt: skip
    return best


def _lock(found: Turning) -> float:
    """How well the stick lies on its edges."""
    return found.coverage - 0.2 * found.rms_px


def first_numbers(seen: list[Sight], guess: np.ndarray, camera: Camera) -> np.ndarray:
    """Form and motion from one of `guesses`."""
    form = Form(*guess[:5], wide=0.004, high=0.003, tip=_length(seen, guess, camera), taper=0.012)
    return np.r_[[getattr(form, k) for k in Form.__dataclass_fields__], guess[5:]]


def _refined(seen, camera, start, known, lies_on, readout_s, reaches) -> Turning:
    """The stick on its edges, from one guess (7 or 9 numbers) or from all numbers of a form and its motion."""
    if known is not None:
        motion = start[5:] if len(start) < FORM + 2 else start[FORM:]
        values = np.r_[[getattr(known, k) for k in Form.__dataclass_fields__], motion]
    else:
        values = first_numbers(seen, start, camera) if len(start) < FORM + 2 else start.copy()
    free = np.arange(len(values)) if known is None else np.arange(FORM, len(values))
    anchor = values.copy()
    anchor[[3, 4]] = 0

    def look(values: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        H, g, offsets, looked = equations(seen, camera, values, reach, readout_s)
        H, g = H[: len(values), : len(values)], g[: len(values)]
        more, pull = loose(values, anchor)
        H, g = H + more, g + pull
        if known is None:
            miss, rows = on_lid(values, np.array([*vars(lies_on).values()]))
            rows = rows[:, :FORM] / ON_LID[:, None]
            H[:FORM, :FORM] += rows.T @ rows
            g[:FORM] -= rows.T @ (miss / ON_LID)
        return H[np.ix_(free, free)], g[free], offsets, looked

    for reach in reaches:
        for _ in range(5):
            H, g, _, _ = look(values, reach)
            size = np.sqrt(np.diag(H))
            step = np.zeros(len(values))
            step[free] = np.linalg.solve(H / size / size[:, None] + 1e-6 * np.eye(len(free)), g / size) / size
            values = changed(values, step)
    H, _, offsets, looked = look(values, 1.5)
    spread = np.zeros((len(values), len(values)))
    spread[np.ix_(free, free)] = np.linalg.inv(H)
    sigma, late = np.sqrt(np.diag(spread)), None
    angle, rate = values[FORM], values[FORM + 1]
    if len(values) > FORM + 2:
        rows = later(seen, values)
        turn, faster = rows @ values
        late = float((turn + np.pi) % (2 * np.pi) - np.pi), float(faster), float(np.sqrt(rows[0] @ spread @ rows[0]))
    rms = float(np.sqrt(np.mean(offsets**2))) if len(offsets) else np.inf
    return Turning(Form(*map(float, values[:FORM])), float(angle), float(rate), sigma[: FORM + 2], rms,
                   len(offsets) / max(looked, 1), late, values)  # fmt: skip


def later(seen: list[Sight], values: np.ndarray) -> np.ndarray:
    """(2, N): from all numbers to how far the frames after the event, in the middle of their time, are off the motion before
    it, in angle and in rate."""
    middle, rows = np.mean([s.t for s in seen if s.group == 1]), np.zeros((2, len(values)))
    rows[0, FORM : FORM + 4], rows[1, [FORM + 1, FORM + 3]] = [-1, -middle, 1, middle], [-1, 1]
    return rows


def steady(seen: list[Sight], values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Information that the driver turns on as before: a turntable does not notice what it pushes. For the camera only."""
    if len(values) < FORM + 4:
        return np.zeros((len(values), len(values))), np.zeros(len(values))
    rows = later(seen, values)
    miss = rows @ values
    miss[0] = (miss[0] + np.pi) % (2 * np.pi) - np.pi
    rows, miss = rows / STEADY[:, None], miss / STEADY
    return rows.T @ rows, -rows.T @ miss


def changed(values: np.ndarray, step: np.ndarray) -> np.ndarray:
    values = values + step
    values[5:FORM] = np.clip(values[5:FORM], [0.001, 0.001, 0.03, SQUARE], [0.02, 0.02, 0.5, 0.05])
    return values


def equations(
    seen: list[Sight], camera: Camera, values: np.ndarray, reach: float, readout_s: float = 0.0,
    axis: tuple[np.ndarray, np.ndarray] | None = None, by_camera: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:  # fmt: skip
    """Least squares over all frames: `H`, `g`, the offsets found, and how many samples were looked at.

    Unknowns: the numbers of the form, angle and rate of each group, two leans of the axis (turns about the world's x and y)
    and, when `by_camera(world, normal)` gives a sample's change with them, the camera's numbers. `axis`: (3,) the point
    about which the axis leans and (2,) rad, how much. The long edges tell the angle; the end of the stick, a point that runs
    on a circle, tells the camera most."""
    count = len(values)
    foot, lean = (np.zeros(3), np.zeros(2)) if axis is None else axis
    tilt = geom.rotvec_to_quat([*lean, 0])
    tilted = geom.quat_to_mat(tilt)
    form = Form(*values[:FORM])
    solid = convex(form.points())
    at_end = (solid.corners[solid.edges][..., 0] > form.tip - END).all(1)
    end = Solid(solid.corners, solid.edges[at_end], solid.normals[at_end])
    unknown = count + 2 + (6 if by_camera else 0)
    H, g, offsets, looked = np.zeros((unknown, unknown)), np.zeros(unknown), [np.zeros(0)], 0

    def late_by(row: np.ndarray) -> np.ndarray:
        return geom.row_time(0.0, row, camera.size[1], readout_s)

    for s in seen:
        own = FORM + 2 * s.group
        t = late_by(camera.project(form.outer(values[own] + values[own + 1] * s.t))[0][1]) + s.t
        pos, quat = form.place(values[own] + values[own + 1] * t)
        pos, quat = tilted @ (pos - foot) + foot, geom.quat_mul(tilt, quat)
        for part in (solid, end):
            if part is solid:  # further in lies the tape
                lines = draw(part, camera, pos, quat)
                lines = lines[(lines.local[:, 0] > 0.45 * form.tip) & (lines.room > 1.5 * reach)]
            else:
                lines = draw(part, camera, pos, quat, spacing=0.5, cut=0.5)
                lines = lines[~lines.crease]
            if not len(lines):
                continue
            far = reach * (END_REACH if part is end else 1)
            found = search(s.photo, lines, far, beside=max(1.0, 2 * s.photo.spread))  # what it lies on is black
            w = weights(lines, found, line_sigma=END_SIGMA if part is end else LINE_SIGMA)
            world = lines.local @ geom.quat_to_mat(quat).T + pos
            grad = slopes(camera, world, lines.normal)
            J = np.zeros((len(lines), unknown))
            for k in (*range(FORM), own):
                h = np.zeros(count)
                h[k] = 1e-5
                there, back = (_moved(lines.local, form, values + d, own, t) for d in (h, -h))
                J[:, k] = ((grad @ tilted) * (there - back)).sum(1) / 2e-5
            row_t = s.t + late_by(lines.pixel[:, 1])
            J[:, own + 1] = J[:, own] * row_t
            J[:, count : count + 2] = np.cross(world - foot, grad)[:, :2]
            if by_camera:
                J[:, count + 2 :] = by_camera(world, lines.normal)
            offset = found.offset - J[:, own] * values[own + 1] * (row_t - t)
            H, g = H + J.T @ (J * w[:, None]), g + J.T @ (w * np.nan_to_num(offset))
            offsets.append(offset[found.ok])
            looked += len(lines)
    return H, g, np.concatenate(offsets), looked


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
