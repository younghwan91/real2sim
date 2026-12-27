"""Fit all bodies of one frame at once: the drawn film against the frame, with the colours taken from the frame itself.

Every layer (a face of a body, the table behind) gets its colour from the pixels that show nothing else, carried on
smoothly to the pixels where layers mix. So light, shadow and paint need no model, and what is left to explain is where
the edges are, how fast they move and which body is in front.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..contract import Camera, geom
from . import film
from .chain import Belief, Motion, Pose, moved
from .film import Form


@dataclass(frozen=True)
class Shutter:
    exposure_s: float
    readout_s: float


@dataclass(frozen=True)
class Rules:
    """How much the parts of the fit are trusted."""

    pixel: float = 0.012  # scatter of one pixel, in square roots of linear light
    line: float = 0.25  # px; how far a whole line lies off its true place: paint, wear, light
    smear: float = 0.06  # the same per px of motion blur
    bend: float = 0.3  # the same per px of the rounding of a crease: light decides where along it the shade changes
    count: float = 0.025  # what a pixel counts when two fits are compared: its error is that of many around it
    table: float = 0.0002  # m; how far from the table the lowest corners of a body may seem to be
    flat: float = 0.00005  # m; the same for a body at rest
    lift: float = 0.001  # m; from here on it may really be above the table, or camera and sizes put it below
    overlap: float = 0.0004  # m; how deep two bodies may seem to be in each other
    edge: float = 1.2  # px; half width of a sharp edge in this clip
    enough: float = 0.03  # px; a fit that moves less is done

    def coarser(self, by: int) -> Rules:
        """The same rules for a picture whose pixels are `by` times as large."""
        edge = max(self.edge / by, 0.8 if by > 1 else 0.0)
        return replace(self, line=self.line / by, edge=edge, enough=0.025 * by, count=self.count * by)


@dataclass
class Result:
    """What one look at a frame says about one body."""

    push: np.ndarray  # (12,) gradient towards a better pose, and towards a better velocity and spin
    info: np.ndarray  # (12, 12) of the picture alone
    offset: np.ndarray  # (L,) px: how far each seen line end lies from where it was drawn
    weight: np.ndarray  # (L,) 1/px^2 of those offsets, from the pixels alone
    smear: float  # px: the fastest line end during the exposure

    def pose_info(self, belief: Belief) -> np.ndarray:
        """(6, 6) of the pose alone, when the speed is known as well as in `belief`."""
        known = np.linalg.inv(np.linalg.inv(belief.info)[6:, 6:])
        out = self.info[:6, :6] - self.info[:6, 6:] @ np.linalg.solve(self.info[6:, 6:] + known, self.info[6:, :6])
        return 0.5 * (out + out.T)


def separation(a: Form, pa: Pose, b: Form, pb: Pose) -> tuple[float, np.ndarray, np.ndarray]:
    """The widest gap between two convex bodies over the axes that can separate them: gap in metres (negative: overlap),
    the axis from a to b, and the point where they come closest along it."""
    Ra, Rb = geom.quat_to_mat(pa[1]), geom.quat_to_mat(pb[1])
    A, B = a.corners @ Ra.T + pa[0], b.corners @ Rb.T + pb[0]
    u, v = np.repeat(Ra.T, 3, 0), np.tile(Rb.T, (3, 1))
    crossed = u[:, [1, 2, 0]] * v[:, [2, 0, 1]] - u[:, [2, 0, 1]] * v[:, [1, 2, 0]]
    size = np.sqrt((crossed**2).sum(1))
    axes = np.concatenate([a.normals @ Ra.T, b.normals @ Rb.T, crossed[size > 1e-3] / size[size > 1e-3, None]])
    axes = axes * np.where(axes @ (pb[0] - pa[0]) < 0, -1.0, 1.0)[:, None]
    gaps = (B @ axes.T).min(0) - (A @ axes.T).max(0) - a.radius - b.radius
    k = int(np.argmax(gaps))
    n = axes[k]
    high, low = (A @ n), (B @ n)
    point = 0.5 * (A[high > high.max() - 2e-4].mean(0) + B[low < low.min() + 2e-4].mean(0))
    return float(gaps[k]), n, point


def order(forms: dict[str, Form], poses: dict[str, Pose], camera: Camera) -> list[str]:
    """Front to back. Of two bodies that overlap in the picture, the one on the camera's side of a plane between them is
    in front."""
    ids, eye = list(poses), camera.T(0)[:3, 3]
    hull = {}
    for i, (pos, quat) in poses.items():
        pixels = camera.project(forms[i].corners @ geom.quat_to_mat(quat).T + pos)[0]
        middle = pixels.mean(0)
        hull[i] = cv2.convexHull((middle + 1.1 * (pixels - middle)).astype(np.float32))
    behind = {i: set() for i in ids}  # who must come before i
    for k, i in enumerate(ids):
        for j in ids[k + 1 :]:
            if cv2.intersectConvexConvex(hull[i], hull[j])[0] <= 0:
                continue
            _, n, point = separation(forms[i], poses[i], forms[j], poses[j])
            front, back = (i, j) if (eye - point) @ n < 0 else (j, i)
            behind[back].add(front)
    out: list[str] = []
    while len(out) < len(ids):
        free = [i for i in ids if i not in out and behind[i] <= set(out)]
        rest = free or [i for i in ids if i not in out]
        out.append(min(rest, key=lambda i: np.linalg.norm(poses[i][0] - eye)))
    return out


def smooth_fill(value: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean of `value` over the pixels of `mask` near each pixel, and how much of `mask` is near."""
    size = (int(3 * sigma) | 1,) * 2
    m = mask.astype(np.float32)
    weight = cv2.GaussianBlur(m, size, sigma, borderType=cv2.BORDER_CONSTANT)
    total = cv2.GaussianBlur(value * m[..., None], size, sigma, borderType=cv2.BORDER_CONSTANT)
    return total / np.maximum(weight, 1e-6)[..., None], weight


def fill(value: np.ndarray, mask: np.ndarray, start: np.ndarray, scales: tuple[float, ...]) -> np.ndarray:
    """`value` carried on from the pixels of `mask` to those around it, each from as near as possible: the last of the
    `scales` (px, falling) that finds something wins. `start` where there is nothing at all."""
    out = start
    for sigma in scales:
        near, weight = smooth_fill(value, mask, sigma)
        trust = (weight / (weight + 0.02))[..., None]
        out = near * trust + out * (1 - trust)
    return out


# Colours for the picture of the masks, as different as three channels allow.
SIGNAL = np.array([[8, 0, 0], [0, 8, 0], [0, 0, 8], [6, 6, 0], [6, 0, 6], [0, 6, 6], [5, 5, 5]], np.float32) / 10


class Shot:
    """One frame, cropped, with the plate behind it."""

    def __init__(self, frame: np.ndarray, plate: np.ndarray, known: np.ndarray, camera: Camera,
                 corner: tuple[int, int], rules: Rules, blocked: np.ndarray | None = None,
                 labels: dict[str, np.ndarray] | None = None) -> None:  # fmt: skip
        """`frame` and `plate`: linear light (h, w, 3) of a crop whose first pixel is `corner` = (row, column).
        `known`: where the plate was ever seen; `blocked`: pixels that show something that is not modelled; `labels`:
        the share of each pixel that a body's mask covers."""
        if not known.all():
            near, weight = smooth_fill(plate, known, 6.0)
            far = plate[known].mean(0) if known.any() else np.full(3, 0.2, np.float32)
            trust = (weight / (weight + 1e-3))[..., None]
            plate = np.where(known[..., None], plate, near * trust + far * (1 - trust)).astype(np.float32)
        self.frame, self.plate, self.known = frame, plate, known
        self.camera, self.corner, self.rules = camera, corner, rules
        self.free = np.ones(frame.shape[:2], bool) if blocked is None else ~blocked
        self.labels = labels or {}
        self.flat = None  # a picture of the masks alone, while the fit looks at nothing else
        h, w = frame.shape[:2]
        rows, cols = np.arange(h) + corner[0] + 0.5, np.arange(w) + corner[1] + 0.5
        self.rows = rows
        grid = np.stack(np.meshgrid(cols, rows), -1)
        if np.any(np.abs(camera.dist) > 1e-9):
            flat = cv2.undistortPoints(grid.reshape(-1, 1, 2), camera.K, camera.dist)
            self.rays = flat.reshape(h, w, 2).astype(np.float32)
        else:
            K = camera.K
            self.rays = np.stack([(grid[..., 0] - K[0, 2]) / K[0, 0], (grid[..., 1] - K[1, 2]) / K[1, 1]], -1).astype(
                np.float32
            )

    def draw(self, forms: dict[str, Form], poses: dict[str, Pose], motion: dict[str, Motion], shutter: Shutter,
             finest: float = 2.5, widen: float = 0.0) -> Picture:  # fmt: skip
        """Draw every body. `finest`: px that a line may move between two of the drawn times."""
        height = self.camera.size[1]
        row_tau = (self.rows / height - 0.5) * shutter.readout_s
        reach = 0.5 * shutter.exposure_s
        tau = np.linspace(row_tau[0] - reach - 1e-6, row_tau[-1] + reach + 1e-6, 24)
        front = order(forms, poses, self.camera)
        seen, speed, middle = {}, {}, {}
        for i in front:
            seen[i] = film.sight(forms[i], self.camera, *motion[i].at(poses[i], tau))
            now = film.sight(forms[i], self.camera, *motion[i].at(poses[i], np.zeros(1)))
            lever, pixel = film.levers(now, self.camera, poses[i][0][None])
            rate = lever @ np.concatenate([motion[i].velocity, motion[i].spin])  # px/s at both ends
            middle[i], speed[i] = (now, lever, pixel), np.abs(rate) * shutter.exposure_s
        fastest = max((s[middle[i][0].outline[0]].max(initial=0) for i, s in speed.items()), default=0)
        count = 1 if fastest < 0.7 else int(np.clip(np.ceil(fastest / (finest + widen)), 3, 24))
        times = ((np.arange(count) + 0.5) / count - 0.5) * shutter.exposure_s
        bodies = {}
        for i in front:
            window = self._window(seen[i], widen)
            if window is None:
                continue
            step = np.sqrt((speed[i] ** 2).mean(1)) / count
            bend = middle[i][0].bend[0]
            half = np.sqrt((self.rules.edge + widen) ** 2 + (0.8 * step) ** 2 + (0.5 * bend) ** 2)
            still = speed[i][middle[i][0].outline[0]].max(initial=0) < 0.5  # once is enough
            when = row_tau[window[0]][None] + (np.zeros((1, 1)) if still else times[:, None])
            bodies[i] = film.draw(forms[i], seen[i], tau, when, self.rays[window], window, half)
        ends = {i: (*middle[i][1:], middle[i][0].bend[0]) for i in bodies}
        return Picture(self, bodies, ends, {i: speed[i] for i in bodies}, shutter)

    def paint_labels(self, widen: float) -> None:
        """Fit to the masks from now on: every body in a colour of its own over a dark table. No light, no shadow."""
        picture = np.full(self.frame.shape, 0.04, np.float32)
        for k, m in enumerate(self.labels.values()):
            picture += m[..., None] * (SIGNAL[k % len(SIGNAL)] - 0.04)
        self.flat = cv2.GaussianBlur(np.maximum(picture, 0), (0, 0), widen / 2.2) if widen else picture

    def _window(self, seen: film.Sight, widen: float) -> tuple[slice, slice] | None:
        T, K = self.camera.T(0), self.camera.K
        points = (seen.contact[seen.outline | seen.crease] - T[:3, 3]) @ T[:3, :3]
        x = K[0, 0] * points[..., 0] / points[..., 2] + K[0, 2] - self.corner[1]
        y = K[1, 1] * points[..., 1] / points[..., 2] + K[1, 2] - self.corner[0]
        pad = 8 + widen
        h, w = self.frame.shape[:2]
        y0, y1 = int(np.clip(y.min() - pad, 0, h)), int(np.clip(y.max() + pad, 0, h))
        x0, x1 = int(np.clip(x.min() - pad, 0, w)), int(np.clip(x.max() + pad, 0, w))
        return (slice(y0, y1), slice(x0, x1)) if y1 - y0 > 4 and x1 - x0 > 4 else None


class Picture:
    """The bodies of a frame as drawn, and the comparison with the frame."""

    def __init__(self, shot: Shot, bodies: dict[str, film.Drawn], ends: dict, speed: dict, shutter: Shutter) -> None:
        self.shot, self.bodies, self.ends, self.speed, self.shutter = shot, bodies, ends, speed, shutter
        h, w = shot.frame.shape[:2]
        count = max((len(b.cover) for b in bodies.values()), default=1)
        self.count = count
        through = np.ones((count, h, w), np.float32)  # light that passes everything in front so far
        self.through, self.share = {}, {}
        for i, b in bodies.items():  # front to back
            rows, cols = b.window
            t = through[:, rows, cols].copy()
            self.through[i] = t
            visible = t * b.cover
            self.share[i] = {f: (visible * part).mean(0) for f, part in b.parts.items()}
            through[:, rows, cols] = t * (1 - b.cover)
        self.behind = through.mean(0)

    def colours(self, margin: int) -> None:
        """Take every layer's colour from the pixels that show only it, at least `margin` px away from the others."""
        shot, self.compared = self.shot, None
        if shot.flat is not None:
            self.table, self.mean = np.full(shot.frame.shape, 0.04, np.float32), {}
            tone = {i: SIGNAL[k % len(SIGNAL)] for k, i in enumerate(shot.labels)}
            self.paint = {(i, f): np.broadcast_to(tone[i], (*share.shape, 3))
                          for i, parts in self.share.items() if i in tone for f, share in parts.items()}  # fmt: skip
            return
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
        scales = (12.0, 5.0, 2.0) if margin < 3 else (12.0, 7.0)

        def inner(share: np.ndarray, free: np.ndarray) -> np.ndarray:
            pure = ((share > 0.985) & free).astype(np.uint8)
            return cv2.erode(pure, around, borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0

        ratio = np.sqrt((shot.frame + 0.002) / (shot.plate + 0.002))
        taken = np.zeros(shot.free.shape, bool)
        for mask in shot.labels.values():
            taken |= mask > 0.02
        pure = inner(self.behind, shot.free & shot.known & ~taken)
        self.table = shot.plate * fill(ratio, pure, np.ones((1, 1, 3), np.float32), scales) ** 2
        self.paint, self.mean, poor = {}, {}, []
        for i, b in self.bodies.items():
            frame, free = shot.frame[b.window], shot.free[b.window]
            if i in shot.labels:  # only the body's own pixels know its colour
                free = free & (shot.labels[i][b.window] > 0.9)
            for f, share in self.share[i].items():
                pure = inner(share, free)
                n = int(pure.sum())
                if n >= 40:
                    self.mean[i, f] = mean = frame[pure].mean(0)
                    self.paint[i, f] = fill(frame, pure, mean, scales)
                elif share.max(initial=0) > 0.05:
                    poor.append((i, f))
        if poor:
            self._mix(poor)
        self._tune()

    def _tune(self) -> None:
        """Let every face's colour differ from what its pure pixels say by a plane over the picture, so that the drawing
        fits best. Without this the mixed pixels would pull at the edges until they make up for a wrong colour."""
        shot = self.shot
        keys = [k for k in self.paint if self.share[k[0]][k[1]].max(initial=0) > 0.02]
        if not keys:
            return
        h, w = shot.free.shape
        on = np.zeros((h, w), bool)
        for i, f in keys:
            on[self.bodies[i].window] |= self.share[i][f] > 0.02
        on &= shot.free
        number = np.full((h, w), -1)
        number[on] = np.arange(on.sum())
        light = self.light()
        r, weight = self._compare()
        columns, places = np.zeros((int(on.sum()), 3 * len(keys)), np.float32), []
        for n, (i, f) in enumerate(keys):
            window, share = self.bodies[i].window, self.share[i][f]
            y, x = np.mgrid[window]
            x, y = (x - x.mean()) / 40, (y - y.mean()) / 40
            row = number[window]
            here = (row >= 0) & (share > 0)
            for k, plane in enumerate((1.0, x, y)):
                columns[row[here], 3 * n + k] = (share * plane)[here]
            places.append((x, y))
        scale = 0.5 / np.sqrt(np.maximum(light[on], 0) + 0.002) / shot.rules.pixel
        same = np.sqrt((scale**2).mean(1))  # one weight for the three channels: one system instead of three
        root = np.sqrt(weight[on])
        a = columns * (same * root)[:, None].astype(np.float32)
        b = (r[on] / scale * (same * root)[:, None]).astype(np.float32)
        level = np.array([max(float(np.mean(self.mean.get(k, 0.1))), 0.01) for k in keys])
        H = (a.T @ a).astype(np.float64) + np.diag(1 / np.repeat(0.15 * level, 3) ** 2)
        change = np.linalg.solve(H, a.T @ b).astype(np.float32)
        for n, k in enumerate(keys):
            x, y = places[n]
            field = change[3 * n] + change[3 * n + 1] * x[..., None] + change[3 * n + 2] * y[..., None]
            self.paint[k] = np.maximum(self.paint[k] + field, 0)

    def _mix(self, poor: list[tuple[str, int]]) -> None:
        """Faces that no pixel shows alone: the constant colours that explain the mixed pixels best."""
        shot = self.shot
        rest = shot.frame - self.behind[..., None] * self.table
        for i, b in self.bodies.items():
            for f, share in self.share[i].items():
                if (i, f) in self.paint:
                    rest[b.window] -= share[..., None] * self.paint[i, f]
        columns = []
        for i, f in poor:
            whole = np.zeros(shot.free.shape, np.float32)
            whole[self.bodies[i].window] = self.share[i][f] * shot.free[self.bodies[i].window]
            columns.append(whole)
        used = sum(columns) > 0.02
        A = np.stack([c[used] for c in columns], -1).astype(np.float64)
        same = []
        for i, _ in poor:  # the body's other faces are the best guess
            others = [m for (j, _), m in self.mean.items() if j == i]
            same.append(np.mean(others, 0) if others else np.full(3, 0.2))
        pull = 30.0 * np.eye(len(poor))
        colour = np.linalg.solve(A.T @ A + pull, A.T @ rest[used] + pull @ np.array(same))
        for (i, f), c in zip(poor, np.clip(colour, 0, 1.5)):
            self.paint[i, f] = np.broadcast_to(c.astype(np.float32), (*self.share[i][f].shape, 3))

    def light(self) -> np.ndarray:
        """The drawn picture in linear light."""
        out = self.behind[..., None] * self.table
        for i, b in self.bodies.items():
            for f, share in self.share[i].items():
                if (i, f) in self.paint:
                    out[b.window] += share[..., None] * self.paint[i, f]
        return out

    def residual(self) -> tuple[np.ndarray, np.ndarray]:
        """(h, w, 3) frame minus drawing in square roots of light, over the pixel scatter, and the weight of each pixel."""
        if self.compared is None:
            self.compared = self._compare()
        return self.compared

    def _compare(self) -> tuple[np.ndarray, np.ndarray]:
        self.root = np.sqrt(np.maximum(self.light(), 0) + 0.002)
        frame = self.shot.frame if self.shot.flat is None else self.shot.flat
        r = (np.sqrt(frame + 0.002) - self.root) / self.shot.rules.pixel
        size = np.sqrt((r * r).mean(-1))
        weight = np.minimum(1, 4.0 / np.maximum(size, 1e-6)) * self.shot.free
        if self.shot.flat is not None:
            return r, np.minimum(1, 30.0 / np.maximum(size, 1e-6)) * self.shot.free
        return r, np.where((self.behind > 0.02) & ~self.shot.known, 0.3 * weight, weight)

    def value(self, i: str) -> float:
        """What the residual costs where body i is drawn or its mask is, single pixels limited to 5 sigmas."""
        r, weight = self.residual()
        near = np.zeros(weight.shape, bool)
        if i in self.bodies:
            near[self.bodies[i].window] = self.bodies[i].cover.max(0) > 0.01
        if i in self.shot.labels:
            near |= self.shot.labels[i] > 0.02
        near = (cv2.dilate(near.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (weight > 0)
        return 0.5 * self.shot.rules.count * float(np.minimum((r[near] ** 2).mean(-1), 25).sum())

    def cost(self) -> float:
        """Half the sum of squares of `residual`, growing only linearly beyond 4."""
        r, weight = self.residual()
        size = np.sqrt((r * r).mean(-1))
        return float((np.where(size < 4, 0.5 * size * size, 4 * size - 8) * (weight > 0)).sum())

    def look(self, ids: Iterable[str]) -> dict[str, Result]:
        """What the difference says about each of these bodies that is in the picture."""
        r, weight = self.residual()
        return {
            i: self._one(i, r[self.bodies[i].window], weight[self.bodies[i].window]) for i in ids if i in self.bodies
        }

    def _own(self, i: str, k: np.ndarray, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cover and light of body i at the times k and the pixels y, x of the crop."""
        b = self.bodies[i]
        rows, cols = b.window
        on = np.flatnonzero((y >= rows.start) & (y < rows.stop) & (x >= cols.start) & (x < cols.stop))
        cover, light = np.zeros(len(y), np.float32), np.zeros((len(y), 3), np.float32)
        at = (k[on] if len(b.cover) > 1 else np.zeros_like(k[on]), y[on] - rows.start, x[on] - cols.start)
        cover[on] = b.cover[at]
        for f, part in b.parts.items():
            if (i, f) in self.paint:
                light[on] += part[at][:, None] * self.paint[i, f][at[1:]]
        return cover, light

    def reach(self, step: dict[str, np.ndarray]) -> float:
        """px: how far a step moves the line end that moves most, within the exposure."""
        half = 0.5 * self.shutter.exposure_s
        ends = [
            np.abs(self.ends[i][0] @ x[:6]) + half * np.abs(self.ends[i][0] @ x[6:])
            for i, x in step.items()
            if i in self.ends
        ]
        return max((e.max() for e in ends), default=0.0)

    def _slopes(self, i: str, free: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """The pixels (N,) of a body's window, of those that are `free`, in which its lines show, and per line the change
        of the picture there (2, N, 3): by its shift outward and by its speed outward."""
        b, (_, h, w) = self.bodies[i], self.bodies[i].cover.shape
        push = self.through[i] * b.slope * free
        at = np.flatnonzero(np.abs(push) > 1e-4)
        shown = np.zeros(h * w, bool)
        shown[at % (h * w)] = True
        folds = {}
        for e, (one, two, s) in b.folds.items():
            if (i, one) in self.paint and (i, two) in self.paint:
                folds[e] = one, two, self.through[i] * b.cover * s * free
                shown |= np.abs(folds[e][2]).max(0).reshape(-1) > 1e-4
        used = np.flatnonzero(shown)
        place = np.zeros(h * w, np.int64)
        place[used] = np.arange(len(used))
        out: dict[int, np.ndarray] = {}
        if len(at):
            k, y, x = np.unravel_index(at, push.shape)
            own = self._own(i, k, y + b.window[0].start, x + b.window[1].start)[1]
            back = self.table[b.window][y, x]
            behind = list(self.bodies)
            for j in reversed(behind[behind.index(i) + 1 :]):
                cover, light = self._own(j, k, y + b.window[0].start, x + b.window[1].start)
                back = back + cover[:, None] * (light - back)
            # A line that moves outward comes nearer to the pixels outside of it, hence the minus.
            change = -push.reshape(-1)[at, None] * (own - back) / self.count
            once = k if len(b.cover) > 1 else np.zeros_like(k)
            line, spot, tau = b.which[once, y, x], place[y * w + x], b.tau[once, y]
            for e in np.unique(line):
                pick = np.flatnonzero(line == e)
                total = [
                    np.bincount(spot[pick], change[pick, c] * t, len(used)) for t in (1.0, tau[pick]) for c in range(3)
                ]
                out[int(e)] = np.stack(total, -1).reshape(-1, 2, 3).transpose(1, 0, 2)
        for e, (one, two, share) in folds.items():
            paint = (self.paint[i, one] - self.paint[i, two]).reshape(-1, 3)[used]
            shift, faster = share.mean(0), (share * b.tau[..., None]).mean(0)
            step = [x.reshape(-1)[used, None] * -paint for x in (shift, faster)]
            out[e] = out.get(e, 0) + np.stack(step)
        return used, out

    def _one(self, i: str, r: np.ndarray, weight: np.ndarray) -> Result:
        b, rules = self.bodies[i], self.shot.rules
        lever, pixel, bend = self.ends[i]
        used, slopes = self._slopes(i, weight > 0)
        if not slopes:
            return Result(np.zeros(12), np.zeros((12, 12)), np.zeros(0), np.zeros(0), 0.0)
        y, x = np.divmod(used, b.cover.shape[2])
        first = [b.window[1].start + self.shot.corner[1] + 0.5, b.window[0].start + self.shot.corner[0] + 0.5]
        spots = np.stack([x, y], -1) + first
        root = np.sqrt(weight.reshape(-1)[used])[:, None]
        scale = 0.5 / self.root[b.window].reshape(-1, 3)[used] / rules.pixel * root  # d (scaled square root) / d light
        columns, sigma = [[], []], []
        for e, some in slopes.items():
            a, c = pixel[e]
            along = ((spots - a) @ (c - a)) / max((c - a) @ (c - a), 1e-9)
            for out, column in zip(columns, some * scale):
                out += [(column * (1 - along)[:, None]).reshape(-1), (column * along[:, None]).reshape(-1)]
            always = rules.line**2 + (rules.bend * bend[e]) ** 2
            sigma += [np.sqrt(always + (rules.smear * blur) ** 2) for blur in self.speed[i][e]]
        # A smear is as uncertain at each of its two ends as a sharp line.
        sigma = np.r_[sigma, 2 * np.array(sigma) / max(self.shutter.exposure_s, 1e-3)]
        place, speed = (np.stack(some, -1).astype(np.float64) for some in columns)
        # When the shutter was open for each end: only there its place and its speed are wrong independently.
        when = (place * speed).sum(0) / np.maximum((place * place).sum(0), 1e-9)
        G = np.concatenate([place, speed - when * place], 1)
        M = G.T @ G
        g = G.T @ (r.reshape(-1, 3)[used] * root).reshape(-1)
        # Each line end is wrong by its own unknown offset: M -> (M^-1 + Sigma)^-1, without inverting M.
        whole = np.eye(len(M)) + M * np.square(sigma)[None]
        M_, g_ = np.linalg.solve(whole, M), np.linalg.solve(whole, g)
        lever = np.concatenate([lever[e] for e in slopes])
        n = len(lever)
        ends = np.zeros((2 * n, 12))
        ends[:n, :6], ends[:n, 6:], ends[n:, 6:] = lever, when[:, None] * lever, lever
        info = ends.T @ M_ @ ends
        offset = np.linalg.solve(M[:n, :n] + np.diag(1e-2 / np.square(sigma[:n])), g[:n])
        return Result(ends.T @ g_, 0.5 * (info + info.T), offset, np.diag(M)[:n].copy(), float(self.speed[i].max()))


class _Climb:
    """The fit of a frame at one softness: for every body the best state so far, what it costs, and what the picture says
    there. A step is drawn for all bodies at once, and each keeps it or, when it did not help, takes a shorter one."""

    def __init__(self, shot: Shot, forms: dict[str, Form], shutter: Shutter, beliefs: dict[str, Belief], held: frozenset[str],
                 resting: bool, widen: float, margin: int) -> None:  # fmt: skip
        self.shot, self.forms, self.shutter, self.beliefs, self.held = shot, forms, shutter, beliefs, held
        self.resting, self.widen, self.margin = resting, widen, margin
        self.poses: dict[str, Pose] = {}
        self.motion: dict[str, Motion] = {}
        self.found: dict[str, Result] = {}
        self.cost = dict.fromkeys(beliefs, np.inf)

    def consider(self, poses: dict[str, Pose], motion: dict[str, Motion]) -> tuple[Picture, list[str]]:
        """Draw a state, and take it for those bodies that it suits better than what they had."""
        picture = self.shot.draw(self.forms, poses, motion, self.shutter, widen=self.widen)
        picture.colours(self.margin)
        rules, better = self.rules(poses), []
        for i, one in self.beliefs.items():
            cost = picture.value(i) + one.cost(poses[i], motion[i]) + sum(rule.cost for rule in rules if i in rule.rows)
            if i not in self.poses or cost < self.cost[i]:
                self.cost[i] = cost
                better.append(i)
        self.poses, self.motion = (new | {i: old[i] for i in self.beliefs if i not in better}
                                   for old, new in ((self.poses, poses), (self.motion, motion)))  # fmt: skip
        self.found = {i: one for i, one in self.found.items() if i not in better} | picture.look(better)
        return picture, better

    def go(self, rounds: int) -> None:
        share = dict.fromkeys(self.beliefs, 1.0)
        for _ in range(rounds):
            step = _step(self.poses, self.motion, self.beliefs, self.found, self.rules(self.poses))
            poses = {i: moved(pose, share[i] * step[i][:6]) if i in step else pose for i, pose in self.poses.items()}
            motion = {i: m.faster(share[i] * step[i][6:]) if i in step else m for i, m in self.motion.items()}
            picture, better = self.consider(poses, motion)
            share = {i: min(2 * x, 1.0) if i in better else x / 3 for i, x in share.items()}
            if picture.reach({i: share[i] * x for i, x in step.items()}) < self.shot.rules.enough:
                break

    def rules(self, poses: dict[str, Pose]) -> list[Rule]:
        return contacts(self.shot.rules, self.forms, poses, self.held, self.resting)


def settle(shot: Shot, forms: dict[str, Form], poses: dict[str, Pose], motion: dict[str, Motion], shutter: Shutter,
           steps: tuple[tuple[float, int, int], ...], beliefs: dict[str, Belief],
           resting: bool = False) -> Settled:  # fmt: skip
    """Move the bodies of a frame that have a belief until the drawing fits and the beliefs and the rules of contact are
    kept; the others stay where they are. `steps`: (extra softness in px, margin in px, rounds); with a negative margin the
    masks are fitted instead of the frame."""
    begin, held, sharp = (poses, motion), frozenset(i for i in poses if i not in beliefs), shot.frame
    for level, (widen, margin, rounds) in enumerate(steps):
        shot.flat = None
        if margin < 0:
            if len(shot.labels) == 0:
                continue
            shot.paint_labels(widen)
        else:
            shot.frame = cv2.GaussianBlur(sharp, (0, 0), widen / 2.2) if widen else sharp
        climb = _Climb(shot, forms, shutter, beliefs, held, resting, widen, margin)
        if level and level == len(steps) - 1:  # what the softer pictures said may be worse than the beginning
            climb.consider(*begin)
        climb.consider(poses, motion)
        climb.go(rounds)
        poses, motion = climb.poses, climb.motion
    shot.frame, shot.flat = sharp, None
    picture = shot.draw(forms, poses, motion, shutter)
    picture.colours(max(steps[-1][1], 2))
    return Settled(poses, motion, picture, picture.look(beliefs), contacts(shot.rules, forms, poses, held, resting))


@dataclass
class Settled:
    poses: dict[str, Pose]
    motion: dict[str, Motion]
    picture: Picture
    results: dict[str, Result]
    rules: list[Rule]  # what contact still asks for


LIMIT = np.array([0.006] * 3 + [0.15] * 3 + [0.3] * 3 + [6.0] * 3)  # m, rad, m/s, rad/s: the longest single step


@dataclass
class Rule:
    """One thing that contact asks for: `rows` . change = `gap`, with `weight`."""

    rows: dict[str, np.ndarray]  # body -> (6,)
    gap: float
    weight: float  # 1/m^2
    cost: float


def contacts(
    rules: Rules, forms: dict[str, Form], poses: dict[str, Pose], held: frozenset[str], resting: bool
) -> list[Rule]:
    """The two lowest corners of a body are on the table, unless they are well above it: what tips turns about an edge that
    stays down. A body at rest has every corner on the table that is close to it. No body is inside another."""
    out, up = [], np.array([0, 0, 1.0])
    for i, (pos, quat) in poses.items():
        if i in held:
            continue
        arm = forms[i].corners @ geom.quat_to_mat(quat).T
        height = arm[:, 2] + pos[2] - forms[i].radius
        low = np.argsort(height)
        low = low[height[low] < height[low[0]] + 0.0015] if resting else low[:2]
        for k in low:
            sigma, share = rules.flat if resting else rules.table, 1 + (height[k] / rules.lift) ** 2
            cost = 0.5 * (rules.lift / sigma) ** 2 * np.log(share)
            out.append(Rule({i: np.r_[up, np.cross(arm[k], up)]}, -height[k], 1 / sigma**2 / share, cost))
    ids = list(poses)
    for n, i in enumerate(ids):
        for j in ids[n + 1 :]:
            size = np.linalg.norm(forms[i].size) + np.linalg.norm(forms[j].size)
            if (i in held and j in held) or np.linalg.norm(poses[i][0] - poses[j][0]) > 0.6 * size:
                continue
            gap, axis, point = separation(forms[i], poses[i], forms[j], poses[j])
            if gap < 0:
                rows = {
                    i: -np.r_[axis, np.cross(point - poses[i][0], axis)],
                    j: np.r_[axis, np.cross(point - poses[j][0], axis)],
                }
                out.append(Rule(rows, -gap, 1 / rules.overlap**2, 0.5 * (gap / rules.overlap) ** 2))
    return out


def _step(poses: dict[str, Pose], motion: dict[str, Motion], beliefs: dict[str, Belief], found: dict[str, Result],
          rules: list[Rule]) -> dict[str, np.ndarray]:  # fmt: skip
    """The step that suits the picture, the beliefs and the rules of contact together. A body that the picture does not
    show follows the other two."""
    if not beliefs:
        return {}
    ids = list(beliefs)
    H, g = np.zeros((12 * len(ids),) * 2), np.zeros(12 * len(ids))
    for k, i in enumerate(ids):
        at = slice(12 * k, 12 * k + 12)
        info = beliefs[i].share(poses[i], motion[i]) * beliefs[i].info
        H[at, at], g[at] = info, info @ beliefs[i].gap(poses[i], motion[i])
        if i in found:
            H[at, at] += found[i].info
            g[at] += found[i].push
    for rule in rules:
        full = np.zeros(len(g))
        for i, row in rule.rows.items():
            if i in beliefs:
                full[12 * ids.index(i) : 12 * ids.index(i) + 6] = row
        H += np.outer(full, full) * rule.weight
        g += full * rule.gap * rule.weight
    size = np.sqrt(np.maximum(np.diag(H), 1e-9))
    x = np.linalg.solve(H / size / size[:, None] + 1e-6 * np.eye(len(H)), g / size) / size
    return {i: np.clip(x[12 * k : 12 * k + 12], -LIMIT, LIMIT) for k, i in enumerate(beliefs)}
