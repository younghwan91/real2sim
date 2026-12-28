"""How a thing turns about a fixed axis, measured on the flat pattern that lies on its disc.

Undo the turn, and all frames must show the same pattern. The pattern is their robust mean; it is eliminated exactly, so that only
the axis and the rate are left to find (variable projection: Golub and Pereyra 1973). That is
sharper than any outline: tape on a disc gives thousands of samples in every frame.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..contract import Poses, Refused, geom, mesh
from .film import Film, sample

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
AGREE = 0.15  # by how much brightness, relative to the bare disc, a frame may differ before it counts as an outlier
STEPS = np.array([2e-4, 2e-4, 2e-3])  # m, m, rad/s: for the slopes
DEGREE = 5  # of the smooth light on the bare disc
BRIGHT = 1.3  # over the bare disc: nothing that lies flat on it. A glint, or wood that stands out of it


@dataclass(frozen=True)
class Turn:
    """A frame that turns with the thing: x points along the thing at `angle`, y to its left, z up from the disc."""

    x: float  # m, where the axis meets the top of the disc
    y: float
    z: float
    angle: float  # rad about +Z at t = 0
    rate: float  # rad/s
    lean: tuple[float, float] = (0.0, 0.0)  # slope of the disc's top along the world's x and y

    def world(self, points: np.ndarray, t: np.ndarray | float) -> np.ndarray:
        """Points (..., 3) of the turning frame in the world at time `t` (scalar or broadcast over the points)."""
        angle = self.angle + self.rate * np.asarray(t)
        c, s = np.cos(angle), np.sin(angle)
        x, y = points[..., 0] * c - points[..., 1] * s, points[..., 0] * s + points[..., 1] * c
        z = self.z + self.lean[0] * x + self.lean[1] * y + points[..., 2]
        return np.stack([self.x + x, self.y + y, z], -1)

    def inside(self, world: np.ndarray, t: np.ndarray | float) -> np.ndarray:
        """The inverse of `world`."""
        angle = self.angle + self.rate * np.asarray(t)
        c, s = np.cos(angle), np.sin(angle)
        x, y = world[..., 0] - self.x, world[..., 1] - self.y
        z = world[..., 2] - self.z - self.lean[0] * x - self.lean[1] * y
        return np.stack([x * c + y * s, y * c - x * s, z], -1)

    def directions(self, vectors: np.ndarray, t: float) -> np.ndarray:
        c, s = np.cos(self.angle + self.rate * t), np.sin(self.angle + self.rate * t)
        x, y, z = np.moveaxis(vectors, -1, 0)
        return np.stack([x * c - y * s, x * s + y * c, z], -1)


@dataclass(frozen=True)
class Lid:
    """The flat top of the disc, in the world."""

    x: float  # m, its middle
    y: float
    z: float
    radius: float
    lean: tuple[float, float]  # slope along the world's x and y

    def under(self, x: float, y: float) -> float:
        """Its height at a place."""
        return self.z + self.lean[0] * (x - self.x) + self.lean[1] * (y - self.y)


def lid(body: mesh.Mesh) -> Lid:
    """The highest flat part of a body that faces up."""
    corners = body.vertices[body.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(normal, axis=1)
    height = corners[..., 2].mean(1)
    flat = (normal[:, 2] > np.cos(np.radians(4)) * size) & (size > 0)
    flat &= height > body.vertices[:, 2].mean()
    points = np.unique(corners[flat].reshape(-1, 3), axis=0) if flat.any() else body.vertices[:1]
    low, high = points.min(0), points.max(0)
    if (high - low)[:2].min() < np.ptp(body.vertices, axis=0)[:2].min() / 4:
        raise Refused("no_disc", "what the thing lies on is not flat on top")
    x, y = (low + high)[:2] / 2
    a, b, z = np.linalg.lstsq(np.c_[points[:, :2] - [x, y], np.ones(len(points))], points[:, 2], rcond=None)[0]
    return Lid(float(x), float(y), float(z), float((high - low)[:2].mean() / 2), (float(a), float(b)))


def from_poses(poses: Poses, thing: str, top: Lid) -> Turn:
    """The turn that the measured poses describe, on the disc `top`."""
    pos, quat = poses.pos[thing], poses.quat[thing]
    ok = np.isfinite(quat).all(1) & np.isfinite(pos).all(1)
    if ok.sum() < 2 or np.abs(quat[ok, 1:3]).max() > 0.02:
        raise Refused("does_not_turn", f"{thing} does not turn about a vertical axis in the poses given")
    t, pos = poses.t[ok], pos[ok]
    angle = np.unwrap(2 * np.arctan2(quat[ok, 3], quat[ok, 0]))
    if np.ptp(angle) < 0.05:
        raise Refused("does_not_turn", f"{thing} turns by only {np.degrees(np.ptp(angle)):.1f} degrees")
    c, s, one, zero = np.cos(angle), np.sin(angle), np.ones(len(t)), np.zeros(len(t))
    rows = np.concatenate([np.stack([one, zero, c, -s], 1), np.stack([zero, one, s, c], 1)])
    x, y, *_ = np.linalg.lstsq(rows, pos[:, :2].T.ravel(), rcond=None)[0]
    rate, start = np.polyfit(t, angle, 1)
    return Turn(float(x), float(y), top.under(x, y), float(start), float(rate), top.lean)


def carried(
    film: Film, turn: Turn, poses: Poses, thing: str, points: np.ndarray
) -> tuple[float, np.ndarray, dict[int, float]]:
    """Angle about the vertical and shift (3,) from the turning frame into the asset frame that, moved by `poses`, draw `points` (N, 3)
    closest to where the turn has them in the pictures; and for each frame of the film with a pose the RMS distance in px of the
    camera's grid that remains. The poses decide where the thing is drawn, the turn only how it looks. The height is not fitted: the
    thing lies on the disc."""
    film = film.part(np.isfinite(poses.at(thing, film.t)[0]).all(1))
    seen, (pos, quat) = film.pixels(turn.world(points, film.t[:, None]))[0], poses.at(thing, film.t)
    turns = np.stack([geom.quat_to_mat(q) for q in quat])
    above = float(np.mean(turn.z - pos[:, 2]))

    def off(p: np.ndarray) -> np.ndarray:
        placed = rotated(points, p[0]) + [p[1], p[2], above]
        there = film.pixels(np.einsum("fij,nj->fni", turns, placed) + pos[:, None])[0]
        return (there - seen) / film.scale

    start = (turn.inside(pos, film.t)[:, :2]).mean(0)  # the asset's origin in the turning frame
    angle = float(np.median(turn.angle + turn.rate * film.t - 2 * np.arctan2(quat[:, 3], quat[:, 0])))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    p = np.r_[angle, -(rotated(np.r_[start, 0.0], angle)[:2])]
    p = least_squares(
        lambda q: np.nan_to_num(off(q)).ravel(), p, x_scale=[1e-2, 1e-3, 1e-3], loss="soft_l1", f_scale=3.0
    ).x
    left = np.sqrt(np.nanmean((off(p) ** 2).sum(-1), axis=1))
    return float(p[0]), np.r_[p[1:], above], dict(zip(film.frames.tolist(), left.tolist()))


def rotated(points: np.ndarray, angle: float) -> np.ndarray:
    """Points (..., 3) turned about +Z."""
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


@dataclass
class Bare:
    """The disc where nothing lies on it: a polynomial over the disc's top, one column of `terms` per colour."""

    x: float
    y: float
    radius: float
    terms: np.ndarray
    level: float  # median over the disc, one channel

    def __call__(self, world: np.ndarray) -> np.ndarray:
        x, y = (world[..., 0] - self.x) / self.radius, (world[..., 1] - self.y) / self.radius
        return (_powers(x, y) @ self.terms).astype(np.float32)


def _powers(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xs, ys = [np.ones_like(x)], [np.ones_like(y)]
    for _ in range(DEGREE):
        xs.append(xs[-1] * x)
        ys.append(ys[-1] * y)
    return np.stack([xs[i] * ys[j] for i in range(DEGREE + 1) for j in range(DEGREE + 1 - i)], -1)


def bare(film: Film, turn: Turn, radius: float, step: float = 0.002) -> Bare:
    """What a place on the disc shows in most frames, in which nothing lies there, made smooth over the disc."""
    points = _grid(0.94 * radius, step)
    pixel, _ = film.pixels(replace(turn, angle=0.0, rate=0.0).world(points, 0.0))
    seen = np.stack([sample(p, pixel) for p in film.images])
    seen[~np.stack([free(film, i, pixel) for i in range(len(film.t))])] = np.nan
    points, seen = points[np.isfinite(seen).any((0, 2))], seen[:, np.isfinite(seen).any((0, 2))]
    if len(points) < 200:
        raise Refused("no_disc", "the top of the disc is hardly seen")
    light = seen @ LUMA
    guess = np.nanquantile(light, 0.7, axis=0)
    for _ in range(3):
        near = np.abs(light - guess) < 5
        mean = np.nansum(np.where(near[..., None], seen, 0), 0) / np.maximum(near.sum(0), 1)[:, None]
        guess = np.where(near.sum(0) > 3, mean @ LUMA, np.nan)
    ok = np.isfinite(guess)
    powers = _powers(points[ok, 0] / radius, points[ok, 1] / radius)
    terms = []
    for value in mean[ok].T:
        weight = np.ones(len(value))
        for _ in range(20):
            fit = np.linalg.lstsq(powers * weight[:, None], value * weight, rcond=None)[0]
            weight = 1 / np.sqrt(1 + (value - powers @ fit) ** 2)
        terms.append(fit)
    terms = np.stack(terms, -1)
    return Bare(turn.x, turn.y, radius, terms, float(np.median(powers @ terms @ LUMA)))


def _grid(radius: float, step: float) -> np.ndarray:
    """(N, 3) points on the disc."""
    x, y = np.meshgrid(np.arange(-radius, radius, step), np.arange(-radius, radius, step))
    keep = np.hypot(x, y) < radius
    return np.stack([x[keep], y[keep], np.zeros(keep.sum())], -1)


def free(film: Film, i: int, pixel: np.ndarray) -> np.ndarray:
    """(N,) bool: no other object is in front of these places in frame `i` of the film."""
    if not film.others[i].any():
        return np.ones(pixel.shape[:-1], bool)
    wide = cv2.dilate(film.others[i].astype(np.float32), np.ones((7, 7)))
    return np.nan_to_num(sample(wide, pixel / film.scale), nan=1.0) < 0.01


def ratios(film: Film, height: float, clean: Bare, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """(F, h, w) float32: brightness of the pictures over that of the bare disc, 1 outside of it; and the first row and column (2,)
    of the part of the film that holds the disc up to `reach` from its axis."""
    camera, eye = film.camera, film.camera.T()[:3, 3]
    rim = clean.radius * np.stack([np.cos(a := np.linspace(0, 2 * np.pi, 90)), np.sin(a)], -1) * reach / clean.radius
    pixel, _ = film.pixels(np.c_[rim + [clean.x, clean.y], np.full(90, height)])
    low = np.clip(np.floor(pixel.min(0)) - 20, 0, None).astype(int)
    high = np.minimum(np.ceil(pixel.max(0)).astype(int) + 20, film.shape[::-1])
    grid = np.stack(np.meshgrid(*(np.arange(a, b) + 0.5 for a, b in zip(low, high))), -1)
    flat = cv2.undistortPoints(((grid + film.corner) / film.scale).reshape(-1, 1, 2), camera.K, camera.dist)[:, 0]
    ray = np.c_[flat, np.ones(len(flat))] @ camera.T()[:3, :3].T
    world = eye + ray * ((height - eye[2]) / ray[:, 2:])
    on = np.hypot(world[:, 0] - clean.x, world[:, 1] - clean.y) < reach
    light = np.maximum(clean(world) @ LUMA, 0.2 * clean.level).reshape(grid.shape[:2])
    on = on.reshape(light.shape)
    part = film.images[:, low[1] : high[1], low[0] : high[0]]
    return np.stack([np.where(on, (p.astype(np.float32) @ LUMA) / light, 1.0).astype(np.float32) for p in part]), low


def _seen(
    film: Film, light: np.ndarray, corner: np.ndarray, hidden: Callable[[Turn, np.ndarray], np.ndarray], turn: Turn,
    points: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """(F, N) bool: which points show what lies flat on the disc: nothing is in front of them, and they are not `BRIGHT` in the
    pictures of `ratios`."""
    clear, brush = ~hidden(turn, points), np.ones((2 * film.scale + 3,) * 2, np.uint8)
    for i, pixel in enumerate(film.pixels(turn.world(points, film.t[:, None]))[0]):
        bright = cv2.dilate((light[i] > BRIGHT).astype(np.float32), brush)
        clear[i] &= free(film, i, pixel) & (np.nan_to_num(sample(bright, pixel - corner), nan=1.0) < 0.01)
    return clear


def refine(
    film: Film,
    turn: Turn,
    clean: Bare,
    hidden: Callable[[Turn, np.ndarray], np.ndarray],
    radius: float,
) -> tuple[Turn, np.ndarray, dict[str, float]]:
    """The turn that makes the frames agree on the pattern within `radius`, and (F, 2) px of the film by which each frame then
    still lies beside it. `hidden(turn, points)` (F, N) bool: which points on the disc lie behind something that stands out of it.
    The angle in the middle of the film stays, it only names the x axis."""
    began, points = turn, _grid(radius, 7e-4)
    light, corner = ratios(film, turn.z, clean, 1.12 * radius)
    middle = float(film.t.mean())

    def moved(now: Turn, d: np.ndarray) -> Turn:
        return replace(now, x=now.x + d[0], y=now.y + d[1], angle=now.angle - d[2] * middle, rate=now.rate + d[2])

    def look(pictures: np.ndarray, now: Turn, aside: Sequence[float] = (0, 0)) -> np.ndarray:
        """(F, N) what lies on the disc at the points, frame by frame."""
        pixel = film.pixels(now.world(points, film.t[:, None]))[0] - corner + aside
        return np.stack([sample(p, q) for p, q in zip(pictures, pixel)])

    for level, blur in enumerate((1.7, 0.8, 0.4)):  # px of the camera's grid
        soft = np.stack([cv2.GaussianBlur(p, (0, 0), blur * film.scale) for p in light])
        clear = _seen(film, light, corner, hidden, turn, points)
        if level == 0:  # most of the disc is bare and tells nothing
            _, mean, _ = _agree(look(soft, turn), clear)
            told = _near(points, np.abs(mean - np.median(mean)) > 0.06, 0.003)
            if told.sum() < 300:
                raise Refused("no_pattern", "nothing that lies on the disc can be seen to turn")
            points, clear = points[told], clear[:, told]
        damping = 1e-3
        now = look(soft, turn)
        weight, mean, cost = _agree(now, clear)
        for _ in range(25):
            slope = [(look(soft, moved(turn, d)) - look(soft, moved(turn, -d))) / 2 for d in np.diag(STEPS)]
            H, g = _newton(np.nan_to_num(now - mean), [np.nan_to_num(s) for s in slope], weight)
            gain = 0.0
            while damping < 1e3:
                d = -np.linalg.solve(H + damping * np.diag(np.diag(H)), g) * STEPS
                tried = moved(turn, d)
                there = look(soft, tried)
                found = _agree(there, clear)
                if found[2] < cost:
                    gain, turn, now, damping = cost - found[2], tried, there, max(damping / 5, 1e-6)
                    weight, mean, cost = found
                    break
                damping *= 6
            if gain < 1e-5 * cost:
                break
    if np.hypot(turn.x - began.x, turn.y - began.y) > 0.02 or abs(turn.rate / began.rate - 1) > 0.2:
        raise Refused("no_pattern", "what lies on the disc does not turn as the poses say")
    aside = beside(film, turn, clean, hidden, radius)
    return turn, aside, {"disagreement": round(cost, 4), "pattern_points": len(points),
                         "frames_off_px": round(float(np.sqrt((aside**2).sum(1).mean()) / film.scale), 2)}  # fmt: skip


def beside(
    film: Film, turn: Turn, clean: Bare, hidden: Callable[[Turn, np.ndarray], np.ndarray], radius: float
) -> np.ndarray:
    """(F, 2) px of the film by which the pattern on the disc lies beside `turn` in each frame. The names are those of `refine`."""
    points = _grid(radius, 7e-4)
    light, corner = ratios(film, turn.z, clean, 1.12 * radius)
    pixel = film.pixels(turn.world(points, film.t[:, None]))[0]
    clear = _seen(film, light, corner, hidden, turn, points)
    total = np.zeros((len(light), 2))
    for blur in (1.5, 0.8, 0.8, 0.5, 0.5):
        soft = [cv2.GaussianBlur(p, (0, 0), blur * film.scale) for p in light]

        def look(way: np.ndarray, soft: list = soft) -> np.ndarray:
            return np.stack([sample(p, q + d) for p, q, d in zip(soft, pixel - corner, way)])

        now = look(total)
        weight, mean, _ = _agree(now, clear)
        slope = np.nan_to_num(np.stack([(look(total + d) - look(total - d)) / 2 for d in np.eye(2)], -1))
        H = np.einsum("fn,fnk,fnl->fkl", weight, slope, slope) + 1e-2 * np.eye(2)
        g = np.einsum("fn,fnk->fk", weight * np.nan_to_num(now - mean), slope)
        total = np.clip(total - np.linalg.solve(H, g[..., None])[..., 0], -3 * film.scale, 3 * film.scale)
        total -= np.median(total, 0)
    return total


def _near(points: np.ndarray, chosen: np.ndarray, reach: float) -> np.ndarray:
    """(N,) bool: the chosen points and those within `reach` of one."""
    if not chosen.any():
        return chosen
    return cKDTree(points[chosen]).query(points)[0] < reach


def _agree(seen: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Weights (F, N), the pattern (N,) and the mean robust cost."""
    ok = ok & np.isfinite(seen)
    value, weight = np.nan_to_num(seen), ok.astype(np.float32)
    for _ in range(6):
        mean = (weight * value).sum(0) / np.maximum(weight.sum(0), 1e-6)
        off = ((value - mean) / AGREE) ** 2
        weight = ok / (1 + off) ** 2
    return weight, mean, float(np.where(ok, off / (1 + off), 0).sum() / max(ok.sum(), 1))


def _newton(miss: np.ndarray, slope: list[np.ndarray], weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal equations after the pattern, one free number per point, has been eliminated."""
    J = np.stack(slope, -1)
    total = np.maximum(weight.sum(0), 1e-6)
    common = np.einsum("fn,fnk->nk", weight, J)
    H = np.einsum("fn,fnk,fnl->kl", weight, J, J, optimize=True) - (common / total[:, None]).T @ common
    return H, np.einsum("fn,fnk->k", weight * miss, J)
