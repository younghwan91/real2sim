"""A ball or a box in free fall, measured in the pictures from before it touches anything.

The shutter stays open for a while and the rows of a picture are read one after another: what falls is smeared, and its lower end is
seen later than its upper one. So nothing is traced. A thing of known shape flies along its parabola, and the picture it leaves is
compared with the real one: how long each pixel was covered by each of its faces, every face in a colour of its own, before a wall.

A camera's curve bends the light of a smear: half covered is not half the light. The exponent of that curve is found with the motion;
taken as 1, a real clip gave a readout longer than a frame.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from ..contract import geom

PARTS = 3  # of an exposure, in each of which everything moves evenly
CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
LOSS = 0.02  # of the wall's brightness: a pixel that is off by more shows something that is not in the model
COLOR_TURNS = 4  # until the colours have settled
ABOUT, TOWARDS = (
    range(0, 180, 15),
    range(-40, 41, 10),
)  # degrees: how a hanging box may be turned about its long axis and lean
CURVE, UNUSUAL = 1.3, 0.1  # exponent of a usual camera's curve over sRGB's, and how far others lie from it
TUMBLE = 3.0  # rad/s, about each axis: how fast a thing spins that a gripper lets go; a guess, only to keep off false answers
STAGES = 12.0, 3.0, 1.0  # times LOSS: while the edges are still pixels away from their place, all of their pixels pull
TOGETHER = 9.0  # so many neighbouring pixels are wrong together
ASIDE = 9  # px of wall to the left and to the right of a thing
ENOUGH = 3000  # pixels of a cut-out that are looked at; of a larger one every second or third


@dataclass(frozen=True)
class Thing:
    """What is known of a thing beforehand."""

    kind: str  # sphere | box
    size: tuple[float, ...]  # m: the diameter, or the edges along the thing's own axes
    rounding: float = 0.0  # m, of a box's edges


@dataclass
class Shot:
    """One frame, cut out around the thing."""

    t: float  # s, of the frame
    x: np.ndarray  # (C,) px, centres of the columns
    y: np.ndarray  # (R,) of the rows
    light: np.ndarray  # (R, C, 3) linear, over the wall's
    wall: np.ndarray  # (3,) linear
    use: np.ndarray  # (R, C) bool: the thing or the wall behind it, nothing else
    step: int = 1  # px from one row or column to the next


@dataclass
class Lens:
    K: np.ndarray
    height: int  # rows of the whole picture
    readout_s: float


@dataclass
class Path:
    """A thing on its way, in the camera's axes: (x right, y down, z forward), m and s."""

    t0: float  # when `pos` and `quat` hold
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    quat: np.ndarray
    spin: np.ndarray  # rad/s

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Places (..., 3) and turns (..., 3, 3)."""
        d = (np.asarray(t) - self.t0)[..., None]
        turn = geom.quat_mul(geom.rotvec_to_quat(self.spin * d), self.quat)
        return self.pos + self.vel * d + self.acc * d**2 / 2, geom.quat_to_mat(turn)


def covered(thing: Thing, lens: Lens, shot: Shot, path: Path, exposure_s: float, soft: float) -> np.ndarray:
    """(R, C, F) for which share of its exposure each pixel shows each visible face of the thing. `soft` px: how wide an edge is that
    does not move."""
    ends = exposure_s * (np.arange(PARTS + 1) / PARTS - 0.5) if exposure_s > 0 else np.zeros(2)
    t = geom.row_time(shot.t, shot.y, lens.height, lens.readout_s)[:, None] + ends
    pos, turn = path.at(t)
    inside = _ball(thing, lens, shot, pos) if thing.kind == "sphere" else _box(thing, lens, shot, pos, turn)
    return np.diff(_mean(inside, soft), axis=-1, prepend=0)


def _mean(inside: np.ndarray, soft: float) -> np.ndarray:
    """(..., F): the mean over time of a ramp from 0 to 1 that is `soft` wide, for distances (..., T, F) that change evenly between
    their T times."""
    a, b = inside[..., :-1, :], inside[..., 1:, :]
    long = b - a
    still = np.abs(long) < 1e-3 * soft
    level = np.clip((a + b) / 2 / soft + 0.5, 0, 1)
    return np.where(still, level, (_sum(b, soft) - _sum(a, soft)) / np.where(still, 1, long)).mean(-2)


def _sum(u: np.ndarray, soft: float) -> np.ndarray:
    return np.where(u > soft / 2, u, np.clip(u + soft / 2, 0, None) ** 2 / (2 * soft))


def _ball(thing: Thing, lens: Lens, shot: Shot, pos: np.ndarray) -> np.ndarray:
    """(R, C, T, 1) px: how far inside its rim each pixel is; seen off the axis the rim is no circle."""
    f = lens.K[0, 0]
    ray = np.stack(
        np.broadcast_arrays((shot.x - lens.K[0, 2]) / f, (shot.y[:, None] - lens.K[1, 2]) / lens.K[1, 1], 1.0), -1
    )
    long = np.linalg.norm(ray, axis=-1)
    far = np.linalg.norm(pos, axis=-1)
    cos = np.einsum("rck,rtk->rct", ray, pos) / (long[..., None] * far[:, None])
    half = np.arcsin(np.clip(thing.size[0] / 2 / far, 0, 0.99))
    return ((half[:, None] - np.arccos(np.clip(cos, -1, 1))) * f)[..., None]


def _box(thing: Thing, lens: Lens, shot: Shot, pos: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """(R, C, T, F) px: how far a pixel lies inside of the largest visible face, of the two largest, of all of them. The rim is that of the
    box with round edges.

    One lies in the other, so that a small face is a difference of two large places: a strip of a few pixels that moves by thirty during
    the exposure would slip through between two of its times."""
    size, r = np.asarray(thing.size), thing.rounding
    mid = pos.shape[0] // 2, pos.shape[1] // 2
    faces = [(axis, side) for axis in range(3) for side in (-1, 1)]
    normal, ray = turn[mid], pos[mid]
    looks = {
        (a, s): -s * float(normal[:, a] @ (ray + s * normal[:, a] * size[a] / 2)) * size.prod() / size[a]
        for a, s in faces
    }
    seen = sorted((f for f in faces if looks[f] > 0), key=lambda f: -looks[f])  # by how large they are in the picture
    core = CORNERS * (size - 2 * r)
    flat = _pixels(lens, pos, turn, core)
    ring = cv2.convexHull(flat[mid].astype(np.float32), returnPoints=False)[:, 0]
    a, b = flat[:, :, ring], flat[:, :, np.roll(ring, -1)]
    far = (np.einsum("rtj,nj->rtn", turn[:, :, 2], core) + pos[:, :, None, 2])[:, :, ring]
    along = np.maximum(np.linalg.norm(b - a, axis=-1), 1e-9)
    aside = ((a - lens.K[:2, 2]) * np.stack([-(b - a)[..., 1], (b - a)[..., 0]], -1)).sum(-1) / along
    # the plane through the eye and an edge of the rim touches the round edge: off the axis that is more than the radius over the distance
    more = r * np.hypot(lens.K[0, 0], aside) / far
    rim = (_within(shot, a, b, a.mean(2)) + more[:, None]).min(-1)
    sharp = _pixels(lens, pos, turn, CORNERS * (size - 0.6 * r))  # the middle of a round edge between two faces
    on = {(a, s): np.flatnonzero(CORNERS[:, a] * s > 0) for a, s in seen}
    out = [rim]
    for k in range(len(seen) - 1, 0, -1):  # without the smallest, then without the next one as well
        edges = np.array([np.intersect1d(on[seen[k]], on[other]) for other in seen if other != seen[k]]).T
        of_it = _within(shot, sharp[:, :, edges[0]], sharp[:, :, edges[1]], sharp[:, :, on[seen[k]]].mean(2)).min(-1)
        out.insert(0, np.minimum(out[0], -of_it))
    return np.stack(out, -1)


def _pixels(lens: Lens, pos: np.ndarray, turn: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(R, T, N, 2) where points of the thing are seen at each time."""
    at = np.einsum("rtij,nj->rtni", turn, points) + pos[:, :, None]
    return at[..., :2] / at[..., 2:] * lens.K[[0, 1], [0, 1]] + lens.K[:2, 2]


def _within(shot: Shot, a: np.ndarray, b: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """(R, C, T, E) px from pixels to the lines through a and b (R, T, E, 2), above 0 on the side of `middle` (R, T, 2)."""
    along = b - a
    normal = np.stack([-along[..., 1], along[..., 0]], -1) / np.maximum(
        np.linalg.norm(along, axis=-1, keepdims=True), 1e-9
    )
    normal *= np.sign(((middle[:, :, None] - a) * normal).sum(-1, keepdims=True))
    off = (a * normal).sum(-1) - shot.y[:, None, None] * normal[..., 1]
    return shot.x[:, None, None] * normal[:, None, ..., 0] - off[:, None]


def shown(cover: np.ndarray, shot: Shot, curve: float) -> tuple[np.ndarray, np.ndarray]:
    """By how much the model is brighter than the picture (N, 3), as a share of the wall's brightness, and the scene's colours (F + 4, 3) that
    fit best: one for
    each face, of which the largest and the wall may get evenly lighter or darker across the cut-out. Light mixes in the scene; then the camera cuts what an
    sRGB file cannot hold, below 0 in a strong red, and bends the rest. Compared are the values that a player shows, not the light: a video keeps colour at
    half its size, and in linear light a strong red would run over its edge and look one per cent too large."""
    x, y = np.meshgrid((shot.x - shot.x.mean()) / np.ptp(shot.x), (shot.y - shot.y.mean()) / np.ptp(shot.y))
    wall, large = 1 - cover.sum(-1), cover[..., cover.sum((0, 1)).argmax()]
    A = np.concatenate([cover, np.stack([large * y, wall, wall * x, wall * y], -1)], -1)[shot.use]
    want = np.clip(shot.light[shot.use], 0, None)
    few = 1e-6 * len(A) * np.eye(A.shape[1])
    colors = np.linalg.solve(A.T @ A + few, A.T @ want ** (1 / curve))
    for turn in range(COLOR_TURNS + 1):
        scene = A @ colors
        more = np.maximum(scene, 0) ** curve - want
        if turn == COLOR_TURNS:
            model, real = (geom.linear_to_srgb(np.clip(x * shot.wall, 0, 1)) for x in (more + want, want))
            return (model - real) / geom.linear_to_srgb(shot.wall).mean(), colors
        slope = np.where(scene > 0, curve * np.maximum(scene, 1e-2) ** (curve - 1), 0)
        for k in range(3):
            B = A * slope[:, k : k + 1]
            colors[:, k] -= np.linalg.solve(B.T @ B + few, B.T @ more[:, k])


@dataclass
class Found:
    path: Path  # at the last frame
    sigma: np.ndarray  # (12, 12) covariance of place, speed, turn and spin
    larger: tuple[float, float]  # by gravity's measure the thing is this many times as large as told, and its sigma
    exposure_s: float
    curve: float
    left: float  # rms of what the model leaves, as a share of the wall's light
    let_go: float  # s, when it would have been at rest
    hung: np.ndarray  # (4,) how it was turned while it hung


def cut_out(light: np.ndarray, t: float, mask: np.ndarray, others: np.ndarray, reach: int, away: int = 7) -> Shot:
    """`light` (H, W, 3) linear, `mask` (H, W) bool of the thing and `others` of what else is not wall; `reach` px above and below the
    mask, as far as the thing is smeared."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    y0, x0 = max(rows[0] - reach, 0), max(cols[0] - ASIDE, 0)
    part = np.s_[y0 : rows[-1] + reach + 1, x0 : cols[-1] + ASIDE + 1]
    near = np.ones((2 * away + 1, 2 * away + 1), np.uint8)
    use = cv2.dilate(others[part].astype(np.uint8), near) == 0
    own = cv2.dilate(mask[part].astype(np.uint8), np.ones((2 * reach - 1, 5), np.uint8)) > 0
    wall = np.median(light[part][use & ~own], 0)
    h, w = use.shape
    step = max(1, round(np.sqrt(h * w / ENOUGH)))
    thin = np.s_[::step, ::step]
    x, y = np.arange(w)[::step] + x0 + 0.5, np.arange(h)[::step] + y0 + 0.5
    return Shot(t, x, y, (light[part] / wall)[thin], wall, use[thin], step)


def hanging(thing: Thing, lens: Lens, shot: Shot, mask: np.ndarray) -> Path:
    """Where a thing hangs at rest, roughly: of all ways to hold a box up, the one whose faces and rim fit the frame best."""
    rows, cols = np.nonzero(mask)
    middle, area = np.array([cols.mean() + 0.5, rows.mean() + 0.5]), float(len(rows))
    way = np.append((middle - lens.K[:2, 2]) / lens.K[[0, 1], [0, 1]], 1.0)
    f, zero = lens.K[0, 0], np.zeros(3)
    if thing.kind == "sphere":
        return Path(
            shot.t, way * f * thing.size[0] / 2 * np.sqrt(np.pi / area), zero, zero, np.array([1.0, 0, 0, 0]), zero
        )
    # its longest edge lies along the mask, turned about itself by up to half a turn and leaning towards the camera or away from it. It
    # leans in the plane of its own line of sight: about any other axis it would turn in the picture as well
    lean = 0.5 * np.arctan2(2 * np.cov(cols, rows)[0, 1], cols.var() - rows.var())
    ahead, long = way / np.linalg.norm(way), np.array([np.cos(lean), np.sin(lean), 0.0])
    long -= ahead * (long @ ahead)
    long /= np.linalg.norm(long)
    side = np.cross(ahead, long)
    first, second, third = np.argsort(thing.size)[::-1]
    paths, off = {}, np.empty((len(ABOUT), len(TOWARDS)))
    for (i, about), (j, towards) in itertools.product(enumerate(np.radians(ABOUT)), enumerate(np.radians(TOWARDS))):
        axes = np.empty((3, 3))
        axes[:, first] = np.cos(towards) * long + np.sin(towards) * ahead
        across = np.cos(towards) * ahead - np.sin(towards) * long
        axes[:, second] = np.cos(about) * side + np.sin(about) * across
        axes[:, third] = np.cross(axes[:, first], axes[:, second])
        axes[:, third] *= np.linalg.det(axes)
        far = f * np.sqrt(thing.size[first] * thing.size[second] / area)
        for _ in range(2):
            path = Path(shot.t, way * far, zero, zero, geom.mat_to_quat(axes), zero)
            cover = covered(thing, lens, shot, path, 0.0, 1.0)
            far *= np.sqrt(cover.sum() * shot.step**2 / area)
        paths[i, j], off[i, j] = path, _cost(shown(cover, shot, CURVE)[0] / STAGES[0])
    # the outline alone cannot tell two narrow faces from a broad one, or which way it leans: every valley is followed to its end
    around = np.pad(np.pad(off, ((1, 1), (0, 0)), mode="wrap"), ((0, 0), (1, 1)), constant_values=np.inf)
    low = np.min(
        [np.roll(around, (di, dj), (0, 1))[1:-1, 1:-1] for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj], 0
    )
    valleys = sorted(zip(*np.nonzero(off <= low)), key=lambda k: off[k])
    return min((_refined(thing, lens, shot, paths[k]) for k in valleys), key=lambda c: c[0])[1]


def _cost(more: np.ndarray) -> float:
    return float((np.sqrt(1 + (more / LOSS) ** 2) - 1).sum())


def _refined(thing: Thing, lens: Lens, shot: Shot, near: Path) -> tuple[float, Path]:
    """The pose at rest with which the frame fits best, near the given one, and what is left then."""

    def moved(x: np.ndarray) -> Path:
        turn = geom.quat_mul(geom.rotvec_to_quat(x[3:6]), near.quat)
        return Path(near.t0, near.pos + x[:3], near.vel, near.acc, turn, near.spin)

    def leaves(x: np.ndarray) -> np.ndarray:
        return shown(covered(thing, lens, shot, moved(x), 0.0, x[6]), shot, CURVE)[0].ravel() / LOSS

    scale = [0.003, 0.003, 0.01, 0.05, 0.05, 0.05, 0.4]
    bounds = [-np.inf] * 6 + [0.3], [np.inf] * 6 + [6.0]
    x = _down_the_stages(leaves, np.array([0.0] * 6 + [1.2]), scale, bounds, STAGES, 12).x
    return _cost(leaves(x) * LOSS), moved(x)


def _down_the_stages(
    leaves: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    scale: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]],
    stages: Sequence[float],
    steps: int,
) -> OptimizeResult:
    """Least squares, first with a loss that is wide and then with a sharp one. The slopes are taken over a fiftieth of `scale`: over the
    tiny steps that a solver chooses by itself they show the kinks at the edges of pixels and no way out."""
    h = np.diag(np.asarray(scale) / 50)

    def slope(x: np.ndarray) -> np.ndarray:
        return np.stack([(leaves(x + e) - leaves(x - e)) / (2 * e.max()) for e in h], 1)

    for wide in stages:
        s = least_squares(
            leaves, x, jac=slope, x_scale=scale, bounds=bounds, loss="soft_l1", f_scale=wide, max_nfev=steps
        )
        x = s.x
    return s


def fit(
    thing: Thing, lens: Lens, still: Sequence[Shot], falling: Sequence[Shot], down: np.ndarray, start: Path, size_free: bool = False,
    drag: float = 0.0, known: dict[str, float] | None = None, spin: np.ndarray | None = None,
) -> Found:  # fmt: skip
    """`still` are frames in which it hangs at rest, `falling` those of its free flight, `down` (3,) the way of gravity in the camera's
    axes. `start` holds roughly at the last frame. A box keeps the turn it had at rest and spins evenly from the moment it is let go. With
    `size_free` its size follows from gravity; `known` fixes `exposure_s` or `curve`. With `spin` (3,), rad/s, `start` is the answer
    of an earlier fit, and only the last steps are taken."""
    known, box = known or {}, thing.kind == "box"
    t1, g = start.t0, geom.GRAVITY - drag * float(start.vel @ down) ** 2
    names = ["x", "y", "z", "vx", "vy", "vz", "soft"] + [k for k in ("exposure_s", "curve") if k not in known]
    begin = {"soft": 1.2, "exposure_s": 0.014, "curve": CURVE} | known
    first = [0.0] * 6 + [begin[k] for k in names[6:]]
    scale = [0.003, 0.003, 0.01, 0.03, 0.03, 0.05] + [
        {"soft": 0.4, "exposure_s": 0.002, "curve": 0.2}[k] for k in names[6:]
    ]
    if box:
        names += ["ra", "rb", "rc", "wa", "wb", "wc"] + (["hx", "hy", "hz"] if still else [])
        first += [0.0] * (len(names) - len(first))
        scale += [0.05] * 3 + [0.3] * 3 + ([0.003, 0.003, 0.01] if still else [])
    if size_free:
        names, first, scale = names + ["larger"], first + [1.0], scale + [0.02]
    rest = still[-1].t if still else t1
    weight = np.sqrt(
        max(TOGETHER / falling[0].step ** 2, 1)
    )  # of one honest number against pixels that are wrong together

    def paths(q: dict[str, float]) -> tuple[Path, Path, float]:
        pos = start.pos + [q["x"], q["y"], q["z"]]
        vel = start.vel + [q["vx"], q["vy"], q["vz"]]
        free = t1 - float(vel @ down) / g
        spin = np.array([q["wa"], q["wb"], q["wc"]]) if box else np.zeros(3)
        turn = (
            geom.quat_mul(geom.rotvec_to_quat(np.array([q["ra"], q["rb"], q["rc"]])), start.quat) if box else start.quat
        )
        fall = Path(t1, pos, vel, g * down, geom.quat_mul(geom.rotvec_to_quat(spin * (t1 - free)), turn), spin)
        held = start.pos - start.vel * (t1 - free) / 2 + ([q["hx"], q["hy"], q["hz"]] if box and still else 0)
        return fall, Path(rest, held, np.zeros(3), np.zeros(3), turn, np.zeros(3)), free

    def leaves(x: np.ndarray) -> np.ndarray:
        q = begin | dict(zip(names, x))
        body = Thing(
            thing.kind, tuple(s * q.get("larger", 1.0) for s in thing.size), thing.rounding * q.get("larger", 1.0)
        )
        fall, hang, _ = paths(q)
        out = [
            shown(covered(body, lens, s, fall, q["exposure_s"], q["soft"]), s, q["curve"])[0].ravel() for s in falling
        ]
        usual = [(q["curve"] - CURVE) / UNUSUAL * weight]
        if not box:
            return np.concatenate([np.concatenate(out) / LOSS, usual])
        out += [shown(covered(body, lens, s, hang, 0.0, q["soft"]), s, q["curve"])[0].ravel() for s in still]
        return np.concatenate([np.concatenate(out) / LOSS, usual, fall.spin / TUMBLE * weight])

    low = [{"soft": 0.3, "exposure_s": 0.001, "curve": 0.8, "larger": 0.7}.get(k, -np.inf) for k in names]
    high = [{"soft": 6.0, "exposure_s": 0.033, "curve": 2.0, "larger": 1.4}.get(k, np.inf) for k in names]
    go = partial(_down_the_stages, leaves, scale=scale, bounds=(low, high), steps=9)
    begun = np.array(first)
    if box and spin is not None:
        begun[names.index("wa") : names.index("wa") + 3] = spin
    elif box:  # the same outline again: does its lower end swing towards the camera or away?
        axis = np.eye(len(names))[names.index("wa")] * TUMBLE / 2
        begun = min((go(begun + k * axis, stages=STAGES[:1]) for k in (-1, 1)), key=lambda s: s.cost).x
    s = go(begun, stages=STAGES if spin is None else STAGES[-1:])
    q = begin | dict(zip(names, s.x))
    rms = float(np.sqrt(np.mean(np.minimum(s.fun**2, 1))))
    cov = np.linalg.pinv(s.jac.T @ s.jac) * rms**2 * weight**2
    pick = [names.index(k) for k in ("x", "y", "z", "vx", "vy", "vz")] + (
        [names.index(k) for k in ("ra", "rb", "rc", "wa", "wb", "wc")] if box else []
    )
    full = np.zeros((12, 12))
    full[np.ix_(range(len(pick)), range(len(pick)))] = cov[np.ix_(pick, pick)]
    fall, hang, free = paths(q)
    larger = (q["larger"], float(np.sqrt(cov[-1, -1]))) if size_free else (1.0, 0.0)
    return Found(fall, full, larger, q["exposure_s"], q["curve"], rms * LOSS, free, hang.quat)
