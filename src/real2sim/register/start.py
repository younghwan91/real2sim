"""A first camera and first places from nothing but the masks and the known sizes.

The outline of a convex body is known completely by its reach in every direction of the picture: the largest `d . x` over
its pixels, for unit vectors `d`. The reach of a box is the largest over its eight projected corners, so masks and boxes
can be compared without knowing which corner is which. Many guesses are refined side by side and the best one wins.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Camera, Refused, geom

ANGLES = np.arange(48) * 2 * np.pi / 48
WAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], -1)  # (D, 2)
SIGNS = np.stack(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], indexing="ij"), -1).reshape(-1, 3)
FOCAL = np.geomspace(0.8, 2.4, 8)  # in picture widths: 64 to 24 degrees across
PITCH = np.radians([8, 16, 25, 35, 47, 62])


@dataclass
class Outline:
    reach: np.ndarray  # (D,) px
    closed: np.ndarray  # (D,) bool: something else touches the mask there, so the body may go on behind it


def outline(mask: np.ndarray, others: np.ndarray) -> Outline:
    """`mask` and `others` (all other objects) are (H, W) bool."""
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, label, stats, _ = cv2.connectedComponentsWithStats(clean)
    if count < 2:
        raise Refused("object_not_seen", "a mask is empty or only specks")
    y, x = np.nonzero(label == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = cv2.convexHull(np.stack([x, y], -1).astype(np.int32))[:, 0] + 0.5
    along = points @ WAYS.T
    # The centre of the last pixel lies on average a quarter to half a pixel inside the body.
    reach, tip = along.max(0) + 0.35, points[along.argmax(0)]
    probe = tip[:, None] + WAYS[:, None] * np.arange(1, 6)[:, None]
    size = np.array(mask.shape[::-1])
    at = np.clip(probe.astype(int), 0, size - 1)
    rim = ((probe < 2) | (probe > size - 2)).any((1, 2))
    return Outline(reach, others[at[..., 1], at[..., 0]].any(1) | rim)


def camera_axes(pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """(..., 3, 3) columns: camera x (right), y (down) and z (forward) in the world, for a camera that looks along +Y
    and down by `pitch`."""
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    o, i = np.zeros_like(cp), np.ones_like(cp)
    x, y, z = np.stack([i, o, o], -1), np.stack([o, -sp, -cp], -1), np.stack([o, cp, -sp], -1)
    cr, sr = cr[..., None], sr[..., None]
    return np.stack([cr * x + sr * y, -sr * x + cr * y, z], -1)


def reach_of(corners: np.ndarray, focal: np.ndarray, center: np.ndarray, axes: np.ndarray, eye: np.ndarray):
    """(..., D) px for world corners (..., V, 3) seen by cameras (...)."""
    cam = np.einsum("...vj,...jk->...vk", corners - eye[..., None, :], axes)
    z = np.maximum(cam[..., 2:], 1e-3)
    pixel = focal[..., None, None] * cam[..., :2] / z + center
    return (pixel @ WAYS.T).max(-2)


def _misfit(have: np.ndarray, want: np.ndarray, closed: np.ndarray) -> np.ndarray:
    """Px in each direction; behind something else the body may only be too small, not too large."""
    d = have - want
    return np.where(closed, np.minimum(d, 0), d)


def _refine(cost, x: np.ndarray, scale: np.ndarray, rounds: int) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on many problems at once: `cost(x)` maps (..., P) to residuals (..., R)."""
    lam = np.full(x.shape[:-1], 1e-2)
    r = cost(x)
    best = _soft(r)
    for _ in range(rounds):
        J = np.stack([(cost(x + h) - cost(x - h)) / 2 for h in 1e-4 * np.diag(scale)], -1) / 1e-4
        w = 1 / np.sqrt(1 + (r / 2) ** 2)
        H = np.einsum("...ri,...r,...rj->...ij", J, w, J)
        g = np.einsum("...ri,...r,...r->...i", J, w, r)
        H += (lam[..., None] * np.diagonal(H, axis1=-2, axis2=-1) + 1e-6)[..., None] * np.eye(x.shape[-1])
        new = x - np.linalg.solve(H, g[..., None])[..., 0] * scale
        r_new = cost(new)
        c = _soft(r_new)
        ok = c < best
        x, r, best = np.where(ok[..., None], new, x), np.where(ok[..., None], r_new, r), np.where(ok, c, best)
        lam = np.where(ok, lam * 0.3, lam * 5).clip(1e-6, 1e4)
    return x, best


def _soft(r: np.ndarray) -> np.ndarray:
    """Mean of a robust loss that is quadratic below about 2 px."""
    return (4 * 2 * (np.sqrt(1 + (r / 2) ** 2) - 1)).mean(-1)


def rests(size: np.ndarray) -> np.ndarray:
    """(6, 4) quaternions: each edge of the box upright, and for each a quarter turn about the vertical."""
    up = [[1, 0, 0, 0], geom.rotvec_to_quat([np.pi / 2, 0, 0]), geom.rotvec_to_quat([0, np.pi / 2, 0])]
    turn = geom.rotvec_to_quat([0, 0, np.pi / 2])
    return np.array([q for u in up for q in (np.asarray(u, float), geom.quat_mul(turn, u))])


@dataclass
class Start:
    focal: float
    pitch: float
    roll: float
    height: float
    xy: np.ndarray  # (B, 2) m
    yaw: np.ndarray  # (B,) rad
    turn: np.ndarray  # (B, 4) which side is down, at yaw 0
    cost: float  # px^2, robust mean over directions and bodies

    def pose(self, b: int, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.abs(geom.quat_to_mat(self.turn[b])[2]) @ size / 2
        return np.r_[self.xy[b], z], geom.quat_mul(geom.rotvec_to_quat([0, 0, self.yaw[b]]), self.turn[b])


def standing(
    outlines: list[Outline], sizes: np.ndarray, picture: tuple[int, int], camera: Camera | None = None, keep: int = 3,
    near: tuple[np.ndarray, np.ndarray] | None = None
) -> list[Start]:  # fmt: skip
    """Places of boxes (`sizes` (B, 3) m) that rest on one table with any of their sides down, and the camera if it is not
    known. Up to `keep` answers that differ, best first: outlines alone cannot always tell which one is right. `near`: log
    focal length, pitch, roll and log height of a first camera (4,) and how far each may be off (4,)."""
    want = np.stack([o.reach for o in outlines])
    closed = np.stack([o.closed for o in outlines])
    center = np.array(picture) / 2
    count, turns = len(sizes), np.stack([rests(s) for s in sizes])  # (B, 6, 4)
    R = geom.quat_to_mat(turns)
    local = np.einsum("bkij,bvj->bkvi", R, SIGNS[None] * sizes[:, None] / 2)  # (B, 6, 8, 3) corners, centre at 0
    local[..., 2] -= local[..., 2].min(-1, keepdims=True)
    tall = local[..., 2].max(-1)  # (B, 6)

    if camera is None:
        focals, pitches, third = FOCAL * picture[0], PITCH, [0, 2, 4]
        if near is not None:  # its height is known as well, so no body has to tell it by the side it stands on
            focals, pitches, third = (near[0][i] + near[1][i] * np.array([-1.5, -0.5, 0.5, 1.5]) for i in (0, 1, 3))
            focals, pitches = np.exp(focals), np.clip(pitches, 0.05, 1.4)
        f, p, k = (x.reshape(-1) for x in np.meshgrid(focals, pitches, third, indexing="ij"))
        axes = camera_axes(p, np.zeros_like(p))
    else:
        T = camera.T()
        f, p, k, center = camera.K[:1, 0], np.arcsin(-T[2:3, 2]), np.zeros(1, int), camera.K[:2, 2]
        axes = T[None, :3, :3]
    # Foot and top of each mask: rays below the horizon give the camera height from the known height of a body.
    middle = (want[:, 0] - want[:, 24]) / 2
    foot, top = (_ray(np.stack([middle, y], -1), f, center, axes) for y in (want[:, 12], -want[:, 36]))
    drop = [-r[..., 2] / np.hypot(r[..., 0], r[..., 1]) for r in (foot, top)]
    if near is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            heights = tall[:, k].T / (1 - drop[1] / drop[0])  # (S, B)
    else:
        heights = np.exp(k)[:, None] * np.ones(count)
    heights = np.where((drop[0] > 0.02) & (heights > 0), heights, np.nan)
    good = np.isfinite(heights).all(1)
    f, p, k, axes, foot, heights = f[good], p[good], k[good], axes[good], foot[good], heights[good]
    if not len(f):
        raise Refused("no_start", "no camera looks down on these masks")
    h = np.median(heights, 1) if camera is None else camera.T()[2:3, 3]
    eye = np.stack([0 * h, 0 * h, h], -1)

    def turned(x: np.ndarray, shape: np.ndarray) -> np.ndarray:
        """Corners (..., 8, 3) at x, y and yaw (..., 3)."""
        c, s = np.cos(x[..., 2:3]), np.sin(x[..., 2:3])
        return np.stack([x[..., :1] + c * shape[..., 0] - s * shape[..., 1],
                         x[..., 1:2] + s * shape[..., 0] + c * shape[..., 1],
                         np.broadcast_to(shape[..., 2], np.broadcast_shapes(c.shape, shape[..., 2].shape))], -1)  # fmt: skip

    ground = foot * (h[:, None] / -foot[..., 2])[..., None]  # (S, B, 3), relative to the eye
    x = np.zeros((len(f), count, 6, 3))
    x[..., :2] = ground[:, :, None, :2]

    def alone(x: np.ndarray) -> np.ndarray:
        have = reach_of(turned(x, local[None]), f[:, None, None], center, axes[:, None, None], eye[:, None, None])
        return _misfit(have, want[None, :, None], closed[None, :, None])

    span = np.median(sizes)
    x, cost = _refine(alone, x, np.array([span, span, 0.3]), 8)
    pick = cost.argmin(-1)  # (S, B) how each body lies
    if camera is not None:
        roll = float(np.arctan2(-axes[0, 2, 0], -axes[0, 2, 1]))
        b, value = np.arange(count), cost[0].min(-1)
        return [Start(float(f[0]), float(p[0]), roll, float(h[0]), x[0, b, pick[0], :2], x[0, b, pick[0], 2],
                      turns[b, pick[0]], float(value.mean()))]  # fmt: skip
    s, b = np.arange(len(f))[:, None], np.arange(count)[None]
    order = np.argsort(np.minimum(cost[s, b, pick], 400).mean(1))[:24]
    f, p, h, x, pick = f[order], p[order], h[order], x[s, b, pick][order], pick[order]
    shape = local[b, pick]  # (S, B, 8, 3)
    lens = np.log(f)

    def together(v: np.ndarray) -> np.ndarray:
        corners = turned(v[..., 4:].reshape(*v.shape[:-1], count, 3), shape)
        axes = camera_axes(v[..., 1], v[..., 2])
        eye = np.zeros((*v.shape[:-1], 3))
        eye[..., 2] = np.exp(v[..., 3])
        have = reach_of(corners, np.exp(v[..., 0])[..., None], center, axes[..., None, :, :], eye[..., None, :])
        r = _misfit(have, want, closed).reshape(*v.shape[:-1], -1)
        weak = np.stack([(v[..., 0] - np.log(1.3 * picture[0])) * 2, v[..., 2] * 20], -1)  # a level camera, usual lens
        if near is not None:
            weak = (v[..., :4] - near[0]) / near[1]
        return np.concatenate([r, weak], -1)

    level = 0 * p if near is None else 0 * p + near[0][2]
    v = np.concatenate([np.stack([lens, p, level, np.log(h)], -1), x.reshape(len(f), -1)], -1)
    v, cost = _refine(together, v, np.r_[0.1, 0.1, 0.05, 0.1, np.tile([span, span, 0.3], count)], 40)
    kept: list[int] = []
    for i in np.argsort(cost):
        ways = _facing(v[i, 4:].reshape(count, 3)[:, 2], turns[np.arange(count), pick[i]])
        for k in kept:
            same_camera = abs(v[i, 0] - v[k, 0]) < 0.12 and abs(v[i, 1] - v[k, 1]) < np.radians(5)
            others = _facing(v[k, 4:].reshape(count, 3)[:, 2], turns[np.arange(count), pick[k]])
            if same_camera and np.abs(np.einsum("bij,bij->bj", ways, others)).min() > np.cos(np.radians(12)):
                break
        else:
            kept.append(i)
        if len(kept) == keep:
            break
    out = []
    for i in kept:
        place = v[i, 4:].reshape(count, 3)
        out.append(Start(float(np.exp(v[i, 0])), float(v[i, 1]), float(v[i, 2]), float(np.exp(v[i, 3])), place[:, :2],
                         place[:, 2], turns[np.arange(count), pick[i]], float(cost[i])))  # fmt: skip
    return out


def _facing(yaw: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """(B, 3, 3) world directions of the edges of boxes, in columns. Opposite directions are the same box."""
    up = np.stack([0 * yaw, 0 * yaw, yaw], -1)
    return geom.quat_to_mat(geom.quat_mul(geom.rotvec_to_quat(up), turn))


def _ray(pixels: np.ndarray, f: np.ndarray, center: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """(S, B, 3) world directions of pixels (B, 2) for S cameras."""
    xy = (pixels - center)[None] / f[:, None, None]
    return np.einsum("sbk,sjk->sbj", np.concatenate([xy, np.ones((*xy.shape[:2], 1))], -1), axes)


def lying(
    seen: Outline, size: np.ndarray, focal: float, center: np.ndarray, T_world_cam: np.ndarray, keep: int = 4
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Up to `keep` poses (pos, quat, cost) of one box in any position on or above the table, best first, more than 10
    degrees apart. The camera is known; the outline alone often fits two or three different poses."""
    size = np.asarray(size, float)
    eye, axes = T_world_cam[:3, 3], T_world_cam[:3, :3]
    middle = np.array([seen.reach[0] - seen.reach[24], seen.reach[12] - seen.reach[36]]) / 2
    ray = _ray(middle[None], np.array([focal]), center, axes[None])[0, 0]
    long = np.argsort(size)[-1]
    lay = {0: [0, 0, 0], 1: [0, 0, -np.pi / 2], 2: [0, np.pi / 2, 0]}[int(long)]  # the longest edge along x
    turns = [
        geom.quat_mul(geom.rotvec_to_quat([0, 0, around]),
                      geom.quat_mul(geom.rotvec_to_quat([0, lift, 0]), geom.rotvec_to_quat([spin, 0, 0])))
        for around in np.arange(12) * np.pi / 12 for lift in np.radians([-50, -25, 0, 25, 50])
        for spin in np.radians([0, 45, 90, 135])
    ]  # fmt: skip
    quat = geom.quat_mul(np.array(turns), geom.rotvec_to_quat(lay))
    pos = eye + ray * ((np.sort(size)[1] - eye[2]) / ray[2]) * np.ones((len(quat), 1))
    corners = SIGNS * size / 2
    span = np.median(size)

    def cost(x: np.ndarray) -> np.ndarray:
        R = geom.quat_to_mat(geom.quat_mul(geom.rotvec_to_quat(x[..., 3:]), quat))
        world = np.einsum("...ij,vj->...vi", R, corners) + x[..., None, :3]
        have = reach_of(world, np.full(x.shape[:-1], focal), center, np.broadcast_to(axes, (*x.shape[:-1], 3, 3)), eye)
        low = world[..., 2].min(-1)  # below the table is impossible, far above it unlikely
        table = np.where(low < 0, low / 0.001, np.maximum(low - 0.3 * span, 0) / 0.01)
        return np.concatenate([_misfit(have, seen.reach, seen.closed), 20 * table[..., None]], -1)

    x, value = _refine(cost, np.concatenate([pos, 0 * pos], -1), np.r_[[span] * 3, [0.3] * 3], 25)
    quat = geom.quat_mul(geom.rotvec_to_quat(x[:, 3:]), quat)
    same = geom.box_turns(size)
    found: list[tuple[np.ndarray, np.ndarray, float]] = []
    for i in np.argsort(value):
        equal = geom.quat_mul(quat[i], same)
        if all(geom.quat_angle(equal, q).min() > np.radians(10) for _, q, _ in found):
            found.append((x[i, :3], quat[i], float(value[i])))
        if len(found) == keep:
            break
    return found
