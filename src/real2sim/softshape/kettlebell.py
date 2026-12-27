"""A kettlebell from its outline in a few frames: a round body with a flat foot, and a bent tube as its handle.

A line of sight through a place on the outline touches the thing, so its smallest distance to the surface is 0. That distance is
exact and quick for the two parts: the body is given by its support function h(angle), which makes it convex and round about its
axis, the handle by a middle line in a plane through the axis and a radius. Shape and one pose per frame are found together; the thing turns
a little between the frames, which tells its width from its turn. The size comes from outside, `width` or its weight.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from ..contract import Camera, Clip, Masks, Refused, geom, mesh

ANGLES = np.radians([-90, -84, -77, -70, -62, -54, -45, -35, -24, -12, 0, 14, 30, 48, 68, 90.0])
FINE = np.radians(np.linspace(-90, 90, 145))
ALONG, THICK = 11, 8  # knots of the handle's middle line and of its radius
STEPS = np.linspace(0, 1, 120)
IRON, COAT = 7150.0, 1300.0  # kg/m^3: grey cast iron 7000 to 7300; a coat of vinyl or rubber
SKIN = 0.0025  # m, of the coat on the body


def _basis(knots: np.ndarray, at: np.ndarray, ends: str = "not-a-knot") -> tuple[np.ndarray, np.ndarray]:
    curve = CubicSpline(knots, np.eye(len(knots)), bc_type=ends)
    return curve(at), curve(at, 1)


HEIGHT, SLOPE = _basis(ANGLES, FINE, ((2, np.zeros(len(ANGLES))), (1, np.zeros(len(ANGLES)))))
LINE, _ = _basis(np.linspace(0, 1, ALONG), STEPS, "natural")
RADIUS, _ = _basis(np.linspace(0, 1, THICK), STEPS, "natural")
SIZE = len(ANGLES) + 2 * ALONG + THICK


@dataclass(frozen=True)
class Form:
    """Own axes: z along the axis upwards, x along the handle, the origin where the body is widest."""

    support: np.ndarray  # (16,) m: how far the plane with normal (cos a, sin a) lies from the origin, for ANGLES
    line: np.ndarray  # (11, 2) m: x and z of the handle's middle line, from the left foot over the top to the right one
    radius: np.ndarray  # (8,) m, of the handle, along the same way

    def vector(self) -> np.ndarray:
        return np.concatenate([self.support, self.line.ravel(), self.radius])

    @staticmethod
    def of(v: np.ndarray) -> Form:
        a, b = len(ANGLES), len(ANGLES) + 2 * ALONG
        return Form(v[:a], v[a:b].reshape(ALONG, 2), v[b:])

    def profile(self) -> tuple[np.ndarray, np.ndarray]:
        """Radius and height of the body, from the middle of the foot to the top."""
        h, d = HEIGHT @ self.support, SLOPE @ self.support
        return np.maximum(h * np.cos(FINE) - d * np.sin(FINE), 0), h * np.sin(FINE) + d * np.cos(FINE)

    def near(self, points: np.ndarray, every: int = 1) -> np.ndarray:
        """(...,) distance of points (..., 3) to the surface, below 0 inside; `every` skips places on the form for a first look."""
        fine, steps = slice(None, None, 4 * every), slice(None, None, 2 * every)
        h, line, radius = HEIGHT[fine] @ self.support, LINE[steps] @ self.line, RADIUS[steps] @ self.radius
        flat = np.hypot(points[..., 0], points[..., 1])
        body = (flat[..., None] * np.cos(FINE[fine]) + points[..., 2:] * np.sin(FINE[fine]) - h).max(-1)
        away = (points[..., :1] - line[:, 0]) ** 2 + points[..., 1:2] ** 2 + (points[..., 2:] - line[:, 1]) ** 2
        return np.minimum(body, (np.sqrt(away) - radius).min(-1))

    def distance(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of (N, 3) points to the surface, below 0 inside: (N,), its slope in space (N, 3) and with the shape (N, SIZE)."""
        flat = np.hypot(points[:, 0], points[:, 1])
        planes = flat[:, None] * np.cos(FINE) + points[:, 2:] * np.sin(FINE) - HEIGHT @ self.support
        k = planes.argmax(1)
        n = np.arange(len(points))
        body = planes[n, k]
        out = points[:, :2] / np.maximum(flat, 1e-9)[:, None]
        up = np.concatenate([out * np.cos(FINE[k])[:, None], np.sin(FINE[k])[:, None]], 1)
        line, radius = LINE @ self.line, RADIUS @ self.radius
        away = np.stack(
            [
                points[:, :1] - line[:, 0],
                np.broadcast_to(points[:, 1:2], (len(points), len(line))),
                points[:, 2:] - line[:, 1],
            ],
            -1,
        )
        far = np.linalg.norm(away, axis=-1)
        j = (far - radius).argmin(1)
        tube = far[n, j] - radius[j]
        side = away[n, j] / np.maximum(far[n, j], 1e-9)[:, None]
        on = tube < body
        with_shape = np.zeros((len(points), SIZE))
        a, b = len(ANGLES), len(ANGLES) + 2 * ALONG
        with_shape[~on, :a] = -HEIGHT[k[~on]]
        with_shape[on, a:b:2] = -side[on, :1] * LINE[j[on]]
        with_shape[on, a + 1 : b : 2] = -side[on, 2:] * LINE[j[on]]
        with_shape[on, b:] = -RADIUS[j[on]]
        return np.where(on, tube, body), np.where(on[:, None], side, up), with_shape

    def scaled(self, factor: float) -> Form:
        return Form(self.support * factor, self.line * factor, self.radius * factor)


Pose = tuple[np.ndarray, np.ndarray]


def seen(clip: Clip, masks: Masks, name: str, frame: int, readout_s: float) -> np.ndarray:
    """(N, 2) px: places on the outline against something lighter, to a fraction of a pixel, moved to where a shutter that
    opens for all rows at once would have seen them."""
    row = {int(f): k for k, f in enumerate(masks.frames)}
    mask = masks.mask(name)[row[frame]]
    others = np.any([masks.mask(i)[row[frame]] for i in masks.ids() if i != name], 0)
    light = geom.srgb_to_linear(clip.read(frame, frame + 1)[0] / 255.0).mean(-1).astype(np.float32)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3.0)
    found = []
    for ring in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(ring) < 40:
            continue
        p = ring[:, 0].astype(np.float32)
        out = -np.stack([_at(cv2.Sobel(soft, cv2.CV_32F, *d), p) for d in ((1, 0), (0, 1))], 1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        way = np.arange(-6, 6.01, 0.25)
        values = np.stack([_at(light, p + s * out) for s in way], 1)
        inside, outside = values[:, :8].mean(1), values[:, -8:].mean(1)
        above = values > ((inside + outside) / 2)[:, None]
        first = above.argmax(1)
        k = np.arange(len(p))
        lo, hi = values[k, np.maximum(first - 1, 0)], values[k, first]
        off = way[first] - 0.25 * (hi - (inside + outside) / 2) / np.maximum(hi - lo, 1e-9)
        clean = (np.abs(np.diff(above.astype(int), axis=1)).sum(1) == 1) & (outside > 2 * inside) & (first > 0)
        edge = p + off[:, None] * out + 0.5
        ends = p + 7 * out, p - 7 * out
        inner = np.all([(e >= 2).all(1) & (e < np.array(mask.shape[::-1]) - 3).all(1) for e in ends], 0)
        beside = _at(cv2.dilate(others.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(np.float32), p) > 0
        found.append(edge[clean & inner & ~beside])
    if not found:
        return np.empty((0, 2))
    edge = np.concatenate(found)
    if readout_s:
        before, after = (np.argwhere(masks.mask(name)[row[f]]).mean(0)[::-1] for f in (max(frame - 1, 0), frame + 1))
        edge = edge - (after - before) / 2 * clip.fps * ((edge[:, 1:] / clip.size[1] - 0.5) * readout_s)
    return edge


def _at(image: np.ndarray, p: np.ndarray) -> np.ndarray:
    return cv2.remap(
        image, *(p[None, :, k].astype(np.float32) for k in (0, 1)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[0]


def fit(
    camera: Camera, outlines: dict[int, np.ndarray], width: float, turn: float = 0.0, rounds: int = 70
) -> tuple[Form, dict[int, Pose], dict]:
    """Shape and poses from outlines {frame: (N, 2) px}. `width` m is that of the body; `turn` rad, about how far the handle
    is turned out of the picture at first, its left end towards the camera when below 0."""
    rays = {}
    eye = camera.T()[:3, 3]
    outlines = {f: p[:: max(len(p) // 350, 1)] for f, p in outlines.items()}
    for f, p in outlines.items():
        way = (
            np.concatenate([(p - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]], np.ones((len(p), 1))], 1)
            @ camera.T()[:3, :3].T
        )
        rays[f] = way / np.linalg.norm(way, axis=1, keepdims=True)
    form = _first(width)
    upright = geom.rotvec_to_quat(np.array([0, 0, turn]))
    poses = {f: placed(camera, p, form, upright) for f, p in outlines.items()}
    for step in range(rounds):
        free = step >= 8  # first only the poses
        wide = max(25.0 * 0.9**step, 0.5)  # px: what is farther off than this counts little
        n = SIZE + 6 * len(rays)
        H, g = np.diag(np.full(n, 1e-6)), np.zeros(n)
        for k, (f, ray) in enumerate(rays.items()):
            miss, slope = _touch(form, poses[f], eye, ray)
            scale = camera.K[0, 0] / np.linalg.norm(poses[f][0] - eye)  # px per m
            r = miss * scale
            weight = 1 / (1 + (r / wide) ** 2) ** 2
            at = np.r_[0:SIZE, SIZE + 6 * k : SIZE + 6 * k + 6]
            J = slope * scale
            H[np.ix_(at, at)] += (J * weight[:, None]).T @ J
            g[at] -= (J * weight[:, None]).T @ r
        rows, lacks = _habits(form, width)
        H[:SIZE, :SIZE] += rows.T @ rows
        g[:SIZE] += rows.T @ lacks
        if not free:
            H[range(SIZE), range(SIZE)] += 1e12
        d = np.linalg.solve(H, g)
        form = Form.of(form.vector() + d[:SIZE])
        for k, f in enumerate(rays):
            move = d[SIZE + 6 * k : SIZE + 6 * k + 6]
            q = geom.quat_mul(geom.rotvec_to_quat(move[3:]), poses[f][1])
            poses[f] = poses[f][0] + move[:3], q / np.linalg.norm(q)
        if wide <= 0.5 and np.abs(d[:SIZE]).max() < 5e-6:
            break
    off = {
        f: np.abs(_touch(form, poses[f], eye, ray)[0]) * camera.K[0, 0] / np.linalg.norm(poses[f][0] - eye)
        for f, ray in rays.items()
    }
    notes = {
        "outline_px_median": {f: round(float(np.median(v)), 3) for f, v in off.items()},
        "outline_px_p95": {f: round(float(np.quantile(v, 0.95)), 2) for f, v in off.items()},
        "rounds": step + 1,
    }
    return form, poses, notes


def follow(camera: Camera, form: Form, outline: np.ndarray, pose: Pose, rounds: int = 25) -> Pose:
    """The pose of a known form in another frame, from where it was in one close by."""
    eye = camera.T()[:3, 3]
    p = outline[:: max(len(outline) // 350, 1)]
    way = (
        np.concatenate([(p - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]], np.ones((len(p), 1))], 1)
        @ camera.T()[:3, :3].T
    )
    ray = way / np.linalg.norm(way, axis=1, keepdims=True)
    for step in range(rounds):
        miss, slope = _touch(form, pose, eye, ray)
        scale = camera.K[0, 0] / np.linalg.norm(pose[0] - eye)
        r, J = miss * scale, slope[:, SIZE:] * scale
        weight = 1 / (1 + (r / max(10 * 0.8**step, 0.5)) ** 2) ** 2
        # the turn about the vertical shows little in one outline: it stays near that of the frame before
        habit = np.diag([0, 0, 0, 0, 0, 1e3])
        d = np.linalg.solve((J * weight[:, None]).T @ J + habit + 1e-6 * np.eye(6), -(J * weight[:, None]).T @ r)
        q = geom.quat_mul(geom.rotvec_to_quat(d[3:]), pose[1])
        pose = pose[0] + d[:3], q / np.linalg.norm(q)
    return pose


def foot(form: Form, around: int = 48) -> mesh.Mesh:
    """The lower part of the body as one convex piece."""
    r, z = form.profile()
    low = np.flatnonzero(z < 0.25 * z.min() if z.min() < 0 else z < z.min() + 0.02)[::4]
    turn = np.arange(around) * 2 * np.pi / around
    return mesh.hull(
        np.stack(
            [np.outer(r[low], np.cos(turn)), np.outer(r[low], np.sin(turn)), np.repeat(z[low, None], around, 1)], -1
        ).reshape(-1, 3)
    )


def _touch(form: Form, pose: Pose, eye: np.ndarray, ray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The smallest distance of each line of sight to the surface, m, and its slope with the shape and the six of the pose."""
    R = geom.quat_to_mat(pose[1])
    o, d = (eye - pose[0]) @ R, ray @ R
    best, gap, n = -(d @ o), 0.02, np.arange(len(ray))
    for count, every in ((13, 3), (9, 1), (7, 1)):  # a coarse look along the line, then two close ones
        t = best[:, None] + np.arange(-(count // 2), count // 2 + 1) * gap
        far = form.near(o + t[..., None] * d[:, None], every)
        k = np.clip(far.argmin(1), 1, count - 2)
        a, b, c = far[n, k - 1], far[n, k], far[n, k + 1]
        best = t[n, k] + np.clip(0.5 * (a - c) / np.maximum(a - 2 * b + c, 1e-9), -1, 1) * gap
        gap /= 4
    point = o + best[:, None] * d
    miss, normal, with_shape = form.distance(point)
    world, arm = normal @ R.T, point @ R.T
    return miss, np.concatenate([with_shape, -world, -np.cross(arm, world)], 1)


def _habits(form: Form, width: float) -> tuple[np.ndarray, np.ndarray]:
    """What holds where the outline says nothing: even curves; and the size, and where the origin is."""
    rows, lacks = [], []
    v = form.vector()

    def habit(where: list[int], shares: list[float], weight: float, want: float = 0.0) -> None:
        row = np.zeros(SIZE)
        row[where] = shares
        rows.append(row * weight)
        lacks.append((want - row @ v) * weight)

    a, b = len(ANGLES), len(ANGLES) + 2 * ALONG
    start = _first(width).vector()
    for k in range(1, a - 1):
        habit([k - 1, k, k + 1], [1, -2, 1], 1e3, start[k - 1] - 2 * start[k] + start[k + 1])
    for c in (0, 1):
        for k in range(1, ALONG - 1):
            at = [a + 2 * (k + s) + c for s in (-1, 0, 1)]
            habit(at, [1, -2, 1], 1e3, start[at] @ [1, -2, 1])
    for k in range(1, THICK - 1):
        habit([b + k - 1, b + k, b + k + 1], [1, -2, 1], 3e3)
    for k in range(ALONG // 2):  # cast in one mould, the handle is the same on the left and on the right
        left, right = a + 2 * k, a + 2 * (ALONG - 1 - k)
        habit([left, right], [1, 1], 3e3)
        habit([left + 1, right + 1], [1, -1], 3e3)
    for k in range(THICK // 2):
        habit([b + k, b + THICK - 1 - k], [1, -1], 1e4)
    widest = int(np.abs(ANGLES).argmin())
    habit([widest], [1.0], 1e7, width / 2)
    slope = SLOPE[int(np.abs(FINE).argmin())]
    habit(list(range(a)), slope.tolist(), 1e7)
    return np.array(rows), np.array(lacks)


def _first(width: float) -> Form:
    """A common kettlebell: a ball cut off below by a flat foot, the handle a little wider than the ball."""
    r, foot = width / 2, 0.8  # the foot lies this far below the middle, as a share of r
    below = ANGLES < -np.arcsin(foot)  # there the edge of the foot carries the plane, above it the ball
    edge = np.sqrt(1 - foot**2) * np.cos(ANGLES) - foot * np.sin(ANGLES)
    support = r * np.where(below, edge, 1.0)
    way = np.array(
        [
            [-0.62, 0.72],
            [-0.98, 1.15],
            [-1.10, 1.62],
            [-1.0, 2.0],
            [-0.62, 2.22],
            [0, 2.26],
            [0.62, 2.22],
            [1.0, 2.0],
            [1.10, 1.62],
            [0.98, 1.15],
            [0.62, 0.72],
        ]
    )
    return Form(support, way * r, np.full(THICK, 0.235 * r))


def placed(camera: Camera, outline: np.ndarray, form: Form, quat: np.ndarray) -> Pose:
    """Turned like `quat`, at the distance at which its body looks as wide as it does in the picture."""
    low, size = outline[:, 1].max(), 2 * form.support[int(np.abs(ANGLES).argmin())]
    best = None
    for v in np.arange(low - 4, outline[:, 1].min(), -4):  # upwards from the foot to where it gets narrower again
        xs = outline[np.abs(outline[:, 1] - v) < 2.5][:, 0]
        if len(xs) < 2:
            continue
        if best and np.ptp(xs) < best[1] - 2 and best[1] > 1.1 * best[3]:
            break
        if best is None or np.ptp(xs) > best[1]:
            best = v, np.ptp(xs), (xs.min() + xs.max()) / 2, best[3] if best else np.ptp(xs)
    if best is None:
        raise Refused("no_outline", "the outline shows no body")
    v, across, u, _ = best
    depth = camera.K[0, 0] * size / across
    p = np.array([(u - camera.K[0, 2]) / camera.K[0, 0] * depth, (v - camera.K[1, 2]) / camera.K[1, 1] * depth, depth])
    return geom.transform(camera.T(), p), quat


# --- weight, mesh -------------------------------------------------------------------------------------


def volume(form: Form, step: float = 0.003) -> tuple[float, np.ndarray, np.ndarray]:
    """m^3 of body and handle together, their centre of mass, and the inertia about it over the mass, as one even solid."""
    r, z = form.profile()
    line, radius = LINE @ form.line, RADIUS @ form.radius
    reach = max(r.max(), np.abs(line[:, 0]).max() + radius.max()) + step
    axes = [
        np.arange(-reach, reach, step),
        np.arange(step / 2, r.max() + step, step),
        np.arange(z.min(), max(z.max(), (line[:, 1] + radius).max()) + step, step),
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    filled = [form.near(part) for part in np.array_split(grid, max(len(grid) // 20000, 1))]
    p = grid[np.concatenate(filled) < 0]
    p = np.concatenate([p, p * [1, -1, 1]])
    middle = p.mean(0)
    q = p - middle
    moment = q.T @ q / len(q) + np.eye(3) * step**2 / 12
    return len(p) * step**3, middle, np.trace(moment) * np.eye(3) - moment


def weigh(form: Form) -> float:
    """kg, of iron with a coat on the body."""
    r, z = form.profile()
    skin = 2 * np.pi * np.trapezoid(r, np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])) * SKIN
    return IRON * (volume(form)[0] - skin) + COAT * skin


def sized(form: Form, mass: float) -> float:
    """m: the width of the body at which this shape weighs `mass`."""
    width = 2 * form.support[int(np.abs(ANGLES).argmin())]
    factor = 1.0
    for _ in range(4):
        factor *= (mass / weigh(form.scaled(factor))) ** (1 / 3)
    return width * factor


def meshes(form: Form, coat: tuple[float, float], around: int = 96) -> tuple[dict[str, mesh.Mesh], list[mesh.Mesh]]:
    """What is drawn, as {"coat", "steel"}, in the form's own axes, and convex pieces of it for contacts. `coat` says how far
    up the handle its left and its right end are coated, as shares of the way from the left foot to the right one."""
    r, z = form.profile()
    keep = np.unique(np.r_[np.flatnonzero(np.diff(z, prepend=z[0] - 1) > 1e-6), len(z) - 1])
    body = _lathe(r[keep], z[keep], around)
    line, radius = LINE @ form.line, RADIUS @ form.radius
    tube, ring = _pipe(line, radius)
    bare = (STEPS[ring] > coat[0]) & (STEPS[ring] < coat[1])
    parts = {"coat": _joined(body, _part(tube, ~bare)), "steel": _part(tube, bare)}
    cuts = np.linspace(0, len(STEPS) - 1, 11).astype(int)
    pieces = [mesh.hull(body.vertices)]
    rings = tube.vertices.reshape(len(STEPS), -1, 3)
    pieces += [
        mesh.hull(rings[a : b + 1 : max((b - a) // 3, 1), ::3].reshape(-1, 3)) for a, b in itertools.pairwise(cuts)
    ]
    return parts, pieces


def coated(form: Form, pose: Pose, camera: Camera, picture: np.ndarray) -> tuple[float, float]:
    """How far the coat goes up the handle on both sides: where the handle gets lighter for good, seen in `picture`."""
    line = LINE @ form.line
    world = np.stack([line[:, 0], 0 * line[:, 0], line[:, 1]], 1) @ geom.quat_to_mat(pose[1]).T + pose[0]
    uv = camera.project(world)[0]
    grey = cv2.GaussianBlur(geom.srgb_to_linear(picture / 255.0).mean(-1).astype(np.float32), (0, 0), 4.0)
    tone = np.log(_at(grey, uv - 0.5) + 1e-3)
    free = np.flatnonzero(form_outside(form, line))
    half = len(STEPS) // 2
    ends = []
    for way in (free[free < half], free[free >= half][::-1]):
        jump = [tone[way[k : k + 6]].mean() - tone[way[max(k - 6, 0) : k]].mean() for k in range(3, len(way) - 6)]
        ends.append(float(STEPS[way[3 + int(np.argmax(jump))]]))
    return ends[0], ends[1]


def form_outside(form: Form, line: np.ndarray) -> np.ndarray:
    """(120,) bool: where the handle's middle line is out of the body."""
    planes = np.abs(line[:, :1]) * np.cos(FINE) + line[:, 1:] * np.sin(FINE) - HEIGHT @ form.support
    return planes.max(1) > 0


def _lathe(r: np.ndarray, z: np.ndarray, around: int) -> mesh.Mesh:
    """Closed, with one chart: the angle to the right, the way along the profile up. The cut is at the back (+y)."""
    turn = np.pi / 2 + np.arange(around) * 2 * np.pi / around
    rings = np.stack([r[:, None] * np.cos(turn), r[:, None] * np.sin(turn), np.repeat(z[:, None], around, 1)], -1)
    vertices = np.concatenate([rings.reshape(-1, 3), [[0, 0, z[0]], [0, 0, z[-1]]]])
    i, j = np.meshgrid(np.arange(len(r) - 1), np.arange(around), indexing="ij")
    n = lambda i, j: i * around + j % around
    quad = np.stack([n(i, j), n(i, j + 1), n(i + 1, j + 1), n(i + 1, j)], -1).reshape(-1, 4)
    up = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))]) + r[0]
    place = lambda i, j: np.stack([j / around, up[i] / (up[-1] + r[-1])], -1)
    charts = np.stack([place(i, j), place(i, j + 1), place(i + 1, j + 1), place(i + 1, j)], -2).reshape(-1, 4, 2)
    faces, uv = [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]], [charts[:, [0, 1, 2]], charts[:, [0, 2, 3]]]
    k = np.arange(around)
    low, top, last = len(vertices) - 2, len(vertices) - 1, len(r) - 1
    faces += [
        np.stack([0 * k + low, n(0, k + 1), n(0, k)], -1),
        np.stack([0 * k + top, n(last, k), n(last, k + 1)], -1),
    ]
    uv += [np.stack([np.stack([(k + 0.5) / around, 0.0 * k], -1), place(0 * k, k + 1), place(0 * k, k)], 1)]
    uv += [
        np.stack(
            [np.stack([(k + 0.5) / around, 1.0 + 0 * k], -1), place(0 * k + last, k), place(0 * k + last, k + 1)], 1
        )
    ]
    return mesh.Mesh(vertices, np.concatenate(faces), np.concatenate(uv) * [0.96, 0.46] + [0.02, 0.02])


def _pipe(line: np.ndarray, radius: np.ndarray, sides: int = 48) -> tuple[mesh.Mesh, np.ndarray]:
    """The handle, closed at both ends, and which ring each face belongs to."""
    ahead = np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    out = np.stack([-ahead[:, 1], ahead[:, 0]], 1)
    turn = np.pi / 2 + np.arange(sides) * 2 * np.pi / sides  # the cut is at the back
    rings = np.stack(
        [
            line[:, :1] + radius[:, None] * np.cos(turn) * out[:, :1],
            radius[:, None] * np.sin(turn),
            line[:, 1:] + radius[:, None] * np.cos(turn) * out[:, 1:],
        ],
        -1,
    )
    vertices = rings.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(line) - 1), np.arange(sides), indexing="ij")
    n = lambda i, j: i * sides + j % sides
    quad = np.stack([n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)], -1).reshape(-1, 4)
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    place = lambda i, j: np.stack([long[i] / long[-1], j / sides], -1)
    charts = np.stack([place(i, j), place(i + 1, j), place(i + 1, j + 1), place(i, j + 1)], -2).reshape(-1, 4, 2)
    faces = np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
    uv = np.concatenate([charts[:, [0, 1, 2]], charts[:, [0, 2, 3]]]) * [0.96, 0.46] + [0.02, 0.52]
    ring = np.tile(np.repeat(np.arange(len(line) - 1), sides), 2)
    if np.linalg.det(vertices[faces]).sum() < 0:
        faces, uv = faces[:, ::-1], uv[:, ::-1]
    return mesh.Mesh(vertices, faces, uv), ring


def _part(whole: mesh.Mesh, pick: np.ndarray) -> mesh.Mesh:
    used, faces = np.unique(whole.faces[pick], return_inverse=True)
    return replace(whole, vertices=whole.vertices[used], faces=faces.reshape(-1, 3), uv=whole.uv[pick])


def _joined(a: mesh.Mesh, b: mesh.Mesh) -> mesh.Mesh:
    return mesh.Mesh(
        np.concatenate([a.vertices, b.vertices]),
        np.concatenate([a.faces, b.faces + len(a.vertices)]),
        np.concatenate([a.uv, b.uv]),
    )
