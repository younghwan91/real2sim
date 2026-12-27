"""What a camera sees of moving bodies: they are drawn at several times while the shutter is open, each picture row at
its own time, nearer bodies over farther ones, all of them over the empty background.

A body is a convex solid with rounded edges. Its picture is bounded by straight lines: the outline, where a visible and a
hidden face meet, and the creases between two visible faces. `Form` holds the solid, `sight` finds the lines for a pose,
`film` adds up the light. The derivative of the picture with respect to the place of each line at both of its ends is
exact and cheap, and a pose moves those ends in a known way (`levers`), so a fit needs no second drawing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Asset, Camera, geom

FAR = 1e4  # px: a line that is not there


@dataclass(frozen=True)
class Form:
    """A convex polyhedron grown by a ball of `radius`, in the asset frame, metres."""

    corners: np.ndarray  # (V, 3) of the inner polyhedron
    edges: np.ndarray  # (E, 2) corner numbers
    sides: np.ndarray  # (E, 2) numbers of the two faces that meet there
    normals: np.ndarray  # (F, 3) outward
    heights: np.ndarray  # (F,) distance of the grown face from the origin
    radius: float
    size: np.ndarray  # (3,) full edge lengths of the box


def form_of(asset: Asset) -> Form | None:
    """The form of an asset that is one box; None for anything else."""
    if len(asset.collision) != 1 or asset.collision[0].kind != "box":
        return None
    shape = asset.collision[0]
    size, r = np.asarray(shape.size, float), float(shape.rounding)
    signs = np.stack(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], indexing="ij"), -1).reshape(-1, 3)
    edges, sides = [], []
    for a in range(8):
        for b in range(a + 1, 8):
            same = signs[a] == signs[b]
            if same.sum() == 2:
                edges.append((a, b))
                sides.append([2 * k + int(signs[a, k] > 0) for k in range(3) if same[k]])
    R = geom.quat_to_mat(shape.quat)
    normals = np.stack([np.eye(3)[k] * s for k in range(3) for s in (-1, 1)]) @ R.T
    heights = np.repeat(size / 2, 2) + normals @ np.asarray(shape.pos, float)
    corners = (signs * (size / 2 - r)) @ R.T + shape.pos
    return Form(corners, np.array(edges), np.array(sides), normals, heights, r, size)


@dataclass
class Sight:
    """The lines of one body at M poses. A line is a plane through the lens, `plane . (x, y, 1)` px outside of it."""

    plane: np.ndarray  # (M, E, 3), scaled to pixels, for undistorted normalised image coordinates
    outline: np.ndarray  # (M, E) bool
    crease: np.ndarray  # (M, E) bool; positive on the side of the second face of `Form.sides`
    faces: np.ndarray  # (M, F) bool: turned to the camera
    contact: np.ndarray  # (M, E, 2, 3) m, world: the points at both ends that make the line
    bend: np.ndarray  # (M, E) px: how wide the rounding of a crease looks, 0 for an outline
    normal: np.ndarray  # (M, E, 3) world normal of the plane, unit


def sight(form: Form, camera: Camera, R: np.ndarray, t: np.ndarray) -> Sight:
    """The lines a pinhole at `camera` sees of a body at the poses R (M, 3, 3), t (M, 3)."""
    T = camera.T(0)
    eye = np.einsum("mji,mj->mi", R, T[:3, 3] - t)  # in the asset frame
    faces = eye @ form.normals.T > form.heights + 1e-6
    one, two = faces[:, form.sides[:, 0]], faces[:, form.sides[:, 1]]
    crease, outline = one & two, one ^ two
    ends = form.corners[form.edges]  # (E, 2, 3)
    way = ends[:, 1] - ends[:, 0]
    way = way / np.linalg.norm(way, axis=1, keepdims=True)
    n1, n2 = form.normals[form.sides[:, 0]], form.normals[form.sides[:, 1]]
    across = eye[:, None] - ends[None, :, 0]
    across = across - np.einsum("mek,ek->me", across, way)[..., None] * way
    far = np.linalg.norm(across, axis=-1, keepdims=True)
    toward = across / far
    side = np.cross(np.broadcast_to(way, toward.shape), toward)
    # Outside is where the hidden face looks.
    hidden = np.where(one[..., None], n2, n1)
    side = side * np.where(np.einsum("mek,mek->me", side, hidden) < 0, -1.0, 1.0)[..., None]
    lean = np.clip(form.radius / far, 0, 1)
    touching = lean * toward + np.sqrt(1 - lean**2) * side
    middle = (n1 + n2) / np.linalg.norm(n1 + n2, axis=1, keepdims=True)
    grown = np.where(crease[..., None], middle, touching)
    points = ends[None] + form.radius * grown[:, :, None]  # (M, E, 2, 3)
    normal = np.cross(points[:, :, 0] - eye[:, None], np.broadcast_to(way, toward.shape))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    reference = np.where(crease[..., None], np.broadcast_to(n2 - n1, normal.shape), touching)
    normal = normal * np.where(np.einsum("mek,mek->me", normal, reference) < 0, -1.0, 1.0)[..., None]
    world = np.einsum("mij,mej->mei", R, normal)
    in_cam = world @ T[:3, :3]
    fx, fy = camera.K[0, 0], camera.K[1, 1]
    steep = np.hypot(in_cam[..., 0] / fx, in_cam[..., 1] / fy)
    plane = in_cam / np.maximum(steep, 1e-12)[..., None]
    contact = np.einsum("mij,mekj->meki", R, points) + t[:, None, None]
    depth = (contact.mean(2) - T[:3, 3]) @ T[:3, 2]
    across = np.abs(np.einsum("mek,ek->me", normal, form.radius * (n2 - n1)))
    bend = np.where(crease, across / np.maximum(depth * steep, 1e-9), 0)
    return Sight(plane, outline, crease, faces, contact, bend, world)


def levers(seen: Sight, camera: Camera, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the first pose of `seen`: (E, 2, 6) how far both ends of each line move outward, in px, per metre and per
    radian of the body (world axes at `t`), and (E, 2, 2) where the ends are in the picture."""
    T = camera.T(0)
    points, normal = seen.contact[0], seen.normal[0]
    in_cam = (points - T[:3, 3]) @ T[:3, :3]
    z = in_cam[..., 2]
    n = normal @ T[:3, :3]
    steep = np.hypot(n[:, 0] / camera.K[0, 0], n[:, 1] / camera.K[1, 1])[:, None]
    arm = np.cross(points - t, normal[:, None])
    lever = np.concatenate([np.broadcast_to(normal[:, None], arm.shape), arm], -1) / (z * steep)[..., None]
    pixel = np.stack([camera.K[0, 0] * in_cam[..., 0] / z + camera.K[0, 2],
                      camera.K[1, 1] * in_cam[..., 1] / z + camera.K[1, 2]], -1)  # fmt: skip
    return lever, pixel


@dataclass
class Drawn:
    """One body in its window at K times within the exposure."""

    window: tuple[slice, slice]  # rows, columns of the crop that is fitted
    cover: np.ndarray  # (K, h, w) 0..1
    parts: dict[int, np.ndarray]  # face -> (K, h, w) share of `cover`; they add up to 1 where there is cover
    which: np.ndarray  # (K, h, w) int8: the outline line that bounds the pixel
    slope: np.ndarray  # (K, h, w) d cover / d (distance outside that line)
    folds: dict[int, tuple[int, int, np.ndarray]]  # crease -> (face on the - side, on the + side, (K, h, w) slope)
    tau: np.ndarray  # (K, h) s from the frame's time to when each row was seen


def draw(form: Form, seen: Sight, times: np.ndarray, tau: np.ndarray, rays: np.ndarray, window: tuple[slice, slice],
         half: np.ndarray) -> Drawn:  # fmt: skip
    """`seen` holds the lines at the evenly spaced `times` (M,); `tau` (K, h): when each row is seen. `rays` (h, w, 2):
    the window's pixels as undistorted normalised coordinates. `half` (E,): half width of each line's soft edge, px."""
    place = (tau - times[0]) / (times[1] - times[0])
    low = np.clip(place.astype(int), 0, len(seen.plane) - 2)
    part = (place - low).astype(np.float32)
    near = np.where(part < 0.5, low, low + 1)
    x, y = rays[..., 0], rays[..., 1]
    shape = (*place.shape, rays.shape[1])

    def distance(e: int) -> np.ndarray:
        a, b = seen.plane[low, e], seen.plane[low + 1, e]
        flips = (seen.outline[low, e] != seen.outline[low + 1, e]) | (seen.crease[low, e] != seen.crease[low + 1, e])
        plane = np.where(flips[..., None], seen.plane[near, e], a + (b - a) * part[..., None]).astype(np.float32)
        d = plane[..., :1] * x[None] + plane[..., 1:2] * y[None]
        d += plane[..., 2:3]
        return d

    cover, which = np.ones(shape, np.float32), np.zeros(shape, np.int8)
    slope = np.zeros(shape, np.float32)
    for e in np.flatnonzero(seen.outline.any(0)):
        d = distance(e)
        on = seen.outline[near, e]
        if not on.all():
            d[~on] = -FAR
        u = np.clip(0.5 - d * np.float32(0.5 / half[e]), 0, 1)
        g = u * u * (3 - 2 * u)
        less = g < cover
        cover = np.where(less, g, cover)
        which[less] = e
        slope = np.where(less, u * (1 - u) * np.float32(-3.0 / half[e]), slope)
    shown = [f for f in range(len(form.normals)) if seen.faces[:, f].any()]
    parts = {f: np.repeat(seen.faces[near, f][..., None], shape[2], 2).astype(np.float32) for f in shown}
    ramps = {}
    for e in np.flatnonzero(seen.crease.any(0)):
        d = distance(e)
        on = seen.crease[near, e][..., None]
        u = np.clip(0.5 - d * np.float32(0.5 / half[e]), 0, 1)
        ramps[e] = (np.where(on, u * u * (3 - 2 * u), 1), np.where(on, u * (1 - u) * np.float32(-3.0 / half[e]), 0), on)
    for e, (g, _, on) in ramps.items():
        one, two = form.sides[e]
        parts[one] = parts[one] * g
        parts[two] = parts[two] * np.where(on, 1 - g, 1)
    total = np.maximum(sum(parts.values()), 1e-3)
    parts = {f: p / total for f, p in parts.items()}
    folds = {}
    for e, (g, s, _) in ramps.items():
        one, two = form.sides[e]
        # Only where both faces share the pixel does the crease between them matter.
        folds[int(e)] = (int(one), int(two), s * np.minimum(parts[one] + parts[two], 1))
    return Drawn(window, cover, parts, which, slope, folds, tau.astype(np.float32))
