"""Frames, rotations and the one camera model every module uses. numpy only.

Conventions (spec `r2s/1`), used in every artifact:

- SI units, radians, seconds. Time is seconds from the first frame of the clip.
- World: right-handed, +Z up, gravity (0, 0, -9.81). The main support surface is the plane z = 0. The origin is the
  point of that plane below the main camera at the first frame; +Y is the direction the camera looks in, projected
  onto the plane, so +X is to the right in the picture.
- `T_a_b` is a 4x4 matrix that maps point coordinates in frame b to frame a.
- Quaternions are unit, scalar first: (w, x, y, z).
- Cameras are OpenCV: x right, y down, z forward. Pixel (0.5, 0.5) is the centre of the top-left pixel.
- Depth is the z coordinate in the camera frame in metres, not the length of the ray.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

GRAVITY = 9.81


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz -> (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 4) wxyz with w >= 0. Stable for every rotation (largest-component branch)."""
    R = np.asarray(R, dtype=np.float64)
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    # Squared magnitudes of 2w, 2x, 2y, 2z; the largest one is the safe divisor.
    sq = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    a = R[..., 2, 1] - R[..., 1, 2]
    b = R[..., 0, 2] - R[..., 2, 0]
    c = R[..., 1, 0] - R[..., 0, 1]
    d = R[..., 0, 1] + R[..., 1, 0]
    e = R[..., 0, 2] + R[..., 2, 0]
    f = R[..., 1, 2] + R[..., 2, 1]
    candidates = np.stack(
        [
            np.stack([sq[..., 0], a, b, c], -1),
            np.stack([a, sq[..., 1], d, e], -1),
            np.stack([b, d, sq[..., 2], f], -1),
            np.stack([c, e, f, sq[..., 3]], -1),
        ],
        -2,
    )
    best = np.argmax(sq, -1)
    q = np.take_along_axis(candidates, best[..., None, None], -2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product; the rotation b followed by a."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, dtype=np.float64) * np.array([1.0, -1.0, -1.0, -1.0])


def quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in radians between two orientations, 0..pi."""
    rel = quat_mul(quat_conj(a), b)
    return 2 * np.arctan2(np.linalg.norm(rel[..., 1:], axis=-1), np.abs(rel[..., 0]))


def rotvec_to_quat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    # sin(x/2)/x tends to 1/2; sinc keeps it exact at zero.
    scale = 0.5 * np.sinc(angle / (2 * np.pi))
    return np.concatenate([np.cos(angle / 2), v * scale], -1)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = np.where(q[..., :1] < 0, -q, q)
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(s, q[..., :1])
    return q[..., 1:] * np.where(s > 1e-12, angle / np.maximum(s, 1e-300), 2.0)


def slerp(a: np.ndarray, b: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Interpolate orientations; u in 0..1, broadcast over leading axes."""
    rel = quat_to_rotvec(quat_mul(quat_conj(a), b))
    return quat_mul(a, rotvec_to_quat(rel * np.asarray(u, dtype=np.float64)[..., None]))


def up_to(direction: np.ndarray) -> np.ndarray:
    """(..., 3) -> (..., 4): the shortest turn that takes +z to this direction, which must not be -z."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    q = np.stack([1 + d[..., 2], -d[..., 1], d[..., 0], np.zeros(d.shape[:-1])], -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def pose_to_mat(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    R = quat_to_mat(quat)
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = pos
    T[..., 3, 3] = 1.0
    return T


def mat_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=np.float64)
    return T[..., :3, 3].copy(), mat_to_quat(T[..., :3, :3])


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform."""
    T = np.asarray(T, dtype=np.float64)
    out = np.zeros_like(T)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply one 4x4 transform to (..., 3) points."""
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def over(outline: Sequence[Sequence[float]], points: np.ndarray) -> np.ndarray:
    """(...,) which of these points (..., 2 or 3) lie over a table top with this convex outline, (x, y) counter-clockwise seen from above. An empty
    one has no end."""
    corners = np.asarray(outline, float).reshape(-1, 2)
    ways = [(corner, after - corner) for corner, after in zip(corners, np.roll(corners, -1, 0))]
    left = [way[0] * (points[..., 1] - y) >= way[1] * (points[..., 0] - x) for (x, y), way in ways]
    return np.all(left, axis=0) if left else np.ones(points.shape[:-1], bool)


def look_at(eye: np.ndarray, target: np.ndarray, up: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """T_world_cam of an OpenCV camera at `eye` looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z = z / np.linalg.norm(z)
    if abs(z @ np.asarray(up, float)) > 1 - 1e-9:  # straight up or down: +y is up in the picture
        up = (0.0, 1.0, 0.0)
    x = np.cross(z, np.asarray(up, float))
    x = x / np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], -1)
    T[:3, 3] = eye
    return T


def distort(xy: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Brown-Conrady (k1, k2, p1, p2, k3) on normalised coordinates, as in OpenCV."""
    k1, k2, p1, p2, k3 = np.asarray(dist, dtype=np.float64)
    x, y = xy[..., 0], xy[..., 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.stack(
        [x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], -1
    )


def undistort(xy: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """The inverse of `distort`, by steps that each take away what is still wrong. In the corner of a wide picture, at (0.96, 0.64) with
    k1 = -0.085, twenty of them leave less than 1e-9."""
    out = np.asarray(xy, dtype=np.float64)
    for _ in range(20):
        out = out - (distort(out, dist) - xy)
    return out


def _reach(dist: np.ndarray) -> float:
    """Squared radius up to which the lens moves points outward. Beyond it the curve turns back into the picture."""
    k1, k2, _, _, k3 = np.asarray(dist, dtype=np.float64)
    roots = np.roots([7 * k3, 5 * k2, 3 * k1, 1.0])  # where the slope of r (1 + k1 r^2 + k2 r^4 + k3 r^6) is zero
    return min((root.real for root in roots if abs(root.imag) < 1e-9 and root.real > 0), default=np.inf)


def project(
    points_world: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray, dist: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """World points (..., 3) -> pixels (..., 2) and depth z (...,).

    Points behind the camera (z <= 0) or so far out that the lens model no longer holds get NaN pixels.
    """
    cam = transform(invert(T_world_cam), points_world)
    z = cam[..., 2]
    xy = cam[..., :2] / np.where(z > 0, z, np.nan)[..., None]
    if dist is not None and np.any(np.asarray(dist) != 0):
        inside = (xy**2).sum(-1, keepdims=True) < _reach(dist)
        xy = np.where(inside, distort(xy, dist), np.nan)
    u = K[0, 0] * xy[..., 0] + K[0, 1] * xy[..., 1] + K[0, 2]
    v = K[1, 1] * xy[..., 1] + K[1, 2]
    return np.stack([u, v], -1), z


def box_turns(size: np.ndarray, tolerance: float = 0.02) -> np.ndarray:
    """(N, 4) quaternions of the turns that map a box with these edge lengths onto itself: 4, 8 or 24 of them."""
    turns = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), order] = signs
            if np.linalg.det(R) > 0 and np.allclose(np.asarray(size)[list(order)], size, rtol=tolerance):
                turns.append(mat_to_quat(R))
    return np.stack(turns)


def row_time(t: float, row: np.ndarray, height: int, readout_s: float) -> np.ndarray:
    """Middle of the exposure of a pixel row (0.5 = centre of the first row) of the frame whose time is t.

    A rolling shutter reads the rows one after another; t belongs to the middle of the picture.
    """
    return t + (np.asarray(row) / height - 0.5) * readout_s


# Linear light in Display P3 numbers -> the same colour in sRGB numbers; strong colours get a channel below 0.
P3_TO_SRGB = [[1.22494, -0.22494, 0.0], [-0.04206, 1.04206, 0.0], [-0.01964, -0.07864, 1.09828]]


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Display-referred 0..1 -> linear light 0..1."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
