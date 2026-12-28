"""The state of a body at the start: measured while it stands still, or fitted to its first moments when it moves."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..contract import Asset, Refused, geom, mesh

FLOOR = np.array([5e-4] * 3 + [np.radians(0.5)] * 3)  # no pose is taken to be better than this
FLAT = np.radians(8)  # a side this close to the table lies on it
NEAR = 0.005  # m, a lowest point this close to the table touches it, or three sigmas of its height
Pose = tuple[np.ndarray, np.ndarray]


@dataclass
class State:
    pos: np.ndarray
    quat: np.ndarray
    linvel: np.ndarray
    angvel: np.ndarray
    frames: int  # how many measured poses it rests on
    info: np.ndarray | None = None  # (6, 6) of a body that stands still, as in `Poses`; None when it moves


def state(asset: Asset, t0: float, t: np.ndarray, pos: np.ndarray, quat: np.ndarray, info: np.ndarray) -> State:
    """From the measured poses (all rows finite) of one body, from `t0` on."""
    if not len(t) or t[0] - t0 > 0.5:
        raise Refused("not_seen_at_start", f"{asset.id} has no measured pose within 0.5 s of the start")
    still = _still(t, pos, quat, info)
    if still >= min(5, len(t)):
        place = _mean(pos[:still], quat[:still], info[:still])
        return State(*place, np.zeros(3), np.zeros(3), still, info[:still].sum(0))
    if t[0] - t0 > 0.1:
        late = f"{asset.id} already moves when it is first measured, {t[0] - t0:.2f} s late"
        raise Refused("moves_before_seen", late)
    return _moving(asset, t0, t, pos, quat, info)


def _offsets(pos: np.ndarray, quat: np.ndarray, start: Pose) -> np.ndarray:
    """(..., 6) metres and radians, world axes, from the pose `start`."""
    return np.concatenate([pos - start[0], geom.quat_to_rotvec(geom.quat_mul(quat, geom.quat_conj(start[1])))], -1)


def _moved(pos: np.ndarray, quat: np.ndarray, offset: np.ndarray) -> Pose:
    return pos + offset[:3], geom.quat_mul(geom.rotvec_to_quat(offset[3:]), quat)


def _still(t: np.ndarray, pos: np.ndarray, quat: np.ndarray, info: np.ndarray) -> int:
    """How many of the first poses show the body in one place: until the median of five in a row has left it."""
    off = _offsets(pos, quat, (pos[0], quat[0]))
    sigma = np.sqrt(np.diagonal(np.linalg.inv(info + np.diag(1e-3 / FLOOR**2)), axis1=1, axis2=2) + FLOOR**2)
    place = np.median(off[:5], axis=0)
    for n in range(len(t)):
        window = slice(max(0, n - 4), n + 1)
        error = 1.25 * np.median(sigma[window], axis=0) * np.sqrt(1 / len(t[window]) + 1 / len(t[:5]))  # of the medians
        if np.any(np.abs(np.median(off[window], axis=0) - place) > 5 * error):
            return max(0, n - 4)
    return len(t)


def _mean(pos: np.ndarray, quat: np.ndarray, info: np.ndarray) -> Pose:
    off = _offsets(pos, quat, (pos[0], quat[0]))
    weight = info + np.diag(1e-3 / FLOOR**2)  # a direction nobody measured gets the plain mean
    mean = np.linalg.solve(weight.sum(0), np.einsum("nij,nj->i", weight, off))
    return _moved(pos[0], quat[0], mean)


def _moving(asset: Asset, t0: float, t: np.ndarray, pos: np.ndarray, quat: np.ndarray, info: np.ndarray) -> State:
    """Position, velocity and acceleration over the first 0.2 s; the acceleration is no larger than a few g."""
    n = int(np.searchsorted(t, t[0] + 0.2, side="right"))
    if n < 4:
        raise Refused("too_few_frames", f"{asset.id} moves at the start and has only {n} poses in the first 0.2 s")
    off, tau = _offsets(pos[:n], quat[:n], (pos[0], quat[0])), t[:n] - t0
    off[:, 3:] = _rounds(off[:, 3:])
    powers = np.stack([np.ones(n), tau, tau**2 / 2], -1)
    weight = np.linalg.inv(np.linalg.inv(info[:n] + np.diag(1e-3 / FLOOR**2)) + np.diag(FLOOR**2))
    normal = np.einsum("na,nb,nij->aibj", powers, powers, weight).reshape(18, 18)
    normal[range(12, 18), range(12, 18)] += 1 / np.array([20.0] * 3 + [300.0] * 3) ** 2
    right = np.einsum("na,nij,nj->ai", powers, weight, off).reshape(18)
    place, speed, _ = np.linalg.solve(normal, right).reshape(3, 6)
    return State(*_moved(pos[0], quat[0], place), speed[:3], speed[3:], n)


def _rounds(turn: np.ndarray) -> np.ndarray:
    """Rotation vectors that go on where the ones before would: a ball that rolls may turn by more than half a round in all."""
    out = turn.copy()
    for k in range(2, len(turn)):
        angle = np.linalg.norm(turn[k])
        if angle > 1e-6:
            ahead = (2 * out[k - 1] - out[k - 2]) @ turn[k] / angle
            out[k] *= 1 + 2 * np.pi * np.round((ahead - angle) / (2 * np.pi)) / angle
    return out


# --- on the table ----------------------------------------------------------------------------------


def on_table(asset: Asset, meshes: Path | None, pos: np.ndarray, quat: np.ndarray, info: np.ndarray) -> Pose | None:
    """The most likely pose of a body that stands or lies on the table; None when it is not near enough to do so.

    Height and tilt are the table's. Place and yaw follow them in the directions the camera is unsure of: too high means
    too near, so that a body moved down only would leave its place in the picture.
    """
    spread = np.linalg.inv(info + np.diag([1e-6] * 3 + [1e-4] * 3))  # 1 km and 100 rad where nothing was observed
    points, radius = corners(asset, meshes)
    side = _side(asset, points, -geom.quat_to_mat(quat)[2])
    if side is None or abs(pos[2] + _lowest(points, radius, quat)) > max(NEAR, 3 * np.sqrt(spread[2, 2])):
        return None

    def laid(pos: np.ndarray, quat: np.ndarray) -> Pose:
        """Turned the short way until the side faces down, and moved up or down onto the table."""
        world = geom.quat_to_mat(quat) @ side
        axis = np.cross(world, [0, 0, -1.0])
        length = np.linalg.norm(axis)
        if length > 0:
            quat = geom.quat_mul(geom.rotvec_to_quat(axis / length * np.arctan2(length, -world[2])), quat)
        return np.array([pos[0], pos[1], -_lowest(points, radius, quat)]), quat

    known = [2, 3, 4]  # height and the two tilts
    needed = _offsets(*laid(pos, quat), (pos, quat))[known]
    return laid(*_moved(pos, quat, spread[:, known] @ np.linalg.solve(spread[np.ix_(known, known)], needed)))


def over(support: list[list[float]], points: np.ndarray) -> np.ndarray:
    """(N,) which of these points (N, 3) in the world are above the table top and not beside it."""
    ahead = [np.subtract(b, a) for a, b in zip(support, [*support[1:], *support[:1]])]
    beside = [points[:, :2] - a for a in support]
    left = [e[0] * p[:, 1] - e[1] * p[:, 0] >= 0 for e, p in zip(ahead, beside)]
    return np.all(left, axis=0) if left else np.ones(len(points), bool)


def _lowest(points: np.ndarray, radius: np.ndarray, quat: np.ndarray) -> float:
    """How far the lowest point is above the origin of the body."""
    return float((points @ geom.quat_to_mat(quat)[2] - radius).min())


def corners(asset: Asset, meshes: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """Points (N, 3) in the asset frame and a radius around each, whose hull is the collision shape."""
    points, radii = [], []
    for s in asset.collision:
        r = s.rounding
        if s.kind == "box":
            half = np.asarray(s.size) / 2 - r
            local = half * np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1]), -1).reshape(-1, 3)
        elif s.kind == "sphere":
            local, r = np.zeros((1, 3)), s.size[0]
        elif s.kind == "capsule":
            local, r = np.array([[0, 0, -s.size[1] / 2], [0, 0, s.size[1] / 2]]), s.size[0]
        elif s.kind == "cylinder":
            local = mesh.cylinder(*s.size).vertices
        else:
            local = mesh.read_obj(Path(meshes) / s.mesh).vertices
        points.append(local @ geom.quat_to_mat(s.quat).T + s.pos)
        radii.append(np.full(len(local), r))
    return np.concatenate(points), np.concatenate(radii)


def _side(asset: Asset, points: np.ndarray, down: np.ndarray) -> np.ndarray | None:
    """The outward normal of the side that lies on the table, in the asset frame; None when no side is near it."""
    shape = asset.collision[0]
    turn = geom.quat_to_mat(shape.quat)
    if len(asset.collision) == 1 and shape.kind == "sphere":
        return down
    if len(asset.collision) == 1 and shape.kind in ("cylinder", "capsule"):
        axis = turn[:, 2]
        lying = down - axis * (down @ axis)
        sides = [lying / max(np.linalg.norm(lying), 1e-12)]
        sides += [axis, -axis] if shape.kind == "cylinder" else []
    elif len(asset.collision) == 1 and shape.kind == "box":
        sides = [*turn.T, *-turn.T]
    else:
        hull = mesh.hull(points)
        corners = hull.vertices[hull.faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = np.linalg.norm(normals, axis=1, keepdims=True)
        sides = list((normals / np.maximum(area, 1e-300))[area[:, 0] > 1e-12])
    best = max(sides, key=lambda n: n @ down)
    return best if best @ down > np.cos(FLAT) else None
