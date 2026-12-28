"""Compare what `register` found with the hidden truth of a synthetic domino. The two worlds differ by a turn and a shift
on the table, because `register` puts the origin below the camera; both are taken out here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real2sim.contract import Assets, Camera, Job, Poses, call, geom, mesh
from real2sim.register import modules
from real2sim.synth.truth import Truth

STILL, REST = [0, 8], [54, 60]  # frames of the synthetic domino: the stick touches at 0.3 s, all is at rest after 1.8 s


def objects(truth: Truth) -> list[dict]:
    """The recipe's list. The known size is the mean of the true ones: a picture cannot tell more about the scale."""
    items = [a for a in truth.load("assets").items if a.role != "background"]
    size = np.mean([a.collision[0].size for a in items if a.role == "dynamic"], 0).tolist()
    return [
        {"id": a.id, "label": a.id, "role": a.role, "surface": a.surface}
        | ({"kind": "box", "size_m": size, "size_sigma": 0.04} if a.role == "dynamic" else {})
        for a in items
    ]


def solve(truth: Truth, out: Path, first: Path | None = None, **params) -> Job:
    given = {"objects": objects(truth), "still": STILL, "driver": STILL, "rest": REST, "square_end": True, **params}
    inputs = {k: truth.dir(k) for k in ("clip", "masks")} | ({"first": first} if first else {})
    return call(modules.solve, inputs, out, given)


def place(truth: Truth, solved: Path, out: Path) -> Job:
    """`truth` is another take, `solved` what `solve` made of the first one."""
    inputs = {k: truth.dir(k) for k in ("clip", "masks")} | {k: solved / k for k in ("camera", "assets", "poses")}
    return call(modules.place, inputs, out, {"still": STILL, "driver": STILL})


def level(camera: Camera) -> np.ndarray:
    """(4, 4) from the world of `camera` to the one whose origin is below it and whose +Y is its viewing direction."""
    T = camera.T()
    y = T[:2, 2] / np.linalg.norm(T[:2, 2])
    out = np.eye(4)
    out[:2, :2] = [[y[1], -y[0]], [y[0], y[1]]]
    out[:3, 3] = -out[:3, :3] @ [*T[:2, 3], 0]
    return out


@dataclass
class Errors:
    """Found minus true."""

    place_mm: np.ndarray  # (B, 2) x, y of the standing blocks
    yaw_deg: np.ndarray  # (B,)
    sigmas: np.ndarray  # (B, 3) the same in stated sigmas of a block on the table
    size: np.ndarray  # (B, 3) relative
    stick_deg: tuple[float, float]  # its angle in the last still frame, and what it turns per second

    @property
    def common_mm(self) -> np.ndarray:
        """(2,) what all blocks are off together: the camera's part."""
        return np.median(self.place_mm, 0)


def errors(truth: Truth, solved: Path, posed: Path | None = None) -> Errors:
    """`solved` holds camera and assets, `posed` (or `solved`) the poses."""
    T, turn = _to_level(truth)
    true_poses, poses = truth.load("poses"), Poses.load((posed or solved) / "poses")
    true_assets, assets = truth.load("assets"), Assets.load(solved / "assets")
    place, yaw, sigmas, size = [], [], [], []
    for i in (a.id for a in assets.items if a.role == "dynamic"):
        edges = np.array(assets.get(i).collision[0].size)
        pos, quat = geom.transform(T, true_poses.pos[i][0][None])[0], geom.quat_mul(turn, true_poses.quat[i][0])
        equal = geom.quat_mul(poses.quat[i][0], geom.box_turns(edges))
        off = geom.quat_to_rotvec(geom.quat_mul(equal, geom.quat_conj(quat)))
        off = off[np.argmin(np.linalg.norm(off, axis=1))]
        place.append((poses.pos[i][0] - pos)[:2] * 1e3)
        yaw.append(np.degrees(off[2]))
        free = np.ix_([0, 1, 5], [0, 1, 5])
        sigma = np.sqrt(np.diag(np.linalg.inv(poses.info[i][0][free])))
        sigmas.append(np.r_[place[-1] * 1e-3, off[2]] / sigma)
        size.append(edges / true_assets.get(i).collision[0].size - 1)
    last = STILL[1] - 1
    mine, theirs = _angles(poses.quat["stick"]), _angles(geom.quat_mul(turn, true_poses.quat["stick"]))
    late, fast = mine[last] - theirs[last], (mine[last] - mine[0]) - (theirs[last] - theirs[0])
    late = (late + 180) % 360 - 180
    return Errors(*map(np.array, (place, yaw, sigmas, size)), (float(late), float(fast / (poses.t[last] - poses.t[0]))))


def rest_errors(
    truth: Truth, solved: Path, frame: int = REST[0] + 2
) -> dict[str, tuple[np.ndarray, float, np.ndarray]]:
    """Of each block measured after the fall: millimetres, degrees, and both in stated sigmas (6,)."""
    T, turn = _to_level(truth)
    true_poses, poses, assets = truth.load("poses"), Poses.load(solved / "poses"), Assets.load(solved / "assets")
    out = {}
    for i in (a.id for a in assets.items if a.role == "dynamic"):
        if not np.isfinite(poses.pos[i][frame]).all():
            continue
        pos, quat = geom.transform(T, true_poses.pos[i][frame][None])[0], geom.quat_mul(turn, true_poses.quat[i][frame])
        equal = geom.quat_mul(poses.quat[i][frame], geom.box_turns(np.array(assets.get(i).collision[0].size)))
        off = geom.quat_to_rotvec(geom.quat_mul(equal, geom.quat_conj(quat)))
        off = off[np.argmin(np.linalg.norm(off, axis=1))]
        moved = poses.pos[i][frame] - pos
        out[i] = moved * 1e3, float(np.degrees(np.linalg.norm(off))), np.r_[moved, off] / poses.sigma(i)[frame]
    return out


def scene_errors(truth: Truth, solved: Path) -> dict[str, list[float] | float]:
    """Camera, disc and stick axis: found minus true."""
    true_camera, camera = truth.load("camera"), Camera.load(solved / "camera")
    T, _ = _to_level(truth)
    R, M = camera.T()[:3, :3], (T @ true_camera.T())[:3, :3]
    pitch = np.degrees(np.arcsin(-R[2, 2]) - np.arcsin(-M[2, 2]))
    roll = np.degrees(np.arctan2(-R[2, 0], -R[2, 1]) - np.arctan2(-M[2, 0], -M[2, 1]))
    found = mesh.read_obj(solved / "assets" / "meshes" / "disc.obj").vertices
    true_assets = truth.load("assets")
    disc = geom.transform(T, mesh.read_obj(true_assets.visual_path("disc")).vertices)
    f, g = camera.K, true_camera.K
    return {
        "focal_percent": round(100 * float(f[0, 0] / g[0, 0] - 1), 2),
        "principal_px": np.round(f[:2, 2] - g[:2, 2], 1).tolist(),
        "pitch_deg": round(float(pitch), 3),
        "roll_deg": round(float(roll), 3),
        "height_mm": round(1e3 * float(camera.T()[2, 3] - true_camera.T()[2, 3]), 2),
        "disc_mm": np.round(1e3 * (_round_body(found) - _round_body(disc)), 2).tolist(),
        "rounding_mm": round(1e3 * (_rounding(Assets.load(solved / "assets")) - _rounding(true_assets)), 2),
    }


def _round_body(vertices: np.ndarray) -> np.ndarray:
    """Middle x, y, height and radius of an upright cylinder."""
    low, high = vertices.min(0), vertices.max(0)
    return np.r_[(low + high)[:2] / 2, high[2], (high - low)[:2].mean() / 2]


def _rounding(assets: Assets) -> float:
    return float(np.mean([a.collision[0].rounding for a in assets.items if a.role == "dynamic"]))


def _to_level(truth: Truth) -> tuple[np.ndarray, np.ndarray]:
    T = level(truth.load("camera"))
    return T, geom.mat_to_quat(T[:3, :3])


def _angles(quat: np.ndarray) -> np.ndarray:
    """(F,) deg, about +Z."""
    return np.degrees(np.unwrap(2 * np.arctan2(quat[:, 3], quat[:, 0])))
