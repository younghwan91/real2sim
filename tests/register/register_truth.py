"""Compare what `register` found with the hidden truth of a synthetic clip. The two worlds differ by a turn and a shift on
the table, because `register` puts the origin below the camera; both are taken out here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from real2sim.contract import Assets, Camera, Job, Poses, call, geom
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


def solve(truth: Truth, out, **params) -> Job:
    given = {"objects": objects(truth), "still": STILL, "driver": STILL, "rest": REST, **params}
    return call(modules.solve, {k: truth.dir(k) for k in ("clip", "masks")}, out, given)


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
    place_mm: np.ndarray  # (B, 2) x, y of the standing blocks
    yaw_deg: np.ndarray  # (B,)
    place_sigmas: np.ndarray  # (B, 3) the same in stated sigmas of a block on the table
    size: np.ndarray  # (B, 3) relative
    focal: float  # relative
    focal_sigmas: float


def errors(truth: Truth, out, notes: dict) -> Errors:
    true_camera, camera = truth.load("camera"), Camera.load(out / "camera")
    true_poses, poses = truth.load("poses"), Poses.load(out / "poses")
    true_assets, assets = truth.load("assets"), Assets.load(out / "assets")
    T = level(true_camera)
    turn = geom.mat_to_quat(T[:3, :3])
    ids = [a.id for a in assets.items if a.role == "dynamic"]
    place, yaw, sigmas, size = [], [], [], []
    for i in ids:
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
    focal = camera.K[0, 0] / true_camera.K[0, 0] - 1
    return Errors(*map(np.array, (place, yaw, sigmas, size)), focal, focal * true_camera.K[0, 0] / notes["focal_px"][1])
