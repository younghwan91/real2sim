"""Stand-in modules that hand out the truth, so that a whole recipe runs with only one real module in it.

`oracle.<type>` outputs the true artifact of the clip in the directory `truth`. The runner keys its cache by that path,
not by what is in it: use a path from `cache.cached`, which changes with the content. `clip`, `camera` and `masks` also
take a `view`. The other params spoil the truth in a known way; the artifact then states that error itself, so that a
test can see whether a module weighs what it gets.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..contract import (
    Appearance,
    Artifact,
    Assets,
    Camera,
    Clip,
    Frames,
    Job,
    Masks,
    Params,
    Poses,
    Rollout,
    Scene,
    geom,
    module,
)
from .truth import Truth

LOST = 3  # index into POSE_STATES


def _give(kind: type[Artifact]) -> None:
    @module(f"oracle.{kind.TYPE}", inputs={}, outputs={kind.TYPE: kind}, params={"truth": ""})
    def give(job: Job) -> None:
        job.save(kind.TYPE, _truth(job).load(kind.TYPE))


for _kind in (Assets, Scene, Rollout, Appearance, Frames):
    _give(_kind)


@module("oracle.clip", inputs={}, outputs={"clip": Clip}, params={"truth": "", "view": "main"})
def clip(job: Job) -> None:
    job.save("clip", _truth(job).load("clip"))


@module(
    "oracle.camera",
    inputs={},
    outputs={"camera": Camera},
    params={"truth": "", "view": "main", "focal": 1.0, "turn_deg": 0.0},
)
def camera(job: Job) -> None:
    """`focal` multiplies the focal length, `turn_deg` turns the camera by that angle about a random axis."""
    true: Camera = _truth(job).load("camera")
    K, T = true.K.copy(), true.T_world_cam.copy()
    K[[0, 1], [0, 1]] *= job.params["focal"]
    axis = np.random.default_rng(job.seed).normal(size=3)
    turn = geom.rotvec_to_quat(np.radians(job.params["turn_deg"]) * axis / np.linalg.norm(axis))
    T[:3, :3] = T[:3, :3] @ geom.quat_to_mat(turn)
    job.save("camera", replace(true, K=K, T_world_cam=T))


@module(
    "oracle.masks",
    inputs={},
    outputs={"masks": Masks},
    params={"truth": "", "view": "main", "grow_px": 0, "every": 1},
)
def masks(job: Job) -> None:
    """`grow_px` widens every mask by that many pixels, or narrows it when negative; `every` keeps each n-th frame."""
    import cv2

    true: Masks = _truth(job).load("masks")
    grow, every = job.params["grow_px"], job.params["every"]
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(grow) + 1,) * 2)
    change = cv2.dilate if grow > 0 else cv2.erode
    bits = {}
    for i in true.ids():
        kept = true.mask(i)[::every].astype(np.uint8)
        bits[i] = Masks.pack(np.stack([change(m, around) for m in kept]) if grow else kept)
    job.save("masks", replace(true, frames=true.frames[::every], bits=bits))


@module(
    "oracle.poses",
    inputs={},
    outputs={"poses": Poses},
    params={"truth": "", "sigma_mm": 0.0, "sigma_deg": 0.0, "lost": 0.0},
)
def poses(job: Job) -> None:
    """Independent errors in every frame: `sigma_mm` across the viewing ray and ten times that along it, `sigma_deg`
    about every axis. A share `lost` of the rows is missing. `info` says all of it."""
    truth = _truth(job)
    true: Poses = truth.load("poses")
    eye = truth.load("camera").T_world_cam[:3, 3]
    sigma, turn = max(job.params["sigma_mm"], 1e-2) * 1e-3, np.radians(max(job.params["sigma_deg"], 1e-3))
    rng = np.random.default_rng(job.seed)
    out = replace(true, pos={}, quat={}, info={}, state={})
    for i, pos in true.pos.items():
        seen = true.state[i] == 0
        lost = seen & (rng.random(len(pos)) < job.params["lost"])
        ray = np.where(seen[:, None], pos - eye, 1.0)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        along = ray[:, :, None] * ray[:, None, :]
        across = np.eye(3) - along
        push, spin = rng.normal(0, sigma, pos.shape), rng.normal(0, turn, pos.shape)
        spoiled = pos + np.einsum("fij,fj->fi", across + 10 * along, push)
        turned = geom.quat_mul(geom.rotvec_to_quat(spin), true.quat[i])
        info = np.zeros((len(pos), 6, 6))
        info[:, :3, :3] = (across + along / 100) / sigma**2
        info[:, 3:, 3:] = np.eye(3) / turn**2
        gone = ~seen | lost
        out.pos[i], out.quat[i] = (np.where(gone[:, None], np.nan, x) for x in (spoiled, turned))
        out.info[i] = np.where(gone[:, None, None], 0, info)
        out.state[i] = np.where(lost, LOST, true.state[i])
    exact = not (job.params["sigma_mm"] or job.params["sigma_deg"] or job.params["lost"])
    job.save("poses", true if exact else out)


@module("oracle.params", inputs={}, outputs={"params": Params}, params={"truth": "", "error": 0.0})
def params(job: Job) -> None:
    """`error` > 0 makes a first guess of them: every value is off by a random factor with that sigma (of its
    logarithm)."""
    true: Params = _truth(job).load("params")
    error, rng = job.params["error"], np.random.default_rng(job.seed)
    if error:
        for name, q in true.values.items():
            guess = float(np.clip(q.value * np.exp(rng.normal(0, error)), q.lo, q.hi))
            sigma = error if q.log else error * q.value
            true.values[name] = replace(q, value=guess, sigma=sigma, provenance="estimated", source="oracle.params")
    job.save("params", true)


def _truth(job: Job) -> Truth:
    return Truth(Path(job.params["truth"])).view(job.params.get("view", "main"))
