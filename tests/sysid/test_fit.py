"""`sysid.fit` against synthetic clips whose numbers are known. Their truth was simulated with other contact settings."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Params, Poses, Refused, Scene, call, geom
from real2sim.sysid.modules import fit, priors
from real2sim.sysid.motion import WIDTH, Motion, box_corners

NEEDED = ("scene", "poses", "camera", "assets")


def fitted(truth, tmp_path: Path, scene: Scene | None = None, poses: Poses | None = None, **params):
    guess = call(priors, {name: truth.dir(name) for name in ("masks", "assets")}, tmp_path / "prior")
    inputs = {name: truth.dir(name) for name in NEEDED} | {"params": guess.outputs["params"]}
    for name, made in (("scene", scene), ("poses", poses)):
        if made is not None:
            inputs[name] = made.save(tmp_path / name)
    job = call(fit, inputs, tmp_path / "fit", params)
    return Params.load(job.outputs["params"]), Params.load(job.outputs["shared"]), job


def seen(camera, corners: np.ndarray, pos: np.ndarray, quat: np.ndarray, px: float = 0.35) -> np.ndarray:
    """(N, 6, 6) inverse covariance of poses whose corners a picture gives to `px` at 640 px width. Depth is weak in it."""

    def picture(d: np.ndarray) -> np.ndarray:
        turned = geom.quat_to_mat(geom.quat_mul(geom.rotvec_to_quat(d[3:]), quat))
        at = camera.project(np.einsum("nij,kj->nki", turned, corners) + (pos + d[:3])[:, None])[0]
        return at.reshape(len(pos), -1) * WIDTH / camera.size[0]

    slope = np.stack([(picture(d) - picture(-d)) / 2e-5 for d in 1e-5 * np.eye(6)], -1)
    loose = np.diag([1e4] * 3 + [10.0] * 3)  # a tracker that keeps within 10 mm and 0.3 rad of what it expects
    return np.einsum("nki,nkj->nij", slope, slope) * 6 / 16 / px**2 + loose


def tracked(truth, seed: int) -> tuple[Scene, Poses]:
    """The scene and the poses as they come from one camera. Half of the variance is new in every frame, the other half stays
    all the time, and with it the scene starts at the wrong place."""
    rng = np.random.default_rng(seed)
    scene, poses, camera, assets = (truth.load(name) for name in NEEDED)
    for i in scene.pos0:
        rows = np.isfinite(poses.pos[i]).all(1)
        pos, quat = poses.pos[i][rows], poses.quat[i][rows]
        info = seen(camera, box_corners(assets.get(i), assets), pos, quat)
        spread = np.linalg.cholesky(np.linalg.inv(info)) / np.sqrt(2)
        stays = spread @ rng.standard_normal(6)
        off = stays + np.einsum("nij,nj->ni", spread, rng.standard_normal((len(pos), 6)))
        poses.pos[i][rows] += off[:, :3]
        poses.quat[i][rows] = geom.quat_mul(geom.rotvec_to_quat(off[:, 3:]), quat)
        poses.info[i][rows] = info
        dx, dy, *_, dyaw = stays[0]
        scene.pos0[i] = scene.pos0[i] + [dx, dy, 0]
        scene.quat0[i] = geom.quat_mul(geom.rotvec_to_quat([0, 0, dyaw]), scene.quat0[i])
    late = {i: t + rng.normal(0, 0.003) for i, t in scene.driver_t.items()}
    return dataclasses.replace(scene, driver_t=late), poses


def test_reads_friction_where_the_motion_shows_it(truth_slide_bounce, tmp_path):
    params, shared, job = fitted(truth_slide_bounce, tmp_path, rollouts=480)
    slides, true = params.values["/pairs/box__support:friction"], truth_slide_bounce.load("params")
    back = params.values["/pairs/ball__support:restitution"]
    assert slides.provenance == "identified" and slides.engine == "mujoco"
    assert abs(np.log(slides.value / true.get("/pairs/box__support:friction"))) < 2 * slides.sigma < 0.3
    assert abs(back.value - true.get("/pairs/ball__support:restitution")) < 2 * back.sigma < 0.3
    for name in ("/pairs/ball__box:friction", "/objects/box:density", "/objects/ball:density"):  # nothing shows them
        assert params.values[name].identifiable is False, name
        assert params.values[name].provenance == "estimated", name
    assert params.fit["loss"]["fitted"] < params.fit["loss"]["guess"]
    assert set(shared.values) == {n for n in params.values if n.endswith(("friction", "restitution", "density"))}
    assert 450 < job.notes["rollouts"] <= 480


def test_refuses_what_no_friction_explains(truth_domino, tmp_path):
    scene: Scene = truth_domino.load("scene")
    behind = {stick: t + 0.2 for stick, t in scene.driver_t.items()}
    with pytest.raises(Refused, match=r"upstream_error.*[56]\.\d frames too late"):
        fitted(truth_domino, tmp_path, dataclasses.replace(scene, driver_t=behind))
    second = list(scene.pos0)[1]
    beside = dataclasses.replace(scene, pos0=scene.pos0 | {second: scene.pos0[second] + [0, 0.02, 0]})
    with pytest.raises(Refused, match=f"upstream_error.*{second} starts"):
        fitted(truth_domino, tmp_path, beside)


def test_refuses_a_clip_in_which_nothing_moves(truth_domino, tmp_path):
    poses = truth_domino.load("poses")
    still = {i: np.repeat(x[:1], len(x), 0) for i, x in poses.pos.items()}
    turned = {i: np.repeat(x[:1], len(x), 0) for i, x in poses.quat.items()}
    with pytest.raises(Refused, match="nothing_moves"):
        Motion(truth_domino.load("scene"), dataclasses.replace(poses, pos=still, quat=turned),
               truth_domino.load("camera"), truth_domino.load("assets"))  # fmt: skip


@pytest.mark.slow
def test_five_clips_as_one_camera_sees_them(synth, tmp_path):
    """Both frictions of every clip, as far off as their sigmas say, and none of what no such clip shows. Five minutes on 16
    cores."""
    shown, off = ("/pairs/block__block:friction", "/pairs/block__support:friction"), []
    for seed in range(5):
        truth = synth("domino", seed=seed, size=(384, 216), views=())
        params, shared, _ = fitted(truth, tmp_path / str(seed), *tracked(truth, seed))
        found, true = [shared.values[name] for name in shown], truth.load("params")
        assert all(q.provenance == "identified" and q.sigma <= 0.3 for q in found)
        assert all((q.identifiable is False) == (name not in shown) for name, q in shared.values.items())
        assert params.fit["loss"]["fitted"] < params.fit["loss"]["guess"] / 5
        off.append([np.log(q.value / true.get(name)) / q.sigma for name, q in zip(shown, found)])
    assert np.abs(off).max() < 3 and np.sqrt(np.mean(np.square(off))) < 1.5, off
