"""The measured motion and the errors of a rollout, against synthetic clips."""

from __future__ import annotations

import dataclasses

import numpy as np

from real2sim.contract import geom
from real2sim.sysid.motion import OUT, WIDTH, Motion, box_corners

NEEDED = ("scene", "poses", "camera", "assets")


def test_the_true_motion_has_no_error_and_a_wrong_one_the_right_size(truth_domino):
    scene, poses, camera, assets = (truth_domino.load(name) for name in NEEDED)
    motion, rollout = Motion(scene, poses, camera, assets), truth_domino.load("rollout")
    assert (motion.residuals([rollout, None]) ** 2).sum(1)[0] < 1e-3
    assert motion.table([rollout])["all"]["moving"] < 0.2
    i, far = motion.lead, 0.01
    moved = dataclasses.replace(rollout, pos=rollout.pos | {i: rollout.pos[i] + [far, 0, 0]})
    depth = (np.linalg.inv(camera.T(0)) @ [*rollout.pos[i][0], 1])[2]
    expected = far * camera.K[0, 0] / depth * WIDTH / camera.size[0]
    assert abs(motion.off_place(moved)[i] / expected - 1) < 0.1
    assert abs(motion.late(rollout)) < 0.1
    late = dataclasses.replace(rollout, t=rollout.t + 3 * motion.step)
    assert abs(motion.late(late) - 3) < 0.1


def test_a_video_that_ends_before_the_rest_has_no_resting_places(truth_domino):
    scene, poses, camera, assets = (truth_domino.load(name) for name in NEEDED)
    whole = Motion(scene, poses, camera, assets)
    middle = int(np.flatnonzero(poses.t == whole.t[whole.rest // 2])[0])
    cut = {i: np.where(np.arange(len(poses.t))[:, None] < middle, x, np.nan) for i, x in poses.pos.items()}
    moving = Motion(scene, dataclasses.replace(poses, pos=cut), camera, assets)
    rollout = truth_domino.load("rollout")
    assert set(whole.parts) == {"moving", "rest"} and set(moving.parts) == {"moving"}
    assert moving.parts["moving"].all() and "rest" not in moving.table([rollout])["all"]
    assert (moving.residuals([rollout]) ** 2).sum() < 1e-3
    late = dataclasses.replace(rollout, t=rollout.t + moving.step)
    assert (moving.residuals([late]) ** 2).sum() > 0.05  # one frame late


def test_the_turns_of_a_box_that_look_the_same_are_the_same(truth_domino):
    scene, poses, camera, assets = (truth_domino.load(name) for name in NEEDED)
    turns, rng = geom.box_turns(np.array(assets.items[0].collision[0].size)), np.random.default_rng(0)
    blocks = [a.id for a in assets.items if a.symmetry == "box" and a.role == "dynamic"]
    flipped = {i: geom.quat_mul(poses.quat[i], turns[rng.integers(len(turns), size=len(poses.t))]) for i in blocks}
    motion = Motion(scene, dataclasses.replace(poses, quat=poses.quat | flipped), camera, assets)
    assert blocks and motion.table([truth_domino.load("rollout")])["all"]["moving"] < 0.2


def test_a_ball_counts_by_its_centre(truth_slide_bounce):
    scene, poses, camera, assets = (truth_slide_bounce.load(name) for name in NEEDED)
    spun = geom.quat_mul(poses.quat["ball"], geom.rotvec_to_quat(np.outer(np.arange(len(poses.t)), [0.3, 0.2, 0.1])))
    motion = Motion(scene, dataclasses.replace(poses, quat=poses.quat | {"ball": spun}), camera, assets)
    assert next(b for b in motion.bodies if b.id == "ball").pixels.shape[1:] == (1, 2)
    assert motion.table([truth_slide_bounce.load("rollout")])["ball"]["moving"] < 0.2


def test_a_body_that_left_the_picture_has_to_be_outside_at_the_end(truth_domino):
    scene, poses, camera, assets = (truth_domino.load(name) for name in NEEDED)
    rollout, last = truth_domino.load("rollout"), list(scene.pos0)[-1]

    def corners(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        turned = np.einsum("nij,kj->nki", geom.quat_to_mat(quat), box_corners(assets.get(last), assets))
        return camera.project(turned + pos[:, None])[0][..., 0]  # px from the left border

    end = rollout.at(last, poses.t)
    camera.K[..., 0, 2] -= corners(*end)[-1].max() + 1  # now it comes to rest one pixel outside
    away = (corners(*end) < 0).all(1)
    poses.pos[last][away], poses.quat[last][away], poses.state[last][away] = np.nan, np.nan, OUT
    motion = Motion(scene, poses, camera, assets)
    assert next(b for b in motion.bodies if b.id == last).gone.any()

    def deepest(moved: float) -> float:
        other = dataclasses.replace(rollout, pos=rollout.pos | {last: rollout.pos[last] + [moved, 0, 0]})
        error = dict(zip([b.id for b in motion.bodies], motion.errors([other])))[last][0]
        return error[next(b for b in motion.bodies if b.id == last).gone].max()

    inside = corners(end[0] + [0.02, 0, 0], end[1])[-1].max() * WIDTH / camera.size[0]
    assert deepest(0) == 0 and abs(deepest(0.02) - inside) < 0.5
