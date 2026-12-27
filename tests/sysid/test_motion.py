"""The measured motion and the errors of a rollout, against synthetic clips."""

from __future__ import annotations

import dataclasses

import numpy as np

from real2sim.contract import geom
from real2sim.sysid.motion import WIDTH, Motion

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
