"""Where the comparison of video and simulation begins, when things move from the first frame on or come in later."""

import dataclasses

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.sysid.motion import Motion

BEGIN = 3  # frame


@pytest.fixture
def late(truth_slide_bounce):
    """The slide and the bounce with a simulation that begins in frame 3, from the true state there."""
    scene, poses, camera, assets, rollout = (
        truth_slide_bounce.load(n) for n in ("scene", "poses", "camera", "assets", "rollout")
    )
    t0, h = float(poses.t[BEGIN]), 1e-3
    state = {i: (rollout.at(i, t0), rollout.at(i, np.array([t0 - h, t0 + h]))) for i in scene.pos0}
    turned = lambda quat: geom.quat_to_rotvec(geom.quat_mul(quat[1], geom.quat_conj(quat[0])))
    begun = dataclasses.replace(
        scene,
        t0=t0,
        duration=scene.duration - t0,
        pos0={i: now[0] for i, (now, _) in state.items()},
        quat0={i: now[1] for i, (now, _) in state.items()},
        linvel0={i: (pos[1] - pos[0]) / (2 * h) for i, (_, (pos, _)) in state.items()},
        angvel0={i: turned(quat) / (2 * h) for i, (_, (_, quat)) in state.items()},
    )
    return begun, poses, camera, assets, rollout


def test_frames_before_the_simulation_begins_do_not_count(late):
    """A hand may still hold things then, or they are not in the picture yet."""
    scene, poses, camera, assets, rollout = late
    loss = lambda poses: float((Motion(scene, poses, camera, assets).residuals([rollout]) ** 2).sum())
    assert Motion(scene, poses, camera, assets).frames[0] == BEGIN and loss(poses) < 0.05
    held = dataclasses.replace(poses, pos={i: x + 0.05 * (poses.frames < BEGIN)[:, None] for i, x in poses.pos.items()})
    assert loss(held) == pytest.approx(loss(poses))


def test_what_sets_out_with_a_speed_never_stood_anywhere(late):
    """The ball bounces, and passes the place where it was first seen a second time."""
    motion = Motion(*late[:4])
    assert motion.lead is None and not motion.places
