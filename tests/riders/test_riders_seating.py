"""Two dummies on their seats, against distances that the laboratory measured before the test."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.riders import hybrid3 as h3
from real2sim.riders import model, seating

HOLD = (np.array([-1.56, 0.16, 0.95]), np.array([-1.56, 0.47, 0.95]))


def seated(hands=HOLD):
    return seating.posture(
        seating.Seated((-1.93, 0.33, 0.53), 24.0, -12.3, -4.0, 20.1, 48.5, 0.320, 0.320, 30.0, hands)
    )


def joint(at, name):
    j = h3.JOINTS[name]
    R, p = at[j.parent]
    return p + R @ j.in_parent


def test_the_knee_is_above_the_hip_and_the_foot_below_and_ahead():
    """Report 5677, data sheet 5: from hip to knee 20 degrees up, the shin 48.5 degrees below level."""
    at = seated()
    for side in "rl":
        hip, knee, ankle = (joint(at, f"{n}_{side}") for n in ("hip", "knee", "ankle"))
        assert np.degrees(np.arctan2(*(knee - hip)[[2, 0]])) == pytest.approx(20.1, abs=0.5)
        assert np.degrees(np.arctan2(*(knee - ankle)[[2, 0]])) == pytest.approx(180 - 48.5, abs=1.0)
        assert abs(knee[1] - 0.33) == pytest.approx(0.320 / 2 - 0.069, abs=0.005)


def test_a_joint_stays_together():
    at = seated()
    for name, j in h3.JOINTS.items():
        R, p = at[j.child]
        assert p + R @ j.in_child == pytest.approx(joint(at, name), abs=1e-9)


def test_the_hands_hold_the_rim():
    at = seated()
    for side, hold in zip("rl", HOLD):
        R, p = at[f"hand_{side}"]
        assert np.linalg.norm(p + R @ seating.GRIP - hold) < 0.002
        assert (R @ [1, 0, 0])[1] * (1 if side == "r" else -1) > 0.7  # the palms face each other


def test_no_joint_is_bent_beyond_its_stop():
    for at in (seated(), seated(None)):
        for name, j in h3.JOINTS.items():
            if name[:-2] in ("knee", "elbow"):
                turn = at[j.parent][0].T @ at[j.child][0]
                bent = np.arctan2(turn[0, 2], turn[2, 2])
                assert abs(j.torque("y", bent)) < 5, name


def test_the_hands_lie_on_the_thighs_when_there_is_nothing_to_hold():
    at = seated(None)
    for side in "rl":
        R, p = at[f"thigh_{side}"]
        own = R.T @ (at[f"hand_{side}"][1] - p)
        assert -0.17 < own[2] < 0.2 and np.hypot(*own[:2]) < 0.16


def test_hands_that_hold_nothing_lie_beside_the_thighs_and_not_in_them():
    """With contact between them, what lies inside at the start would be caught there."""
    at = seating.posture(seating.Seated((-1.954, -0.33, 0.546), 20.7, -8.3, -4.0, 21.0, 50.4, 0.274, 0.217, 30.0, None))
    body = model.body_solid(at)
    for name in ("hand_r", "hand_l", "forearm_r", "forearm_l"):
        x, _ = model.surface_of(name, 22.0)
        R, p = at[name]
        deep = body(x @ R.T + p)
        assert 0.002 < deep.min() < 0.03, name  # clear of it, and close to it


def test_an_elbow_is_as_far_out_as_the_door_lets_it():
    """The left arm of who sits on the left is the one beside the door. The other one, and the hands, do not care."""
    asked = seating.Seated((-1.93, 0.33, 0.53), 24.0, -12.3, -4.0, 20.1, 48.5, 0.320, 0.320, 30.0, HOLD)
    free, held = seating.posture(asked), seating.posture(replace(asked, room=0.62))
    outer = lambda at: joint(at, "elbow_l")[1]
    assert outer(free) > 0.62 - seating.ELBOW and 0.55 - seating.ELBOW < outer(held) <= 0.62 - seating.ELBOW
    assert joint(held, "elbow_r") == pytest.approx(joint(free, "elbow_r")) and held["hand_l"][1] == pytest.approx(
        free["hand_l"][1]
    )
