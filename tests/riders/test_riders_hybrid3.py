"""The numbers of the dummy, against others of the same report that were measured on their own."""

import numpy as np
import pytest

from real2sim.riders import hybrid3 as h3

INCH = 0.0254


@pytest.fixture(scope="module")
def standing():
    return h3.assemble({}, np.zeros(3))


def at(standing, body, *place):
    turn, middle = standing[body]
    return middle + turn @ np.array(place)


def test_it_weighs_what_its_parts_weigh():
    assert sum(b.kg for b in h3.BODIES.values()) == pytest.approx(75.9, abs=0.1)
    assert all(b.kg == pytest.approx(h3.BODIES[n[:-1] + "l"].kg) for n, b in h3.BODIES.items() if n.endswith("_r"))


def test_a_joint_holds_two_bodies_at_one_place(standing):
    for joint in h3.JOINTS.values():
        assert at(standing, joint.child, *joint.in_child) == pytest.approx(at(standing, joint.parent, *joint.in_parent))


def test_it_is_as_tall_as_the_report_says(standing):
    """Table 1: sitting height 34.8 in with the hip 3.4 in above the seat, shoulder 20.2 in, knee 19.4 in above the sole."""
    hip = at(standing, "pelvis", *h3.JOINTS["hip_r"].in_parent)[2]
    top = at(standing, "head", 0, 0, h3.BODIES["head"].half[2])[2]
    assert top - hip == pytest.approx((34.8 - 3.4) * INCH, abs=0.01)
    shoulder = at(standing, "chest", *h3.JOINTS["shoulder_r"].in_parent)[2]
    assert shoulder - hip == pytest.approx((20.2 - 3.4) * INCH, abs=0.02)
    knee, ankle = (
        at(standing, "shin_r", *h3.JOINTS["knee_r"].in_child),
        at(standing, "shin_r", *h3.JOINTS["ankle_r"].in_parent),
    )
    assert knee[2] - ankle[2] == pytest.approx((19.4 - 3.0) * INCH, abs=0.01)


def test_left_is_the_mirror_of_right(standing):
    for name in h3.BODIES:
        if name.endswith("_r"):
            right, left = standing[name][1], standing[name[:-1] + "l"][1]
            assert left == pytest.approx(right * [1, -1, 1], abs=1e-3)
            assert right[1] < 0  # +y is the dummy's left


def test_inertia_is_that_of_a_solid_thing():
    for name, body in h3.BODIES.items():
        main = np.linalg.eigvalsh(body.inertia)
        assert main[0] > 0 and main[0] + main[1] > main[2] * 0.95, name
        assert np.allclose(body.inertia, body.inertia.T)


def test_the_long_way_of_the_pelvis_runs_from_its_back_down_to_the_thighs():
    """Tables 25 and 33 of the report name different axes; only one of them is possible."""
    inertia = h3.BODIES["pelvis"].inertia
    along, across = np.array([0.8, 0, -0.6]), np.array([0.6, 0, 0.8])
    assert along @ inertia @ along < across @ inertia @ across


def test_joints_resist_as_they_were_measured():
    """At 50 degrees the neck 3500 in lb forwards and 1500 backwards, the lower back 23000. A knee is free up to its stop."""
    in_lb = 0.112985
    neck, back, knee = h3.JOINTS["neck"], h3.JOINTS["lower_back"], h3.JOINTS["knee_r"]
    assert neck.torque("y", np.radians(50)) == pytest.approx(-3500 * in_lb, rel=0.01)
    assert neck.torque("y", np.radians(-50)) == pytest.approx(1500 * in_lb, rel=0.01)
    assert back.torque("y", np.radians(50)) == pytest.approx(-23000 * in_lb, rel=0.01)
    assert knee.torque("y", np.radians(55)) == 0
    assert knee.torque("y", np.radians(55 + 48.9 + 25.5)) == pytest.approx(-2.32 * 25.5**2 * in_lb, rel=0.01)


def test_a_joint_holds_its_limb_stretched_out_and_no_more():
    """FMVSS 208 sets the limbs so: 1 g, level, just held."""
    arm = [h3.BODIES[n] for n in ("arm_r", "forearm_r", "hand_r")]
    assert h3.JOINTS["shoulder_r"].rub == pytest.approx(11, abs=1.5)
    assert h3.JOINTS["shoulder_r"].rub < sum(b.kg for b in arm) * 9.81 * 0.6
    assert h3.JOINTS["neck"].rub == 0
