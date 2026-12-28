"""The numbers of the dummy, against others of the same report that were measured on their own."""

import numpy as np
import pytest

from real2sim.riders import hybrid3 as h3
from real2sim.riders.numbers import Numbers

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


def test_the_head_swings_out_on_its_neck_as_measured():
    """Table 8 of the report: a fifth of critical damping, to every side. Here two joints in a row turn alike and the head sits still on them."""
    losses = [h3.losses(name) for name in ("neck", "head")]
    placed = h3.assemble({}, np.zeros(3))
    base = placed["chest"][1] + h3.JOINTS["neck"].in_parent
    for k, axis in enumerate("xyz"):
        stiff = [-(h3.JOINTS[n].torque(axis, 0.05) - h3.JOINTS[n].torque(axis, -0.05)) / 0.1 for n in ("neck", "head")]
        both, damped = (1 / sum(1 / x for x in its) for its in (stiff, [loss[axis] for loss in losses]))
        weight = 0.0
        for name in ("neck", "head"):
            r = placed[name][1] - base
            weight += h3.BODIES[name].inertia[k, k] + h3.BODIES[name].kg * (r @ r - r[k] ** 2)
        assert damped / (2 * np.sqrt(both * weight)) == pytest.approx(0.20, abs=0.01), axis


def test_the_ribs_pass_the_federal_test_of_the_chest():
    """49 CFR 572.34: a cylinder of 23.4 kg hits the chest at 6.71 m/s. The ribs give 63.5 to 72.6 mm under 5.16 to 5.9 kN and swallow 69 to 85 %
    of the energy. Behind them stands what of the trunk goes with the spine at once."""
    n = Numbers()
    step, jacket = 2e-6, 4e5
    for behind in (22.0, 32.0):
        x, v, most, peak, work = np.zeros(3), np.array([6.71, 0.0, 0.0]), 0.0, 0.0, [0.0, 0.0]
        for _ in range(40000):
            push = max(x[0] - x[1], 0.0) * jacket
            deep, rate = x[1] - x[2], v[1] - v[2]
            back = n.ribs_n_m * deep + n.ribs_loss * rate
            v = v + step * np.array([-push / 23.36, (push - back) / n.ribs_kg, back / behind])
            x = x + step * v
            work[int(rate <= 0)] += push * rate * step
            most, peak = max(most, deep), max(peak, push)
        assert 0.0635 <= most <= 0.0726 and 5160 <= peak <= 5900, behind
        assert 0.69 <= 1 + work[1] / work[0] <= 0.85, behind
