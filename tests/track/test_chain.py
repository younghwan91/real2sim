"""What the neighbours say about a frame, on motions whose truth is known."""

import numpy as np

from real2sim.contract import geom
from real2sim.track.chain import Belief, Motion, expect

DT = 1 / 30


def _tipping(count: int = 12, blow: int | None = None) -> list[tuple[np.ndarray, np.ndarray, Motion]]:
    """A body that turns faster and faster about an axis through the origin; at `blow` it stops dead."""
    out = []
    for f in range(count):
        until = f if blow is None else min(f, blow)
        angle, rate = (1.0 + 0.3 * until) * until * DT, 0.0 if blow is not None and f > blow else 1.0 + 0.6 * f
        quat = geom.rotvec_to_quat(np.array([0, angle, 0]))
        arm = geom.quat_to_mat(quat) @ [0, 0, 0.04]
        spin = np.array([0, rate, 0])
        out.append((arm, quat, Motion(np.cross(spin, arm), np.zeros(3), spin, np.zeros(3))))
    return out


def _seen(truth, sigma=(1e-4, 2e-3), wrong=()) -> dict[int, Belief]:
    info = np.diag(1 / np.repeat([*sigma, 0.02, 0.5], 3) ** 2)
    seen = {f: Belief((p, q), m, info) for f, (p, q, m) in enumerate(truth)}
    for f in wrong:
        quat = geom.quat_mul(geom.rotvec_to_quat(np.array([0, 0, 0.5])), seen[f].pose[1])
        seen[f] = Belief((seen[f].pose[0] + [0, 0.03, 0], quat), seen[f].motion, info)
    return seen


def _off(belief: Belief, true) -> tuple[float, float]:
    return 1e3 * np.linalg.norm(belief.pose[0] - true[0]), np.degrees(geom.quat_angle(belief.pose[1], true[1]))


def test_smooth_motion_is_expected_closely():
    truth = _tipping()
    belief = expect(_seen(truth), 6, DT)
    mm, deg = _off(belief, truth[6])
    assert mm < 0.3 and deg < 0.5
    np.testing.assert_allclose(belief.motion.spin, truth[6][2].spin, atol=0.4)


def test_a_misread_neighbour_does_not_bend_the_chain():
    truth = _tipping()
    mm, deg = _off(expect(_seen(truth, wrong=(5,)), 6, DT), truth[6])
    assert mm < 1.0 and deg < 1.0


def test_the_frame_itself_is_not_asked():
    truth = _tipping()
    a, b = (expect(_seen(truth, wrong=wrong), 6, DT) for wrong in ((), (6,)))
    np.testing.assert_allclose(a.pose[0], b.pose[0])


def test_after_the_last_frame_much_is_possible():
    truth = _tipping()
    seen = {f: one for f, one in _seen(truth).items() if f < 6}
    ahead = expect(seen, 6, DT)
    sigma = np.degrees(np.sqrt(np.linalg.inv(ahead.info)[4, 4]))
    assert 1 < sigma < 10 and _off(ahead, truth[6])[1] < 2 * sigma
    between = np.degrees(np.sqrt(np.linalg.inv(expect(_seen(truth), 6, DT).info)[4, 4]))
    assert between < 0.5 * sigma


def test_a_blow_makes_the_belief_wide():
    truth = _tipping(blow=6)
    belief = expect(_seen(truth), 6, DT)
    sigma = np.sqrt(np.linalg.inv(belief.info)[4, 4])
    assert geom.quat_angle(belief.pose[1], truth[6][1]) < 3 * sigma


def test_nothing_near_says_nothing():
    assert expect(_seen(_tipping(3)), 40, DT) is None


def test_what_falls_is_expected_further_down():
    """Three frames of a ball in the air say where the fourth has it, and three before a gap what lies in it."""
    fall = lambda t: (np.array([0.4 * t, 0, 1.0 - geom.GRAVITY * t**2 / 2]), np.array([1.0, 0, 0, 0]))
    truth = [(*fall(f * DT), Motion()) for f in range(8)]
    blind = {
        f: Belief(one.pose, one.motion, np.diag(np.r_[np.diag(one.info)[:6], np.zeros(6)]))
        for f, one in _seen(truth).items()
    }
    for known, f in (((0, 1, 2), 3), ((0, 1, 2, 5, 6, 7), 3)):
        some = {k: blind[k] for k in known}
        with_it, without = (_off(expect(some, f, DT, falling), truth[f])[0] for falling in (range(8), ()))
        assert with_it < 1.0 and without > 2 * with_it
