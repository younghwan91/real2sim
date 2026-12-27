"""The driver turns about an upright axis: the axis from its start poses, the angle from the pictures."""

from dataclasses import dataclass, replace

import cv2
import numpy as np
import pytest

from real2sim.contract import Poses, geom
from real2sim.register.fit import solid_of
from real2sim.track.driver import _pose, axis, turned
from real2sim.track.series import Crew, Scene


@dataclass
class Film:
    """What `turned` asks of a clip."""

    t: np.ndarray
    size: tuple[int, int]

    def __len__(self) -> int:
        return len(self.t)


def test_axis_of_a_turning_body():
    t, centre, arm = np.arange(9) / 30, np.array([0.2, 0.5]), np.array([-0.1, 0.02, 0.04])
    angle = 0.7 - 0.4 * t
    quat = geom.rotvec_to_quat(angle[:, None] * np.array([0, 0, 1.0]))
    pos = geom.quat_to_mat(quat) @ arm + np.r_[centre, 0]
    pos[4], quat[4] = np.nan, np.nan
    info, state = np.zeros((9, 6, 6)), np.where(np.arange(9) == 4, 3, 0)
    found = axis(Poses(np.arange(9), t, {"d": pos}, {"d": quat}, {"d": info}, {"d": state}, metric=True), "d")
    np.testing.assert_allclose(found[0], [*centre, 0], atol=1e-9)
    np.testing.assert_allclose(found[1], arm, atol=1e-9)
    np.testing.assert_allclose(np.delete(found[2] - angle, 4), 0, atol=1e-9)


@pytest.mark.parametrize("quat", [[1.0, 0, 0, 0], [0.9, 0.1, 0.2, 0.3]])
def test_no_axis_when_it_stands_still_or_tilts(quat):
    quat = np.tile(np.array(quat) / np.linalg.norm(quat), (5, 1))
    start = Poses(np.arange(5), np.arange(5) / 30, {"d": np.zeros((5, 3))}, {"d": quat}, {"d": np.zeros((5, 6, 6))},
                  {"d": np.zeros(5, int)}, metric=True)  # fmt: skip
    assert axis(start, "d") is None


def test_the_angle_is_measured_and_a_late_driver_shows(truth_domino):
    camera, assets, poses, masks = (truth_domino.load(k) for k in ("camera", "assets", "poses", "masks"))
    (stick,), K = masks.ids("driver"), camera.K.copy()
    K[:2] *= 3  # the stick is only two pixels wide in the small picture
    camera = replace(camera, K=K, size=tuple(3 * n for n in camera.size))
    count, solid = 12, solid_of(assets, stick)
    centre, arm, angle = axis(poses, stick)
    t, begin = np.arange(count) / 30, angle[0]
    true = begin - 0.4 * t + np.where(np.arange(count) > 8, 0.02, 0.0)  # pushed ahead by 1.1 degrees in the last frames
    frames = np.full((count, *camera.size[::-1], 3), 90, np.uint8)
    pos, quat = (np.stack(x) for x in zip(*(_pose(centre, arm, a) for a in true)))
    for frame, p, q in zip(frames, pos, quat):
        pixel = camera.project(solid.corners @ geom.quat_to_mat(q).T + p)[0]
        hull = cv2.convexHull(((pixel - 0.5) * 16).round().astype(np.int32))
        cv2.fillConvexPoly(frame, hull, (210, 180, 130), cv2.LINE_AA, 4)
    known, info = np.arange(count) < 9, np.zeros((count, 6, 6))
    start = Poses(np.arange(count), t, {stick: np.where(known[:, None], pos, np.nan)}, {stick: np.where(known[:, None], quat, np.nan)},
                  {stick: info}, {stick: np.where(known, 0, 3)}, metric=True)  # fmt: skip
    nothing = Poses(np.arange(count), t, {}, {}, {}, {}, metric=True)
    crew = Crew(Scene(frames, None, (0, 0), camera, {}, 1 / 30, whole=frames), 1)
    done = turned(crew, Film(t, camera.size), assets, start, stick, nothing, (0, 8), 0.0)
    assert (done.state == 0).all()
    np.testing.assert_allclose(np.degrees(done.angle - true), 0, atol=0.2)
    np.testing.assert_allclose(done.constant, [begin, -0.4], atol=0.01)
    assert np.degrees(np.median(done.late(t)[9:])) == pytest.approx(1.15, abs=0.2)
