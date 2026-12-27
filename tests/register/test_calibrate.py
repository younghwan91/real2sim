from dataclasses import replace

import drawn
import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.register import calibrate, disc, modules
from real2sim.register.fit import Picture, moved

PRIOR = calibrate.Prior(
    drawn.SIZE, 0.04 * drawn.SIZE, radius=0.0014, radius_sigma=0.0006, lean=np.radians(0.5), lid=calibrate.FOLLOWS
)


def solved(lean_deg: float):
    """The truth, and the fits by the blocks alone and with the outline of a lid that leans to the side."""
    true = drawn.state(disc.Disc(0.085, 0.50, 0.055, 0.035, 0.055, 0.0, np.radians(lean_deg)))
    picture = Picture(drawn.photo(true), true.size, blur=0.7)
    start = replace(
        true, camera=true.camera + [0.01, -1, 1, 0.002, 0.002, 0.005], place=true.place + [5e-4, -1e-3, 0.02, 0, 0]
    )
    start.disc = np.r_[true.disc[:5] + [1e-3, -1e-3, 5e-4, -5e-4, 0], 0, 0]
    alone = calibrate.fit(start, [picture], PRIOR)
    return true, alone, calibrate.fit(alone.state, [picture], replace(PRIOR, lid=1.0), reach=(2.5, 1.5))


@pytest.fixture(scope="module")
def level():
    return solved(0.0)


@pytest.fixture(scope="module")
def leaning():
    return solved(2.0)


def test_camera_and_places_come_back_within_their_sigmas(level):
    true, *fits = level
    for found in fits:
        off, sigma = found.state.camera - true.camera, found.sigma()
        assert np.abs(off / sigma[found.layout.camera]).max() < 2
        between = (found.state.place - true.place)[:, :3]
        between -= between.mean(0)
        assert np.abs(between[:, :2]).max() < 5e-4 and np.abs(np.degrees(between[:, 2])).max() < 0.5


def test_a_level_lid_helps_the_camera(level):
    _, alone, helped = level
    used, note = modules._asked(alone, helped)
    assert used is helped and note["used"]
    assert (helped.sigma()[[0, 3, 5]] < 0.9 * alone.sigma()[[0, 3, 5]]).all()


def test_a_leaning_lid_does_not_become_a_roll_of_the_camera(leaning):
    true, alone, helped = leaning
    assert abs(np.degrees(helped.state.camera[4] - true.camera[4])) > 0.7  # what it would do
    used, note = modules._asked(alone, helped)
    assert used is alone and not note["used"]
    assert note["camera_with"] != note["camera_without"]
    assert abs(used.state.camera[4] - true.camera[4]) < 2 * used.sigma()[4]


def test_a_box_that_lies_beside_its_picture_is_named(level):
    true, *_ = level
    picture, camera = Picture(drawn.photo(true), true.size, blur=0.7), true.view()
    poses = modules._empty(np.arange(2), np.arange(2) / 30, ["a", "b"])
    boxes = {"a": 0, "b": 2}

    class Assets:  # only what `solid_of` reads
        meshes = None

        @staticmethod
        def get(name):
            from real2sim.contract import Asset, Shape

            return Asset(
                name, "dynamic", [Shape("box", drawn.SIZE.tolist(), rounding=drawn.RADIUS)], "", 0.0, [0.0] * 3
            )

    for name, b in boxes.items():
        modules._write(poses, name, (0, 2), *true.standing(b), np.eye(6))
    assert modules._beside(picture, camera, Assets, poses, list(boxes), 0) == {}
    poses.pos["b"][:] += [6e-4, 0, 0]  # 1.3 px
    assert list(modules._beside(picture, camera, Assets, poses, list(boxes), 0)) == ["b"]


@pytest.mark.parametrize("tilt, corners", [(0.0, 4), (20.0, 2)])
def test_touch_and_how_it_changes(tilt, corners):
    size, radius = drawn.SIZE, 0.001
    quat = geom.quat_mul(geom.rotvec_to_quat([0, 0, 0.7]), geom.rotvec_to_quat([0, np.radians(90 + tilt), 0]))
    pos = np.array([0.1, 0.4, 0.02])
    height, by_pose, by_size, by_radius = calibrate.touch(size, radius, pos, quat)
    assert len(height) == corners

    def numeric(change):
        return (calibrate.touch(*change(1e-7))[0] - calibrate.touch(*change(-1e-7))[0]) / 2e-7

    for k, unit in enumerate(np.eye(6)):
        np.testing.assert_allclose(
            numeric(lambda h, u=unit: (size, radius, *moved(pos, quat, h * u))), by_pose[:, k], atol=1e-5
        )
    for k, unit in enumerate(np.eye(3)):
        np.testing.assert_allclose(
            numeric(lambda h, u=unit: (size + h * u, radius, pos, quat)), by_size[:, k], atol=1e-5
        )
    np.testing.assert_allclose(numeric(lambda h: (size, radius + h, pos, quat)), by_radius, atol=1e-5)


def test_the_lean_of_a_standing_box_is_kept_apart():
    """Whoever puts the box straight must neither turn nor move it: its place and yaw know nothing of its lean."""
    A = np.random.default_rng(0).normal(size=(12, 6))
    info = A.T @ A
    apart = modules._on_its_foot(info)
    place, lean = [0, 1, 5], [3, 4]
    assert not apart[np.ix_(place, lean)].any()
    at_height = np.linalg.inv(info[np.ix_([0, 1, 5, 3, 4], [0, 1, 5, 3, 4])])
    np.testing.assert_allclose(np.linalg.inv(apart[np.ix_(place, place)]), at_height[:3, :3])
