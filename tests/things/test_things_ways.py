"""Free ways, and when a thing is taken to lie on the table: what formulas say."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from real2sim.contract import Camera, geom
from real2sim.things.follow import Follower, Track, lying
from real2sim.things.kinds import Body
from real2sim.things.ways import Family, Way

UPRIGHT, T = np.array([1.0, 0, 0, 0]), np.arange(12) / 30


def _box(scale: float = 1.0) -> Follower:
    """A box of 6 cm, and a camera that looks at the table from 1 m away; both so many times larger."""
    looks = geom.look_at(np.array([0, 0, 0.6]) * scale, np.array([0, 0.8, 0]) * scale)
    eye = Camera((640, 360), np.array([[800.0, 0, 320], [0, 800, 180], [0, 0, 1]]), looks, T)
    body = Body("box", np.array([0.06, 0.04, 0.03]) * scale, 0.001 * scale)
    return Follower(SimpleNamespace(camera=eye), "box", body, None)


BOX = _box()


def _track(way: Way, info: float = 1e8) -> Track:
    pos, quat = way.at(T)
    return Track(np.arange(len(T)), T, pos, quat, np.tile(info * np.eye(6), (len(T), 1, 1)))


def test_what_slides_comes_to_rest_and_turns_no_longer():
    way = Way("slides", 0.0, np.zeros(3), UPRIGHT, np.array([1.0, 0, 0]), np.array([0, 0, 2.0]), slows=2.5)
    pos, quat = way.at(np.array([0.2, 0.4, 5.0]))
    assert pos[:, 0] == pytest.approx([0.2 - 0.05, 0.2, 0.2])  # v t - a t^2 / 2, at most v^2 / 2 a
    assert geom.quat_to_rotvec(quat)[:, 2] == pytest.approx([0.3, 0.4, 0.4])
    assert way.speed(np.array([0.2, 5.0]))[:, 0] == pytest.approx([0.5, 0])


def test_what_flies_falls_and_keeps_its_spin():
    way = Way("flies", 0.1, np.array([0, 0, 1.0]), UPRIGHT, np.array([0.5, 0, 1.0]), np.array([3.0, 0, 0]))
    pos, quat = way.at(np.array([0.3]))
    assert pos[0] == pytest.approx([0.1, 0, 1.0 + 0.2 - geom.GRAVITY * 0.02])
    assert geom.quat_to_rotvec(quat)[0] == pytest.approx([0.6, 0, 0])
    assert way.speed(np.array([0.3]))[0] == pytest.approx([0.5, 0, 1.0 - geom.GRAVITY * 0.2, 3.0, 0, 0])


@pytest.mark.parametrize(("kind", "spin", "slows"), [("slides", [0, 0, 1.5], 2.0), ("flies", [2.0, -1.0, 0.5], 0.0)])
def test_a_way_is_found_through_its_poses(kind, spin, slows):
    vel = np.array([0.6, -0.2, 0.4 * (kind == "flies")])
    true = Way(kind, 0.0, np.array([0.1, 0.5, 0.2]), UPRIGHT, vel, np.array(spin), slows)
    track = _track(true)
    ways = Family.of(kind, track.at(0), track, radius=1.0)
    found = ways.way(ways.through(track))
    assert found.vel == pytest.approx(true.vel, abs=2e-3) and found.spin == pytest.approx(true.spin, abs=0.02)
    assert found.slows == pytest.approx(slows, abs=0.02)


def test_a_ball_rolls_as_fast_as_it_goes():
    track = _track(Way("rolls", 0.0, np.array([0, 0, 0.02]), UPRIGHT, np.array([0.5, 0, 0]), np.zeros(3), 0.2))
    ways = Family.of("rolls", track.at(0), track, radius=0.02)
    assert ways.way(ways.through(track)).spin == pytest.approx([0, 25.0, 0], abs=0.1)


def _slid(high: np.ndarray, quat: np.ndarray = UPRIGHT) -> Track:
    pos = np.stack([0.5 * T, np.full(len(T), 0.8), BOX.body.size[2] / 2 + high], 1)
    return Track(np.arange(len(T)), T, pos, np.tile(quat, (len(T), 1)), np.tile(np.eye(6) / 0.001**2, (len(T), 1, 1)))


def test_only_what_stays_on_a_side_lies_on_the_table():
    everywhere = set(range(len(T)))
    assert lying(BOX, _slid(np.zeros(len(T)))) == everywhere
    assert lying(BOX, _slid(np.full(len(T), 0.002))) == everywhere, "the camera may be a little wrong"
    assert not lying(BOX, _slid(np.full(len(T), 0.02)))
    since = T % 0.12  # s, since it touched the table last
    assert not lying(BOX, _slid(geom.GRAVITY / 2 * since * (0.12 - since))), "it hops, by 18 mm"
    leans = geom.rotvec_to_quat(np.radians([30.0, 0, 0]))
    low = _slid(np.zeros(len(T)), leans)
    lowered = dataclasses.replace(low, pos=low.pos - [0, 0, BOX.lowest(low.at(0))])
    assert not lying(BOX, lowered), "it stands on an edge"


@pytest.mark.parametrize("scale", [0.2, 5.0])
def test_a_larger_world_that_looks_the_same_is_taken_the_same(scale):
    """As far above the table in the picture, five times as far in metres: its size is as little known as the camera."""
    larger = lambda track: dataclasses.replace(track, pos=track.pos * scale, info=track.info / scale**2)
    assert lying(_box(scale), larger(_slid(np.full(len(T), 0.008)))) == set(range(len(T)))
    assert not lying(_box(scale), larger(_slid(np.full(len(T), 0.02))))
