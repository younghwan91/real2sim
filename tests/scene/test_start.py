"""The start of one body from its measured poses: on the table, in motion, or not to be had."""

from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Asset, Refused, Shape, geom, mesh
from real2sim.scene import start

UP, OVER = np.array([1.0, 0, 0, 0]), geom.rotvec_to_quat([np.pi / 2, 0, 0])  # as made, and laid on its side
BOX = [Shape("box", [0.02, 0.03, 0.08], rounding=0.002)]
TABLE = [Shape("box", [0.1, 0.1, 0.01]), *(Shape("box", [0.01, 0.01, 0.05], [x, 0, -0.03]) for x in (-0.04, 0.04))]
RESTING = {  # shapes, how they rest, height of the origin, z component of the shape's own z axis then
    "box standing": (BOX, UP, 0.04, 1),
    "box lying": (BOX, OVER, 0.015, 0),
    "ball": ([Shape("sphere", [0.02])], UP, 0.02, None),
    "can standing": ([Shape("cylinder", [0.02, 0.06])], UP, 0.03, 1),
    "can lying": ([Shape("cylinder", [0.02, 0.06])], OVER, 0.02, 0),
    "pill lying": ([Shape("capsule", [0.01, 0.05])], OVER, 0.01, 0),
    "pyramid": ([Shape("convex", mesh="pyramid.obj")], UP, 0.01, 1),
    "table": (TABLE, UP, 0.055, 1),
}


def asset(shapes: list[Shape]) -> Asset:
    return Asset("thing", "dynamic", shapes, "", 1e-5, [1e-4] * 3)


@pytest.fixture
def meshes(tmp_path: Path) -> Path:
    corners = [[x, y, -0.01] for x in (-0.02, 0.02) for y in (-0.02, 0.02)] + [[0, 0, 0.03]]
    mesh.write_obj(tmp_path / "pyramid.obj", mesh.hull(np.array(corners)))
    return tmp_path


def rows(t: np.ndarray, pos: np.ndarray, turn: np.ndarray, sigma: float = 0.0) -> tuple:
    """Poses measured at `t`, off by `sigma` in millimetres and tenths of a degree."""
    noise = np.random.default_rng(0).normal(0, max(sigma, 1e-6) * 1e-3, (2, len(t), 3))
    quat = geom.rotvec_to_quat(turn + noise[1] * np.radians(100))
    precision = 1 / (max(sigma, 0.01) * np.array([1e-3] * 3 + [np.radians(0.1)] * 3)) ** 2
    return t, pos + noise[0], quat, np.tile(np.diag(precision), (len(t), 1, 1))


@pytest.mark.parametrize("name", RESTING)
def test_every_shape_rests_on_the_table(name: str, meshes: Path) -> None:
    """Measured 2 mm too high or too low and 2 degrees askew, with some yaw."""
    shapes, rest, height, upright = RESTING[name]
    for yaw, away, askew in ((0.3, 0.002, [0.02, 0.028, 0]), (2.0, -0.002, [-0.03, 0.01, 0])):
        quat = geom.quat_mul(geom.rotvec_to_quat([0, 0, yaw]), rest)
        measured = np.array([0.1, 0.2, height + away]), geom.quat_mul(geom.rotvec_to_quat(askew), quat)
        pos, found = start.on_table(asset(shapes), meshes, *measured, np.eye(6) * 1e8)
        assert pos == pytest.approx([0.1, 0.2, height], abs=5e-5)
        if upright is not None:
            assert abs(geom.quat_to_mat(found)[2, 2]) == pytest.approx(upright, abs=1e-6)
            assert np.degrees(geom.quat_angle(found, measured[1])) <= np.degrees(np.linalg.norm(askew)) + 0.01


def test_what_does_not_lie_on_the_table_stays_where_it_is(meshes: Path) -> None:
    precise = np.eye(6) * 1e8
    assert start.on_table(asset(BOX), meshes, np.array([0, 0, 0.06]), UP, precise) is None  # 2 cm above it
    leaning = geom.rotvec_to_quat([0, 0.35, 0])
    assert start.on_table(asset(BOX), meshes, np.array([0, 0, 0.041]), leaning, precise) is None
    unsure = np.diag([1e8, 1e8, 1e4, 1e8, 1e8, 1e8])  # the height is known to 10 mm: 20 mm may well be nothing
    assert start.on_table(asset(BOX), meshes, np.array([0, 0, 0.06]), UP, unsure) is not None


@pytest.mark.parametrize("spin", [[1.0, 2.0, -3.0], [4.0, 31.0, 0.0]], ids=["slow", "more than a round in all"])
def test_a_body_in_flight_keeps_its_velocity(spin: list[float]) -> None:
    t, speed, spin = np.arange(12) / 30, np.array([0.5, -0.2, 1.0]), np.array(spin)
    flight = np.array([0, 0, 0.3]) + speed * t[:, None] + 0.5 * np.array([0, 0, -geom.GRAVITY]) * t[:, None] ** 2
    turn = geom.quat_to_rotvec(geom.rotvec_to_quat(spin * t[:, None]))
    for sigma, limit in ((0.0, 0.01), (0.3, 0.06)):
        found = start.state(asset(BOX), 0.0, *rows(t, flight, turn, sigma))
        assert found.info is None
        assert found.pos == pytest.approx([0, 0, 0.3], abs=1e-3)
        assert np.linalg.norm(found.linvel - speed) < limit
        assert np.linalg.norm(found.angvel - spin) < 5 * limit + 0.02 * np.linalg.norm(spin)


def test_a_body_that_starts_later_stands_still_until_then() -> None:
    """Only the poses before it moves count."""
    t = np.arange(30) / 30
    pos = np.zeros((30, 3)) + np.where(t > 0.5, t - 0.5, 0)[:, None] * [0.3, 0, 0]
    found = start.state(asset(BOX), 0.0, *rows(t, pos, np.zeros((30, 3)), 0.3))
    assert found.info is not None and 10 <= found.frames <= 18 and not found.linvel.any()
    assert np.abs(found.pos).max() < 0.4e-3


@pytest.mark.parametrize(
    "code, first, count", [("not_seen_at_start", 0.6, 9), ("moves_before_seen", 0.2, 9), ("too_few_frames", 0.0, 3)]
)
def test_no_guess(code: str, first: float, count: int) -> None:
    t = first + np.arange(count) / 30
    with pytest.raises(Refused, match=code):
        start.state(asset(BOX), 0.0, *rows(t, t[:, None] * [1.0, 0, 0], np.zeros((count, 3))))
