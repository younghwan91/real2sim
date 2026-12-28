"""From the nodes of a run back to what one sees."""

import numpy as np
import pytest

from real2sim.contract import Impact, Quantity, geom
from real2sim.contract.crash import Obstacle
from real2sim.riders import outcome
from real2sim.riders.hybrid3 import turn

BODY = np.array([[-0.3, 0, -0.5], [0.3, 0, -0.5]])  # its axis, below the sheet


def _band(height: float, wide: float = 0.047, rows: int = 60) -> np.ndarray:
    """A belt along x, `height` above the plane z = 0."""
    x = np.linspace(-0.3, 0.3, rows)
    y = np.linspace(-wide / 2, wide / 2, 5)
    return np.stack([np.repeat(x, 5), np.tile(y, rows), np.full(5 * rows, height)], 1)


def _frame(R: np.ndarray, p: list[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _sheet() -> np.ndarray:
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(-0.2, 0.2, 81), indexing="ij")
    return np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)


def test_a_body_is_found_from_its_three_nodes():
    R, p = turn("z", 0.4) @ turn("y", -0.7), np.array([1.0, 2.0, 3.0])
    x = np.stack([p, p + 0.05 * R[:, 0], p + 0.05 * R[:, 1]])
    [(Q, q)] = outcome.bodies(x, {"head": np.array([1, 2, 3])}).values()
    assert np.allclose(Q, R) and np.allclose(q, p)


def test_a_shirt_lies_under_the_belt_that_presses_on_it_and_is_left_alone_farther_away():
    sheet = _sheet()
    pressed = outcome.tucked(sheet, _band(-0.03), BODY)
    under = np.abs(sheet[:, 1]) < 0.0235
    assert (pressed[under, 2] <= -0.03).all() and (pressed[under, 2] > -0.036).all()
    away = np.abs(sheet[:, 1]) > 0.12
    assert np.array_equal(pressed[away], sheet[away])
    assert np.abs(np.diff(pressed[:, 2].reshape(81, 81), axis=1)).max() < 0.0065  # a slope, not a step


def test_a_belt_in_the_air_leaves_the_shirt_alone():
    sheet = _sheet()
    assert np.array_equal(outcome.tucked(sheet, _band(0.02), BODY), sheet)


def test_a_belt_in_a_corner_leaves_what_rises_beside_it_alone():
    """The lap belt lies where the belly meets the thighs: they rise beside it, and it has not sunk in."""
    sheet = _sheet()
    sheet[:, 2] = np.maximum(np.abs(sheet[:, 1]) - 0.03, 0) * 1.2
    assert np.array_equal(outcome.tucked(sheet, _band(0.004), BODY), sheet)


def test_it_does_not_matter_which_side_of_the_belt_is_its_front():
    sheet, belt = _sheet(), _band(-0.02)
    other = belt.reshape(-1, 5, 3)[:, ::-1].reshape(-1, 3)
    assert np.allclose(outcome.tucked(sheet, belt, BODY)[:, 2], outcome.tucked(sheet, other, BODY)[:, 2], atol=1e-3)


def test_a_bag_waits_behind_its_lid_until_its_gas_comes():
    x = np.random.default_rng(0).uniform([-0.1, -0.1, 0], [0.1, 0.1, 0.05], (200, 3))
    lid = _frame(turn("y", 0.5), [0.3, 0.2, 0.1])
    behind = lambda t: geom.transform(geom.invert(lid), outcome.behind(geom.transform(lid, x), lid, t, 0.02))
    assert (behind(0.0)[:, 2] < -0.02).all() and np.abs(behind(0.0)[:, :2]).max() < 0.03
    assert np.allclose(behind(0.02), behind(0.0))
    assert np.allclose(behind(0.02 + outcome.OPENS), x)
    halfway = behind(0.02 + outcome.OPENS / 2)[:, 2].mean()
    assert behind(0.0)[:, 2].mean() < halfway < x[:, 2].mean()


@pytest.fixture
def impact() -> Impact:
    T = _frame(turn("y", -0.01), [1.5, 6.0, 0.0])
    wall = Obstacle("wall", _frame(np.eye(3), [1.6, 6.0, 0]).tolist(), [0.5, 2.0, 1.4], 0.5)
    return Impact(Quantity(15.0, "m/s", 0.1, 10, 20, "truth", "a test"), T, wall, end_s=0.05)


def test_before_the_touch_the_riders_go_with_the_car(impact):
    x = np.array([[-2.0, 0.3, 1.0], [-1.0, -0.3, 0.5]])
    now, then = outcome.riding(x, impact, 0.0), outcome.riding(x, impact, -0.02)
    assert np.allclose(now, geom.transform(impact.T_world_car, x))
    assert np.allclose(now - then, 0.3 * impact.ahead())
    with pytest.raises(ValueError, match="touch"):
        outcome.riding(x, impact, 0.01)
