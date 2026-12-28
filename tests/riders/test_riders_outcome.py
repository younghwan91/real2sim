"""From the nodes of a run back to what one sees."""

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.riders import belt, outcome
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


def _sheet() -> tuple[np.ndarray, np.ndarray]:
    """A shirt spread out on the plane z = 0, its outside up."""
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(-0.2, 0.2, 81), indexing="ij")
    k = (81 * np.arange(80)[:, None] + np.arange(80)).ravel()
    return np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1), np.stack([k, k + 81, k + 82, k + 1], 1)


def test_a_body_is_found_from_its_three_nodes():
    R, p = turn("z", 0.4) @ turn("y", -0.7), np.array([1.0, 2.0, 3.0])
    x = np.stack([p, p + 0.05 * R[:, 0], p + 0.05 * R[:, 1]])
    [(Q, q)] = outcome.bodies(x, {"head": np.array([1, 2, 3])}).values()
    assert np.allclose(Q, R) and np.allclose(q, p)


def test_a_shirt_lies_under_the_belt_that_presses_on_it_and_is_left_alone_farther_away():
    sheet, faces = _sheet()
    pressed = outcome.tucked(sheet, faces, _band(-0.03), BODY)
    under = np.abs(sheet[:, 1]) < 0.0235
    assert (pressed[under, 2] < -0.03).all() and (pressed[under, 2] > -0.036).all()
    away = np.abs(sheet[:, 1]) > 0.12
    assert np.array_equal(pressed[away], sheet[away])
    assert np.abs(np.diff(pressed[:, 2].reshape(81, 81), axis=1)).max() < 0.0065  # a slope, not a step


def test_a_belt_in_the_air_leaves_the_shirt_alone():
    sheet, faces = _sheet()
    assert np.array_equal(outcome.tucked(sheet, faces, _band(0.02), BODY), sheet)


def test_a_belt_in_a_corner_leaves_what_rises_beside_it_alone():
    """The lap belt lies where the belly meets the thighs: they rise beside it, and it has not sunk in."""
    sheet, faces = _sheet()
    sheet[:, 2] = np.maximum(np.abs(sheet[:, 1]) - 0.03, 0) * 1.2
    assert np.abs(outcome.tucked(sheet, faces, _band(0.006), BODY) - sheet).max() < 1e-3


def test_a_belt_that_stands_on_its_edge_does_not_tear_the_shirt():
    sheet, faces = _sheet()
    belt = _band(0.0)
    belt[:, 1:] = np.stack([0 * belt[:, 1], belt[:, 1] - 0.005], 1)  # across is now up and down
    pressed = outcome.tucked(sheet, faces, belt, BODY)
    assert np.allclose(pressed[:, :2], sheet[:, :2]) and pressed[:, 2].min() > -0.034


def test_cloth_that_faces_away_from_the_belt_is_not_pulled_through_it():
    sheet, faces = _sheet()
    assert np.array_equal(outcome.tucked(sheet, faces[:, ::-1], _band(0.02), BODY), sheet)


def test_a_drawn_belt_reaches_its_ring_however_much_the_reel_has_let_out():
    strip = belt.Strip(np.array([[-0.5, 0.0, 0.2], [0.3, 0, 0]]), _band(0.0, rows=10), belt.cells(10))
    whole = outcome.to_the_ring(strip.x + [0.2, 0, 0], strip, _frame(np.eye(3), [0.1, 0, 0]))
    assert len(whole) == len(strip.x) + 5 and np.array_equal(whole[5:], strip.x + [0.2, 0, 0])
    assert np.allclose(whole[:5].mean(0), strip.line[0] + [0.1, 0, 0])
    assert np.allclose(whole[4] - whole[0], strip.x[4] - strip.x[0])


def test_a_bag_waits_behind_its_lid_until_its_gas_comes():
    x = np.random.default_rng(0).uniform([-0.1, -0.1, 0], [0.1, 0.1, 0.05], (200, 3))
    lid = _frame(turn("y", 0.5), [0.3, 0.2, 0.1])
    behind = lambda t: geom.transform(geom.invert(lid), outcome.behind(geom.transform(lid, x), lid, t, 0.02))
    assert (behind(0.0)[:, 2] < -0.02).all() and np.abs(behind(0.0)[:, :2]).max() < 0.03
    assert np.allclose(behind(0.02), behind(0.0))
    assert np.allclose(behind(0.02 + outcome.OPENS), x)
    halfway = behind(0.02 + outcome.OPENS / 2)[:, 2].mean()
    assert behind(0.0)[:, 2].mean() < halfway < x[:, 2].mean()


def test_up_to_the_touch_the_riders_go_with_the_car():
    x, T = np.array([[-2.0, 0.3, 1.0], [-1.0, -0.3, 0.5]]), _frame(turn("y", -0.01), [1.5, 6.0, 0.0])
    now, then = (outcome.riding(x, T, np.array([15.0, 0, 0]), t) for t in (0.0, -0.02))
    assert np.allclose(now, geom.transform(T, x)) and np.allclose(now - then, [0.3, 0, 0])
    with pytest.raises(ValueError, match="touch"):
        outcome.riding(x, T, np.array([15.0, 0, 0]), 0.01)


def test_a_tape_is_gone_where_it_has_torn_and_stays_so():
    before = np.stack([np.zeros(4), np.zeros(4), np.arange(4) * 0.02], 1)
    torn = before + [[0, 0, 0], [0, 0, 0], [0, 0, 0.003], [0, 0, 0.003]]
    way = np.stack([before, before + [0, 0, 0.001], torn, before])
    clock = np.array([0, 0.01, 0.02, 0.03])
    assert outcome.tears(clock, way, np.full(3, 0.10)).tolist() == [np.inf, pytest.approx(0.02), np.inf]
    assert np.isinf(outcome.tears(clock, way, np.array([0.10, 0.20, 0.10]))).all()


def test_a_corner_that_the_engine_has_lost_goes_back_among_its_neighbours():
    sheet, faces = _sheet()
    now = sheet * [1.04, 1.04, 1.0]  # cloth under tension
    lost = now.copy()
    lost[3000] += [0.0, 0.0, 0.15]
    lost[[1000, 1001]] += [0.05, 0.1, 0.0]
    mended, count = outcome.mended(lost, faces, sheet)
    assert count == 3 and np.abs(mended - now).max() < 0.004
    same, none = outcome.mended(now, faces, sheet)
    assert none == 0 and same is now


def test_a_fold_is_no_lost_corner():
    sheet, faces = _sheet()
    folded = np.stack([np.abs(sheet[:, 0]), sheet[:, 1] * 0.3, 0.002 * np.sin(400 * sheet[:, 0])], 1)
    assert outcome.mended(folded, faces, sheet)[1] == 0
