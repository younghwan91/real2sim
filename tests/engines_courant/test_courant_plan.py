"""Where a run puts the obstacle, so that the first touch is where and when the film has it."""

from dataclasses import replace

import numpy as np
import pytest
from courant_toys import tube

from real2sim.car import build
from real2sim.car import deck as cards_of_a_car
from real2sim.contract import Impact, Obstacle, Quantity, Refused, geom
from real2sim.engines.courant import obstacle, plan
from real2sim.engines.courant.deck import Car


def turned(yaw: float, pitch: float, place: list[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0.0, 0.0, yaw]))) @ geom.quat_to_mat(
        geom.rotvec_to_quat(np.array([0.0, pitch, 0.0]))
    )
    T[:3, 3] = place
    return T


def impact(obstacle: Obstacle, T_world_car: np.ndarray) -> Impact:
    speed = Quantity(15.0, "m/s", 0.0, 0.0, 40.0, "truth", "made up")
    return Impact(speed=speed, T_world_car=T_world_car, obstacle=obstacle, end_s=0.1)


CORNERS = np.array([[0.05, 0.7, 0.4], [0.02, -0.7, 0.5], [-4.0, 0.8, 0.3], [-4.0, -0.8, 1.0]])


@pytest.mark.parametrize("lean", [0.0, 0.0084])
def test_the_foremost_node_reaches_a_wall_that_leans_after_its_way_and_no_other_does(lean: float):
    wall = Obstacle("wall", turned(0.3, lean, [7.0, 2.0, 0.0]).tolist(), [0.5, 3.0, 1.4], 0.6)
    told = impact(wall, turned(0.28, 0.0, [6.9, 1.9, 0.0]))
    T = plan.to_world(told, CORNERS, np.zeros(3), way=0.2)
    at_touch = geom.transform(geom.invert(np.array(wall.T_world)), geom.transform(T, CORNERS) + 0.2 * told.ahead())
    np.testing.assert_allclose(at_touch[:, 0].max(), 0.0, atol=1e-12)
    np.testing.assert_allclose(T[:3, 0], told.ahead())
    assert T[2, 3] == 0  # both floors are z = 0


def test_beside_its_way_the_car_is_where_it_was_filmed():
    wall = Obstacle("wall", turned(0.0, 0.0, [7.0, 2.0, 0.0]).tolist(), [0.5, 3.0, 1.4], 0.6)
    T = plan.to_world(impact(wall, turned(0.0, 0.0, [6.9, 1.9, 0.0])), CORNERS, np.array([0.0, 0.0, -0.02]), way=0.2)
    np.testing.assert_allclose(T[:3, 3], [7.0 - 0.05 - 0.2, 1.9, 0.0], atol=1e-12)


def test_a_car_that_comes_askew_keeps_its_own_direction_and_goes_another_way():
    wall = Obstacle("wall", np.eye(4).tolist(), [0.5, 9.0, 1.4], 0.6)
    told = replace(
        impact(wall, turned(-0.4, 0.0, [-0.1, 0.0, 0.0])), askew=0.4
    )  # its way is along x, it points 0.4 to the right
    T = plan.to_world(told, CORNERS, np.zeros(3), way=0.2)
    np.testing.assert_allclose(T[:3, 0], [np.cos(0.4), -np.sin(0.4), 0], atol=1e-12)
    np.testing.assert_allclose((geom.transform(T, CORNERS) + 0.2 * told.ahead())[:, 0].max(), 0.0, atol=1e-12)


def test_what_goes_past_a_narrow_obstacle_does_not_meet_it():
    block = Obstacle("block", np.eye(4).tolist(), [1.0, 1.0, 0.65], 0.3)
    ahead = obstacle.ahead_of(
        block, np.array([[-1.0, 0.4, 0.3], [-1.0, 0.6, 0.3], [-1.0, 0.0, 0.7]]), np.array([1.0, 0, 0])
    )
    np.testing.assert_allclose(ahead, [1.0, np.inf, np.inf])


def test_a_pole_is_met_first_in_its_middle():
    pole = Obstacle("pole", np.eye(4).tolist(), [0.254, 1.5], 0.3)
    places = np.array([[-1.0, 0.0, 0.3], [-1.0, 0.127 * 0.6, 0.3], [-1.0, 0.2, 0.3]])
    np.testing.assert_allclose(
        obstacle.ahead_of(pole, places, np.array([1.0, 0, 0])), [1.0, 1.0 + 0.127 * 0.2, np.inf], atol=1e-12
    )


def test_a_wall_may_stand_askew_but_must_be_wider_than_what_comes():
    car = np.array([[0.0, y, z] for y in (-0.8, 0.8) for z in (0.3, 1.45)] + [[-4.2, y, 0.3] for y in (-0.8, 0.8)])
    askew = Obstacle("wall", turned(np.pi / 6, 0.0, [1.0, 0.0, 0.0]).tolist(), [0.5, 4.0, 1.4], 0.3)
    text, kg = obstacle.cards(impact(askew, np.eye(4)), np.eye(4), car, Car([], []))
    corners = np.array([[float(line[k : k + 20]) for k in (0, 20, 40)] for line in text.splitlines()[4:7]])
    assert kg == 0
    np.testing.assert_allclose(corners[0] - corners[1], 4000 * np.array([-0.5, np.sqrt(3) / 2, 0]), atol=1e-6)
    with pytest.raises(Refused, match="narrow_wall"):
        obstacle.cards(impact(replace(askew, size_m=[0.5, 1.5, 1.4]), np.eye(4)), np.eye(4), car, Car([], []))


def test_a_car_goes_as_its_impact_says():
    wall = Obstacle("wall", np.eye(4).tolist(), [0.5, 9.0, 1.4], 0.6)
    rolls = replace(impact(wall, np.eye(4)), askew=0.2)
    going = plan.going(rolls)
    np.testing.assert_allclose([going.ahead, going.left], [15e3 * np.cos(0.2), 15e3 * np.sin(0.2)])
    assert going.rolls and not plan.going(replace(rolls, comes="carried")).rolls


def test_a_course_says_how_the_deck_was_read_and_what_touches_itself(tmp_path):
    """The words by which the score tells whether two courses may be compared."""
    archive, wall = tube(tmp_path), Obstacle("wall", np.eye(4).tolist(), [0.5, 9.0, 1.4], 0.6)
    car = build.structure(cards_of_a_car.read(archive))
    said = plan.write(tmp_path, archive, car, impact(wall, np.eye(4)), {}, {}).settings
    sheets, foam = said["reading"].split("; ")
    assert sheets == "as LS-DYNA: ELFORM 2 as Ishell 4, 9 and 16 as Ishell 12, thickness kept"
    assert foam == "soft foam as Isolid 17, Ismstr 10" and said["contact"] == "TYPE7, stiffness 0.3, none below 0.5 us"
