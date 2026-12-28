"""The room: where its lamps are, which way they shine, and what a ray meets."""

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.crash.hall import room

T = np.eye(4)
T[:3, 3] = 1.6, 6.0, 0.0  # an obstacle's frame: +x into the wall


@pytest.fixture(scope="module")
def panes() -> dict[str, room.Pane]:
    return {pane.name: pane for pane in room.banks(room.read("mga"), room.frame(T), 12.5)}


def test_the_table_counts_from_the_wall_towards_the_car():
    np.testing.assert_allclose(geom.transform(room.frame(T), np.array([1.0, 2.0, 0.5])), [0.6, 4.0, 0.5])


def test_every_bank_shines_on_the_car(panes):
    car = np.array([-0.5, 6.0, 0.8])
    for pane in panes.values():
        middle = pane.corner + (pane.right + pane.down) / 2
        assert pane.front @ (car - middle) > 0, pane.name
        assert pane.down[2] < 0, f"{pane.name}: its first row must be the upper one"


def test_a_ray_to_a_lamp_finds_its_core_and_one_between_two_lamps_finds_nothing(panes):
    hall = room.read("mga")
    row = next(b for b in hall["banks"] if b["name"] == "right_low")
    eye = np.array([-0.8, 5.2, 1.0])
    lift = np.radians(row["up"])
    for column, line, light in ((3, 2, 12.5), (7, 0, 12.5), (3.5, 2, 0.0), (3, 2.5, 0.0)):
        lamp = np.array(row["start"]) + [
            column * row["across"],
            -line * row["row"] * np.cos(lift),
            line * row["row"] * np.sin(lift),
        ]
        way = geom.transform(room.frame(T), lamp) - eye
        assert room.seen(panes.values(), eye[None], way[None])[0, 1] == pytest.approx(light), (column, line)


def test_what_stands_before_hides_what_stands_behind():
    wall = room.Pane(
        "wall", np.array([0.0, 2, 2]), np.array([2.0, 0, 0]), np.array([0, 0, -2.0]), np.full((1, 1, 3), 0.5)
    )
    far = room.Pane(
        "far", np.array([0.0, 3, 2]), np.array([2.0, 0, 0]), np.array([0, 0, -2.0]), np.full((1, 1, 3), 9.0)
    )
    eye, way = np.array([[1.0, 0, 1], [1, 0, 1], [1, 4, 1]]), np.array([[0.0, 1, 0], [0, -1, 0], [0, -1, 0]])
    np.testing.assert_allclose(room.seen([far, wall], eye, way)[:, 0], [0.5, 0, 0])  # the last one looks at their backs


def test_a_lamp_for_the_renderer_lies_where_the_pane_does(panes):
    pane = panes["left_high"]
    pane = room.Pane(pane.name, pane.corner, pane.right, pane.down, np.arange(6.0).reshape(1, 2, 3) + 1)
    light, picture = room.as_light(pane)
    turn = geom.quat_to_mat(light.quat)
    np.testing.assert_allclose(-turn[:, 2], pane.front, atol=1e-9)  # an area lamp shines along its -z
    # Its columns go along +x and its rows along -y: at the pane's corner lies the first pixel of the pane
    first = pane.corner + pane.right / 4 - light.pos
    column = int((first @ turn[:, 0] / light.size[0] + 0.5) * picture.shape[1])
    np.testing.assert_allclose(picture[0, column] * light.radiance, pane.light[0, 0])


def test_the_panes_come_back_from_their_file(panes, tmp_path):
    room.store(panes.values(), tmp_path / room.FILE)
    back = room.load(tmp_path / room.FILE)
    assert [p.name for p in back] == list(panes)
    np.testing.assert_allclose(back[3].light, panes[back[3].name].light)
