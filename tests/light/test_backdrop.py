"""A wall that stands behind the end of the table."""

import numpy as np
import pytest

from real2sim.contract import Asset, Assets, Camera, Refused, geom, mesh
from real2sim.light import rays
from real2sim.light.backdrop import set_back
from real2sim.register import wall

SIZE, FOOT = (640, 360), np.array([[0.0, 104.0], [640.0, 118.0]])  # px, the line between table and wall


@pytest.fixture
def room(tmp_path) -> tuple[Assets, Camera]:
    camera = Camera(SIZE, np.array([[800.0, 0, 325], [0, 800, 187], [0, 0, 1]]),
                    geom.look_at([0, 0, 0.23], [0, 0.5, 0]), np.array([0.0]))  # fmt: skip
    mesh.write_obj(tmp_path / "wall.obj", wall.quad(FOOT, camera))
    mesh.write_obj(tmp_path / "disc.obj", mesh.cylinder(0.05, 0.04).moved([0.1, 0.5, 0.02]))
    items = [Asset(i, "background", [], f"{i}.obj", 0.0, [0.0] * 3) for i in ("disc", "wall")]
    return Assets(items, tmp_path), camera


def _seen(assets: Assets, camera: Camera) -> rays.Seen:
    things = {i: [rays.convex(mesh.read_obj(assets.visual_path(i)).vertices)] for i in ("disc", "wall")}
    return rays.look(camera, SIZE, things, ["disc", "wall"], assets.support)


def test_the_wall_goes_back_and_the_picture_stays(room, tmp_path):
    (assets, camera), eye = room, room[1].T()[:3, 3]
    made = set_back(assets, camera, 0.05, tmp_path / "back")
    old, new = (mesh.read_obj(a.visual_path("wall")).vertices for a in (assets, made))
    np.testing.assert_allclose(camera.project(new)[0], camera.project(old)[0], atol=1e-3)
    normal = np.cross(old[1] - old[0], [0, 0, 1.0])
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(
        np.abs((new - old) @ normal), 0.05 * np.abs((old - eye) @ normal / ((old[0] - eye) @ normal)), rtol=1e-3
    )
    assert _seen(made, camera).owner[90, 320] == 1 and made.check() == []


def test_the_table_ends_where_the_wall_stood(room, tmp_path):
    """Without its end every pixel up to 20 px above the line would see a table that is not there."""
    assets, camera = room
    made = set_back(assets, camera, 0.05, tmp_path / "back")
    before, after = _seen(assets, camera), _seen(made, camera)
    away = np.abs(np.arange(360)[:, None] + 0.5 - np.interp(np.arange(640) + 0.5, *FOOT.T)) > 1
    np.testing.assert_array_equal(after.owner[away], before.owner[away])
    table = before.owner == rays.SUPPORT
    np.testing.assert_allclose(after.point[table & away], before.point[table & away], atol=1e-9)


def test_the_disc_and_the_files_that_came_stay_as_they_are(room, tmp_path):
    assets, camera = room
    old = mesh.read_obj(assets.visual_path("wall")).vertices
    made = set_back(assets, camera, 0.05, tmp_path / "back")
    np.testing.assert_array_equal(mesh.read_obj(assets.visual_path("wall")).vertices, old)
    for a in (assets, made):
        np.testing.assert_allclose(mesh.read_obj(a.visual_path("disc")).vertices[:, 1].mean(), 0.5, atol=1e-6)


def test_no_wall_no_step_back(room, tmp_path):
    assets, camera = room
    assets.items = [a for a in assets.items if a.id != "wall"]
    with pytest.raises(Refused, match="no_wall"):
        set_back(assets, camera, 0.05, tmp_path / "back")
