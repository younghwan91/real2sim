"""What Blender gets from an OBJ file, what `layers` works out before Blender starts, and what becomes of its light."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from render_truth import Table, block, coverage, rests, slides

from real2sim.contract import Appearance, CameraProfile, Refused
from real2sim.contract.look import Layers, finish
from real2sim.contract.mesh import box, write_obj
from real2sim.render import layers, parts
from real2sim.render.layers import _crop, _feather, _poses, _scene
from real2sim.render.modules import develop


def test_flat_sides_stay_flat_and_edges_round(tmp_path) -> None:
    write_obj(tmp_path / "box.obj", box((0.015, 0.025, 0.075), 0.0015))
    (made,) = parts.read(tmp_path / "box.obj").values()
    corners = made.vertices[made.faces]
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(flat, axis=-1)
    flat /= area[:, None]
    side = np.abs(flat).max(-1) > 0.9999
    assert area[side].sum() > 0.8 * area.sum()
    lean = np.degrees(np.arccos(np.clip((made.normals * flat[:, None]).sum(-1), -1, 1)))
    assert lean[side].max() < 3.0
    assert lean[~side].max() > 10.0  # the faces of the rounding shade like one smooth surface
    assert np.allclose(np.linalg.norm(made.normals, axis=-1), 1)


def test_sharp_box_has_sharp_edges(tmp_path) -> None:
    write_obj(tmp_path / "box.obj", box((0.1, 0.2, 0.3)))
    (made,) = parts.read(tmp_path / "box.obj").values()
    assert np.allclose(np.abs(made.normals).max(-1), 1)
    assert made.uv.shape == (12, 3, 2)


def test_groups_and_backward_numbers(tmp_path) -> None:
    (tmp_path / "two.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "usemtl wood\nf 1/1 2/2 3/3 4/4\nusemtl tape\nv 0 0 1\nv 1 0 1\nv 1 1 1\nf -3/1 -2/2 -1/3\n"
    )
    made = parts.read(tmp_path / "two.obj")
    assert {name: len(part.faces) for name, part in made.items()} == {"wood": 2, "tape": 1}
    assert np.allclose(made["tape"].vertices[made["tape"].faces][0, :, 2], 1)
    assert np.allclose(made["wood"].uv[1], [[0, 0], [1, 1], [0, 1]])


def test_crop_holds_the_thing_and_its_surroundings(tmp_path) -> None:
    profile = CameraProfile(shutter_s=0.01, readout_s=0.02)
    table = Table(
        tmp_path, {"box": (block(), slides((0.0, 0.42, 0.06), (1.0, 0, 0)))}, size=(640, 360), profile=profile
    )
    scene = _scene(table.assets, table.camera, table.look, table.motion, ())
    x0, y0, x1, y1 = _crop(scene, _poses(scene, table.motion, 0.0, profile))
    alpha = coverage(table.camera, {"box": block()}, table.motion, 0.0, profile, times=4, fine=2)
    rows, columns = np.nonzero(alpha)
    assert x0 < columns.min() and columns.max() < x1 and y0 <= rows.min() and rows.max() < y1
    near = table.camera.project(np.array([[0.13, 0.42, 0.0], [-0.13, 0.42, 0.0], [0.0, 0.31, 0.0]]))[0]
    assert np.all((near >= [x0, y0]) & (near <= [x1, y1]))
    gone = Table(tmp_path, {"box": (block(), rests((5.0, 0.42, 0.06)))}, size=(640, 360))
    scene = _scene(gone.assets, gone.camera, gone.look, gone.motion, ())
    assert _crop(scene, _poses(scene, gone.motion, 0.0, profile)) is None


def test_feather_reaches_the_border_of_the_picture() -> None:
    whole = _feather((0, 0, 64, 40), (64, 40))
    assert (whole == 1).all()
    part = _feather((10, 0, 64, 40), (64, 40))[..., 0]
    assert part[20, 0] < 0.05 and part[20, -1] == 1 and part[0, -1] == 1


def test_poses_cover_the_open_shutter(tmp_path) -> None:
    profile = CameraProfile(shutter_s=0.01, readout_s=0.02)
    table = Table(tmp_path, {"box": (block(), slides((0.0, 0.42, 0.06), (1.0, 0, 0)))}, profile=profile)
    scene = _scene(table.assets, table.camera, table.look, table.motion, ())
    pos, quat = _poses(scene, table.motion, 1.0, profile)["box"]
    assert pos[0, 0] == pytest.approx(0.985) and pos[-1, 0] == pytest.approx(1.015) and len(pos) == len(quat) == 33


def test_an_unknown_thing_is_refused(tmp_path) -> None:
    table = Table(tmp_path, {"box": (block(), rests((0.0, 0.42, 0.06)))})
    table.motion.moves.clear()
    with pytest.raises(Refused) as refused:
        _poses(_scene(table.assets, table.camera, table.look, table.motion, ()), table.motion, 0.0, CameraProfile())
    assert refused.value.code == "no_pose"
    del table.look.materials["box"]
    with pytest.raises(Refused) as refused:
        layers(table.assets, table.camera, table.look, table.motion, 0.0)
    assert refused.value.code == "no_material"


def test_textures_painted_on_another_mesh_are_refused(tmp_path) -> None:
    table = Table(tmp_path, {"box": (block(), rests((0.0, 0.42, 0.06)))})
    table.look.painted_on = {"box": table.assets.mesh_sha256("box")}
    assert "box" in _scene(*table.given()).corners
    write_obj(tmp_path / "box.obj", block((0.03, 0.03, 0.11)))
    with pytest.raises(Refused, match="other_mesh"):
        _scene(*table.given())
    assert "box" not in _scene(*table.given(), hide=("box",)).corners  # what is not drawn may have any mesh


def test_shares_of_a_finished_picture() -> None:
    """A thing on the left quarter, its shadow on the next one."""
    plate, clear, dim = np.full((8, 16, 3), 0.4, np.float32), np.zeros((8, 16, 3), np.float32), np.ones((8, 16, 3))
    alpha, thing = np.zeros((8, 16)), clear.copy()
    alpha[:, :4], thing[:, :4], dim[:, 4:8] = 1, 0.1, 0.5
    now = Layers(thing, alpha, dim, np.ones((8, 16, 3)), clear, clear)
    look = Appearance({}, [], CameraProfile(), plate, np.ones((8, 16), int))
    made = develop(now, look, 0)
    assert made["plate_share"] == pytest.approx(0.75) and made["relit_share"] == pytest.approx(0.25)
    picture = cv2.imdecode(np.frombuffer(made["png"], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    assert (picture == np.round(finish(now, look, 0) * 255)).all()
    assert len(np.unique(picture[0, :, 0])) == 3
