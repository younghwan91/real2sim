import numpy as np
import pytest
from softshape_mock import camera, pillow

from real2sim.contract import Camera, mesh
from real2sim.softshape import raster, skin


@pytest.fixture(scope="module")
def dressed():
    shape = pillow((0.5, 0.65), 34, (-0.12, 0.9), 0.05)
    return shape, *skin.skin(shape, camera(), [], 0.004, shape.vertices[shape.seam])


def test_frame_0_lands_pixel_by_pixel(dressed):
    shape, cloth, _, sheet = dressed
    seen = skin._seen(shape, camera(), [])
    texel = cloth.uv[seen] * sheet.size
    texel[..., 1] = sheet.size[1] - texel[..., 1]
    place, window = np.array(sheet.places["seen"]), np.array(sheet.window[:2])
    pixel = (texel - place) / sheet.fine + window
    assert np.abs(pixel - camera().project(shape.vertices)[0][shape.faces[seen]]).max() < 0.01
    assert 0.2 < seen.mean() < 0.6


def test_charts_do_not_overlap_and_lie_inside(dressed):
    _, cloth, cord, _ = dressed
    corners = np.concatenate([cloth.uv, cord.uv])
    assert corners.min() >= 0 and corners.max() <= 1
    a, b, c = np.moveaxis(corners, 1, 0)
    area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() / 2
    # drawn flat, all triangles together cover as much as their areas add up to: then none lies on another
    flat = np.concatenate([corners.reshape(-1, 2), np.ones((3 * len(corners), 1))], 1)
    eye = Camera((2048, 2048), np.diag([2048.0, 2048, 1]), np.eye(4), np.arange(2) / 30)
    seen = raster.look(flat, np.arange(len(flat)).reshape(-1, 3), eye).face >= 0
    assert seen.mean() == pytest.approx(area, rel=0.01)


def test_the_file_keeps_groups_and_the_order_of_vertices(dressed, tmp_path):
    _, cloth, cord, _ = dressed
    written = skin.write(tmp_path / "pillow.obj", {"cloth": cloth, "piping": cord})
    text = (tmp_path / "pillow.obj").read_text()
    assert [line for line in text.splitlines() if line.startswith("usemtl")] == ["usemtl cloth", "usemtl piping"]
    back = mesh.read_obj(tmp_path / "pillow.obj")
    assert np.abs(back.vertices - written).max() < 1e-6 and len(back.faces) == len(cloth.faces) + len(cord.faces)
    assert np.linalg.det(cord.vertices[cord.faces]).sum() > 0  # the cord is closed and looks outward
