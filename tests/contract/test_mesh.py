import numpy as np
import pytest

from real2sim.contract import geom, mesh
from real2sim.contract.mesh import box, cylinder, hull, join, normals, principal, read_obj, solid, sphere, write_obj

SOLIDS = {
    "box": box((0.015, 0.025, 0.075)),
    "rounded": box((0.015, 0.025, 0.075), 0.0015),
    "cylinder": cylinder(0.066, 0.044),
    "sphere": sphere(0.02),
    "wedge": hull(np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.05, 0], [0.1, 0.05, 0], [0, 0, 0.04], [0, 0.05, 0.04]])),
}
SOLIDS["joined"] = join(SOLIDS["box"].moved((0, 0, 0.1)), SOLIDS["cylinder"])


def inside(points, triangles):
    """(P, T) whether each 2D point lies strictly inside each triangle."""
    a, b, c = (triangles[None, :, k] for k in range(3))
    p = points[:, None]

    def side(u, v):
        return (v[..., 0] - u[..., 0]) * (p[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (p[..., 0] - u[..., 0])

    return (side(a, b) > 1e-9) & (side(b, c) > 1e-9) & (side(c, a) > 1e-9)


def test_volume_and_inertia_of_known_solids():
    volume, com, inertia = solid(box((0.2, 0.3, 0.4)).moved((1.0, 2.0, 3.0)))
    assert volume == pytest.approx(0.024) and com == pytest.approx([1, 2, 3])
    assert np.diag(inertia) == pytest.approx([(0.09 + 0.16) / 12, (0.04 + 0.16) / 12, (0.04 + 0.09) / 12])
    volume, com, inertia = solid(cylinder(0.05, 0.1, sides=256))
    assert volume == pytest.approx(np.pi * 0.05**2 * 0.1, rel=1e-3)
    assert inertia[2, 2] == pytest.approx(0.05**2 / 2, rel=1e-3)
    assert solid(sphere(0.1, 4000))[0] == pytest.approx(4 / 3 * np.pi * 1e-3, rel=5e-3)
    assert solid(SOLIDS["rounded"])[0] < solid(SOLIDS["box"])[0]


def test_principal_axes_rebuild_the_tensor():
    inertia = solid(join(box((0.05, 0.02, 0.01)), box((0.01, 0.02, 0.05)).moved((-0.03, 0.01, 0.02))))[2]
    moments, quat = principal(inertia)
    R = geom.quat_to_mat(quat)
    assert R @ np.diag(moments) @ R.T == pytest.approx(inertia, abs=1e-12)
    assert principal(np.diag([3.0, 1.0, 2.0]))[1] == pytest.approx([1, 0, 0, 0])


@pytest.mark.parametrize("name", SOLIDS)
def test_charts_do_not_overlap_and_are_not_mirrored(name):
    uv = SOLIDS[name].uv
    assert uv.min() > 0 and uv.max() < 1
    edge = uv[:, 1:] - uv[:, :1]
    assert np.all(edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0] > 0)
    assert np.all(inside(uv.mean(1), uv).sum(1) == 1)


def test_the_six_sides_of_a_box_keep_their_proportions():
    block = SOLIDS["rounded"]
    corners = block.vertices[block.faces]
    length = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=-1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flat = np.abs(normal).max(1) > 0.9999 * np.linalg.norm(normal, axis=1)
    scale = np.linalg.norm(block.uv[:, 1] - block.uv[:, 0], axis=-1) / length
    assert scale[flat] == pytest.approx(scale[flat][0], rel=1e-6)


def test_shading_keeps_flat_sides_flat_and_round_ones_round():
    block = box((0.015, 0.025, 0.075), 0.0011, segments=6)
    corners = block.vertices[block.faces]
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(flat, axis=-1)
    side = area > 0.1 * area.max()
    off = np.einsum("fki,fi->fk", normals(block), flat / area[:, None])
    assert np.degrees(np.arccos(np.clip(off[side], -1, 1))).max() < 0.3
    drum = SOLIDS["cylinder"]
    around = np.abs(normals(drum)[..., 2]) < 0.5
    out = drum.vertices[drum.faces][around] * [1, 1, 0]
    assert normals(drum)[around] == pytest.approx(out / np.linalg.norm(out, axis=-1, keepdims=True), abs=1e-3)


@pytest.mark.parametrize("name", SOLIDS)
def test_obj_round_trip(name, tmp_path):
    mesh = SOLIDS[name]
    write_obj(tmp_path / "a.obj", mesh)
    back = read_obj(tmp_path / "a.obj")
    assert back.vertices == pytest.approx(mesh.vertices, abs=1e-9)
    assert np.array_equal(back.faces, mesh.faces)
    assert back.uv == pytest.approx(mesh.uv, abs=1e-6)


def test_reads_polygons_and_numbers_counted_from_the_end(tmp_path):
    (tmp_path / "a.obj").write_text("v 0 0 0 1 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n")
    mesh = read_obj(tmp_path / "a.obj")
    assert mesh.faces.tolist() == [[0, 1, 2], [0, 2, 3]] and mesh.uv is None


def test_across_a_sheet_of_squares_and_triangles():
    """A roof: two sloping squares and a triangle at the end; its ridge looks straight up."""
    nodes = np.array([[0, -1, 0], [2, -1, 0], [2, 0, 1], [0, 0, 1], [2, 1, 0], [0, 1, 0], [9, 9, 9]], float)
    faces = np.array([[0, 1, 2, 3], [3, 2, 4, 5], [2, 1, 4, 4]])
    found = mesh.across(nodes, faces[:2])
    half = np.sqrt(0.5)
    np.testing.assert_allclose(
        found, [[0, -half, half]] * 2 + [[0, 0, 1]] * 2 + [[0, half, half]] * 2 + [[0, 0, 0]], atol=1e-12
    )
    np.testing.assert_allclose(np.abs(mesh.across(nodes, faces[2:])[[1, 2, 4]]), [[1, 0, 0]] * 3, atol=1e-12)
