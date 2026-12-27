import numpy as np
import pytest

from real2sim.contract import mesh
from real2sim.softshape import body
from real2sim.softshape.bend import halved, regrid
from real2sim.softshape.sewn import sewn


@pytest.fixture(scope="module")
def filled():
    coarse = sewn((0.50, 0.65), 0.034, (14, 18))
    shape = regrid(coarse, halved(halved(coarse.a)), halved(halved(coarse.b)))
    shape.vertices[:, 2] = np.maximum(shape.vertices[:, 2], 0)
    plane = np.array([0.215, 0, 0]), np.array([1.0, 0, 0])
    fine = [((0.0, 0.05), 0.10, 0.5)]
    return shape, *body.fill(
        shape.vertices, shape.faces, 500, fine=fine, ridge=shape.vertices[shape.seam], planes=[plane]
    )


def test_cells_are_well_shaped_and_close(filled):
    _, nodes, cells = filled
    assert abs(len(nodes) / 500 - 1) < 0.1
    assert body.quality(nodes, cells).min() > 0.2 and mesh.sizes(nodes, cells).min() > 0
    skin = mesh.surface(cells)
    edges = np.sort(np.concatenate([skin[:, [0, 1]], skin[:, [1, 2]], skin[:, [2, 0]]]), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert np.array_equal(np.unique(cells), np.arange(len(nodes)))


def test_it_holds_the_volume_and_lies_flat(filled):
    shape, nodes, cells = filled
    assert mesh.sizes(nodes, cells).sum() == pytest.approx(shape.volume(), rel=0.12)
    low = nodes[:, 2]
    assert (low == 0).sum() > 20 and not ((low > 0) & (low < 0.003)).any() and low.min() == 0


def test_it_is_finer_under_the_weight_and_stays_behind_the_plane(filled):
    _, nodes, cells = filled
    size = np.cbrt(mesh.sizes(nodes, cells))
    away = np.linalg.norm(nodes[cells].mean(1)[:, :2] - [0.0, 0.05], axis=1)
    assert np.median(size[away < 0.08]) < 0.75 * np.median(size[away > 0.22])
    assert nodes[:, 0].max() <= 0.215


def test_the_surface_lies_on_the_cloth(filled):
    shape, nodes, cells = filled
    skin = np.unique(mesh.surface(cells))
    top = skin[(nodes[skin, 2] > 0.12) & (np.abs(nodes[skin, 0]) < 0.12) & (np.abs(nodes[skin, 1]) < 0.2)]
    from real2sim.softshape.bend import on_top

    off = [on_top(shape, nodes[k, :2])[2] - nodes[k, 2] for k in top]
    assert len(top) > 10 and np.abs(off).max() < 5e-4


def test_the_edge_gets_as_many_cells_through_its_thickness_as_asked(filled):
    shape, nodes, cells = filled
    front = np.isin(shape.seam, shape.front)
    usual = {"ridge": shape.vertices[shape.seam], "rounds": 25, "fine": [((0.0, 0.05), 0.10, 0.5)]}
    more, finer = body.fill(shape.vertices, shape.faces, 500, deep=np.where(front, 3.0, 0.0), **usual)
    edge = {}
    for name, (x, c) in {"before": (nodes, cells), "after": (more, finer)}.items():
        middle, large = x[c].mean(1), np.cbrt(mesh.sizes(x, c) * 6 * np.sqrt(2))  # the edge of a regular cell as large
        for side, sign in (("front", 1), ("back", -1)):
            rim = sign * (middle[:, 1] + sign * 0.28) < 0.05
            edge[name, side] = np.median(large[rim & (np.abs(middle[:, 0]) < 0.15)])
    assert edge["after", "front"] < 0.7 * edge["before", "front"] and len(more) > 1.2 * len(nodes)
    assert edge["after", "back"] > 0.7 * edge["before", "back"]
    assert mesh.sizes(more, finer).min() > 0


def test_a_thing_too_thin_is_refused():
    plate = mesh.box((0.3, 0.3, 0.01))
    with pytest.raises(ValueError, match="thicker"):
        body.rounded(plate.vertices, plate.faces, 0.012)
