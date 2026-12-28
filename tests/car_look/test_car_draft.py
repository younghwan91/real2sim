"""A skin while it is being made: cut along outlines, joined with pieces, finished."""

import numpy as np
from test_car_surface import sheet

from real2sim.car.look.draft import Draft, band, disc, polygon, strip
from real2sim.car.look.surface import refine


def draft(shape=lambda x, y: 0.2 * x * x):
    nodes, faces = sheet(shape)
    fine = refine(nodes, faces)
    return nodes, Draft.of(nodes, fine, ["paint"], np.zeros(len(fine.faces), int), element=fine.owner)


def areas(skin):
    corners = skin.rest[skin.faces].astype(float)
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2


def seen_from_above(skin, its):
    corners = skin.rest[skin.faces[its]].astype(float)
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2


def test_a_round_sticker_and_a_rectangle_have_their_true_outline():
    _nodes, made = draft()
    whole = areas(made.skin()).sum()
    target = made.cut(made.of_group("paint"), *disc([0.05, 0.05, 0], 0.03, along=2))
    made.dress(target, "target", lambda x: (x[:, :2] - 0.02) / 0.06)
    label = made.cut(made.of_group("paint"), *strip([0.10, 0.02, 0], [0.13, 0.05, 0], 0.02, along=2))
    made.dress(label, "label", lambda x: x[:, :2])
    skin = made.skin()
    assert not skin.check()
    group = np.array(skin.groups)[skin.group]
    assert abs(seen_from_above(skin, group == "target") / (np.pi * 0.03**2) - 1) < 0.015
    assert abs(seen_from_above(skin, group == "label") / (np.hypot(0.03, 0.03) * 0.02) - 1) < 1e-4
    assert np.isclose(areas(skin).sum(), whole, rtol=1e-4)
    own = skin.uv[skin.faces[group == "target"]]
    assert own.min() > -0.001 and own.max() < 1.001


def test_the_vertices_of_a_cut_go_with_the_sheet():
    nodes, made = draft()
    made.dress(made.cut(made.of_group("paint"), *disc([0.05, 0.05, 0], 0.03, along=2)), "target")
    skin = made.skin()
    bent = nodes + np.stack([0 * nodes[:, 0], 0 * nodes[:, 0], 0.5 * nodes[:, 0] ** 2], 1)
    now = np.einsum("vk,vkj->vj", skin.shares, bent[skin.on])
    off = now[:, 2] - (0.2 + 0.5) * now[:, 0] ** 2
    inner = (skin.rest[:, 0] > 0.02) & (skin.rest[:, 0] < 0.14)
    assert np.abs(off[inner]).max() < 2e-5
    still = np.einsum("vk,vkj->vj", skin.shares, nodes[skin.on])
    assert np.abs(still - skin.rest).max() < 1e-6


def test_a_hole_leaves_nothing_behind():
    _nodes, made = draft()
    made.drop(made.cut(made.of_group("paint"), *disc([0.05, 0.05, 0], 0.03, along=2)))
    skin = made.skin()
    away = np.linalg.norm(skin.rest[:, :2] - 0.05, axis=1)
    assert away.min() > 0.0295


def test_a_piece_hangs_on_the_nodes_around_its_foot_as_one_stiff_thing():
    from real2sim.contract import mesh

    nodes, made = draft(lambda x, y: 0.02 * np.sin(40 * x))
    box = mesh.box((0.02, 0.02, 0.05)).moved((0.08, 0.06, 0.05))
    foot = np.flatnonzero(np.linalg.norm(nodes[:, :2] - [0.08, 0.06], axis=1) < 0.05)
    made.add(box.vertices, box.faces, "box", foot)
    skin = made.skin()
    its = skin.stiff == 0
    assert its.any() and (skin.stiff[~its] == -1).all()
    assert len(np.unique(skin.on[its])) == 16 and np.isin(skin.on[its], foot).all()


def test_every_shape_is_closed_and_looks_outwards():
    from real2sim.car.look import pieces

    line = pieces.smooth_path([[0, 0, 0], [0.1, 0, 0.02], [0.2, 0.03, 0.02]])
    shapes = {
        "mirror": pieces.housing([1, 2, 3], [0.13, 0.2, 0.15]),
        "lock": pieces.swollen([1, 2, 3], [0.014, 0.008, 0.014]),
        "cable": pieces.tube(line, 0.006),
        "handle": pieces.handle([0, 0, 0], [0.2, 0, 0], [0, -1, 0], 0.03, 0.025),
        "plate": pieces.plate([0, 0, 0], [0.3, 0, 0], [0, 0, 0.1], 0.003),
    }
    for name, shape in shapes.items():
        corners = shape.vertices[shape.faces]
        volume = np.linalg.det(corners - shape.vertices.mean(0)).sum() / 6
        assert volume > 0, name
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert np.abs(area.sum(0)).max() < 1e-9, name


def test_the_housing_of_a_mirror_is_flat_behind_and_round_in_front():
    from real2sim.car.look import pieces

    x = pieces.housing([0, 0, 0], [0.18, 0.2, 0.12]).vertices
    assert np.allclose(np.ptp(x, 0), [0.18, 0.2, 0.12], rtol=0.04) and x[x[:, 0].argmax(), 2] < -0.03
    high = lambda at: np.ptp(x[np.abs(x[:, 0] - at) < 0.004, 2])
    assert high(x[:, 0].min() + 0.012) > 0.09 and high(x[:, 0].max() - 0.02) < 0.075


def test_bands_and_polygons():
    _nodes, made = draft(lambda x, y: 0 * x)
    line = np.array([[[0.02, 0.03, 0], [0.12, 0.03, 0]], [[0.12, 0.03, 0], [0.12, 0.09, 0]]])
    made.dress(made.cut(made.of_group("paint"), *band(line, 0.008, along=2)), "rubber")
    made.dress(
        made.cut(made.of_group("paint"), *polygon([[0.03, 0.05, 0], [0.09, 0.05, 0], [0.06, 0.1, 0]], along=2)), "black"
    )
    skin = made.skin()
    group = np.array(skin.groups)[skin.group]
    # two legs that share a square at the corner, and round ends: half a disc at one, a quarter where they meet
    want = 0.016 * (0.10 + 0.06) + np.pi * 0.008**2 * 1.25 - 0.008**2
    assert abs(seen_from_above(skin, group == "rubber") / want - 1) < 0.02
    assert abs(seen_from_above(skin, group == "black") / (0.06 * 0.05 / 2) - 1) < 1e-4
