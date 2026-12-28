"""The fine surface that hangs on the nodes of a structure."""

import numpy as np

from real2sim.car.look.surface import refine


def sheet(shape, across=12, along=9, step=0.015):
    """A grid of quadrilaterals whose nodes lie on z = shape(x, y)."""
    x, y = np.meshgrid(np.arange(across) * step, np.arange(along) * step, indexing="ij")
    nodes = np.stack([x, y, shape(x, y)], -1).reshape(-1, 3)
    row = np.arange(across * along).reshape(across, along)
    faces = np.stack([row[:-1, :-1], row[1:, :-1], row[1:, 1:], row[:-1, 1:]], -1).reshape(-1, 4)
    return nodes, faces


def test_it_follows_a_turn_exactly_and_passes_through_the_nodes():
    nodes, faces = sheet(lambda x, y: 0.4 * x * x - 0.2 * x * y)
    fine = refine(nodes, faces)
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(fine.hang @ (nodes @ turn.T + [1, 2, 3]), (fine.hang @ nodes) @ turn.T + [1, 2, 3])
    own = fine.hang @ nodes
    for node in nodes:
        assert np.linalg.norm(own - node, axis=1).min() < 1e-12


def test_a_curved_panel_loses_its_facets():
    """The middle of an edge lies 28 um inside a dome of 1 m; the fine vertices are ten times nearer to it."""
    radius = 1.0
    nodes, faces = sheet(lambda x, y: np.sqrt(radius**2 - (x - 0.08) ** 2 - (y - 0.06) ** 2) - radius)
    fine = refine(nodes, faces)
    own = fine.hang @ nodes
    inner = (np.abs(own[:, 0] - 0.0825) < 0.05) & (np.abs(own[:, 1] - 0.06) < 0.03)
    off = np.linalg.norm(own[inner] - [0.08, 0.06, -radius], axis=1) - radius
    assert np.abs(off).max() < 3e-6


def test_a_sharp_edge_stays_sharp():
    """Two flat sheets that meet at a right angle: no vertex leaves its plane, and the edge has two sets of vertices."""
    nodes, faces = sheet(lambda x, y: 0 * x)
    bent = nodes.copy()
    far = nodes[:, 0] > 0.0751
    bent[far, 2], bent[far, 0] = nodes[far, 0] - 0.075, 0.075
    fine = refine(bent, faces)
    own = fine.hang @ bent
    assert np.minimum(np.abs(own[:, 2]), np.abs(own[:, 0] - 0.075)).max() < 1e-12
    assert (np.linalg.norm(own[:, [0, 2]] - [0.075, 0], axis=1) < 1e-9).sum() == 2 * (2 * 9 - 1)


def test_neighbours_look_the_same_way_whatever_the_order_of_their_corners():
    nodes, faces = sheet(lambda x, y: 0.1 * x * x)
    faces[::3] = faces[::3, ::-1]
    faces[1::4] = np.roll(faces[1::4], 1, axis=1)
    fine = refine(nodes, faces, inside=np.array([0.08, 0.06, -5.0]))
    corners = (fine.hang @ nodes)[fine.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert normal[:, 2].min() > 0


def test_triangles_and_coarse_faces_leave_no_gap():
    nodes, faces = sheet(lambda x, y: 0.3 * x * y)
    faces[5] = [faces[5][0], faces[5][1], faces[5][2], faces[5][2]]
    fine = refine(nodes, faces)
    corners = (fine.hang @ nodes)[fine.faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    assert area.min() > 0
    own = np.bincount(fine.owner, minlength=len(faces))
    assert own[5] == 4 and (np.delete(own, 5) == 8).all()
    coarse = refine(nodes, faces, fine=np.zeros(len(faces), bool))
    assert np.bincount(coarse.owner)[5] == 1 and len(coarse.faces) == 2 * len(faces) - 1


def test_what_breaks_away_has_vertices_of_its_own():
    nodes, faces = sheet(lambda x, y: 0.3 * x * y)
    lost = np.zeros(len(faces), bool)
    lost[[20, 21]] = True
    fine = refine(nodes, faces, lost=lost)
    its = np.isin(fine.owner, [20, 21])
    assert not set(fine.faces[its].ravel()) & set(fine.faces[~its].ravel())
    touched = np.unique(fine.hang[np.unique(fine.faces[~its])].indices)
    alone = np.setdiff1d(faces[lost], faces[~lost])
    assert not set(alone) & set(touched)
