"""A cover for an engine: nowhere through itself, not stretched, and the drawn mesh hangs on it."""

import numpy as np
import pytest
from softshape_mock import camera, look, pillow

from real2sim.contract import geom, mesh
from real2sim.softshape import cover, skin
from real2sim.softshape import pillow as method
from real2sim.softshape.crossing import crossing

SIZE = (0.508, 0.66)


@pytest.fixture(scope="module")
def cloth():
    return pillow(SIZE, 36, (-0.12, 0.9), 0.03, gathered=0.08)


@pytest.fixture(scope="module")
def drawn(cloth):
    return cover.hung(cloth, *method.lines_for(cloth, np.array([-0.13, 0.9]), 0.006, 0.012))


def pressed_in(cloth):
    """The seam at the back right corner pushed through the upper panel, as a neighbour does it that leans on it."""
    x = cloth.vertices.copy()
    corner = cloth.table(1)[-1, -1]
    near = np.exp(-0.5 * (np.linalg.norm(cloth.cut - cloth.cut[corner], axis=1) / 0.03) ** 2)
    x += near[:, None] * [-0.06, -0.06, 0.05]
    return cloth.at(x)


def test_a_crossing_is_two_triangles_that_cut_each_other():
    flat = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    through = np.array([[0.2, 0.2, -1], [0.3, 0.2, 1], [0.2, 0.3, 1]])
    faces = np.arange(6).reshape(2, 3)
    assert crossing(np.concatenate([flat, through]), faces).tolist() == [[0, 1]]
    assert len(crossing(np.concatenate([flat, through + [0, 0, 1.01]]), faces)) == 0
    joined = np.array([[0, 1, 2], [0, 1, 3]])  # neighbours along an edge do not count
    assert len(crossing(np.concatenate([flat, [[0.3, 0.3, 0.1]]]), joined)) == 0


def test_cloth_that_goes_through_itself_is_laid_smooth_there_and_nowhere_else(cloth):
    wrong = pressed_in(cloth)
    assert len(crossing(wrong.vertices, wrong.faces)) > 0
    lines = method.lines_for(cloth, None)
    right = cover.uncrossed(wrong, *lines)
    fine = cover.hung(right, *lines).shape
    assert len(crossing(right.vertices, right.faces)) == len(crossing(fine.vertices, fine.faces)) == 0
    moved = np.linalg.norm(right.vertices - wrong.vertices, axis=1) > 1e-9
    corner = cloth.cut[cloth.table(1)[-1, -1]]
    assert moved.any() and np.linalg.norm(cloth.cut[moved] - corner, axis=1).max() < 0.3
    assert right.vertices[:, 2].min() >= 0 and not moved[cloth.front[:-3]].any()  # the picture shows the front seam


def test_no_triangle_lies_in_both_panels(cloth, drawn):
    for shape in (cloth, drawn.shape):
        whole = np.unique(np.sort(shape.faces, 1), axis=0)
        assert len(whole) == len(shape.faces) and not np.isin(shape.faces, shape.seam).all(1).any()


def test_a_stretched_cover_is_eased(cloth):
    pulled = cloth.vertices.copy()
    pulled[cloth.table(1)[0, 0]] += [-0.01, -0.01, 0]
    lines, rest = cover.edges(cloth)
    long = lambda x: np.linalg.norm(x[lines[:, 0]] - x[lines[:, 1]], axis=1) / rest - 1
    assert long(pulled).max() > 0.2 and long(cover.eased(cloth.at(pulled)).vertices).max() < 0.0315


def test_the_drawn_mesh_goes_with_the_cover_and_the_cord_keeps_its_thickness(cloth, drawn):
    cord, _ = skin._tube(drawn.cord, 0.002)
    seen = np.concatenate([drawn.shape.vertices, cord.vertices])
    which, shares, hanging = drawn.ties(cord.vertices)
    assert which.shape == shares.shape == (len(seen), 24) and np.abs(hanging - cord.vertices).max() < 1e-9
    assert np.abs(mesh.carry(cloth.vertices, which, shares) - seen).max() < 1e-9
    turn = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0.3, -0.5, 0.8])))
    moved = mesh.carry(cloth.vertices @ turn.T + [0.1, 0.2, 0.3], which, shares)
    assert np.abs(moved - (seen @ turn.T + [0.1, 0.2, 0.3])).max() < 1e-9
    # pressed flat to half its height the pillow keeps a cord about as thick as it was
    low = mesh.carry(cloth.vertices * [1.1, 1.1, 0.5], which, shares)[len(drawn.shape.vertices) :].reshape(-1, 8, 3)
    thick = np.linalg.norm(low - low.mean(1, keepdims=True), axis=2)
    assert 0.0008 < thick.min() and thick.max() < 0.0025
    beside = np.linalg.norm(drawn.shape.vertices[drawn.shape.seam] - drawn.cord[::2], axis=1)
    assert beside.max() < 1e-9


@pytest.mark.parametrize("bow", [0, 0.01, 0.1])  # 1/m
def test_the_cord_hangs_on_a_corner_that_lies_flat(cloth, bow):
    """Both panels on nearly one plane, as in an ear with nothing in it: no share of their nodes leads far out of it."""
    x, corner = cloth.vertices.copy(), cloth.table(1)[-1, -1]
    far = np.linalg.norm(cloth.cut - cloth.cut[corner], axis=1)
    empty = far < 0.15
    x[empty, 2] = 0.02 + bow * far[empty] ** 2
    drawn = cover.hung(cloth.at(x), *method.lines_for(cloth, None))
    cord, _ = skin._tube(drawn.cord, 0.002)
    which, shares, hanging = drawn.ties(cord.vertices)
    assert np.abs(shares.sum(1) - 1).max() < 1e-9 and np.abs(shares).max() < 5
    assert np.array_equal(mesh.carry(x, which, shares)[-len(hanging) :], hanging)
    assert np.linalg.norm(hanging - cord.vertices, axis=1).max() < 0.0021  # flat at worst, and nowhere farther off


def test_the_drawn_seam_runs_along_the_piping(cloth):
    eye = camera()
    seen = look(eye, {"pillow": cloth})
    see = method.evidence(eye, "pillow", seen.masks, seen.lines["pillow"], seen.points, np.inf)
    beside = cloth.vertices.copy()
    beside[cloth.front, 2] += 0.004  # about 6 px
    bent = method.Bent(cloth.at(beside), 0.036, see)
    before = cover.hung(bent.shape, *method.lines_for(cloth, None)).shape
    after = cover.hung(cover.laid(bent, eye), *method.lines_for(cloth, None)).shape
    assert method.misses(before, eye, see)["seam_median"] > 3
    assert method.misses(after, eye, see)["seam_median"] < 0.3
    finer = cover.laid(bent, eye, 0.008)
    assert len(finer.a) == round(0.508 / 0.008) + 1 and len(finer.b) == round(0.66 / 0.008) + 1
