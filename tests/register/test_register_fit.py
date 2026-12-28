import cv2
import drawn
import numpy as np
import pytest

from real2sim.contract import geom, mesh
from real2sim.register import fit

TRUE = drawn.state()


@pytest.fixture(scope="module")
def picture():
    return fit.Picture(drawn.photo(TRUE), TRUE.size, blur=0.7)


def test_a_block_is_found_from_a_start_beside_it(picture):
    camera, solid = TRUE.view(), TRUE.solid(1)
    pos, quat = TRUE.standing(1)
    start = fit.moved(pos, quat, np.array([0.002, -0.004, 0.001, 0.01, -0.01, 0.04]))
    found = fit.fit_pose(picture, camera, solid, *start)
    sigma = np.sqrt(np.diag(np.linalg.inv(found.info)))
    off = np.r_[found.pos - pos, geom.quat_to_rotvec(geom.quat_mul(found.quat, geom.quat_conj(quat)))]
    outline = found.found.offset[~found.lines.crease]  # a crease lies anywhere in the width of its rounding
    assert found.coverage > 0.95 and np.sqrt(np.nanmean(outline**2)) < 0.15
    assert np.linalg.norm(camera.project(found.pos[None])[0] - camera.project(pos[None])[0]) < 0.1
    assert np.abs(off / sigma).max() < 3


def test_the_drawn_outline_is_that_of_the_rounded_body():
    camera, (pos, quat) = TRUE.view(), TRUE.standing(2)
    lines = fit.draw(TRUE.solid(2), camera, pos, quat, spacing=2)
    fine = mesh.box(TRUE.edges, TRUE.radius, segments=24).vertices @ geom.quat_to_mat(quat).T + pos
    hull = cv2.convexHull(camera.project(fine)[0].astype(np.float32))
    away = [cv2.pointPolygonTest(hull, p, True) for p in lines.pixel[~lines.crease].astype(np.float32).tolist()]
    assert (lines.edge >= len(TRUE.solid(2).edges)).any()  # with its round corners
    assert np.abs(away).max() < 0.03


def test_rows_say_how_the_lines_move():
    camera, (pos, quat) = TRUE.view(), TRUE.standing(0)
    lines = fit.draw(TRUE.solid(0), camera, pos, quat)
    rows = fit.pose_rows(camera, lines, pos, quat)
    for k, h in enumerate(1e-6 * np.eye(6)):
        there, back = (
            camera.project(lines.local @ geom.quat_to_mat(q).T + p)[0]
            for p, q in (fit.moved(pos, quat, h), fit.moved(pos, quat, -h))
        )
        np.testing.assert_allclose(rows[:, k], ((there - back) * lines.normal).sum(1) / 2e-6, rtol=1e-3, atol=1e-2)


def outline(x: float, count: int = 12) -> fit.Lines:
    """An upright line at `x` in a picture 60 px high."""
    zero = np.zeros(count)
    pixel = np.stack([np.full(count, x), np.linspace(15, 45, count)], -1)
    return fit.Lines(np.zeros((count, 3)), np.zeros((count, 3)), pixel, np.tile([1.0, 0], (count, 1)), zero + 1,
                     np.zeros(count, int), np.zeros(count, bool), zero, zero + np.inf, zero)  # fmt: skip


def test_the_edge_of_a_shadow_is_not_taken_for_the_outline():
    """A white side face, its lower part in shadow, on wood: the shadow is the stronger change, but its hue is the same."""
    image = np.empty((60, 200, 3))
    image[:, :96], image[:, 96:100], image[:, 100:] = 0.8, 0.12, drawn.WOOD
    found = fit.search(fit.Picture(image, (200, 60), blur=0.7), outline(97.0), 6.0)
    np.testing.assert_allclose(found.offset, 3.0, atol=0.3)


@pytest.mark.parametrize("smear", [0, 2])
def test_a_bright_thing_is_no_wider_before_black(smear):
    """A colour keeps its hue until it is nearly dark, but the edge lies where the colour changes most, on both of its sides."""
    image = np.full((60, 200, 3), drawn.BLACK)
    image[:, 50:100] = [0.55, 0.38, 0.20]
    picture = fit.Picture(cv2.blur(image, (smear + 1, 1)), (200, 60))
    for left, right in ((99.3, 100.0), (50.6, 50.0)):
        found = fit.search(picture, outline(left), 3.0, beside=2 * picture.spread)
        np.testing.assert_allclose(left + found.offset, right, atol=0.3)


def test_a_line_that_changes_in_brightness_only_counts_less():
    image, lines = np.full((60, 200, 3), 0.8), outline(99.0)
    image[:, 100:] = 0.3
    grey = fit.search(fit.Picture(image, (200, 60)), lines, 3.0)
    image[:, 100:] = drawn.COLORS[1]
    blue = fit.search(fit.Picture(image, (200, 60)), lines, 3.0)
    np.testing.assert_allclose(grey.offset, 1, atol=0.2)
    assert fit.weights(lines, grey).sum() < 0.2 * fit.weights(lines, blue).sum()
