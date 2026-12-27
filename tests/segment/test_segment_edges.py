import cv2
import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.segment import edges

WOOD, RED, BLUE = (150, 115, 75), (185, 55, 5), (3, 87, 141)


def draw(polygons, size=(200, 160), fine=8):
    """The picture and the true labels (more than half of the pixel) of coloured polygons on wood; the last is in front."""
    light = np.full((size[1] * fine, size[0] * fine, 3), geom.srgb_to_linear(np.array(WOOD) / 255), np.float32)
    label = np.zeros(light.shape[:2], np.uint8)
    for i, (points, color) in enumerate(polygons, 1):
        corners = [np.round(np.array(points) * fine).astype(np.int32)]
        cv2.fillPoly(light, corners, geom.srgb_to_linear(np.array(color) / 255).tolist())
        cv2.fillPoly(label, corners, i)
    picture = cv2.GaussianBlur(cv2.resize(light, size, interpolation=cv2.INTER_AREA), (0, 0), 0.7)
    shares = [cv2.resize((label == i).astype(np.float32), size, interpolation=cv2.INTER_AREA) for i in range(3)]
    return np.round(geom.linear_to_srgb(picture) * 255).astype(np.uint8), np.argmax(shares, 0).astype(np.uint8)


@pytest.fixture(scope="module")
def two_blocks():
    red, blue = [(30, 20), (80, 26), (74, 140), (24, 134)], [(66, 40), (150, 60), (140, 120), (60, 100)]
    return draw([(red, RED), (blue, BLUE)])


def test_an_outline_that_is_two_pixels_off_is_corrected(two_blocks):
    picture, truth = two_blocks
    rough = np.where(cv2.erode((truth == 1).astype(np.uint8), np.ones((5, 5))) > 0, 1, 0)
    rough = np.where(cv2.dilate((truth == 2).astype(np.uint8), np.ones((5, 5))) > 0, 2, rough).astype(np.uint8)
    fixed = edges.sharpen(picture, rough)
    assert (rough != truth).mean() > 0.02
    assert (fixed != truth).mean() < 0.003


def test_sharpen_leaves_a_picture_without_objects_alone(two_blocks):
    picture, truth = two_blocks
    np.testing.assert_array_equal(edges.sharpen(picture, np.zeros_like(truth)), 0)


def test_outlines_follow_the_highest_score_and_have_no_crumbs(two_blocks):
    picture, truth = two_blocks
    signed = [
        cv2.distanceTransform((truth == i).astype(np.uint8), cv2.DIST_L2, 5)
        - cv2.distanceTransform((truth != i).astype(np.uint8), cv2.DIST_L2, 5)
        for i in (1, 2)
    ]
    signed[0][150:153, 180:183] = 5  # a crumb far away
    scores = [cv2.resize(s, (100, 80), interpolation=cv2.INTER_AREA)[None] for s in signed]
    labels = edges.outlines(picture[None], scores)[0]
    for i in (1, 2):
        both, either = ((labels == i) & (truth == i)).sum(), ((labels == i) | (truth == i)).sum()
        assert both / either > 0.97
    assert not labels[145:158, 175:188].any()


def test_where_both_sides_look_alike_the_outline_stays(monkeypatch):
    """Something a little lighter than the wood, one pixel larger than the network thinks: noise would decide pixel by pixel."""
    picture, truth = draw([([(30, 20), (150, 26), (140, 140), (24, 134)], (164, 127, 84))])
    noise = np.random.default_rng(0).normal(0, 4, picture.shape)
    picture = np.clip(picture + noise, 0, 255).astype(np.uint8)
    rough = cv2.erode(truth, np.ones((3, 3), np.uint8))
    np.testing.assert_array_equal(edges.sharpen(picture, rough), cv2.medianBlur(rough, 3))
    monkeypatch.setattr(edges, "ALIKE", 0.0)
    assert (edges.sharpen(picture, rough) != cv2.medianBlur(rough, 3)).sum() > 100


def test_a_thing_too_thin_to_show_its_colour_stays():
    picture, truth = draw([([(20, 20), (23.5, 20), (60, 140), (56.5, 140)], RED)])
    kept = edges.sharpen(picture, truth) == 1
    assert (kept & (truth == 1)).sum() > 0.95 * (truth == 1).sum()
