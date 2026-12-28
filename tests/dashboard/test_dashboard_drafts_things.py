"""What the finder or somebody's own box marks becomes an outline on the film and a picture of the thing alone."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.dashboard.drafts import things

W, H = 640, 360
BLOCK = np.s_[100:260, 200:240]


@pytest.fixture(scope="module")
def film() -> np.ndarray:
    """A purple block on a table with some grain."""
    rng = np.random.default_rng(0)
    picture = np.full((H, W, 3), (170, 130, 90), np.uint8)
    picture[BLOCK] = (90, 50, 110)
    return np.clip(picture + rng.normal(0, 3, picture.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def mask() -> np.ndarray:
    """On half the raster, as the finder makes it."""
    small = np.zeros((H // 2, W // 2), bool)
    small[50:130, 100:120] = True
    return small


def test_a_thing_is_cut_out_with_its_outline(film: np.ndarray, mask: np.ndarray) -> None:
    made = things.cut(film, mask)
    np.testing.assert_allclose(made.box, [200, 100, 240, 260], atol=2)
    [line] = made.outline
    assert cv2.contourArea(np.array(line, np.float32)) == pytest.approx(40 * 160, rel=0.05)
    alpha = made.picture[..., 3]
    inside = made.picture[alpha == 255][:, :3]
    assert (alpha == 0).any() and np.abs(inside.mean(0) - (90, 50, 110)).max() < 3
    assert (alpha > 128).sum() == pytest.approx(40 * 160, rel=0.05)


def test_the_picture_of_a_large_thing_stays_small(film: np.ndarray) -> None:
    large = cv2.resize(film, (4 * W, 4 * H))
    made = things.cut(large, np.ones((H, W), bool))
    assert max(made.picture.shape) == things.LARGEST and made.box == [0, 0, 4 * W, 4 * H]


def test_the_box_that_somebody_draws_finds_the_thing_in_it(film: np.ndarray) -> None:
    """The box is drawn as people draw: too large, and not in the middle."""
    found = things.in_box(film, [186, 80, 262, 271])
    true = np.zeros((H, W), bool)
    true[BLOCK] = True
    assert (found & true).sum() / (found | true).sum() > 0.9


def test_a_box_in_which_nothing_stands_out_is_taken_as_it_is(film: np.ndarray) -> None:
    found = things.in_box(film, [400, 100, 480, 180])
    assert found.sum() == 80 * 80 and found[100:180, 400:480].all()


def outline(*corners: tuple[float, float]) -> list[list[list[float]]]:
    return [[list(corner) for corner in corners]]


def test_what_looks_alike_is_taken_for_one_kind() -> None:
    """Three blocks, the last one turned so that it shows two of its sides; a book; a cup as high as the book; and a ball."""
    looks = {
        "a": things.look([100, 100, 140, 260], [], "box"),
        "b": things.look([180, 104, 222, 262], [], "box"),
        "c": things.look([260, 96, 330, 250], outline((260, 106), (300, 96), (330, 240), (290, 250)), "box"),
        "book": things.look([400, 120, 575, 260], outline((400, 120), (545, 120), (575, 250), (415, 260)), "box"),
        "cup": things.look([600, 107, 718, 260], outline((600, 115), (718, 115), (695, 255), (620, 255)), "box"),
        "ball": things.look([750, 160, 850, 260], [], "sphere"),
    }
    assert things.alike(looks) == {"a": "a", "b": "a", "c": "a", "book": "book", "cup": "cup", "ball": "ball"}


def test_what_may_stand_on_something() -> None:
    book, can = [100, 200, 300, 260], [180, 120, 230, 215]
    assert things.stacked({"can": can, "book": book}) == {"can": {"book": True}}
    behind = [180, 120, 230, 201]  # the book hides its foot
    assert things.stacked({"can": behind, "book": book}) == {"can": {"book": False}}
    beside, before = [320, 120, 370, 215], [180, 180, 230, 290]
    assert things.stacked({"can": beside, "book": book}) == things.stacked({"can": before, "book": book}) == {}


def test_a_round_mask_is_a_ball_and_a_long_one_a_box(mask: np.ndarray) -> None:
    row, column = np.mgrid[: H // 2, : W // 2]
    assert things.shape(np.hypot(row - 90, column - 160) < 40) == "sphere"
    assert things.shape(mask) == "box"


def test_a_shadow_on_known_ground_is_no_part_of_the_thing() -> None:
    rng = np.random.default_rng(0)
    bare = np.clip(np.array([150, 110, 70]) + rng.normal(0, 6, (H, W, 1)) + rng.normal(0, 2, (H, W, 3)), 0, 255).astype(
        np.uint8
    )
    row, column = np.mgrid[:H, :W]
    ball, shadow = np.hypot(row - 150, column - 200) < 40, np.hypot((row - 175) * 2, column - 245) < 40
    light = geom.srgb_to_linear(bare.astype(np.float32) / 255)
    light[shadow] *= 0.25
    film = np.rint(geom.linear_to_srgb(light) * 255).astype(np.uint8)
    film[ball] = [220, 120, 30]
    found = things.refined(film, ball | shadow, bare)
    assert (found & ball).sum() > 0.97 * ball.sum() and (found & ~ball).sum() < 0.05 * ball.sum()
    assert things.shape(found) == "sphere"
    assert (things.refined(bare, ball, bare) == ball).all()  # there is nothing: the mask stays as it was
