"""What the finder or somebody's own box marks becomes an outline on the film and a picture of the thing alone."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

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


# three blocks, the last one turned so that it shows two of its sides, and a book
BOXES = {"a": [100, 100, 140, 260], "b": [180, 104, 222, 262], "c": [260, 96, 330, 250], "book": [400, 200, 600, 260]}


def test_what_looks_alike_is_taken_for_one_kind() -> None:
    assert things.alike(BOXES) == {"a": "a", "b": "a", "c": "a", "book": "book"}


def test_a_round_mask_is_a_ball_and_a_long_one_a_box(mask: np.ndarray) -> None:
    row, column = np.mgrid[: H // 2, : W // 2]
    assert things.shape(np.hypot(row - 90, column - 160) < 40) == "sphere"
    assert things.shape(mask) == "box"
