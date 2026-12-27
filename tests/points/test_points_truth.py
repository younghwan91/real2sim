import cv2
import numpy as np
import pytest
from points_truth import FRAMES, SIZE, Film

from real2sim.contract import Clip, Masks, geom


def dotted(x: float, y: float, wide: float, high: float) -> np.ndarray:
    """A dark print with one soft bright dot."""
    rows, cols = np.mgrid[0:480, 0:640]
    dot = np.exp(-(((cols + 0.5 - 640 * x) / wide) ** 2 + ((rows + 0.5 - 480 * y) / high) ** 2) / 2)
    return (0.02 + 0.7 * dot[..., None] * np.ones(3)).astype(np.float32)


@pytest.fixture(scope="module")
def dots():
    return Film(seed=1, frames=40, noise=0, prints={"sheet": dotted(0.35, 0.8, 8, 8), "ball": dotted(0.66, 0.45, 5, 7)})


# On the ball the middle of the dot is itself seen up to 0.15 px beside its place, to the other side once it turns away.
@pytest.mark.parametrize(("name", "most"), [("sheet", 0.2), ("ball", 0.35)])
def test_a_dot_of_the_print_is_seen_where_the_truth_says(dots, name, most):
    grid = np.stack(np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5), -1)
    inside = np.stack([cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) for mask in dots.masks[name]])  # no wall in it
    light = geom.srgb_to_linear(dots.frames[..., 0] / 255) * inside
    bright = np.where(light > 0.2 * light.max((1, 2), keepdims=True), light, 0)
    seen = np.einsum("fhw,hwc->fc", bright, grid) / bright.sum((1, 2))[:, None]
    around = seen[0] + 7 * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    path, shown = dots.follow(name, around, 0)
    away = np.linalg.norm(seen - path[:, 0], axis=1)[shown.all(1)]
    assert np.linalg.norm(path[:, 0] - path[0, 0], axis=1).max() > 8  # it does move
    assert len(away) > 30
    assert away.max() < most, away.round(3)


@pytest.mark.parametrize("name", ["card", "sheet", "ball"])
def test_what_a_pixel_shows_is_what_the_truth_puts_there(soft, name):
    for start in (0, 23, 59):
        rows, cols = np.nonzero(soft.masks[name][start])
        uv = np.stack([cols, rows], -1)[::97] + 0.5
        path, shown = soft.follow(name, uv, start)
        on = np.isfinite(path[start, :, 0])  # all but some at the very edge
        assert on.mean() > 0.95
        np.testing.assert_allclose(path[start, on], uv[on], atol=2e-3)
        assert shown[start, on].mean() > (0.95 if start == 59 else 0.6)  # the bar is gone by then


def test_the_card_never_moves_and_the_bar_hides_it(soft):
    uv = np.array([[285.0, 40.0], [300.5, 52.25]])
    path, shown = soft.follow("card", uv, 7)
    np.testing.assert_allclose(path, np.broadcast_to(uv, path.shape), atol=1e-3)
    assert shown[0].all() and shown[-1].all() and not shown.all()
    assert np.isnan(soft.follow("ball", [[60, 80]], 0)[0]).all()  # that is on the sheet


def test_the_film_is_a_clip_with_masks(soft, soft_inputs):
    clip, masks = Clip.load(soft_inputs["clip"]), Masks.load(soft_inputs["masks"])
    assert len(clip) == FRAMES and clip.size == SIZE and masks.ids("dynamic") == ["sheet", "ball"]
    assert np.abs(clip.read().astype(int) - soft.frames).mean() < 3  # what the codec does
    assert not (soft.masks["ball"] & soft.masks["sheet"]).any()
