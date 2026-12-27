import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from real2sim.points import choose, match


@pytest.fixture(scope="module")
def near(soft):
    """What a tracker says that is half a pixel off, and the truth: {thing: (uv, path, true, shown)}."""
    rng = np.random.default_rng(0)
    said = {}
    for thing in ("sheet", "ball"):
        mask = soft.masks[thing][0]
        uv, _ = choose.places(choose.blur(soft.frames[0], mask, 1.5), mask, 60, 0.05)
        true, shown = soft.follow(thing, uv, 0)
        wrong = gaussian_filter1d(rng.normal(size=true.shape), 4, axis=0)
        said[thing] = uv, true + 0.5 * wrong / wrong.std(), true, shown
    return said


# On a small ball that turns, half of the window's surface is another one soon.
@pytest.mark.parametrize(("thing", "median", "most"), [("sheet", 0.06, 0.25), ("ball", 0.25, 1.1)])
def test_a_tracker_that_is_half_a_pixel_off_is_put_right(soft, near, thing, median, most):
    uv, path, true, shown = near[thing]
    better, doubt, _ = match.sharpen([match.soften(f) for f in soft.frames], soft.masks[thing], uv, 0, path, shown)
    matched = np.isfinite(doubt) & shown
    matched[0] = False
    off = np.linalg.norm(better - true, axis=-1)[matched]
    assert matched.sum() > 0.9 * shown[1:].sum()
    assert np.median(off) < median and np.percentile(off, 95) < most
    sure = doubt[matched] < np.median(doubt[matched])
    assert np.percentile(off[sure], 95) < 0.7 * np.percentile(off[~sure], 95)


def test_light_that_fades_and_slopes_and_a_shadow_that_slides_take_no_place_along(soft):
    mask, rng = soft.masks["card"][0], np.random.default_rng(0)
    uv, _ = choose.places(choose.blur(soft.frames[0], mask, 1.5), mask, 60, 0.05)
    x = np.arange(mask.shape[1])
    frames = np.repeat(soft.frames[:1], 30, 0).astype(float)
    for f in range(30):  # 13 % brighter, a slope, and the edge of a shadow that crosses the card
        shade = (1 + 0.13 * f / 29) * (1 + 0.002 * f * (x - 285) / 40) * np.where(x < 240 + 3 * f, 0.6, 1)
        frames[f] *= cv2.GaussianBlur(shade[None], (0, 0), 2).reshape(1, -1, 1)
    grey = [match.soften(np.clip(f + rng.normal(0, 1, f.shape), 0, 255).astype(np.uint8)) for f in frames]
    path = uv + gaussian_filter1d(rng.normal(0, 0.5, (30, *uv.shape)), 4, axis=0)
    better, doubt, _ = match.sharpen(grey, np.repeat(mask[None], 30, 0), uv, 0, path, np.ones(path.shape[:2], bool))
    off, matched = np.linalg.norm(better - uv, axis=-1), np.isfinite(doubt)
    assert matched.mean() > 0.95
    assert np.median(off[matched]) < 0.04 and np.percentile(off[matched], 95) < 0.2
    dragged = off[matched] > 0.1  # by an edge that lies in the window: then the window says that it does not fit
    assert np.median(doubt[matched][dragged]) > 5 * np.median(doubt[matched][~dragged])
