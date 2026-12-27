import numpy as np
import pytest

from real2sim.points import network
from real2sim.points.cowtracker2 import NEAR, together

SIZE = (64, 32)  # what the stand-in for a network takes


def drift(clip: np.ndarray, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Everything moves by (3, 1) px of the small picture per grey level since the first one."""
    assert clip.shape[1:] == (SIZE[1], SIZE[0], 3)
    since = clip[:, 0, 0, 0].astype(float) - clip[0, 0, 0, 0]
    return places + since[:, None, None] * (3, 1), np.full((len(clip), len(places)), 0.9)


def shades(*levels: int) -> np.ndarray:
    return np.array(levels, np.uint8)[:, None, None, None] * np.ones((72, 160, 3), np.uint8)


def test_places_are_followed_both_ways_in_pixels_of_the_clip():
    uv, start = np.array([[20.5, 10.0], [100.0, 60.0], [81.0, 33.0]]), np.array([0, 2, 5])
    path, sure = network.follow(drift, SIZE, shades(0, 1, 2, 3, 4, 5), uv, start, (0, 0, 160, 72))
    want = uv + (np.arange(6)[:, None] - start)[..., None] * (3 * 160 / 64, 1 * 72 / 32)
    np.testing.assert_allclose(path, want, atol=1e-9)
    assert (sure[start, [0, 1, 2]] == 1).all() and sure.min() == 0.9


def test_a_picture_that_repeats_is_shown_once():
    shown = []

    def count(clip, places):
        shown.append(clip[:, 0, 0, 0].tolist())
        return drift(clip, places)

    path, _ = network.follow(
        count, SIZE, shades(7, 7, 7, 8, 9, 9), np.array([[50.0, 30.0]]), np.array([1]), (0, 0, 160, 72)
    )
    assert shown == [[7, 8, 9]]  # from the first copy on, and nothing before it
    np.testing.assert_allclose(path[:, 0, 0], 50 + np.array([0, 0, 0, 1, 2, 2]) * 7.5)


def test_the_network_sees_the_things_and_a_little_around_them():
    masks = np.zeros((4, 72, 160), bool)
    masks[0, 30:40, 40:60] = masks[3, 34:44, 50:70] = True
    x0, y0, x1, y1 = box = network.around(masks, SIZE)
    assert x0 < 40 and x1 > 70 and y0 < 30 and y1 > 44
    assert (x1 - x0) / (y1 - y0) == pytest.approx(2, abs=0.1)
    path, _ = network.follow(drift, SIZE, shades(0, 1), np.array([[45.0, 35.0]]), np.array([0]), box)
    np.testing.assert_allclose(path[1, 0], (45 + 3 * (x1 - x0) / 64, 35 + (y1 - y0) / 32))
    masks[:] = True
    assert network.around(masks, SIZE) == (0, 0, 160, 72)


def test_places_go_through_the_head_with_their_helpers_and_never_too_many():
    places = np.random.default_rng(0).uniform((30, 30), (600, 350), (200, 2))
    helpers = np.stack(np.meshgrid(np.arange(2, 640, 9.0), np.arange(2, 384, 9.0)), -1).reshape(-1, 2)
    calls = together(places, helpers, 500)
    assert sorted(np.concatenate([index[:keep] for index, keep in calls])) == list(range(200))
    for index, keep in calls:
        assert len(index) <= 500 and (index[keep:] >= 200).all()
        near = np.abs(helpers[:, None] - places[index[:keep]]).max(-1).min(1) <= NEAR
        assert set(index[keep:] - 200) == set(np.flatnonzero(near))
