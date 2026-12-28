"""The camera's part: a known sensor, matrix, shutter and blur, and whether they come back."""

import cv2
import numpy as np
import pytest

from real2sim.contract import CameraProfile, Refused, geom
from real2sim.crash.hall import response

LIMIT = [0.47, 0.93, 0.85]
COLORS = [[1.15, -0.075, -0.075], [0.0, 1.0, 0.0], [-0.3, 0.0, 1.3]]


def filmed(scene: np.ndarray) -> np.ndarray:
    """Scene light -> the file's own linear light, with its 8 bits."""
    shown = CameraProfile(limit=LIMIT, colors=COLORS).to_display(scene.astype(np.float32))
    return geom.srgb_to_linear(np.round(shown * 255) / 255)


def ramps() -> tuple[np.ndarray, list[np.ndarray]]:
    """Two painted surfaces, one a little warm, one a little cold, from dark to brighter than white."""
    ramp = np.linspace(0.08, 1.1, 300)[None, :].repeat(60, 0)
    warm, cold = ramp[..., None] * [1.03, 1, 0.98], ramp[..., None] * [0.98, 1, 1.03]
    scene = np.concatenate([warm, cold])
    scene += np.random.default_rng(0).normal(0, 0.004, scene.shape)
    first = np.arange(120)[:, None].repeat(300, 1) < 60
    return filmed(scene), [first, ~first]


def test_limits_and_matrix_come_back_from_grey_surfaces():
    light, greys = ramps()
    full = filmed(np.full((1, 3), 30.0))[0]
    limit, colors, miss = response.response(light, greys, full)
    assert miss < 3
    np.testing.assert_allclose(limit, LIMIT, atol=0.05)
    # What counts is the colour that light of any brightness gets
    ours = CameraProfile(limit=limit, colors=colors)
    for scene in ([0.3] * 3, [0.6] * 3, [5.0] * 3, [0.5, 0.21, 0.23], [0.8, 0.6, 0.6]):
        shown = 255 * ours.to_display(np.array([scene], np.float32))
        np.testing.assert_allclose(shown, 255 * geom.linear_to_srgb(filmed(np.array([scene]))), atol=7)


def test_a_file_that_drowns_the_dark():
    camera = CameraProfile(curve=response.curve(0.015))
    np.testing.assert_allclose(camera.to_linear(np.array([0.0, 1.0])), [0.015, 1.0], rtol=1e-6)
    np.testing.assert_allclose(camera.to_display(np.array([0.004, 0.015], np.float32)), 0)
    np.testing.assert_allclose(camera.to_linear(camera.to_display(np.array([0.1, 0.6], np.float32))), [0.1, 0.6], rtol=1e-3)  # fmt: skip
    assert response.curve(0.0) == []


def test_red_things_tell_how_much_red_a_camera_adds():
    """The same make, but set to stronger colours: a red tank is brighter in red than white is."""
    true = CameraProfile(limit=[0.5, 0.92, 0.86], colors=[[1.3, -0.15, -0.15], [0.0, 1.0, 0.0], [-0.3, 0.0, 1.3]])
    chance = np.random.default_rng(2)
    red = chance.uniform(0.2, 1.4, (4000, 1)) * [1.0, 0.12, 0.12]
    grey = chance.uniform(0.05, 1.2, (4000, 1)) * [1.0, 1.0, 1.0]
    file = lambda x: geom.srgb_to_linear(np.round(255 * true.to_display(np.asarray(x, np.float32))) / 255)
    light, full = file(np.concatenate([red, grey])), file([[9.0] * 3])[0]
    limit, colors = response.reddened(COLORS, full, light)
    np.testing.assert_allclose(limit, true.limit, atol=0.02)
    np.testing.assert_allclose(colors, true.colors, atol=0.03)
    limit, colors = response.reddened(COLORS, full, light[4000:])
    assert colors == COLORS and limit[1] == pytest.approx(0.92, abs=0.01)


def test_noise_is_counted_from_black():
    """The same noise in the file, whether its levels are taken for light as they are or through the curve."""
    black, noise = 0.0145, [2e-4, 1e-7]
    light = np.linspace(0.001, 0.8, 50)
    a, b = response.from_black(noise, black)
    np.testing.assert_allclose(a * (black + (1 - black) * light) + b, (1 - black) ** 2 * (noise[0] * light + noise[1]))
    assert response.from_black(noise, 0.0) == noise


def test_without_a_ramp_nothing_is_guessed():
    light, greys = ramps()
    with pytest.raises(Refused, match="no_grey_ramp"):
        response.response(np.full_like(light, 0.6), greys, np.ones(3))


@pytest.mark.parametrize("share", [0.4, 1.0])
def test_the_shutter_comes_back_from_marks_that_move(share: float):
    """A picture of marks runs 5.4 px a frame and comes to rest; every picture is the mean over its exposure."""
    chance, fine = np.random.default_rng(3), 8
    marks = cv2.resize(
        chance.integers(0, 2, (16, 60)).astype(np.float32), (600 * fine, 160), interpolation=cv2.INTER_NEAREST
    )
    marks = cv2.GaussianBlur(0.05 + 0.5 * marks, (0, 0), sigmaX=0.9 * fine, sigmaY=0.9)
    speed = np.concatenate([np.full(14, 5.4), np.linspace(5.4, 0, 10), np.zeros(12)])
    place = np.concatenate([[0], np.cumsum(speed)])
    film = []
    for f in range(len(speed)):
        wide = np.zeros((200, 800 * fine), np.float32)
        while_open = place[f] + speed[f] * share * ((np.arange(16) + 0.5) / 16 - 0.5) + 10
        for x in np.round(while_open * fine).astype(int):
            wide[20:180, x : x + 600 * fine] += marks / 16
        light = cv2.resize(wide, (800, 200), interpolation=cv2.INTER_AREA)
        film.append(np.repeat(np.round(255 * geom.linear_to_srgb(light))[..., None], 3, -1))
    film = np.array(film, np.uint8)
    maps = np.stack([np.float64([[1, 0, x - place[0]], [0, 1, 0]]) for x in place[:-1]])
    mask = np.zeros((200, 800), bool)
    mask[30:170, 30:590] = True
    found, _ = response.shutter(film, maps, range(2, 12, 3), range(27, 35), mask, CameraProfile())
    assert found == pytest.approx(share, abs=0.06)


def test_softness_is_that_of_straight_edges_at_rest():
    big = np.zeros((1600, 1600), np.float32) + 0.08
    big[400:1200, 440:1160] = 0.6
    small = cv2.GaussianBlur(cv2.resize(big, (200, 200), interpolation=cv2.INTER_AREA), (0, 0), 1.1)
    picture = np.repeat(255 * geom.linear_to_srgb(small)[..., None], 3, -1).astype(np.float32)
    corners = np.array([[55.0, 50], [145, 50], [145, 150], [55, 150]])
    lines = [np.array([a, b]) for a, b in zip(corners, np.roll(corners, -1, 0))]
    assert response.softness(picture, lines) == pytest.approx(1.1, abs=0.1)
    assert response.softness(picture, [np.array([[-300.0, 0], [-200, 5]])]) is None
