"""What a film tells about paint, by numbers whose truth is known."""

import numpy as np

from real2sim.car.look import paint
from real2sim.car.look.materials import SPRAY, STOCK, stock
from real2sim.contract import Appearance, CameraProfile


def test_the_paint_is_found_beside_lamps_that_are_mirrored_in_the_wrong_place():
    """Two fifths metallic red under clear coat. In every fifth place the film shows a lamp that the drawing has beside it."""
    random = np.random.default_rng(1)
    chalk, metal = random.uniform(0.6, 1.2, (6000, 1)), random.lognormal(-0.4, 0.6, (6000, 1))
    coat = random.uniform(0, 0.03, (6000, 1))
    color = np.array([0.13, 0.024, 0.048])
    shown = coat + color * (0.6 * chalk + 0.4 * metal) + random.normal(0, 0.002, (6000, 3))
    shown[::5] += random.uniform(0.05, 0.6, (1200, 1))
    found, share, off = paint.mixed(shown, *(np.repeat(x, 3, 1) for x in (chalk, coat, metal)))
    assert np.abs(found - color).max() < 0.004 and abs(share - 0.4) < 0.11 and off < 0.1


def test_a_channel_that_was_full_goes_with_the_others():
    look = Appearance(camera=CameraProfile(limit=[0.47, 0.93, 0.87]))
    held = paint._held(look)
    light = np.array(
        [[[0.47, 0.90, 0.85], [0.47, 0.93, 0.87], [0.2, 0.03, 0.05], [0.47, 0.93, 0.55], [0.46, 0.5, 0.65]]]
    )
    paper, blown, red, yellow, sky = paint._possible(paint._paper(light, np.full((1, 5, 3), 1.09), held))[0]
    assert np.allclose(sky, np.array([0.5, 0.5, 0.65]) / 1.09, atol=0.01)  # a bluish white does not turn pink
    assert np.ptp(paper) < 0.09 and paper.min() > 0.75
    assert np.abs(blown - paint.PAPER).max() < 0.01
    assert np.allclose(red, light[0, 2] / 1.09)
    assert yellow[0] > 0.8 and yellow[2] < 0.55


def test_white_under_more_light_than_computed_stays_white():
    grey, red, black = paint._possible(np.array([[1.02, 1.36, 1.7], [0.6, 0.1, 0.05], [0.0, -0.01, 0.0]]))
    assert (
        np.allclose(grey, np.array([0.6, 0.8, 1.0]) * paint.PAPER)
        and np.allclose(red, [0.6, 0.1, 0.05])
        and black.min() > 0
    )


def test_white_paper_tells_how_bright_the_lamps_are():
    share = np.full((1000, 3), 0.2)
    share[:100] = [1.1, 1.2, 1.19]
    assert abs(paint._brighter(share) * paint.PAPER - 1.2) < 1e-6 and paint._brighter(share[100:]) == 1


def test_what_nobody_saw_goes_on_as_it_is_beside_it():
    picture, known = np.zeros((64, 64, 3), np.float32), np.zeros((64, 64), bool)
    known[:, :20], known[:, 44:] = True, True
    picture[:, :20], picture[:, 44:] = [1.0, 0, 0], [0, 0, 1.0]
    whole = paint._filled(picture, known)
    assert np.array_equal(whole[known], picture[known])
    assert whole[32, 22, 0] > 0.8 and whole[32, 41, 2] > 0.8 and 0.2 < whole[32, 32, 0] < 0.8


def test_every_material_that_another_one_names_is_there():
    made = stock(["paint", "window_front", "spray_green", "sticker_ncap", "seat"])
    named = {n for m in made.values() for n in (m.worn, m.inner) if n}
    assert named <= set(made) and {"car/bare_metal", "car/cracked_glass", "car/paint_inner"} <= set(made)
    assert made["car/spray_green"].base_color == SPRAY["green"] and made["car/sticker_ncap"].base_color == [0.5] * 3
    assert all(max(m.base_color) <= 1 and 0 <= m.roughness <= 1 for m in STOCK.values())
