"""The hall without the car, from states whose truth is known."""

import cv2
import numpy as np

from real2sim.contract import CameraProfile, geom
from real2sim.crash.hall import cover, plate

SIZE = (160, 240)
CAMERA = CameraProfile()


def hall(seed: int = 0) -> np.ndarray:
    """Scene light of a floor with stains."""
    chance = np.random.default_rng(seed)
    return 0.35 + 0.1 * cv2.GaussianBlur(chance.normal(0, 6, (*SIZE, 3)).astype(np.float32), (0, 0), 3)


def levels(light: np.ndarray, chance: np.random.Generator) -> np.ndarray:
    return (
        np.clip(255 * geom.linear_to_srgb(light) + chance.normal(0, 1.0, light.shape), 0, 255).round().astype(np.uint8)
    )


def test_a_state_is_what_most_free_pictures_show():
    true, chance = hall(), np.random.default_rng(1)
    gain = 1 + 0.03 * np.sin(np.arange(8))
    film, free = [], []
    for f in range(8):
        light, open_ = true * gain[f], np.ones(SIZE, bool)
        light = light.copy()
        light[60:100, 20 * f : 20 * f + 50] = 0.02  # the car, known
        open_[56:104, max(20 * f - 4, 0) : 20 * f + 54] = False
        light[20:30, 30 * f : 30 * f + 25] = 0.9  # a splinter, unknown
        film.append(levels(light, chance)), free.append(open_)
    made = plate.state(np.array(film), range(8), free, gain, CAMERA, np.ones(SIZE))
    seen = made.count > 0
    assert seen.mean() > 0.9
    off = np.abs(made.light - true)[seen]
    assert np.quantile(off, 0.95) < 0.02


def test_what_hangs_below_the_car_is_not_the_hall():
    """In its shade the last rows beside it still show the car; beyond the shade nothing hides them."""
    true, chance, arrives = hall(), np.random.default_rng(1), np.ones(SIZE)
    arrives[:, :120] = 0.1
    light, open_ = true.copy(), np.ones(SIZE, bool)
    open_[:60] = False
    light[:64] = 0.02
    film = np.array([levels(light, chance) for _ in range(8)])
    made = plate.state(film, range(8), [open_] * 8, np.ones(8), CAMERA, arrives)
    assert (
        (made.count[60:66, :118] == 0).all()
        and (made.count[68:, :118] == 8).all()
        and (made.count[60:, 130:] == 8).all()
    )


def test_two_states_give_the_hall_without_the_shade():
    true = hall()
    x = np.linspace(0, 1, SIZE[1])[None, :].repeat(SIZE[0], 0)
    early, late = 1 - 0.4 * (x < 0.7), 1 - 0.4 * (x > 0.3)
    glass = np.zeros(SIZE, bool)
    glass[120:] = True
    lost = 0.06
    states = []
    for share, hidden in ((early, x < 0.15), (late, x > 0.85)):
        light = np.where(glass[..., None], true - lost * (1 - share[..., None]), true * share[..., None])
        states.append(plate.State(light.astype(np.float32), np.where(hidden, 0, 8), share.astype(np.float32)))
    missing = plate.lost(states, glass)
    np.testing.assert_allclose(missing, lost, atol=0.005)
    made, count = plate.together(states, glass, missing)
    assert (count > 0).all()
    np.testing.assert_allclose(made, true, atol=0.012)

    own, shadow = plate.own(made, glass, missing)[..., None], 0.3
    drawn, filmed = made * (own + (1 - own) * shadow), np.where(glass[..., None], true - 0.7 * lost, 0.3 * true)
    inside = np.r_[:116, 124 : SIZE[0]]  # the edge of the glass is soft
    np.testing.assert_allclose(drawn[inside].mean(-1), filmed[inside].mean(-1), atol=0.008)


def test_the_hidden_part_joins_the_seen_one():
    """The other camera sees another white, another black, half the brightness on one side, and a table that is not there."""
    true = hall()
    seen = np.ones(SIZE, bool)
    seen[40:130, 60:180] = False
    floor = np.zeros(SIZE, bool)
    floor[80:] = True
    true[~floor] *= 0.02
    slope = np.linspace(0.8, 1.2, SIZE[1])[None, :, None]
    source = (true * slope / [0.9, 0.8, 1.1] + 0.012).astype(np.float32)
    source[100:110, 100:120] = 1.0  # a lamp, cut at white
    source[90:128, 184:190] = 0.02
    made = plate.hidden(np.where(seen[..., None], true, 0).astype(np.float32), seen, source, floor, [0.9] * 3)
    lamp = np.zeros(SIZE, bool)
    lamp[98:112, 98:122] = True
    np.testing.assert_allclose(made[seen], true[seen], atol=1e-6)
    off = np.abs(made - true)[~seen & ~lamp]
    assert np.median(off) < 0.02 and np.quantile(off, 0.95) < 0.1
    assert (made[102:108, 102:118] >= 0.9).all()


def test_a_dim_curtain_goes_on_where_the_other_camera_sees_black():
    """The curtain hangs over a floor; the car hides the lower half of it and a part of the floor."""
    true = np.full((*SIZE, 3), 0.03, np.float32)
    floor = np.zeros(SIZE, bool)
    floor[110:] = True
    true[floor] = 0.4
    seen = np.ones(SIZE, bool)
    seen[60:140, 60:180] = False
    source = np.where(floor[..., None], true, 0.0).astype(np.float32)
    made = plate.hidden(np.where(seen[..., None], true, 0), seen, source, floor, [0.9] * 3)
    np.testing.assert_allclose(made[62:104, 60:180], 0.03, atol=0.008)
    np.testing.assert_allclose(made[116:138, 60:180], 0.4, atol=0.03)


def test_flicker_is_read_beside_smoke():
    true, chance = hall(), np.random.default_rng(1)
    gain = 1 + 0.05 * np.sin(np.arange(30) / 2)
    gain /= gain[:4].mean()
    film = []
    for f in range(30):
        light = true * gain[f]
        light[:60, :120] += 0.01 * f  # smoke over a quarter of the picture
        film.append(levels(light, chance))
    found = plate.flicker(np.array(film), np.ones(SIZE, bool), range(4), CAMERA)
    np.testing.assert_allclose(found, gain, atol=0.006)


def test_a_cut_channel_of_a_grey_floor_is_as_bright_as_the_others():
    light = np.array([[[0.47, 0.7, 0.72], [0.3, 0.31, 0.3], [0.47, 0.92, 0.9], [0.47, 0.7, 0.72]]], np.float32)
    grey = np.array([[True, True, True, False]])
    made = plate.uncut(light, grey, [0.47, 0.92, 0.9])
    np.testing.assert_allclose(made[0, 0], [0.72, 0.7, 0.72])
    np.testing.assert_allclose(made[0, 1:], light[0, 1:])  # nothing full, all full, not grey


def test_a_line_of_letters_gives_way_to_the_floor():
    true = np.tile(np.linspace(0.2, 0.6, SIZE[0])[:, None, None], (1, SIZE[1], 3)).astype(np.float32)
    printed = true.copy()
    printed[142:150, 20:120:5] = 1.0
    made = plate.without_print(printed, [[10, 138, 130, 154]])
    np.testing.assert_allclose(made, true, atol=0.01)


def test_the_tail_is_followed_and_what_it_leaves_is_free():
    """A textured car of 120 px drives in, stops, and lamps slide over its paint."""
    chance, height, width = np.random.default_rng(4), 200, 420
    marks = cv2.resize(chance.integers(40, 220, (12, 24)).astype(np.uint8), (120, 60), interpolation=cv2.INTER_NEAREST)
    place = np.concatenate([np.arange(0, 80, 4.0), np.full(6, 80.0)])
    film = []
    for f, x in enumerate(place):
        picture = np.full((height, width), 90, np.uint8)
        car = marks.copy()
        car[10:14, (60 - 3 * f) % 100 : (60 - 3 * f) % 100 + 18] = 250
        picture[80:140, 40 + int(x) : 160 + int(x)] = car
        picture[84:136:12, 124:240:12] = picture[85:137:12, 124:240:12] = 255  # mirror images that stay where they are
        film.append(np.repeat(cv2.GaussianBlur(picture, (0, 0), 0.8)[..., None], 3, -1))
    mask = np.zeros((height, width), bool)
    mask[80:140, 40:160] = True
    film, late = np.array(film), 19
    marks = cover.marks(film, np.roll(mask, int(place[late]), 1), late, late - 8, place[late] - place[late - 8])
    ahead, back = cover.way(film, marks, late, len(place) - 1), cover.way(film, marks, late, 0)[::-1]
    np.testing.assert_allclose(ahead[:, 0, 2], place[late:] - place[late], atol=0.5)
    np.testing.assert_allclose(back[:, 0, 2], place[: late + 1] - place[late], atol=0.5)
    maps = cover.way(film, marks - np.float32([place[late], 0]), 0, len(place) - 1)
    free = cover.Outline(mask, tail_end=100, metre=40).passed(maps[-3:])
    assert free[100, :118].all() and not free[100, 125:235].any() and free[170].all() and not free[20].any()
