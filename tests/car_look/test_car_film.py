"""Pictures for stickers and wheels, read off the film."""

import numpy as np
from test_car_draft import draft

from real2sim.car.look.draft import disc
from real2sim.car.look.film import chart, sharpened


def test_every_texel_knows_its_place_on_the_car():
    _, made = draft()
    its = made.cut(made.of_group("paint"), *disc([0.08, 0.06, 0], 0.04, along=2))
    made.dress(its, "target", lambda x: (x[:, :2] - [0.04, 0.02]) / 0.08)
    skin = made.skin()
    shown = chart(skin, ["target"], (64, 64))
    v, u = np.nonzero(shown.triangle >= 0)
    place = np.einsum("nk,nkj->nj", shown.shares[v, u], skin.rest[skin.faces[shown.triangle[v, u]]])
    want = np.stack([(u + 0.5) / 64, 1 - (v + 0.5) / 64], 1) * 0.08 + [0.04, 0.02]
    assert np.abs(place[:, :2] - want).max() < 1e-4
    away = np.hypot((np.arange(64) + 0.5) / 64 - 0.5, 0.0)
    assert abs((shown.triangle >= 0).mean() / (np.pi / 4) - 1) < 0.03 and away.max() < 0.5


def test_a_blurred_picture_gets_its_edges_back():
    """The camera will blur it once more when the car is drawn: then it has to look as it did."""
    import cv2

    sharp = np.full((96, 96, 3), 0.8, np.float32)
    sharp[30:60, 40:50] = 0.05
    seen = cv2.GaussianBlur(sharp, (0, 0), 3.0)
    back = sharpened(seen, 3.0)
    assert np.abs(cv2.GaussianBlur(back, (0, 0), 3.0) - seen).max() < 0.02
    slope = lambda x: np.abs(np.diff(x[45, :, 0])).max()
    assert slope(back) > 1.4 * slope(seen)
    assert back.min() >= 0 and back.max() < 0.95
