"""The wall behind a thing that shades it in every frame."""

from __future__ import annotations

import cv2
import numpy as np

from real2sim.contract import geom
from real2sim.plate.background import unshaded


def test_the_wall_without_the_shadow_that_moves_over_it() -> None:
    """A ball goes down in front of a wall, its shadow beside it, with an edge as soft as a lamp a hand wide makes it. Every place is free
    of both at some time, none of the frames is."""
    height, width, count = 480, 640, 48
    y, x = np.mgrid[:height, :width]
    rng = np.random.default_rng(0)
    wall = (
        (0.3 + 0.1 * x / width)[..., None]
        * np.array([1.0, 0.97, 0.94])
        * (1 + 0.02 * rng.standard_normal((height, width, 1)))
    )
    gain = np.linspace(1, 1.1, count).astype(np.float32)
    film, room = np.empty((count, height, width, 3), np.uint8), np.empty((count, height, width), np.uint8)
    for f in range(count):
        middle = 80 + 300 * f / (count - 1)
        ball = (x - 220) ** 2 + (y - middle) ** 2 < 56**2
        shade = 1 - 0.4 * cv2.GaussianBlur(
            ((x - 400) ** 2 + (y - middle - 20) ** 2 < 60**2).astype(np.float32), (0, 0), 6
        )
        picture = np.where(ball[..., None], 0.01, wall * shade[..., None]) * gain[f]
        film[f] = np.round(255 * np.clip(geom.linear_to_srgb(picture), 0, 1))
        room[f] = np.where(cv2.dilate(ball.astype(np.uint8), np.ones((9, 9))) > 0, 0, 255)
    last = (wall * shade[..., None]).astype(np.float32)  # the plate as it comes: without the ball, with its shadow
    before = np.abs(last / wall - 1).mean(-1)
    made = unshaded(last, film, room, gain, np.ones((height, width), bool))
    after = np.abs(cv2.GaussianBlur((made / wall).astype(np.float32), (0, 0), 3) - 1).mean(-1)
    print(
        f"off by {100 * np.percentile(before, 99):.1f} % before, {100 * np.percentile(after, 99):.1f} % after (99 % of the places)"
    )
    assert np.percentile(before, 99) > 0.2
    assert np.percentile(after, 99) < 0.03
