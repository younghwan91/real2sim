"""What the first look makes of a film: who moves by himself, and who has only rolled in."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from real2sim.dashboard.drafts import look
from real2sim.intake.film import Film

W, H, COUNT, FPS, HIT = 640, 360, 90, 30.0, 40


def film(ball: np.ndarray) -> Film:
    """A ball at these places, and a block that slides on when it is hit, on a table with some grain."""
    rng = np.random.default_rng(0)
    table = np.full((H, W, 3), (170, 130, 90)) + rng.normal(0, 5, (H, W, 1)).repeat(3, 2)
    pictures = []
    for number, x in enumerate(ball):
        picture = np.clip(table, 0, 255).astype(np.uint8).copy()
        slides = round(40 * min(max(number - HIT, 0) / 12, 1))
        cv2.rectangle(picture, (330 + slides, 170), (380 + slides, 250), (30, 90, 150), cv2.FILLED)
        cv2.circle(picture, (round(x), 230), 24, (220, 60, 40), cv2.FILLED)
        pictures.append(np.clip(picture + rng.normal(0, 1.5, picture.shape), 0, 255).astype(np.uint8))
    frames = np.stack(pictures)
    return Film(Path("ball.mp4"), (W, H), FPS, 0, frames, frames, {}, [])


def seen(film: Film) -> list[tuple[str, bool]]:
    event = look._rolled_in(film, look.find_event(film.small, film.fps))
    return [(thing.role, thing.hidden) for thing in event.things]


def rolls(begin: float, first: int = 0) -> np.ndarray:
    """From `begin` to the block, and it stays there."""
    way = np.interp(np.arange(COUNT), [first, HIT], [begin, 300])
    return np.where(np.arange(COUNT) < first, -100, way)


@pytest.mark.parametrize(
    ("ball", "comes_in"),
    [(rolls(100), False), (rolls(-30, 1), True), (rolls(-30, 20), True)],
    ids=["there", "at once", "later"],
)
def test_a_ball_that_comes_to_rest_was_moved_by_no_motor(ball: np.ndarray, comes_in: bool) -> None:
    assert seen(film(ball)) == [("dynamic", comes_in), ("dynamic", False)]


def test_what_goes_on_until_the_end_is_moved_by_something() -> None:
    turns = 200 + 100 * np.sin(2 * np.pi * (np.arange(COUNT) - HIT + 11.25) / 45)
    assert seen(film(turns))[0] == ("driver", False)
