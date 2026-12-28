"""What the first look makes of a film: who moves by himself, who has only rolled in, and what a hand has to do with it."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import made_up_draft
import numpy as np
import pytest

from real2sim.contract import Refused, media
from real2sim.dashboard import notes
from real2sim.dashboard.drafts import ends, look, takes
from real2sim.intake.film import Film

W, H, COUNT, FPS, HIT = 640, 360, 90, 30.0, 40


def film(ball: np.ndarray, arm: np.ndarray | None = None, hit: int = HIT, y: int = 230) -> Film:
    """A ball at these places, and a block that slides on when it is hit, on a table with some grain. `arm`: how far one reaches in from the left."""
    rng = np.random.default_rng(0)
    table = np.full((H, W, 3), (170, 130, 90)) + rng.normal(0, 5, (H, W, 1)).repeat(3, 2)
    pictures = []
    for number, x in enumerate(ball):
        picture = np.clip(table, 0, 255).astype(np.uint8).copy()
        slides = round(40 * min(max(number - hit, 0) / 12, 1))
        cv2.rectangle(picture, (330 + slides, 170), (380 + slides, 250), (30, 90, 150), cv2.FILLED)
        if arm is not None:
            cv2.line(picture, (-40, 240), (round(arm[number]), 225), (214, 164, 138), 34)
        cv2.circle(picture, (round(x), y), 24, (220, 60, 40), cv2.FILLED)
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


def test_what_rolls_in_is_no_turntable_that_was_switched_on_late() -> None:
    """It touches the block on its way, slowly, and leaves the picture on the other side."""
    its = film(np.concatenate([np.full(20, -100), np.arange(-30, 720, 5)]), hit=20 + 68, y=262)
    assert look._begun_late(its, look.find_event(its.small, its.fps)) is None


def test_a_fast_ball_stays_round_where_the_picture_loses_its_pale_side(tmp_path: Path, monkeypatch) -> None:
    small = film(rolls(-30, 20))  # the finder works on a picture half as large as the film
    seen = dataclasses.replace(small, size=(2 * W, 2 * H), frames=small.frames.repeat(2, 1).repeat(2, 2))
    event = look._rolled_in(seen, look.find_event(seen.small, seen.fps))
    half = np.arange(W) > event.things[0].mask.any(0).nonzero()[0].mean()
    monkeypatch.setattr(look.things, "refined", lambda _, mask, bare=None: (mask & half).repeat(2, 0).repeat(2, 1))
    ball = look._pieces(tmp_path, seen, event)[0]
    x0, y0, x1, y1 = ball["box"]
    assert ball["shape"] == "sphere" and x1 - x0 > 80 and y1 - y0 > 80  # of 96 px, and not half of it


COMES, LETS_GO = 14, 32  # the pictures in which a hand brings the ball in, and lets go of it


def by_hand(lets_go: int = LETS_GO) -> Film:
    """It lets go, stays for a moment, and withdraws."""
    ball, number = rolls(-60, COMES), np.arange(COUNT)
    at = float(ball[lets_go]) - 20
    return film(ball, np.where(number <= lets_go, ball - 20, at - 14 * np.maximum(number - lets_go - 3, 0)))


@pytest.fixture
def for_any_things(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    chain = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, chain))


def test_the_ends_of_a_film_tell_what_a_hand_has_brought() -> None:
    seen = by_hand()
    with pytest.raises(Refused, match="sets the things in motion"):
        look.find_event(seen.small, seen.fps)
    event = ends.by_both_ends(seen)
    block, ball = event.things
    assert (block.hidden, block.frame) == (False, 0) and abs(block.first - HIT) <= 2
    assert (ball.hidden, ball.frame) == (True, COUNT - 1) and 1500 < ball.mask.sum() < 2100  # a disc of 24 px has 1810
    assert ends.alone_from(seen.small, ball) == LETS_GO + 2  # in the picture before that one they still touch
    assert event.still[0] == 0 and COMES - 6 <= event.still[1] <= COMES and HIT + 12 <= event.rest[0] < COUNT - 5


def test_nothing_is_told_by_an_end_that_is_not_calm_or_not_without_the_hand() -> None:
    turns = 200 + 100 * np.sin(2 * np.pi * np.arange(COUNT) / 45)
    assert ends.by_both_ends(film(turns)) is None
    stays = np.minimum(rolls(-60, COMES), 120)
    assert ends.by_both_ends(film(rolls(-60, COMES), stays)) is None


def taken_away(ball: np.ndarray, arm: np.ndarray, lies: int, after: int) -> Film:
    """For so many pictures it lies beside the block, then an arm takes it out again, and the film goes on for a while."""
    calm = HIT + 12 + lies
    at = ball[calm - 1]
    comes, goes, over = np.linspace(-20, at - 20, 10), np.linspace(at - 20, -120, 12), np.full(after, -100)
    return film(
        np.concatenate([ball[:calm], np.full(10, at), goes + 20, over]), np.concatenate([arm[:calm], comes, goes, over])
    )


NO_ARM = np.full(COUNT, -100)


@pytest.mark.usefixtures("for_any_things")
@pytest.mark.parametrize(("lies", "after"), [(12, 20), (30, 90)], ids=["soon", "and the film goes on for long"])
def test_what_is_taken_away_after_it_has_come_to_rest_was_seen_lying(lies: int, after: int) -> None:
    its = taken_away(rolls(-30, 20), NO_ARM, lies, after)
    event = look._event(its)
    assert sorted((thing.hidden, thing.fate) for thing in event.things) == [(False, "rests"), (True, "rests")]
    assert HIT + 10 <= event.rest[0] < event.rest[1] - 4 and event.count <= HIT + 12 + lies + 2


@pytest.mark.usefixtures("for_any_things")
def test_what_a_hand_has_brought_it_may_take_away_again() -> None:
    ball, number = rolls(-60, COMES), np.arange(COUNT)
    arm = np.where(number <= LETS_GO, ball - 20, ball[LETS_GO] - 20 - 14 * np.maximum(number - LETS_GO - 3, 0))
    event = ends.by_both_ends(taken_away(ball, arm, 15, 60))
    assert sorted(thing.hidden for thing in event.things) == [False, True] and event.count <= HIT + 12 + 15 + 2


@pytest.mark.usefixtures("for_any_things")
def test_a_calm_moment_before_it_happens_is_not_the_end_of_it() -> None:
    """A hand lays the ball down and goes, comes back and pushes it, and it rolls past the block and out of the picture."""
    lays, waits, back = np.linspace(-60, 150, 14), np.full(24, 150), np.linspace(-120, 130, 6)
    ball = np.concatenate([np.full(14, -100), lays, waits, np.arange(150, 760, 16), np.full(30, 800)])
    arm = np.concatenate([np.full(14, -100), lays - 20, np.linspace(130, -120, 6), np.full(12, -120), back])
    arm = np.concatenate([arm, np.linspace(130, -120, 12), np.full(len(ball) - len(arm) - 12, -120)])
    hit = 14 + 14 + 24 + 10
    event = ends.by_both_ends(film(ball, arm, hit, y=262))
    assert [(thing.hidden, thing.frame) for thing in event.things] == [(False, 0)] and event.end > hit


COMES_IN = [
    np.full(20, -100),
    np.arange(-30, 306, 16),
]  # until it touches the block, and then it goes on in front of it
OFF = [np.arange(420, 720, 20), np.full(20, 800)]


@pytest.mark.usefixtures("for_any_things")
@pytest.mark.parametrize("a_picture", [16, 1.5], ids=["fast", "slowly to the edge"])
def test_what_rolls_through_was_never_seen_lying(a_picture: float) -> None:
    """If it goes on slowly, hardly anything differs from one picture to the next."""
    its = film(np.concatenate([*COMES_IN, np.arange(306, 420, a_picture), *OFF]), hit=41, y=262)
    assert [thing.fate for thing in look._event(its).things if thing.hidden] == ["gone"]


@pytest.mark.usefixtures("for_any_things")
def test_a_hand_may_roll_a_ball_in_where_the_chain_lets_it(tmp_path: Path) -> None:
    media.write_video(tmp_path / "video.mp4", by_hand().frames, FPS, crf=12)
    notes.write(tmp_path / "about.json", {"video": "video.mp4", "name": "hand", "made": "", "job": None})
    look.look(tmp_path)
    found = notes.read(tmp_path / "found.json")
    assert found["refused"] is None and found["changes"] == ["hand"]
    [ball] = [piece for piece in found["pieces"] if piece["comes_later"]]
    assert ball["shape"] == "sphere" and abs(ball["alone"] - LETS_GO) <= 2
