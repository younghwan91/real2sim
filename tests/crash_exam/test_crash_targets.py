"""Round targets: found by themselves, placed to a few hundredths of a pixel, and followed through a crash whose truth is known."""

from __future__ import annotations

import cv2
import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.crash.exam import targets

PLACES = [(60.3, 40.7, 20.0, 0.1), (130.65, 80.2, 12.0, -0.2), (200.1, 45.45, 15.0, 0.0)]  # x, y, radius, turn


def picture(places: list[tuple[float, float, float, float]], blur: tuple[float, float] = (0.9, 0.9)) -> np.ndarray:
    shown = np.full((120, 260, 3), 70.0)
    for x, y, r, turn in places:
        c, s = r * np.cos(turn), r * np.sin(turn)
        drawn._target(shown, np.array([x, y]), np.array([x + c, y + s]), np.array([x + s, y - c]), fine=8)
    return cv2.GaussianBlur(shown, (0, 0), *blur)[..., 1].astype(np.float32)


def test_targets_are_found_by_themselves_and_nothing_else_is() -> None:
    rng = np.random.default_rng(1)
    shown = picture(PLACES) + rng.normal(0, 3, (120, 260)).astype(np.float32)
    cv2.rectangle(shown, (20, 90), (60, 110), 230, -1)  # a label with corners
    found = targets.find(shown)
    assert len(found) == len(PLACES)
    assert np.allclose([(c.x, c.y) for c in found], [(x, y) for x, y, *_ in PLACES], atol=0.1)
    assert [c.radius for c in found] == pytest.approx([r for *_, r, _ in PLACES], abs=2)  # to where its rim is blurred


@pytest.mark.parametrize("smear", [0.9, 2.0])
def test_a_smeared_target_lies_where_it_was_in_the_middle_of_the_exposure(smear: float) -> None:
    """At 5 px a millisecond a target smears over the whole way of a picture."""
    rng, off = np.random.default_rng(2), []
    for _ in range(12):
        x, y = 60 + rng.random(), 60 + rng.random()
        shown = picture([(x, y, 20.0, 0.05)], (smear, 0.9)) + rng.normal(0, 3, (120, 260)).astype(np.float32)
        its = targets.fit(shown, [targets.Cross(x + 1.2, y - 0.9, 20.0, (0.0, np.pi / 2))])[0]
        off.append([(its.x - x) / its.sigma, (its.y - y) / its.sigma, its.x - x, its.y - y])
    off = np.array(off)
    assert np.abs(off[:, 2:]).max() < 0.06
    assert np.sqrt((off[:, :2] ** 2).mean()) < targets.SAID[0]  # what it says of its error is no less than the error


def test_a_lamp_that_shines_in_one_quarter_does_not_move_it() -> None:
    shown = picture([(60.4, 60.6, 20.0, 0.0)])
    y, x = np.mgrid[:120, :260]
    shown += (90 * np.exp(-(((x - 66) / 3.0) ** 2 + ((y - 52) / 9.0) ** 2) / 2)).astype(np.float32)
    its = targets.find(shown)[0]
    assert np.hypot(its.x - 60.4, its.y - 60.6) < 0.25


def test_the_drawn_film_is_followed_from_end_to_end(crash) -> None:
    """All targets whose sheet stays flat, against where they were drawn."""
    tracks, truth = crash.tracks, []
    for t in tracks.t[::10]:
        middles, _ = drawn.places(crash.car, crash.course, float(crash.impact.since(t)))
        truth.append(crash.camera.project(middles)[0])
    truth = np.array(truth)
    start = tracks.uv[tracks.start[0]]
    at_start = crash.camera.project(
        drawn.places(crash.car, crash.course, float(crash.impact.since(tracks.t[tracks.start[0]])))[0]
    )[0]
    for n in (0, 1, 2, 3, 4, 5, 6, 8):  # the seventh lies where the fender is crushed to a stripe
        column = np.linalg.norm(start - at_start[n], axis=1).argmin()
        off = np.linalg.norm(tracks.uv[::10, column] - truth[:, n], axis=1)
        assert tracks.moves[column] and np.nanmax(off) < 0.25, n
        assert tracks.visible[tracks.t > 0.03, column].all()
