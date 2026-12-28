"""A sheet of paper on the table: its corners are found to a fraction of a pixel from where somebody has roughly pointed, or without anybody pointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from made_up_sheet import A4, FAR_M, LETTER, SIZE, drawn, focal, lying

from real2sim.contract import media
from real2sim.dashboard.drafts import look, sheet

FREE = np.zeros(SIZE[::-1], bool)  # nothing moves


@pytest.mark.parametrize("turned", [0.1, 0.8, 1.5, 2.4])
def test_the_corners_are_where_the_edges_meet(turned: float) -> None:
    true = lying(turned)
    pointed = true + np.random.default_rng(1).uniform(-8, 8, (4, 2))
    at = sheet.refined(drawn(true), pointed)
    assert np.linalg.norm(at - true, axis=1).max() < 0.3
    assert sheet.laid(at, A4, SIZE) == A4  # the long side comes first, however it runs into the depth
    assert sheet.laid(np.roll(at, 1, 0), A4, SIZE) == A4[::-1]


def test_a_thing_on_the_edge_of_a_sheet_does_no_harm() -> None:
    true = lying(0.3)
    right, bottom = true[2] - 60
    over = np.s_[int(bottom) - 20 : int(bottom) + 60, int(right) - 40 : int(right) + 10]
    assert np.linalg.norm(sheet.refined(drawn(true, on_it=over), true + 5) - true, axis=1).max() < 0.3


def test_where_no_edge_is_seen_nothing_is_made_up() -> None:
    assert sheet.refined(drawn(None), lying(0.3)) is None


@pytest.mark.parametrize("sides", [A4, LETTER])
def test_a_sheet_is_seen_by_itself(sides: tuple[float, float]) -> None:
    true = lying(0.5, sides=sides)
    picture = drawn(true)
    at, kind = sheet.found(picture, (A4, LETTER), FREE)
    near = min(np.linalg.norm(np.roll(at[::way], k, 0) - true, axis=1).max() for way in (1, -1) for k in range(4))
    assert near < 0.3 and kind == sides
    x, y = np.rint(true.mean(0)).astype(int)
    moves = FREE.copy()
    moves[y - 5 : y + 5, x - 5 : x + 5] = True
    assert sheet.found(picture, (A4, LETTER), moves) is None  # it is a thing itself


def test_what_is_no_sheet_is_not_taken_for_one() -> None:
    assert sheet.found(drawn(None), (A4, LETTER), FREE) is None
    square = lying(0.5, sides=(0.2, 0.2))
    assert sheet.found(drawn(square), (A4, LETTER), FREE) is None


def test_the_way_across_that_runs_least_into_the_depth_tells_the_scale() -> None:
    assert sheet.scale(lying(0.0, slope=np.pi / 2), A4) == pytest.approx(FAR_M / focal())  # seen from right above
    assert sheet.scale(lying(0.0), A4) == pytest.approx(FAR_M / focal(), rel=0.2)


def test_whoever_moves_a_corner_that_was_found_has_the_last_word(tmp_path: Path) -> None:
    true, found = lying(0.8), {"size": list(SIZE)}
    media.write_image(tmp_path / "frame-0.jpg", drawn(true))
    pointed = {"of": "A4 paper", "px": (true + 6).tolist(), "m": list(A4), "by": "hand"}
    first = look.on_its_edges(tmp_path, found, pointed, None)
    assert first["by"] == "edges" and np.linalg.norm(first["px"] - true, axis=1).max() < 0.3 and first["m"] == list(A4)
    assert look.on_its_edges(tmp_path, found, pointed | {"px": first["px"]}, first) == first
    moved = pointed | {"px": [[first["px"][0][0] + 5, first["px"][0][1]], *first["px"][1:]]}
    assert look.on_its_edges(tmp_path, found, moved, first) == moved
    far = pointed | {"px": (true + 40).tolist()}
    assert look.on_its_edges(tmp_path, found, far, first) == far  # there are no edges
