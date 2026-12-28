"""Where the two pictures of the stage lie: as large as they fit, close to each other, and always with the same place in both."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Page

ROOMS = [(1024, 576), (358, 403), (1360, 700), (358, 640), (300, 900)]
SIZES = [(1280, 720), (720, 1280), (640, 640)]
LOOKS = ["over", "beside", "difference"]
CASES = list(itertools.product(LOOKS, ROOMS, SIZES))


@pytest.fixture
def pair(page: Page):
    page.goto("/")

    def call(name: str, *given: Any) -> Any:
        return page.evaluate(
            "async ([name, given]) => (await import('./web/stage/pair.js'))[name](...given)", [name, given]
        )

    return call


def middle(shown: dict[str, Any]) -> tuple[float, float]:
    """The place of the picture, from 0 to 1, in the middle of its pane."""
    pane, whole = shown["pane"], shown["whole"]
    return (
        (pane["x"] + pane["width"] / 2 - whole["x"]) / whole["width"],
        (pane["y"] + pane["height"] / 2 - whole["y"]) / whole["height"],
    )


@pytest.mark.parametrize("zoom", [1, 1.6, 8])
def test_every_pane_is_full_and_inside_the_stage(pair, zoom: float) -> None:
    for look, room, size in CASES:
        shown = pair("laid", look, room, size, {"zoom": zoom, "x": 0.9, "y": 0.2})
        assert len(shown) == (2 if look == "beside" else 1)
        for one in shown:
            pane, whole = one["pane"], one["whole"]
            for start, length, limit in (("x", "width", room[0]), ("y", "height", room[1])):
                assert -0.01 <= pane[start] and pane[start] + pane[length] <= limit + 0.01, (look, room, size)
                assert whole[start] <= pane[start] + 0.01, "a gap before the picture"
                assert whole[start] + whole[length] >= pane[start] + pane[length] - 0.01, "a gap after the picture"
            assert whole["width"] / whole["height"] == pytest.approx(size[0] / size[1])


def test_two_pictures_stand_close_to_each_other_in_the_middle(pair) -> None:
    for (_, room, size), zoom in itertools.product(CASES, (1, 2)):
        first, second = (one["pane"] for one in pair("laid", "beside", room, size, {"zoom": zoom, "x": 0.5, "y": 0.5}))
        gaps = second["x"] - first["x"] - first["width"], second["y"] - first["y"] - first["height"]
        assert max(gaps) == pytest.approx(12)
        for start, length, limit in (("x", "width", room[0]), ("y", "height", room[1])):
            assert first[start] + second[start] + second[length] == pytest.approx(limit), "not in the middle"


def test_two_pictures_lie_so_that_they_are_larger(pair) -> None:
    """Beside each other unless it is a clear gain to lay them below each other."""
    whole = {"zoom": 1, "x": 0.5, "y": 0.5}
    for (_, (width, height), size), gap in itertools.product(CASES, [12]):
        first, second = (one["pane"] for one in pair("laid", "beside", [width, height], size, whole))
        ratio = size[0] / size[1]
        beside, below = min((width - gap) / 2, height * ratio), min(width, (height - gap) / 2 * ratio)
        assert (second["y"] > first["y"]) == (below > 1.1 * beside)
        assert first["width"] == pytest.approx(below if below > 1.1 * beside else beside)


def test_a_pair_needs_no_more_room_than_its_pictures(pair) -> None:
    whole = {"zoom": 1, "x": 0.5, "y": 0.5}
    for _, room, size in CASES:
        snug = pair("snug", room, size)
        assert snug[0] <= room[0] + 0.01 and snug[1] <= room[1] + 0.01
        before, after = pair("laid", "beside", room, size, whole), pair("laid", "beside", snug, size, whole)
        assert after[0]["pane"]["x"] == pytest.approx(0) and after[0]["pane"]["y"] == pytest.approx(0)
        for one, other in zip(before, after, strict=True):
            assert one["pane"]["width"] == pytest.approx(other["pane"]["width"])


def test_which_picture_a_press_means(pair) -> None:
    eye = {"zoom": 1, "x": 0.5, "y": 0.5}
    for _, room, size in CASES:
        for side, one in enumerate(pair("laid", "beside", room, size, eye)):
            pane = one["pane"]
            middle = {"x": pane["x"] + pane["width"] / 2, "y": pane["y"] + pane["height"] / 2}
            assert pair("sideAt", "beside", room, size, eye, middle) == side
        assert pair("sideAt", "beside", room, size, eye, {"x": room[0] / 2, "y": room[1] / 2}) is None, "between them"


def test_both_sides_show_the_same_place(pair) -> None:
    for (_, room, size), zoom, x in itertools.product(CASES, (1, 3), (0.1, 0.7)):
        first, second = pair("laid", "beside", room, size, {"zoom": zoom, "x": x, "y": x})
        assert middle(first) == pytest.approx(middle(second))


def test_what_is_under_the_pointer_stays_there(pair) -> None:
    """In each direction, as long as no edge of the picture stops it."""
    held = 0
    for look, room, size in CASES:
        eye = {"zoom": 2, "x": 0.5, "y": 0.5}
        for side, shown in enumerate(pair("laid", look, room, size, eye)):
            pane, whole = shown["pane"], shown["whole"]
            point = {"x": pane["x"] + 0.4 * pane["width"], "y": pane["y"] + 0.55 * pane["height"]}
            nearer = pair("moved", eye, look, room, size, point | {"factor": 1.5})
            after = pair("laid", look, room, size, nearer)[side]
            assert nearer["zoom"] == 3
            for start, length in (("x", "width"), ("y", "height")):
                hidden_before = after["pane"][start] - after["whole"][start]
                hidden_after = after["whole"][length] - after["pane"][length] - hidden_before
                if min(hidden_before, hidden_after) > 0.01:
                    place, now = ((point[start] - one[start]) / one[length] for one in (whole, after["whole"]))
                    assert now == pytest.approx(place), (look, room, size, side)
                    held += 1
    assert held > len(CASES)


def test_a_pull_takes_the_picture_along_and_ends_at_its_edge(pair) -> None:
    look, room, size = "over", (1024, 576), (1280, 720)
    eye = {"zoom": 2, "x": 0.5, "y": 0.5}
    [before] = pair("laid", look, room, size, eye)
    [after] = pair(
        "laid", look, room, size, pair("moved", eye, look, room, size, {"x": 500, "y": 300, "dx": 40, "dy": -25})
    )
    assert after["whole"]["x"] - before["whole"]["x"] == pytest.approx(40)
    assert after["whole"]["y"] - before["whole"]["y"] == pytest.approx(-25)
    far = pair("moved", eye, look, room, size, {"x": 500, "y": 300, "dx": 5000})
    back = pair("moved", far, look, room, size, {"x": 500, "y": 300, "dx": -10})
    assert pair("laid", look, room, size, far)[0]["whole"]["x"] == pytest.approx(0)
    assert pair("laid", look, room, size, back)[0]["whole"]["x"] == pytest.approx(-10), (
        "a pull beyond the edge is not remembered"
    )


def test_nearer_and_further_have_their_ends(pair) -> None:
    whole = {"zoom": 1, "x": 0.5, "y": 0.5}
    for look, room, size in CASES:
        assert pair("moved", {"zoom": 1.2, "x": 0.4, "y": 0.6}, look, room, size, {"factor": 0}) == pytest.approx(whole)
        assert pair("moved", whole, look, room, size, {"factor": 100})["zoom"] == 8
