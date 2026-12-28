"""What is looked at: every view, and the states of it that a person can meet. Each lane adds those of its own view."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from playwright.sync_api import Page

SILENCE = object()


@dataclass(frozen=True)
class State:
    """`path` may name the scene as `{scene}`. `ready` is what has to be on the page before one looks. `answers` stands in for the server, below
    /api/: a value is its JSON, SILENCE is a server that does not answer. `act` brings the page from there into the state."""

    name: str
    path: str
    ready: str
    answers: dict[str, Any] = field(default_factory=dict)
    act: Callable[[Page], None] | None = None


def card(name: str, **changes: Any) -> dict[str, Any]:
    """A scene as `GET /api/scenes` lists it."""
    says = {"en": name, "ko": f"{name} 장면"}
    its = {
        "id": f"{name}-20261228T010203.456Z",
        "title": says,
        "kind": "rigid",
        "state": "ready",
        "made": "2026-12-28T01:02:03+00:00",
    }
    return (
        its
        | {"preview": None, "still": None, "drawn": False, "known": True, "can": ["compare", "move", "lab"]}
        | changes
    )


FITTING = {
    "say": {"en": "Fitting friction and weight to the film", "ko": "미끄러움과 무게를 영상에 맞추는 중"},
    "share": 0.4,
    "seconds_left": 250,
}
BUSY = [
    card("Falling blocks", state="running", job="a", progress=FITTING),
    card("Just begun", state="running", job="b", progress=None),
    card("Ball", state="failed", job="c"),
    card("A name that somebody gave without thinking of how much room there is for it on a phone", known=True),
    card("Trial", known=False),
]

FILM_IS_THERE = ".stage:has(canvas):not(:has(.compare-wait))"


def _begin_quiz(page: Page) -> None:
    page.locator(".compare-ask button").click()
    page.locator(".compare-choice button:not([aria-disabled])").first.wait_for()


def _end_quiz(page: Page) -> None:
    _begin_quiz(page)
    for n in range(10):
        page.locator(".compare-steps", has_text=str(n + 1)).wait_for()
        page.locator(".compare-choice button:not([aria-disabled])").nth(n % 2).click()
    page.locator(".compare-marks").wait_for()


BEGUN = [
    {"id": f"fall-{state}", "title": says, "state": state, "made": f"2026-12-28T0{hour}:02:03.456Z", "picture": picture}
    for hour, (state, picture, says) in enumerate(
        [
            ("ready", "/web/icon.svg", {"en": "fall", "ko": "떨어지는 공"}),
            ("open", "/web/icon.svg", {"en": "IMG_2041", "ko": "IMG_2041"}),
            ("looking", None, {"en": "A video with a long name from a phone", "ko": "휴대폰에서 온 이름이 긴 영상"}),
            ("open", None, {"en": "The oldest", "ko": "가장 오래된 것"}),
        ][::-1]
    )
]

STATES = [
    State("home", "/", ".home-film canvas"),
    State("home-busy", "/", ".home-making", answers={"scenes": BUSY}),
    State("home-begun", "/", ".home-begun", answers={"scenes": [], "drafts": {"drafts": BEGUN}}),
    State(
        "home-libraries",
        "/",
        ".home-foot",
        answers={"scenes": []},
        act=lambda page: page.locator(".home-foot button").click(),
    ),
    State("home-empty", "/", ".drop", answers={"scenes": []}),
    State("home-lost", "/", "[role=alert]", answers={"scenes": SILENCE}),
    State("compare", "/scene/{scene}/compare?t=1.2", FILM_IS_THERE),
    State("compare-beside", "/scene/{scene}/compare?t=1.2&look=beside", FILM_IS_THERE),
    State("compare-difference", "/scene/{scene}/compare?t=1.2&look=difference", FILM_IS_THERE),
    State("compare-lost", "/scene/{scene}/compare?t=1.2", "[role=alert]", answers={"scenes/*/both.mp4": SILENCE}),
    State("compare-quiz", "/scene/{scene}/compare?t=1.2", FILM_IS_THERE, act=_begin_quiz),
    State("compare-score", "/scene/{scene}/compare?t=1.2", FILM_IS_THERE, act=_end_quiz),
    State("move", "/scene/{scene}/move", ".move-stage.ready"),
    State(
        "move-chosen",
        "/scene/{scene}/move",
        ".move-stage.ready",
        act=lambda page: page.locator(".move-things button").nth(2).click(),
    ),
    State("lab", "/scene/{scene}/lab", ".stage"),
    State("make", "/new", "h1"),
    State("nowhere", "/scene", ".nothing"),
    State("parts", "/ui", ".gallery"),
    State("parts-dialog", "/ui", ".gallery", act=lambda page: page.locator("[data-open=dialog]").click()),
    State("parts-panel", "/ui", ".gallery", act=lambda page: page.locator("[data-open=panel]").click()),
]
