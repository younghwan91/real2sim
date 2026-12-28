"""What is looked at: every view, and the states of it that a person can meet. Each lane adds those of its own view."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from made_up_run import SLOW

from real2sim.dashboard.drafts import takes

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
    "say": {"en": "Fitting friction and weight to the film", "ko": "마찰과 무게를 영상에 맞추는 중"},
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

FRICTION = {
    "name": "/pairs/block__support:friction", "kind": "friction", "say": {"en": "Grip", "ko": "마찰"},
    "of": {"en": "block on the table", "ko": "블록과 탁자 사이"}, "unit": "", "value": 0.18, "low": 0.06, "high": 0.54, "least": 0, "most": 5,
    "ends": [{"en": "slippery", "ko": "미끄러움"}, {"en": "grippy", "ko": "뻑뻑함"}],
    "factors": True, "band": [0.15, 0.21], "provenance": "identified", "tells": True, "met": True,
    "under": [{"id": "block", "say": {"en": "block", "ko": "블록"}, "one": {"en": "on the table", "ko": "탁자에서"}}],
}  # fmt: skip


def made_up_range(states: str, **changes: Any) -> dict[str, Any]:
    """A range that is made up: `states` has one letter for each run, d for done, r running, w waiting, f failed, s stopped."""
    names = {"d": "done", "r": "running", "w": "waiting", "f": "failed", "s": "stopped"}
    why = {
        "en": "The simulation became unstable and was given up.",
        "ko": "시뮬레이션이 불안정해져 중간에 그만두었습니다.",
    }
    runs = [
        {"id": f"{k:016x}", "value": round(0.06 * 1.37**k, 3), "state": names[state]}
        | {"far": {"way": 0.004 * (k + 1), "rest": 0.007 * (k + 1)} if state == "d" else None}
        | {"why": why if state == "f" else None, "off": 0.004 * (k + 1) if state == "d" else None}
        | {"tells": [{"en": "Nothing falls over.", "ko": "아무것도 쓰러지지 않습니다."}] if state == "d" else None}
        for k, state in enumerate(states)
    ]
    own = {"id": "f" * 16, "value": 0.18, "state": "waiting", "far": None, "why": None, "tells": None, "off": None}
    its = {
        "id": "e" * 16,
        "scene": "",
        "name": None,
        "vary": FRICTION,
        "changes": {},
        "say": [],
        "tries": runs,
        "own": own,
    }
    its |= {
        "luck": None,
        "luck_to_come": False,
        "strikes": next((run["id"] for run in reversed(runs) if run["state"] == "done"), None),
        "nearest": {"way": None, "rest": None},
        "state": "running",
        "left_s": 7,
    }
    return its | changes


HERE = {"version": "1.0", "libraries": "ready", "language": "en"}
ELSEWHERE = {
    "scene": "", "engine": {"name": "SuperDex", "version": "1.0"}, "price": {"usd": 0.02, "at_most_usd": 0.033, "minutes": 16}, "at_once": 2,
    "pace": None, "original": {"id": "f" * 16, "value": None, "state": "done", "far": None, "why": None}, "engine_changed": True,
    "luck": {"way": 0.001, "rest": 0.002}, "luck_to_come": False, "measured_from": "video", "knobs": [FRICTION], "kept": [],
}  # fmt: skip
# The run that a made-up answer names is nowhere, so it cannot be shown
RENTS = {"tries?scene=*": ELSEWHERE, "tries/f*/*": SILENCE}


def _try_it(page: Page) -> None:
    page.locator(".lab-span + .slider + .spend .button.main").click()
    page.locator(".lab-verdict").wait_for()
    page.locator(".lab-verdict progress").wait_for(state="detached", timeout=60_000)
    page.locator(".lab-strip:visible canvas").nth(2).wait_for()


def _try_the_weight(page: Page) -> None:
    """All blocks heavier or lighter alike: they fall as before."""
    page.locator(".chips label").nth(1).click()
    _try_it(page)


def _when_what_happens(page: Page) -> None:
    _try_it(page)
    page.locator(".lab-fold summary").click()
    page.locator(".lab-facts td").first.wait_for()


def _as_a_table(page: Page) -> None:
    _try_it(page)
    page.locator(".acts [aria-haspopup=menu]").click()
    page.locator(".menu:popover-open button").last.click()


def _back_to_before_a_change(page: Page) -> None:
    rail = page.locator(".transport input[type=range]")
    rail.press("End")
    page.locator(".move-add button").first.click()
    page.locator(".menu:popover-open button").first.click()
    page.locator(".timeline-below.noted").wait_for()
    rail.press("Home")
    page.locator(".transport-own .button.quiet:not(:has(svg))").wait_for()  # to have the change from here on


LAB, ANSWER = "/scene/{scene}/lab", "/scene/{scene}/lab?range=" + "e" * 16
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
            ("ready", "web/icon.svg", {"en": "fall", "ko": "떨어지는 공"}),
            ("open", "web/icon.svg", {"en": "IMG_2041", "ko": "IMG_2041"}),
            ("looking", None, {"en": "A video with a long name from a phone", "ko": "휴대폰에서 온 이름이 긴 영상"}),
            ("open", None, {"en": "The oldest", "ko": "가장 오래된 것"}),
        ][::-1]
    )
]
BEGUN[2] |= {"job": "one", "ended": "failed"}

STATES = [
    State("home", "/", ".home-film canvas"),
    State("home-busy", "/", ".home-making", answers={"scenes": BUSY}),
    State(
        "home-begun", "/", ".home-begun", answers={"scenes": [], "drafts": {"drafts": BEGUN, "works": takes.works()}}
    ),
    State(
        "home-libraries",
        "/",
        ".home-foot",
        answers={"scenes": []},
        act=lambda page: page.locator(".home-foot button").click(),
    ),
    State("home-empty", "/", ".drop", answers={"scenes": []}),
    State("home-lost", "/", "[role=alert]", answers={"scenes": SILENCE}),
    State("parts", "/ui", ".timeline button"),
    State("compare", "/scene/{scene}/compare?t=1.2", FILM_IS_THERE),
    State("compare-beside", "/scene/{scene}/compare?t=1.2&look=beside", FILM_IS_THERE),
    State("compare-difference", "/scene/{scene}/compare?t=1.2&look=difference", FILM_IS_THERE),
    State("compare-slow", f"/scene/{SLOW}/compare?t=0.25", FILM_IS_THERE),
    State("compare-lost", "/scene/{scene}/compare?t=1.2", "[role=alert]", answers={"scenes/*/both.mp4": SILENCE}),
    State("compare-quiz", "/scene/{scene}/compare?t=1.2", FILM_IS_THERE, act=_begin_quiz),
    State("compare-score", "/scene/{scene}/compare?t=1.2", FILM_IS_THERE, act=_end_quiz),
    State("move", "/scene/{scene}/move", ".move-stage.ready"),
    State(
        "move-chosen",
        "/scene/{scene}/move",
        ".move-stage.ready",
        act=lambda page: page.locator(".things button").nth(2).click(),
    ),
    State("move-later", "/scene/{scene}/move", ".move-stage.ready", act=_back_to_before_a_change),
    State("lab", LAB, ".lab-span"),
    State("lab-found", LAB, ".lab-span", act=_try_it),
    State("lab-flat", LAB, ".lab-span", act=_try_the_weight),
    State("lab-facts", LAB, ".lab-span", act=_when_what_happens),
    State("lab-table", LAB, ".lab-span", act=_as_a_table),
    State(
        "lab-going",
        ANSWER,
        ".lab-verdict progress",
        answers={"tries/sweep/*": made_up_range("dddrrwww"), "tries/0*/*": SILENCE},
    ),
    State(
        "lab-broken",
        ANSWER,
        ".lab-verdict",
        answers={"tries/sweep/*": made_up_range("dffssss", state="stopped", left_s=0), "tries/0*/*": SILENCE},
    ),
    State(
        "lab-paid",
        LAB,
        ".lab-span",
        act=lambda page: page.locator(".spend .button.main").click(),
        answers=RENTS | {"here": HERE | {"account": True}},
    ),
    State("lab-poor", LAB, ".note", answers=RENTS | {"here": HERE | {"account": False}}),
    State("lab-lost", LAB, "[role=alert]", answers={"tries?scene=*": SILENCE}),
    State("make", "/new", "h1"),
    State("nowhere", "/scene", ".nothing"),
    State("parts", "/ui", ".gallery"),
    State("parts-dialog", "/ui", ".gallery", act=lambda page: page.locator("[data-open=dialog]").click()),
    State("parts-panel", "/ui", ".gallery", act=lambda page: page.locator("[data-open=panel]").click()),
]
