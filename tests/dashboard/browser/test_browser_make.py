"""A video of one's own in a real browser: every state of the three steps and of a run, and what somebody does with mouse, finger and keys."""

from __future__ import annotations

import json
import signal
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import look
import made_up_draft
import made_up_run
import pytest
from made_up_draft import SAID

from real2sim.dashboard import notes
from real2sim.dashboard.drafts import takes
from real2sim.synth.truth import Truth

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

REFUSED = {"code": "no_lock", "detail": "62% of the drawn lines were found in the picture"}
DARK = {"code": "too_dark", "detail": "even the brightest parts of the picture are nearly black", "of": "film"}
HAND = {
    "code": "hand",
    "detail": "something that comes from the edge of the picture sets the things in motion",
    "of": "event",
}
BALL = {"name": "tennis ball", "material": "tennis ball", "shape": "sphere"}


@dataclass(frozen=True)
class Dashboard:
    address: str
    runs: Path
    going: str  # the run that is on its way
    refused: str
    done: str


@pytest.fixture(scope="module")
def dashboard(truth_domino: Truth, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Dashboard]:
    """A server of its own: a draft for every state, a run on its way, one that was refused, and one that is through."""
    root = tmp_path_factory.mktemp("make")
    runs = root / "runs"

    def draft(name: str, said: dict[str, Any] | None = None, **found: Any) -> Path:
        return made_up_draft.make(runs, truth_domino, name, said, **found)

    def run(name: str, until: str | None, ended: str, **row: Any) -> Path:
        return made_up_draft.run(runs, truth_domino, draft(name, SAID), until, ended, **row)

    for name in ("fresh-0001", "play-0007", "box-0008"):
        draft(name)
    draft("ready-0002", SAID)
    draft("later-0003", SAID, rest=None)
    draft("dark-0004", refused=DARK, pieces=[])
    draft("hand-0005", refused=HAND, pieces=[], still=None, rest=None, event=None)
    draft("balls-0006", SAID | {"what": {block: BALL for block in made_up_draft.BLOCKS}})
    for name in ("line-0009", "guess-0012", "vain-0013"):
        draft(name, {"things": {"right": True}, "what": SAID["what"]})
    draft("round-0011")
    for folder in (draft("round-0010"), runs / "drafts" / "round-0011"):
        found = notes.read(folder / "found.json")
        pieces = [one | {"shape": "sphere"} for one in found["pieces"] if one["id"] in ("driver", "green")]
        notes.write(folder / "found.json", found | {"pieces": pieces})
    going = run("going-000a", "roll", "running", status="running")
    refused = run("refused-000b", "register", "incomplete", status="refused", refusal=REFUSED, cost_usd=0.004)
    done = run("done-000c", None, "done")
    camera = made_up_run.with_own(done, "register.camera") / "camera.json"
    notes.write(camera, notes.read(camera) | {"scale_sigma": 0.1})
    with pytest.MonkeyPatch.context() as patch, made_up_draft.served(root, going.name) as address:
        patch.setattr(takes, "chains", lambda: (takes.RIGID,))  # what the others add is in test_browser_make_several.py
        yield Dashboard(address, runs, going.name, refused.name, done.name)


def press(name: str) -> Callable[[Page], None]:
    return lambda page: page.locator(name).first.click()


STATES: dict[
    str, tuple[str, str, Callable[[Page], None] | None]
] = {  # name -> address, what has to be there, and what is done then
    "begin": ("/new", ".make-begun li", None),
    "refused": ("/new/dark-0004", ".note.bad", None),
    "doubt": ("/new/hand-0005", ".note.bad", None),
    "things": ("/new/fresh-0001", ".make-things button", None),
    "chosen": ("/new/fresh-0001", ".make-things button", press(".make-things button")),
    "drawing": ("/new/fresh-0001", ".make-things button", press(".make-add")),
    "what": ("/new/ready-0002?ask=what", ".make-cuts", None),
    "size": ("/new/ready-0002?ask=size", ".make-edge", None),
    "guess": ("/new/line-0009?ask=size", ".make-edge", press(".make-open .button.quiet >> nth=-1")),
    "ruler": ("/new/line-0009?ask=ruler", ".make-corner", None),
    "starter": ("/new/ready-0002?ask=starter", ".make-cuts", None),
    "ground": ("/new/ready-0002?ask=ground", ".make-few", None),
    "when": ("/new/later-0003?ask=when", ".timeline", None),
    "price": ("/new/ready-0002", ".spend", None),
    "obstacle": ("/new/balls-0006", ".make-open .note", None),
    "ball": ("/new/round-0010", ".note.bad", None),
    "going": ("/job/{going}", ".make-run", None),
    "stopping": ("/job/{going}", ".make-run", press(".make-open .button")),
    "trouble": ("/job/{refused}", ".note.bad", None),
    "done": ("/job/{done}", ".make-open .button.main", None),
}


LOOKS = [
    ("en", 1440, "light"),
    ("ko", 1024, "dark"),
    ("en", 390, "dark"),
    ("ko", 390, "light"),
]  # each width, theme and language with others


@pytest.mark.parametrize("name", STATES)
def test_nothing_is_wrong_with(name: str, browser: Browser, dashboard: Dashboard, pictures: Path) -> None:
    wrong, taken = [], {}
    for language, width, theme in LOOKS:
        with look.opened(browser, dashboard.address, language, width) as (page, errors):
            page.emulate_media(color_scheme=theme)
            _open(page, dashboard, name)
            picture = taken[theme, width] = pictures / f"make-{name}-{language}-{width}-{theme}.png"
            found = look.problems(page, language, picture)
            found += look.sticks_out(page) if width == 390 else look.lost_focus(page) if width == 1440 else []
            wrong += [f"{language} {width} {theme}: {what}" for what in [*found, *errors]]
    look.sheet(taken, pictures / f"make-{name}.jpg")
    assert not wrong, "\n".join(wrong)


def _open(page: Page, dashboard: Dashboard, name: str) -> None:
    path, ready, act = STATES[name]
    page.goto(path.format(**vars(dashboard)))
    page.locator(ready).first.wait_for()
    page.wait_for_load_state("networkidle") if "going" not in path else None
    if act:
        act(page)
    page.wait_for_timeout(300)


@pytest.fixture
def page(browser: Browser, dashboard: Dashboard) -> Iterator[Page]:
    with look.opened(browser, dashboard.address, "en", 1440) as (page, errors):
        yield page
    assert not errors, "\n".join(errors)


@pytest.fixture
def phone(browser: Browser, dashboard: Dashboard) -> Iterator[Page]:
    with look.opened(browser, dashboard.address, "en", 390) as (page, errors):
        yield page
    assert not errors, "\n".join(errors)


def said(dashboard: Dashboard, draft: str) -> dict[str, Any]:
    return json.loads((dashboard.runs / "drafts" / draft / "said.json").read_text())


def names(page: Page) -> list[str]:
    return page.locator(".make-things:not(.small) > button:not(.make-add)").all_inner_texts()


def test_what_is_no_thing_goes_and_comes_back(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/play-0007")
    page.locator(".make-things button", has_text="purple").click()
    page.locator(".make-thing.chosen").wait_for(state="attached")
    page.get_by_role("button", name="Not a thing, take it away").click()
    page.get_by_text("Taken away.").first.wait_for()
    assert names(page) == ["the first to move", *made_up_draft.BLOCKS[1:]]
    page.get_by_role("button", name="Undo").click()
    look.until(page, "document.querySelectorAll('.make-things:not(.small) > button').length === 8")
    page.locator(".make-things button", has_text="purple").click()
    page.locator(".make-things button", has_text="blue").click()
    page.get_by_role("button", name="They are one thing").click()
    look.until(page, "document.querySelectorAll('.make-things:not(.small) > button').length === 7")
    assert {"id": "purple", "pieces": ["purple", "blue"]}.items() <= said(dashboard, "play-0007")["things"]["list"][
        1
    ].items()


@pytest.mark.parametrize("how", ["at once", "mouse", "finger", "keys"])
def test_a_box_is_drawn_around_a_thing(how: str, page: Page, phone: Page, dashboard: Dashboard) -> None:
    page = phone if how == "finger" else page
    page.goto("/new/box-0008")
    page.locator(".make-add").wait_for()
    before = page.locator(".make-things:not(.small) > button").count()
    if how != "at once":  # a mouse need not say first that it is about to draw
        page.locator(".make-add").click()
    board = page.locator(".make-picture > svg").bounding_box()
    corner, other = (
        (board["x"] + x * board["width"], board["y"] + y * board["height"]) for x, y in ((0.2, 0.5), (0.4, 0.8))
    )
    if how in ("mouse", "at once"):
        page.mouse.move(*corner)
        page.mouse.down()
        page.mouse.move(*other, steps=4)
        page.mouse.up()
    elif how == "finger":
        look.swipe(page, page.locator(".make-picture > svg"), across=60, down=50)
    else:
        page.locator(".make-picture > svg").focus()
        for key in ("ArrowLeft", "ArrowLeft", "Shift+ArrowDown", "Shift+ArrowRight"):
            page.keyboard.press(key)
    page.get_by_role("button", name="This is it").click()
    look.until(page, f"document.querySelectorAll('.make-things:not(.small) > button').length === {before + 1}")
    page.get_by_role("heading", name="How does it move?").wait_for()
    drawn = said(dashboard, "box-0008")["things"]["list"][-1]
    assert drawn["id"].startswith("own_") and drawn["picture"].endswith(".png")
    if how in ("mouse", "at once"):
        assert drawn["box"] == pytest.approx([77, 108, 154, 173], abs=2)  # of 384 x 216


def test_a_finger_that_draws_does_not_scroll(phone: Page) -> None:
    phone.goto("/new/fresh-0001")
    phone.locator(".make-add").click()
    before = phone.evaluate("scrollY")
    look.swipe(phone, phone.locator(".make-picture > svg"), down=-80)
    assert phone.evaluate("scrollY") == before


def test_what_cannot_be_made_is_said_at_the_first_question_about_it(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/round-0011")
    page.get_by_text("This looks like a ball, and so far only boxes can be made.").wait_for()
    page.get_by_role("button", name="That is not right").click()
    page.get_by_role("button", name="Yes, these 2").click()
    page.get_by_role("heading", name="What is this?").wait_for()
    assert "Ball" not in page.locator(".make-open .chips").first.inner_text()
    page.get_by_text("Something else").click()
    page.get_by_label("What do you call it?").fill("ball")
    page.keyboard.press("Enter")
    page.locator(".make-open .button.main").click()
    page.get_by_text("So far only boxes can be made").wait_for()
    assert page.get_by_role("heading", name="What is this?").is_visible()  # not one question more, and no price
    assert page.locator(".make-settled.to-come").count() == 0 and page.locator(".spend").count() == 0
    page.get_by_role("link", name="Choose another video").click()
    useless = page.locator(".make-begun", has_text="Cannot be used")
    useless.locator('a[href*="round-0011"]').wait_for()
    assert page.locator('.make-begun a[href*="round-0011"]').count() == 1  # and nowhere among those to go on with


def test_a_phone_shows_at_once_that_a_video_cannot_be_used(phone: Page) -> None:
    """Nobody has to scroll past everything that is all right with it."""
    phone.goto("/new/dark-0004")
    phone.get_by_role("link", name="Choose another video").wait_for()
    another = phone.get_by_role("link", name="Choose another video").bounding_box()
    assert another["y"] + another["height"] < phone.locator(".make-checks").bounding_box()["y"] < 844


def test_nobody_is_stuck_who_cannot_measure(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/guess-0012")
    page.get_by_role("heading", name="How large is one of them?").wait_for()
    page.get_by_role("button", name="I cannot measure it").click()
    page.get_by_text("This is a guess: as large as a Jenga block, which looks most like it.").wait_for()
    page.locator(".make-open .button.main").click()
    page.get_by_role("heading", name="What sets it all going?").wait_for()
    assert page.get_by_role("button", name="7.5 × 2.5 × 1.5 cm, a guess").is_visible()
    assert said(dashboard, "guess-0012")["size"]["purple"]["by"] == "usual"


def test_a_scene_whose_sizes_were_guessed_says_so(page: Page, dashboard: Dashboard) -> None:
    page.goto(f"/scene/{dashboard.done}/compare")
    page.get_by_text("The sizes here are a guess, for nobody measured a thing in this scene.").wait_for()


def test_who_finds_nothing_of_known_size_goes_on_with_a_guess(page: Page) -> None:
    page.goto("/new/vain-0013")
    page.get_by_role("button", name="I cannot measure it").click()
    page.get_by_role("button", name="Something of known size lies beside it").click()
    page.get_by_text("Nothing like that").click()
    page.locator(".make-open .button.main").click()
    page.get_by_text("This is a guess: as large as a Jenga block").wait_for()
    page.locator(".make-open .button.main").click()
    page.get_by_role("heading", name="What sets it all going?").wait_for()


def test_a_line_of_known_length_fills_the_size_in(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/line-0009?ask=size")
    page.get_by_role("button", name="I cannot measure it").click()
    page.get_by_role("button", name="Something of known size lies beside it").click()
    page.get_by_text("Bank card, long side").click()
    page.locator(".make-end").first.wait_for()  # a line, and no longer the corners of a sheet of paper
    page.locator(".make-open .button.main").click()
    page.get_by_text("Estimated from what you pointed at").wait_for()
    edges = [
        float(value) for value in page.locator(".make-edge input").evaluate_all("(all) => all.map((one) => one.value)")
    ]
    assert edges == sorted(edges, reverse=True) and edges[0] > 0.5
    page.locator(".make-open .button.main").click()
    page.get_by_role("heading", name="What sets it all going?").wait_for()
    assert said(dashboard, "line-0009")["size"]["purple"]["size_m"] == pytest.approx(
        [e / 100 for e in edges[::-1]], abs=1e-4
    )


def test_a_refusal_leads_back_to_its_answer(page: Page, dashboard: Dashboard) -> None:
    page.goto(f"/job/{dashboard.refused}")
    page.get_by_role("link", name="Change that answer").click()
    page.get_by_role("heading", name="How large is one of them?").wait_for()
    assert page.locator(".make-edge input").first.input_value() == "7.5"


def test_the_moments_are_found_in_the_video(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/later-0003?ask=when")
    rail = page.get_by_role("slider", name="Time")
    rail.focus()
    for _ in range(3):
        page.keyboard.press("ArrowRight")
    page.get_by_role("button", name="Here").first.click()
    page.keyboard.press("Tab")
    rail.focus()
    page.keyboard.press("End")
    page.keyboard.press("PageDown")
    page.get_by_role("button", name="Here").last.click()
    page.locator(".make-open .button.main").click()
    page.get_by_text(
        "The things begin to move at once"
    ).wait_for()  # three pictures are too few, and nothing is asked behind that
    assert page.locator(".spend").count() == 0
    rail.focus()
    page.keyboard.press("Home")
    for _ in range(7):
        page.keyboard.press("ArrowRight")
    page.get_by_role("button", name="Here").first.click()
    page.locator(".make-open .button.main").click()
    page.locator(".spend").wait_for()
    when = said(dashboard, "later-0003")["when"]
    assert when["still"] == 7 and 45 < when["rest"] < 60


def _press_stop(page: Page, dashboard: Dashboard) -> None:
    page.goto(f"/job/{dashboard.going}")
    page.locator(".make-open .button").click()
    page.get_by_role("dialog").get_by_role("button", name="Stop").click()
    look.until(page, "!history.state?.layer")  # a layer closes by going back, and nothing may come in its way


def test_a_run_that_is_stopped_says_so_until_it_has_ended(page: Page, dashboard: Dashboard) -> None:
    job = dashboard.runs / dashboard.going / "job.json"
    asked = json.loads(job.read_text())
    with subprocess.Popen(["sleep", "60"]) as run:
        job.write_text(json.dumps(asked | {"pid": run.pid}))
        _press_stop(page, dashboard)
        page.get_by_role("heading", name="Stopping").wait_for()
        assert run.wait(5) == -signal.SIGTERM
    page.reload()  # its containers are still being given back
    page.get_by_role("heading", name="Stopping").wait_for()
    assert page.locator(".make-open .button").count() == 0
    (dashboard.runs / dashboard.going / "stopped.json").unlink()
    job.write_text(json.dumps(asked))


def test_a_stop_that_is_refused_is_said(browser: Browser, dashboard: Dashboard) -> None:
    words = {"en": "Open the address that the dashboard printed.", "ko": "대시보드를 시작했을 때 나온 주소로 여세요."}
    with look.opened(browser, dashboard.address, "en", 1440) as (page, errors):
        page.route("**/stop", lambda route: route.fulfill(status=403, json={"code": "locked", "say": words}))
        _press_stop(page, dashboard)
        page.get_by_text("this could not stop it").wait_for()
        page.get_by_text("Open the address").wait_for()
        page.get_by_role("button", name="Stop").wait_for()
        assert all("403" in error for error in errors), "Chromium says itself that the server refused, Firefox does not"


@pytest.mark.parametrize("leaves", [True, False], ids=["leaves", "stays"])
@pytest.mark.parametrize("name", ["IMG_2041.MOV", "blocks.mp4"])
def test_a_video_goes_in_and_pulls_nobody_away(page: Page, name: str, leaves: bool) -> None:
    coming: list[Route] = []
    page.route("**/api/drafts?name=*", lambda route: coming.append(route))
    video = {"name": name, "mimeType": "" if name.endswith("MOV") else "video/mp4", "buffer": b"a film"}
    page.goto("/new")
    page.locator(".drop input").set_input_files(files=[video])
    page.get_by_text("Sending the video").wait_for()
    if leaves:
        page.locator(".top-home").click()
        page.wait_for_url("**/")
    coming.pop().fulfill(status=201, json={"id": "fresh-0001"})
    page.wait_for_timeout(300)
    assert page.url.endswith("/" if leaves else "/new/fresh-0001")


def test_where_nothing_was_found_one_begins_to_draw(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/hand-0005")
    page.get_by_role("button", name="Mark the things myself").click()
    page.get_by_role("heading", name="Draw a box around it").wait_for()
    assert page.locator(".make-drawn").count() == 1


def test_a_refused_video_can_be_played(page: Page, dashboard: Dashboard) -> None:
    page.goto("/new/dark-0004")
    page.locator(".make-played").wait_for()
    look.until(page, "document.querySelector('.make-played').readyState >= 1", seconds=20)
    assert page.locator(".make-played").evaluate("(video) => video.duration") == pytest.approx(2, abs=0.1)


def test_the_example_runs_to_its_end_by_itself(page: Page, dashboard: Dashboard) -> None:
    drawn = json.loads(page.request.get("api/drafts/ready-0002").body()) | {"id": "example-00aa", "example": True}
    asked: list[dict[str, Any]] = []

    def begin(route: Route) -> None:
        asked.append(route.request.post_data_json)
        route.fulfill(status=201, json={"id": dashboard.done})

    page.route("**/api/drafts/example-00aa", lambda route: route.fulfill(json=drawn))
    page.route("**/api/jobs", begin)
    page.goto("/new/example-00aa")
    page.wait_for_url(f"**/job/{dashboard.done}")
    page.get_by_role("link", name="Look at it").wait_for()
    assert asked == [{"draft": "example-00aa", "at_most_usd": 0}]
    page.goto("/new/example-00aa?ask=size")  # and whoever comes back to its answers starts nothing
    page.get_by_role("heading", name="How large is one of them?").wait_for()
    assert len(asked) == 1
