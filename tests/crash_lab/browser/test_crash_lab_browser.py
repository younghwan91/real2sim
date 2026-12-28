"""The page in a real browser, with the car of a few plates, or with the page that $CRASH_LAB_PAGE names. Left out where Playwright is missing:

    uv sync --all-extras --group browser && uv run playwright install chromium-headless-shell
    uv run pytest -q tests/crash_lab/browser

The pictures lie in .cache/browser afterwards.
"""

from __future__ import annotations

import functools
import http.server
import io
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from real2sim.contract import Camera, Clip, Impact, Quantity, media
from real2sim.crash.lab import film
from real2sim.crash.lab import page as writer
from real2sim.crash.lab.__main__ import Quiet
from real2sim.crash.lab.library import build
from real2sim.crash.lab.types import Setting

playwright = pytest.importorskip("playwright.sync_api")
PICTURES = Path(__file__).parents[3] / ".cache" / "browser"
WHOLE = "!document.querySelector('.lab-wait')"
SIZES = {"desk": (1440, 900), "phone": (390, 844), "narrow": (360, 740)}


def filmed(folder: Path, impact: Impact) -> dict:
    """A film from the side, green until 20 ms after the touch and blue from then on."""
    pictures = np.zeros((60, 64, 96, 3), np.uint8)
    pictures[:24, ..., 1] = pictures[24:, ..., 2] = 200
    media.write_video(folder / "film.mp4", pictures, 30)
    clip = Clip(video=folder / "film.mp4", size=(96, 64), t=np.arange(60) / 1000)
    beside = np.eye(4)
    beside[:3, :3], beside[:3, 3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [-2.0, -6.0, 0.7]
    lens = np.array([[96.0, 0, 48], [0, 96.0, 32], [0, 0, 1]])
    camera = Camera((96, 64), lens, beside, clip.t[:5], scale_anchor="a test", metric=True)
    touch = Quantity(0.004, "s", 0.0, 0.0, 1.0, "measured", "a test")
    (folder / "data").mkdir()
    return film.write(folder / "data", "film", clip, camera, replace(impact, touch_s=touch)) | {"test": "15.0"}


@pytest.fixture(scope="module")
def served(car, crash, tmp_path_factory) -> Iterator[Callable[..., str]]:
    """The address of a page: of a folder, or of these runs. `measured`: on the real car of the film."""
    servers = []

    def at(its: dict | str, measured: dict | None = None) -> str:
        folder = its if isinstance(its, str) else tmp_path_factory.mktemp("page")
        if not isinstance(its, str):
            tests = [
                {
                    **asdict(Setting(speed, 1.0, "wall", 1.0, 1200.0)),
                    "id": str(speed),
                    "sealed": not its,
                    "measured": its,
                }
                for speed, its in ((15.0, measured), (11.0, None))
            ]
            about = {"tests": tests, "credit": ["a car of plates"], "film": filmed(folder, crash(15.0)[0])}
            writer.write(folder, car, build(car, its), about)
        servers.append(http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=folder)))
        threading.Thread(target=servers[-1].serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{servers[-1].server_address[1]}/"

    yield at
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def address(digested, served) -> str:
    several = {
        "film": digested(15.0),
        "fast": digested(22.0),
        "narrow": digested(15.0, 0.4),
        "narrow-fast": digested(22.0, 0.4),
    }
    return served(os.environ.get("CRASH_LAB_PAGE") or several)


@pytest.fixture(scope="module")
def browser() -> Iterator[playwright.Browser]:
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        yield browser
        browser.close()


@pytest.fixture
def opened(browser, address):
    """A page in a window of some size and language, whole; whatever it reports as an error fails the test."""
    contexts, errors = [], []

    def go(size: str = "desk", asked: str = "", locale: str = "en-US", theme: str = "light", at: str = address):
        wide, high = SIZES[size]
        touched = size != "desk"
        context = browser.new_context(
            viewport={"width": wide, "height": high},
            locale=locale,
            color_scheme=theme,
            is_mobile=touched,
            has_touch=touched,
            reduced_motion="reduce",
        )
        context.set_default_timeout(120_000)  # a processor draws the real car in seconds
        contexts.append(context)
        page = context.new_page()
        page.on("console", lambda said: said.type == "error" and errors.append(said.text))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(at + asked)
        page.wait_for_function(WHOLE)
        stand_at(page, 0.05)
        return page

    yield go
    for context in contexts:
        context.close()
    assert not errors, "\n".join(errors)


def stand_at(page, t: float) -> None:
    page.evaluate(f"import('./state.js').then((s) => {{ s.playing.value = false; s.at.value = {t}; }})")
    settle(page)


def settle(page) -> None:
    page.evaluate(
        "new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 60))))"
    )


def car_of(page) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(page.locator(".lab-car").screenshot())).convert("RGB")).astype(int)


def red(picture: np.ndarray) -> float:
    return float(((picture[..., 0] > 50) & (picture[..., 0] > 2 * picture[..., 1:].max(-1))).mean())


def test_the_car_is_on_its_stage(opened):
    page = opened()
    assert red(car_of(page)) > 0.005
    assert page.locator(".lab-numbers dd b").count() == 4


def test_the_speed_slider_crumples_the_car_and_says_what_comes_of_it(opened):
    page = opened()
    before = car_of(page)
    slider = page.get_by_role("slider", name="Speed")
    slider.fill(str(float(slider.get_attribute("max")) - 4))
    settle(page)
    assert np.abs(car_of(page) - before).mean() > 0.3
    assert "pushed in" in page.locator(".lab-said").inner_text()


def test_it_can_be_turned_taken_apart_and_cut_open(opened):
    page = opened()
    before = car_of(page)
    page.locator(".lab-car").press("ArrowLeft")
    settle(page)
    turned = car_of(page)
    assert np.abs(turned - before).mean() > 0.3
    page.get_by_role("slider", name="Take apart").fill("3")
    settle(page)
    assert red(car_of(page)) < 0.3 * red(turned)


def test_far_from_all_runs_it_does_not_know(opened):
    page = opened(asked="?speed=99")
    assert page.locator(".lab-numbers dd b").all_inner_texts() == ["?"] * 4


STRIP = """async (slider) => {
  const { known, set } = await import('./state.js');
  const drawn = slider.parentElement.querySelector('.known').getAttribute('style');
  const colours = [...drawn.matchAll(/accent\\) (\\d+)%/g)].map((found) => Number(found[1]));
  return colours.map((sure, i) => {
    set({ speed_mps: (Number(slider.min) + ((slider.max - slider.min) * i) / (colours.length - 1)) / 3.6 });
    return [sure > 0, known() !== 'unknown'];
  });
}"""


@pytest.mark.parametrize("overlap", [100, 70, 55])
def test_the_strip_under_a_slider_has_no_colour_where_the_page_does_not_know(opened, overlap):
    slider = opened(asked=f"?speed=60&overlap={overlap}").get_by_role("slider", name="Speed")
    coloured, known = np.array(slider.evaluate(STRIP)).T
    assert len(known) > 8 and coloured.tolist() == known.tolist()


CORNERS = """import('./state.js').then(({ open }) => {
  const [piece] = open.value.pieces;
  const start = piece.starts[piece.moves[0].gone[0]];
  return new Set(piece.solid.geometry.index.array.slice(start, start + 3)).size;
})"""


def test_an_element_that_broke_away_is_gone_from_then_on(opened, digested, served):
    page = opened(at=served({"film": digested(15.0)}))  # it breaks after 20 ms
    seen = {}
    for t in (0.05, 0.0, 0.03):
        stand_at(page, t)
        seen[t] = page.evaluate(CORNERS)
    assert seen == {0.05: 1, 0.0: 3, 0.03: 1}


def test_a_computed_number_is_as_wide_as_two_readings_of_the_car_differ(opened, digested, served):
    film = replace(digested(15.0), engine="an engine@tests")
    harder = replace(film, curves=film.curves | {"decel": np.float32(1.1) * film.curves["decel"]})
    page = opened(at=served({"film": film, "read otherwise": harder}))
    pushed, hardest, *_ = page.locator(".lab-numbers dd button").all_inner_texts()
    most = film.curves["decel"].max() / 9.81
    assert "".join(hardest.split()) == f"{most:.0f}g\u00b1{0.1 * most:.0f}" and "\u00b1" not in pushed
    assert page.locator(".lab-sure").inner_text().endswith("what another reading of the car's model changes")


def test_beside_the_real_car_it_says_how_far_the_front_gives_way_and_springs_back(opened, digested, served):
    """A cabin that goes nearly as far may still belong to a front that stands out again."""
    film = {"film": digested(15.0)}
    said = []
    for shorter in (0.3, 0.41):
        measured = {"shorter": [shorter, 0.42], "way": [0.47, 0.5], "source": "a test"}  # computed, real
        page = opened(at=served(film, measured))
        said.append(page.locator(".panel", has=page.locator(".against")).inner_text())
    assert all("gives way 6% less" in text for text in said)
    assert ["springs back 17 cm, the real one's 8 cm" in text for text in said] == [True, False]


def test_the_steel_slider_says_that_its_answer_is_rough(opened, digested, served):
    made_up = {"film": digested(15.0), "steel": digested(15.0, 1.0, 1.25)}
    computed = {name: replace(its, engine="an engine@tests") for name, its in made_up.items()}
    said = [opened(at=served(runs)).locator(".panel").first.inner_text() for runs in (computed, made_up)]
    assert all("Steel of the front rails" in text for text in said)
    assert ["28 to 60% more" in text for text in said] == [True, False]


def test_a_car_that_nothing_stops_says_how_fast_it_still_goes(opened, digested, served):
    page = opened(at=served({"film": digested(15.0, 0.4, slips=0.15)}), asked="?overlap=40")
    last = page.locator(".lab-numbers dl > div").last.inner_text().split()
    assert last[:3] == ["still", "going", "at"] and 20 < float(last[3]) < 54 and last[4] == "km/h"
    assert page.locator(".lab-line ol li").all_inner_texts() == ["First touch", "Hardest moment"]


def test_the_car_is_seen_coming(opened):
    page = opened()
    stand_at(page, -0.01)
    assert red(car_of(page)) > 0.005


def test_the_film_shows_the_same_moment_up_to_the_line(opened, digested, served):
    page = opened(at=served({"film": digested(15.0)}), asked="?view=film")
    line = page.locator(".lab-wipe")

    def left_of_the_middle(share: float, t: float) -> str:
        line.fill(str(share))
        stand_at(page, t)
        there = (1000 * t + 4 + 0.5) / 30  # s in the file; the touch is 4 ms after its first picture
        page.wait_for_function(f"Math.abs(document.querySelector('.lab-film video').currentTime - {there}) < 0.01")
        page.wait_for_function("!document.querySelector('.lab-film video').seeking")
        page.wait_for_timeout(200)
        picture = Image.open(io.BytesIO(page.locator(".lab-film").screenshot())).convert("RGB")
        red, green, blue = picture.getpixel((int(0.45 * picture.width), int(0.6 * picture.height)))
        return "green" if green > 1.5 * max(red, blue) else "blue" if blue > 1.5 * max(red, green) else "car"

    assert [left_of_the_middle(0.5, t) for t in (0.01, 0.04, 0.015)] == ["green", "blue", "green"]
    assert left_of_the_middle(0.1, 0.01) == "car"


def test_one_crash_alone_does_not_answer_for_another_speed(opened, digested, served):
    page = opened(at=served({"film": digested(15.0)}))
    speed = page.get_by_role("slider", name="Speed")
    assert speed.is_disabled() and page.locator(".lab-numbers dd b").first.inner_text() != "?"
    page.locator(".tests button").nth(1).click()
    assert page.locator(".lab-numbers dd b").all_inner_texts() == ["?"] * 4
    page.locator(".tests button").first.click()
    assert "?" not in page.locator(".lab-numbers dd b").all_inner_texts()


@pytest.mark.parametrize("size", ["phone", "narrow"])
def test_nothing_is_wider_than_a_phone(opened, size):
    page = opened(size)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize(
    "asked", ["", "?view=side&peel=3", "?view=front&colour=bent&peel=1", "?view=side&cut=0", "?overlap=55&speed=70"]
)
@pytest.mark.parametrize(("size", "locale", "theme"), [("desk", "en-US", "light"), ("phone", "ko-KR", "dark")])
def test_pictures_for_whoever_looks_at_them(opened, asked, size, locale, theme):
    page = opened(size, asked, locale, theme)
    PICTURES.mkdir(parents=True, exist_ok=True)
    name = "".join(c if c.isalnum() else "-" for c in asked.lstrip("?")) or "first"
    page.screenshot(path=PICTURES / f"crash-lab-{size}-{name}.png")
