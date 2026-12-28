"""Both sides of the stage show the same picture, the line of time names it, and its colours are those of the file. The film that is played
says in both halves which picture it is, and the test reads that back from the stage."""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import coded
import look
import numpy as np
import pytest
from PIL import Image
from states import FILM_IS_THERE

from real2sim.contract import Clip, Frames, media
from real2sim.dashboard import media as films

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

COUNT = 60  # pictures, as many as the made-up scene has
COLOURS = [
    (0, 0, 0),
    (255, 255, 255),
    (128, 128, 128),
    (200, 40, 40),
    (40, 160, 60),
    (30, 70, 190),
    (240, 200, 30),
    (90, 60, 40),
]

READ = """({cells, share, band}) => {
  const stage = document.querySelector(".stage canvas"), time = document.querySelector(".timeline input");
  const eye = new OffscreenCanvas(2 * cells, 1).getContext("2d", {willReadFrequently: true});
  window.read = () => {
    const [w, h] = [stage.width, stage.height], y = h * band, cell = w * share;
    const middle = (x) => [x * cell + cell * 0.4, y - cell * 0.1, cell * 0.2, cell * 0.2];
    for (let i = 0; i < cells; i++) {
      eye.drawImage(stage, ...middle(i), i, 0, 1, 1);
      eye.drawImage(stage, w - cells * cell + middle(i)[0], ...middle(i).slice(1), cells + i, 0, 1, 1);
    }
    const seen = eye.getImageData(0, 0, 2 * cells, 1).data;
    const number = (from) => Array.from({length: cells}, (_, i) => (seen[4 * (from + i)] > 128) << i).reduce((a, b) => a + b);
    return [number(0), number(cells), Number(time.value)];
  };
}"""
# Whatever draws has to wait at every step, as on a slow computer: there two drawings of one video fall apart.
WATCH = """(ms) => new Promise((done) => {
  const seen = [], until = performance.now() + ms, draw = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function (...all) {
    for (const from = performance.now(); performance.now() < from + 15; );
    return draw.apply(this, all);
  };
  const look = () => { seen.push(read()); performance.now() < until ? requestAnimationFrame(look) : done(seen); };
  look();
})"""


def _film(folder: Path, clip: Clip, frames: Frames) -> Path:
    with pytest.MonkeyPatch.context() as patch:  # given back at once: the server in this process reads it, too
        patch.setenv("R2S_CACHE", str(folder / "cache"))
        return films.file(clip, frames, "both.mp4")


@pytest.fixture(scope="module")
def film(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("coded")
    return _film(folder, coded.clip(folder, COUNT), coded.drawing(folder, range(COUNT)))


def _show(page: Page, scene: str, film: Path) -> None:
    """The scene's first picture stands still on the stage, from this film."""
    page.route("**/both.mp4", _in_parts(film))
    page.goto(f"/scene/{scene}/compare?t=0")
    page.locator(".stage:has(canvas):not(:has(.compare-wait))").wait_for(timeout=60_000)


@pytest.fixture(params=[1, 8], ids=["as filmed", "in slow motion"])
def stage(request: pytest.FixtureRequest, browser: Browser, address: str, scene: str, film: Path) -> Iterator[Page]:
    """Also when the very same film was recorded with eight times as many pictures a second."""

    def recorded(route: Route) -> None:
        answer = route.fetch()
        its = answer.json()
        its["film"]["fps"] *= request.param
        route.fulfill(response=answer, json=its)

    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.route(f"**/api/scenes/{scene}", recorded)
        yield _readable(page, scene, film)
    assert not errors, "\n".join(errors)


def _readable(page: Page, scene: str, film: Path) -> Page:
    _show(page, scene, film)
    page.evaluate(
        READ,
        {
            "cells": coded.CELLS,
            "share": coded.CELL / coded.W,
            "band": (coded.BAND.start + coded.BAND.stop) / 2 / coded.H,
        },
    )
    return page


def _in_parts(film: Path) -> Callable[[Route], None]:
    """Hands out a file as the server does: only from a film that comes in parts can a browser take any picture."""
    whole = film.read_bytes()

    def answer(route: Route) -> None:
        first, last = re.fullmatch(r"bytes=(\d+)-(\d*)", route.request.headers.get("range", "bytes=0-")).groups()
        part = whole[int(first) : int(last) + 1 if last else None]
        span = f"bytes {first}-{int(first) + len(part) - 1}/{len(whole)}"
        route.fulfill(
            status=206,
            body=part,
            headers={"content-type": "video/mp4", "content-range": span, "accept-ranges": "bytes"},
        )

    return answer


@pytest.mark.parametrize("speed", [0, 1, 2], ids=["1×", "½×", "¼×"])
def test_both_sides_play_the_same_picture(stage: Page, speed: int) -> None:
    stage.locator(".transport-speeds").get_by_role("radio").nth(speed).check(force=True)
    stage.get_by_role("button", name="Play").click()
    seen = stage.evaluate(WATCH, 2500)
    assert len({left for left, _, _ in seen}) > 5, "it does not play"
    assert [row for row in seen if len(set(row)) > 1] == []


def test_every_picture_can_be_gone_to(stage: Page) -> None:
    stage.get_by_role("button", name="Play").click()
    stage.wait_for_timeout(1500)  # by then the player believes a browser whose times were right while it played
    stage.get_by_role("button", name="Pause").click()
    order = np.random.default_rng(3).permutation(COUNT).tolist()
    for number in order:
        stage.evaluate(
            "(to) => { const t = document.querySelector('.timeline input'); t.value = to; t.dispatchEvent(new Event('input')); }",
            number,
        )
        stage.wait_for_function("(to) => read().every((one) => one === to)", arg=number, timeout=20_000)


def test_picture_by_picture_in_both_directions(stage: Page) -> None:
    for name, way in (("One picture on", 1), ("One picture back", -1)):
        begun = stage.evaluate("read()[2]")
        for steps in range(1, 21):
            stage.get_by_role("button", name=name).click()
            stage.wait_for_function(
                "(to) => read().every((one) => one === to)", arg=begun + way * steps, timeout=20_000
            )


def test_a_film_in_slow_motion_says_so_and_keeps_the_time_of_what_happened(page: Page, slow: str) -> None:
    """1000 pictures a second: the thumb stands on single milliseconds."""
    page.goto(f"/scene/{slow}/compare?t=0.25")
    page.locator(FILM_IS_THERE).wait_for(timeout=60_000)  # the clock is there before the film
    clock, thumb = page.locator(".clock b"), page.get_by_role("slider", name="Time")
    page.locator(".clock", has_text="0.250 / 0.399 s").wait_for()
    assert page.get_by_role("radio", name="30× slower", exact=True).is_checked()
    page.get_by_role("button", name="One picture on").click()
    page.locator(".clock", has_text="0.251").wait_for()
    thumb.press("ArrowRight")
    page.locator(".clock", has_text="0.252").wait_for()
    assert thumb.get_attribute("aria-valuetext") == "0.252 s"
    page.wait_for_url("**t=0.252*")
    page.get_by_role("radio", name="60× slower", exact=True).check(force=True)
    page.get_by_role("button", name="Play").click()
    page.wait_for_timeout(1000)
    page.get_by_role("button", name="Pause").click()
    assert 0.257 < float(clock.inner_text()) < 0.28, "a second of looking is 17 milliseconds of what happened"


def _patches(folder: Path) -> Path:
    """A film of eight plain colours, the same on both sides."""
    patches = np.uint8(COLOURS).reshape(2, 4, 3).repeat(coded.H // 2, 0).repeat(coded.W // 4, 1)
    media.write_video(folder / "real.mp4", np.stack([patches] * COUNT), coded.FPS, crf=1)
    (folder / "images").mkdir()
    for k in range(COUNT):
        media.write_image(folder / "images" / f"{k:06d}.png", patches)
    t = np.arange(COUNT) / coded.FPS
    return _film(folder, Clip(folder / "real.mp4", coded.SIZE, t), Frames(folder / "images", coded.SIZE, t))


def _seen(page: Page) -> np.ndarray:
    """The stage as a picture of the screen shows it."""
    return np.asarray(Image.open(io.BytesIO(page.locator(".stage canvas").screenshot())).convert("RGB")).astype(int)


# Without a graphics card Firefox reckons strong blues up to 9 levels off, on both sides alike. A film with a wrong colour tag is 14 to 19 off.
OFF = {"chromium": 3, "firefox": 10, "webkit": 10}


def test_colours_are_those_of_the_file(page: Page, scene: str, tmp_path: Path) -> None:
    """On the canvas, and on the picture of the screen."""
    drawn, seen = _colours(page, scene, tmp_path)
    limit = OFF[page.context.browser.browser_type.name]
    assert np.abs(drawn - COLOURS).max() <= limit, drawn
    assert np.abs(seen - COLOURS).max() <= limit, seen


def _colours(page: Page, scene: str, tmp_path: Path) -> tuple[np.ndarray, np.ndarray]:
    _show(page, scene, _patches(tmp_path))
    places = [((column + 0.3) / 4, (row + 0.4) / 2) for row in range(2) for column in range(4)]
    drawn = page.evaluate(
        """(places) => { const c = document.querySelector(".stage canvas"), g = c.getContext("2d");
        return places.map(([x, y]) => [...g.getImageData(x * c.width, y * c.height, 1, 1).data].slice(0, 3)); }""",
        places,
    )
    screen = _seen(page)
    return np.array(drawn), np.array([screen[int(y * screen.shape[0]), int(x * screen.shape[1])] for x, y in places])


def test_two_equal_sides_have_no_difference_not_even_at_the_edge(page: Page, scene: str, tmp_path: Path) -> None:
    _show(page, scene, _patches(tmp_path))
    page.get_by_role("radio", name="Difference").check(force=True)
    page.locator(".compare-note").wait_for()
    left = page.evaluate(
        """() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => {
        const c = document.querySelector(".stage canvas"), all = c.getContext("2d").getImageData(0, 0, c.width, c.height).data, rows = [];
        for (let y = 0; y < c.height; y++) { let most = 0; for (let i = 4 * y * c.width; i < 4 * (y + 1) * c.width; i++) if (i % 4 < 3) most = Math.max(most, all[i]); rows.push(most); }
        done(rows); })))"""
    )
    inside = max(left[20:-20])  # what the codec makes of eight colours that meet
    assert max(left[:20] + left[-20:]) <= inside + 8, (left[:4], left[-4:], inside)
