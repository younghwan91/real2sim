"""The films of a scene for a browser: the same moment at the same number, found at once, in the colours of the file."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

import coded
import numpy as np
import pytest

from real2sim.contract import Clip, Frames, media
from real2sim.dashboard import media as films

FIRST, LAST = 5, 34  # what the drawing covers of the clip


@pytest.fixture
def pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Clip, Frames]:
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    return coded.clip(tmp_path), coded.drawing(tmp_path, range(FIRST, LAST + 1))


def said(path: Path) -> list[tuple[int, int, int]]:
    return [coded.read(picture) for picture in media.read_video(path)]


def close(grey: int, wanted: int) -> bool:
    return abs(grey - wanted) <= 2


@pytest.mark.parametrize("name, grey", [("real.mp4", coded.FILM), ("simulated.mp4", coded.DRAWING)])
def test_a_side_is_cut_to_the_pictures_that_both_have(pair: tuple[Clip, Frames], name: str, grey: int) -> None:
    pictures = said(films.file(*pair, name))
    assert [(left, right) for left, right, _ in pictures] == [(n, n) for n in range(FIRST, LAST + 1)]
    assert all(close(level, grey) for *_, level in pictures)


def halves(both: np.ndarray, high: int = coded.H) -> tuple[np.ndarray, np.ndarray]:
    return both[:high], both[-high:]


def test_one_film_holds_both_sides_real_above_simulated(pair: tuple[Clip, Frames]) -> None:
    pictures = media.read_video(films.file(*pair, "both.mp4"))
    assert pictures.shape[1:] == (2 * coded.H + films.SEAM, coded.W, 3) and len(pictures) == LAST - FIRST + 1
    for number, both in enumerate(pictures, FIRST):
        above, below = (coded.read(half) for half in halves(both))
        assert above[:2] == below[:2] == (number, number)
        assert close(above[2], coded.FILM) and close(below[2], coded.DRAWING)


def test_its_first_picture_is_there_before_the_film(pair: tuple[Clip, Frames]) -> None:
    both = media.read_image(films.file(*pair, "both.jpg"))
    assert [coded.read(half)[:2] for half in halves(both)] == [(FIRST, FIRST)] * 2


def test_the_two_sides_do_not_run_into_each_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Colour is kept more coarsely than brightness, and whoever scales a picture looks at the rows beside it."""
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    orange, blue = (np.full((128, 256, 3), colour, np.uint8) for colour in ((220, 120, 30), (30, 60, 200)))
    clip, frames = plain(tmp_path, orange, blue)
    for name in ("both.mp4", "both.jpg"):
        path = films.file(clip, frames, name)
        both = media.read_image(path) if path.suffix == ".jpg" else media.read_video(path)[1]
        for half, colour in zip(halves(both, 128), (orange, blue), strict=True):
            assert np.abs(half.astype(int) - colour).max() <= 3, name


def test_every_picture_says_its_number_between_the_two_sides(pair: tuple[Clip, Frames]) -> None:
    """Not every browser knows which picture of a film it shows."""
    pictures = media.read_video(films.file(*pair, "both.mp4"))
    for number, both in enumerate(pictures):
        code = both[both.shape[0] // 2 - 2 : both.shape[0] // 2 + 2].mean((0, 2))
        cells = [part.mean() > 128 for part in np.array_split(code, films.BITS)]
        assert sum(int(cell) << bit for bit, cell in enumerate(cells)) == number


def plain(folder: Path, real: np.ndarray, drawn: np.ndarray) -> tuple[Clip, Frames]:
    """A film of three equal pictures, and three equal drawings."""
    media.write_video(folder / "real.mp4", np.stack([real] * 3), 30, crf=1)
    (folder / "images").mkdir()
    for k in range(3):
        media.write_image(folder / "images" / f"{k:06d}.png", drawn)
    size, t = real.shape[1::-1], np.arange(3) / 30
    return Clip(folder / "real.mp4", size, t), Frames(folder / "images", size, t)


@pytest.mark.parametrize("name", ["both.mp4", "real.mp4", "simulated.mp4", "preview.mp4"])
def test_a_browser_finds_every_picture_at_once(pair: tuple[Clip, Frames], name: str) -> None:
    tags = "color_space", "color_primaries", "color_transfer"
    entries = f"packet=pts_time,dts_time,flags:stream=codec_name,pix_fmt,color_range,{','.join(tags)}"
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json", "-show_entries", entries]
    found = json.loads(
        subprocess.run([*command, films.file(*pair, name)], check=True, capture_output=True, text=True).stdout
    )
    [stream] = found["streams"]
    # With one of the tags missing Chrome guesses all of them from the size, and a small film gets other colours.
    assert stream == {"codec_name": "h264", "pix_fmt": "yuv420p", "color_range": "tv"} | dict.fromkeys(tags, "bt709")
    keys = [float(p["pts_time"]) for p in found["packets"] if "K" in p["flags"]]
    assert keys[0] == 0 and np.diff([*keys, len(found["packets"]) / coded.FPS]).max() <= 0.5 + 1e-3
    assert all(p["pts_time"] == p["dts_time"] for p in found["packets"])  # none waits for a later one


def test_a_drawing_of_every_second_picture_keeps_the_time(tmp_path: Path, pair: tuple[Clip, Frames]) -> None:
    clip = pair[0]
    every_second = coded.drawing(tmp_path / "half", range(0, 40, 2))
    film = films.file(clip, every_second, "both.mp4")
    assert films.rate(every_second.t) == 15 and media.probe(film)["fps"] == 15
    assert [coded.read(halves(both)[0])[0] for both in media.read_video(film)] == list(range(0, 40, 2))


def test_the_preview_shows_the_event_with_both_sides_beside_each_other(pair: tuple[Clip, Frames]) -> None:
    event = 0.9, 1.0
    preview = media.read_video(films.file(*pair, "preview.mp4", event))
    assert preview.shape[1:3] == (coded.H, 2 * coded.W) and coded.W <= films.PREVIEW_WIDTH
    numbers = []
    for real, drawn in (np.split(picture, 2, axis=1) for picture in preview):
        (number, _, dark), (same, _, light) = coded.read(real), coded.read(drawn)
        assert number == same and close(dark, coded.FILM) and close(light, coded.DRAWING)
        numbers.append(number)
    assert numbers == list(range(round((event[0] - films.AROUND[0]) * coded.FPS), LAST + 1))


def test_its_still_shows_the_middle_of_the_event(pair: tuple[Clip, Frames]) -> None:
    halves = np.split(media.read_image(films.file(*pair, "preview.jpg", (0.4, 0.8))), 2, axis=1)
    assert [coded.read(half)[:2] for half in halves] == [(18, 18)] * 2


def test_a_large_film_has_a_small_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(films, "PREVIEW_WIDTH", 192)
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    pair = coded.clip(tmp_path, 6), coded.drawing(tmp_path, range(6))
    for name in ("preview.mp4", "preview.jpg"):
        found = media.probe(films.file(*pair, name))
        assert (found["width"], found["height"]) == (2 * 192, 108)


def test_colours_come_back_as_they_were(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    colours = [
        (0, 0, 0),
        (255, 255, 255),
        (128, 128, 128),
        (200, 40, 40),
        (40, 160, 60),
        (30, 70, 190),
        (240, 200, 30),
        (90, 60, 40),
    ]
    picture = np.repeat(np.repeat(np.uint8(colours).reshape(2, 4, 3), 64, 0), 64, 1)
    both = media.read_video(films.file(*plain(tmp_path, picture, picture), "both.mp4"))[1].astype(int)
    for half in halves(both, 128):
        assert np.abs(half[32::64, 32::64].reshape(8, 3) - colours).max() <= 3


def test_a_film_is_made_once_however_many_ask(pair: tuple[Clip, Frames], monkeypatch: pytest.MonkeyPatch) -> None:
    made, encode = [], films.encode
    monkeypatch.setattr(films, "encode", lambda *args, **more: (made.append(args), encode(*args, **more)))
    asking = [threading.Thread(target=films.file, args=(*pair, "both.mp4")) for _ in range(4)]
    for one in asking:
        one.start()
    for one in asking:
        one.join()
    films.file(*pair, "both.mp4")
    assert len(made) == 1


def test_another_drawing_in_the_same_place_makes_another_film(pair: tuple[Clip, Frames]) -> None:
    clip, frames = pair
    before = films.file(clip, frames, "simulated.mp4")
    first = frames.images / "000000.png"
    media.write_image(first, coded.picture(77, coded.DRAWING))
    os.utime(first, ns=(1, 1))
    after = films.file(clip, frames, "simulated.mp4")
    assert after != before and said(after)[0][0] == 77


def test_a_film_that_breaks_off_leaves_nothing(pair: tuple[Clip, Frames]) -> None:
    clip, frames = pair
    broken = frames.images / "000020.png"
    broken.write_bytes(b"no picture")
    with pytest.raises(OSError):
        films.file(clip, frames, "both.mp4")
    kept = [path for path in (media.cache_dir() / "dashboard").rglob("*") if path.is_file()]
    assert not kept
