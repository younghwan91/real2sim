"""Whatever a phone writes becomes a film that the pipeline reads, and every number about it stays true."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Refused, geom, media
from real2sim.dashboard.drafts import film

W, H, N = 320, 180, 90
HLG = "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited:log-level=error"
TAGS = ("-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-color_range", "tv")


def ffmpeg(*args: object, pictures: np.ndarray | None = None) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, input=pictures and pictures.tobytes())


def grey(frames: np.ndarray) -> list[int]:
    """Which picture each one is, read off its grey level."""
    return [round((float(f[H // 2 :, W // 2 :].mean()) - 20) / 2) for f in frames]


def clock(video: Path) -> np.ndarray:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        video,
    ]
    said = subprocess.run([*map(str, cmd)], check=True, capture_output=True, text=True).stdout
    return np.sort([float(line.strip(",")) for line in said.split()])


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Picture i is grey 20 + 2 i."""
    path = tmp_path_factory.mktemp("film") / "plain.mp4"
    frames = np.repeat((20 + 2 * np.arange(N, dtype=np.uint8))[:, None], H * W * 3, 1).reshape(N, H, W, 3)
    media.write_video(path, frames, 30)
    return path


def light(colours: np.ndarray) -> np.ndarray:
    """Light of BT.709 colours, 1 is white, as a phone stores it in HLG: reference white lies at 203 of 1000 nits, the screen adds a gamma
    of 1.2 (ITU-R BT.2100, BT.2408)."""
    to_2020 = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]])
    scene = (colours @ to_2020.T * 203 / 1000) ** (1 / 1.2)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    return np.where(scene <= 1 / 12, np.sqrt(3 * scene), a * np.log(np.maximum(12 * scene - b, 1e-9)) + c)


@pytest.fixture(scope="module")
def phone(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray]:
    """HEVC with 10 bits in HLG, filmed upright, with an uneven clock: what an iPhone writes. And the light of its four quarters."""
    folder = tmp_path_factory.mktemp("phone")
    colours = np.array([[0.05] * 3, [0.5] * 3, [0.4, 0.1, 0.05], [0.03, 0.06, 0.4]])
    picture = np.concatenate(
        [np.concatenate([np.full((H // 2, W // 2, 3), c) for c in pair], 1) for pair in colours.reshape(2, 2, 3)]
    )
    raw = np.repeat(np.rint(light(picture) * 65535).astype("<u2")[None], 24, 0)
    uneven = "scale=out_color_matrix=bt2020:out_range=tv,settb=1/600,setpts='(N+0.4*mod(N,2))/30/TB'"
    source = ("-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{W}x{H}", "-r", 30, "-i", "-")
    encoder = ("-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params", HLG, "-crf", 8, "-tag:v", "hvc1", *TAGS)
    cmd = ["ffmpeg", "-v", "error", *source, "-vf", uneven, "-enc_time_base", "1:600", *encoder, folder / "flat.mov"]
    subprocess.run([*map(str, cmd)], check=True, input=raw.tobytes())
    ffmpeg("-display_rotation", 90, "-i", folder / "flat.mov", "-c", "copy", folder / "phone.mov")
    return folder / "phone.mov", colours


def test_a_film_that_can_be_read_stays_what_it_is(plain: Path, tmp_path: Path) -> None:
    assert film.usable(plain, tmp_path) == film.Usable(plain, plain, 0, [])
    its = film.about(plain)
    assert (its.width, its.height, its.hdr) == (W, H, False)
    assert its.seconds == pytest.approx(3, abs=0.05) and its.fps == pytest.approx(30)


def test_a_phone_film_in_hdr_gets_ordinary_colours(phone: tuple[Path, np.ndarray], tmp_path: Path) -> None:
    video, colours = phone
    its = film.about(video)
    assert its.hdr and (its.width, its.height) == (H, W)
    its = film.usable(video, tmp_path)
    assert its.changes == ["hdr"] and its.film == its.clip and its.first == 0
    info = media.probe(its.film)
    assert (info["width"], info["height"], info["n_frames"]) == (H, W, 24)
    np.testing.assert_allclose(info["times"], clock(video), atol=1e-3)
    assert np.ptp(np.diff(info["times"])) > 0.02  # uneven, as it came
    seen = geom.srgb_to_linear(media.read_video(its.film)[5].astype(np.float32) / 255)
    quarters = [seen[rows, columns].mean((0, 1)) for rows, columns in QUARTERS]
    np.testing.assert_allclose(quarters, colours, rtol=0.06, atol=0.004)


# of the picture after a quarter turn to the left, in the order of the colours
QUARTERS = [
    (np.s_[W // 2 + 20 : -20], np.s_[20 : H // 2 - 20]),
    (np.s_[20 : W // 2 - 20], np.s_[20 : H // 2 - 20]),
    (np.s_[W // 2 + 20 : -20], np.s_[H // 2 + 20 : -20]),
    (np.s_[20 : W // 2 - 20], np.s_[H // 2 + 20 : -20]),
]


def test_a_part_of_a_film_leaves_the_film_as_it_is(plain: Path, tmp_path: Path) -> None:
    its = film.usable(plain, tmp_path, part=(1.0, 2.0))
    assert (its.changes, its.clip, its.first) == (["part"], plain, 30)
    np.testing.assert_array_equal(media.read_video(its.film, stop=30), media.read_video(plain, start=30, stop=60))


def test_a_part_of_a_format_that_cannot_be_cut_is_written_anew(plain: Path, tmp_path: Path) -> None:
    ffmpeg("-i", plain, "-c:v", "libvpx", "-b:v", "2M", "-pix_fmt", "yuv420p", tmp_path / "browser.webm")
    its = film.usable(tmp_path / "browser.webm", tmp_path, part=(1.0, 2.0))
    assert its.film == its.clip and its.clip.match(f"{tmp_path}/clip-*.mp4") and its.first == 0
    assert np.abs(np.subtract(grey(media.read_video(its.film)), range(30, 60))).max() <= 1  # VP8 is no exact copy


def test_a_part_of_an_upright_film_stays_upright(phone: tuple[Path, np.ndarray], tmp_path: Path) -> None:
    its = film.usable(phone[0], tmp_path, part=(0.2, 0.6))
    info = media.probe(its.film)
    assert its.changes == ["part", "hdr"] and (info["width"], info["height"]) == (H, W)
    assert info["times"][-1] == pytest.approx(0.4, abs=0.06)


def test_a_fast_film_gives_every_second_picture(tmp_path: Path) -> None:
    frames = np.repeat((20 + 2 * np.arange(N, dtype=np.uint8))[:, None], H * W * 3, 1).reshape(N, H, W, 3)
    media.write_video(tmp_path / "fast.mp4", frames, 120)
    its = film.usable(tmp_path / "fast.mp4", tmp_path)
    info = media.probe(its.film)
    assert its.changes == ["fps"] and info["fps"] == pytest.approx(60, rel=0.02)
    assert grey(media.read_video(its.film)) == list(range(0, N, 2))
    assert info["times"][-1] == pytest.approx(88 / 120, abs=1e-3)


@pytest.mark.parametrize("content", [b"", b"no film at all", b"\x00\x00\x00\x18ftypmp42" + bytes(500)])
def test_what_is_no_film_is_refused(content: bytes, tmp_path: Path) -> None:
    (tmp_path / "x.mp4").write_bytes(content)
    with pytest.raises(Refused, match="unreadable"):
        film.about(tmp_path / "x.mp4")


def test_a_sound_alone_is_no_film(tmp_path: Path) -> None:
    ffmpeg("-f", "lavfi", "-i", "sine=duration=1", tmp_path / "sound.m4a")
    with pytest.raises(Refused, match="unreadable"):
        film.about(tmp_path / "sound.m4a")


def long_film(event_s: float, seconds: float = 40.0) -> np.ndarray:
    """Small pictures as `film.glance` makes them: somebody shakes the camera at both ends, a stick turns all the time, and once something falls."""
    rng = np.random.default_rng(0)
    pictures = np.full((round(seconds * film.GLANCES_PER_S), 90, 160, 3), 120, np.uint8)
    for number, picture in enumerate(pictures):
        t = number / film.GLANCES_PER_S
        picture[10:14, 100 + number % 9 : 112 + number % 9] = 200
        if abs(t - event_s) < 0.6:
            picture[40:70, 20 + 8 * (number % 5) : 60 + 8 * (number % 5)] = 30
        if t < 2 or t > seconds - 3:
            picture[:] = rng.integers(0, 255, picture.shape)
    return pictures


@pytest.mark.parametrize(("event_s", "part"), [(20.0, (16, 26)), (4.0, (2, 10)), (35.0, (31, 37))])
def test_of_a_long_film_the_part_is_chosen_in_which_something_happens(event_s: float, part: tuple) -> None:
    begin, end = film.busiest(long_film(event_s))
    assert begin == pytest.approx(part[0], abs=0.9) and end == pytest.approx(part[1], abs=0.9)
    assert begin >= 2 and end <= 37  # none of the shaking


def test_a_film_that_only_shakes_gives_its_middle() -> None:
    rng = np.random.default_rng(0)
    assert film.busiest(rng.integers(0, 255, (150, 9, 16, 3), np.uint8)) == (10.0, 20.0)


def test_small_pictures_of_a_whole_film(plain: Path) -> None:
    pictures = film.glance(plain)
    assert pictures.shape[1:] == (90, 160, 3) and len(pictures) == pytest.approx(3 * film.GLANCES_PER_S, abs=1)
    assert np.all(np.diff(pictures.mean((1, 2, 3))) > 5)  # the film grows brighter all the time


@pytest.mark.parametrize("longest_s", [60.0, 1.0], ids=["every picture", "key frames"])
def test_a_whole_film_beside_itself(plain: Path, monkeypatch: pytest.MonkeyPatch, longest_s: float) -> None:
    monkeypatch.setattr(film, "LONG_S", longest_s)
    strip = film.strip(plain)
    assert strip.shape == (90, 160 * film.STRIP, 3)
    assert longest_s < 3 or np.all(np.diff(strip.reshape(90, film.STRIP, 160, 3).mean((0, 2, 3))) >= 0)


def test_a_film_that_goes_on_longer_than_it_says_is_cut_off(plain: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said = dataclasses.replace(film.about(plain), seconds=1.0)
    monkeypatch.setattr(film, "about", lambda _: said)
    assert len(film.glance(plain)) <= film.GLANCES_PER_S + 1


def test_what_takes_for_ever_is_refused(plain: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(film, "ASKED_S", 0.001)
    with pytest.raises(Refused, match="unreadable: ffprobe was not done"):
        film.about(plain)


def test_the_strip_of_a_few_pictures_that_last_for_minutes_stays_small(
    plain: Path, tmp_path: Path, monkeypatch
) -> None:
    """At five pictures a second a file of nothing would fill the memory."""
    slow, run, read = tmp_path / "slow.mp4", film._run, []
    ffmpeg("-i", plain, "-vf", "setpts=N*20/TB", "-frames:v", 30, "-fps_mode", "passthrough", slow)
    assert film.about(slow).seconds > 500
    monkeypatch.setattr(film, "_run", lambda *args, **more: read.append(run(*args, **more)) or read[-1])
    strip = film.strip(slow)
    assert strip.shape == (90, 160 * film.STRIP, 3)
    assert sum(map(len, read)) <= 3 * strip.nbytes
