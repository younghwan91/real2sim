"""Films in the benchmark's form, and the seal on the second take."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from iq_toys import drawing

from real2sim.contract import Clip, Refused, call, media
from real2sim.iq import benchmark, films, modules

LISTED = """scenario,description
0194_perspective-center_take-1_trimmed-weight-on-pillow.mp4,x
0195_perspective-right_take-1_trimmed-weight-on-pillow.mp4,x
0392_perspective-center_take-2_trimmed-weight-on-pillow.mp4,x
"""


def numbers(path: Path) -> np.ndarray:
    """(150, 3) mean of Y, U and V as they stand in the file."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(150, 3, -1).mean(-1)


def test_the_five_seconds_that_are_asked_for(tmp_path: Path) -> None:
    frames = drawing(tmp_path, range(240)).save(tmp_path / "frames")
    call(modules.film, {"frames": frames}, tmp_path)
    clip = Clip.load(tmp_path / "film")
    assert len(clip) == 150 and clip.fps == pytest.approx(30)
    seen = clip.read().mean((1, 2, 3))
    assert np.abs(seen - np.arange(90, 240)).max() <= 1.5  # each picture is as bright as its number
    info = media.probe(clip.video)
    assert info["n_frames"] == 150 and info["times"][-1] == pytest.approx(149 / 30, abs=1e-3)


@pytest.mark.parametrize(
    ("numbers", "how", "code"),
    [
        (range(200), {}, "part_of_film"),
        (range(0, 240, 2), {}, "part_of_film"),
        (range(240), {"size": (44, 36)}, "other_picture"),
        (range(240), {"rate": 24}, "other_clock"),
    ],
)
def test_what_cannot_be_scored_is_refused(tmp_path: Path, numbers: range, how: dict, code: str) -> None:
    with pytest.raises(Refused, match=code):
        films.cut(drawing(tmp_path, numbers, **how), tmp_path / "film.mp4")


def test_colours_are_the_numbers_of_bt709_and_the_file_is_silent_about_it(tmp_path: Path) -> None:
    """OpenCV reads such a file as it reads the benchmark's own; with a tag it would show other colours than theirs."""
    green = np.full((150, 36, 64, 3), (30, 160, 60), np.uint8)
    path = films.write(tmp_path / "film.mp4", green)
    entries = "stream=color_space,color_primaries,color_transfer,color_range"
    command = ["ffprobe", "-v", "error", "-show_entries", entries, "-of", "default=nw=1:nk=1", str(path)]
    assert set(subprocess.run(command, check=True, capture_output=True, text=True).stdout.split()) == {"unknown"}
    red, grn, blue = np.array([30, 160, 60]) / 255
    luma = 0.2126 * red + 0.7152 * grn + 0.0722 * blue
    want = [16 + 219 * luma, 128 + 224 * (blue - luma) / 1.8556, 128 + 224 * (red - luma) / 1.5748]
    assert np.abs(numbers(path) - want).max() < 1


def test_the_films_that_know_nothing(tmp_path: Path) -> None:
    shown = tmp_path / "shown.mp4"
    media.write_video(shown, (np.full((36, 64, 3), 60 + k, np.uint8) for k in range(90)), 30)
    made = films.baselines(shown, "0001_perspective-left_trimmed-x.mp4", tmp_path)
    assert {path.name for path in made.values()} == {"0001_perspective-left_trimmed-x.mp4"}
    frozen, looped = numbers(made["frozen"])[:, 0], numbers(made["looped"])[:, 0]
    assert np.ptp(frozen) < 0.5 and frozen[0] == pytest.approx(looped[89], abs=1)
    assert np.abs(looped[90:] - looped[:60]).max() < 1 and looped[89] - looped[0] > 60


def test_names_of_the_files() -> None:
    files = benchmark.names("weight-on-pillow", "center", LISTED)
    assert files["shown"] == (
        "split-videos/conditioning/30FPS/0194_conditioning-videos_30FPS_perspective-center_take-1_trimmed-weight-on-pillow.mp4"
    )
    assert files["second_mask"] == (
        "video-masks/real/30FPS/0392_video-masks_30FPS_perspective-center_take-2_trimmed-weight-on-pillow.mp4"
    )
    for scene, view in (
        ("weight-on-pillow", "right"),
        ("pillow", "center"),
    ):  # a take is missing; only a part of the name
        with pytest.raises(Refused, match="no_such_scene"):
            benchmark.names(scene, view, LISTED)


def test_the_second_take_is_not_opened_on_this_computer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODAL_TASK_ID", raising=False)
    monkeypatch.setattr(benchmark, "download", lambda *_: pytest.fail("it was fetched"))
    with pytest.raises(Refused, match="not_sealed"), benchmark.sealed():
        pass
    call(modules.film, {"frames": drawing(tmp_path, range(240)).save(tmp_path / "frames")}, tmp_path)
    with pytest.raises(Refused, match="not_sealed"):
        call(modules.score, {"center": tmp_path / "film"}, tmp_path / "out")


def test_the_seal_ends_with_the_container(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_TASK_ID", "ta-0")
    with pytest.raises(RuntimeError), benchmark.sealed() as folder:
        assert folder.parts[:2] == ("/", "tmp") and folder.is_dir()
        raise RuntimeError
    assert not folder.exists()


def test_a_film_that_was_not_cut_is_refused(tmp_path: Path) -> None:
    video = tmp_path / "whole.mp4"
    media.write_video(video, np.zeros((240, 36, 64, 3), np.uint8), 30)
    Clip(video, (64, 36), np.arange(240) / 30).save(tmp_path / "whole")
    for inputs, code in (({"left": tmp_path / "whole"}, "other_form"), ({}, "no_film")):
        with pytest.raises(Refused, match=code):
            call(modules.score, inputs, tmp_path / "out")
