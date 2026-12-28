"""A film of a fast camera: recorded with 1000 pictures a second and played with 33, so one looks at it 30 times slower. Every time that is said
stays in seconds of what happened."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import made_up_run
import numpy as np
import pytest
from starlette.testclient import TestClient

from real2sim.contract import media
from real2sim.dashboard import export, scenes
from real2sim.dashboard import media as films
from real2sim.dashboard.tries import take
from real2sim.dashboard.tries.lab import lab
from real2sim.synth.truth import Truth

PLAYED = 1000 / 30


@pytest.fixture
def slow(runs: Path, truth_slow: Truth) -> str:
    return made_up_run.make(runs.parent, truth_slow, made_up_run.SLOW, source="clip").name


@pytest.mark.parametrize(
    "recorded, slower",
    [(24, 1), (30000 / 1001, 1), (60, 1), (120, 4), (240, 8), (240000 / 1001, 8), (500, 20), (1000, 30), (5000, 200)],
)
def test_what_no_screen_can_show_is_played_slower_by_a_number_that_one_says(recorded: float, slower: int) -> None:
    """30 times, not 33.3: the page says it, and there it is exact."""
    t = 3 + np.arange(400) / recorded
    assert float(films.rate(t)) == pytest.approx(recorded)
    assert films.slower(t) == pytest.approx(slower, rel=1e-9)
    assert 22 <= films.plays(t) <= 60


def test_both_rates_are_said_and_the_file_has_that_of_the_eye(page: TestClient, runs: Path, slow: str) -> None:
    film = page.get(f"/api/scenes/{slow}").json()["film"]
    assert (film["fps"], film["plays"], film["frames"]) == (1000, pytest.approx(PLAYED), 400)
    said = media.probe(scenes.film(runs, slow, "both.mp4"))
    assert said["fps"] == pytest.approx(PLAYED) and len(said["times"]) == 400


def test_the_moments_are_those_of_what_happened(page: TestClient, slow: str) -> None:
    moments = {moment["id"]: moment["t"] for moment in page.get(f"/api/scenes/{slow}").json()["moments"]}
    assert moments["touches"] == pytest.approx(0.30, abs=0.03) and max(moments.values()) <= 0.4


def test_the_preview_shows_a_moment_before_and_after_as_the_eye_sees_it(
    runs: Path, slow: str, page: TestClient
) -> None:
    times = [moment["t"] for moment in page.get(f"/api/scenes/{slow}").json()["moments"]]
    seen = len(media.probe(scenes.film(runs, slow, "preview.mp4"))["times"]) / PLAYED
    assert seen == pytest.approx((times[-1] - times[0]) * 30 + 0.6 + 0.8, abs=0.1)


def test_a_piece_of_the_quiz_lasts_as_long_as_ever(page: TestClient, slow: str) -> None:
    pairs = page.post("/api/quiz", json={"scene": slow}).json()["pairs"]
    [pieces] = {(pair["frames"], pair["fps"], pair["plays"]) for pair in pairs if pair["kind"] == "piece"}
    assert pieces == (40, 1000, pytest.approx(PLAYED)), "1.2 s of looking"


def test_the_motion_keeps_all_that_the_run_has(runs: Path, slow: str, truth_slow: Truth) -> None:
    """At the usual pace a quarter of its samples is more than a screen shows."""
    t = truth_slow.load("rollout").t
    for scene, every in ((made_up_run.SCENE, 4), (slow, 1)):
        raw = export.file(scenes.parts(runs, scene), "motion.bin").read_bytes()
        head = json.loads(raw[4 : 4 + struct.unpack("<I", raw[:4])[0]])
        assert head["step"] == pytest.approx(every * (t[1] - t[0]))


def test_a_try_is_taken_along_as_slow(runs: Path, slow: str, tmp_path: Path) -> None:
    jpeg = tmp_path / "one.jpg"
    media.write_image(jpeg, np.zeros((64, 64, 3), np.uint8))
    body = jpeg.read_bytes()
    (tmp_path / "pictures").write_bytes(struct.pack("<13I", 12, *[len(body)] * 12) + 12 * body)
    take.film(lab(runs, slow), tmp_path / "pictures", tmp_path / "film.mp4")
    assert media.probe(tmp_path / "film.mp4")["fps"] == pytest.approx(PLAYED)
