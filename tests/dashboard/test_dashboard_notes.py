"""Small files that several processes read and write at the same time."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import pytest

from real2sim.dashboard import notes


def test_what_was_written_is_read_again(tmp_path: Path) -> None:
    notes.write(tmp_path / "said.json", {"what": "나무 블록", "size_m": [0.1, 0.02]})
    assert notes.read(tmp_path / "said.json") == {"what": "나무 블록", "size_m": [0.1, 0.02]}
    assert "나무 블록" in (tmp_path / "said.json").read_text()  # a person can read it as well


def test_a_number_that_is_none_is_none_for_the_page(tmp_path: Path) -> None:
    notes.write(tmp_path / "done.json", {"far": math.nan, "most": math.inf})
    assert notes.read(tmp_path / "done.json") == {"far": None, "most": None}


def test_nobody_ever_reads_half_of_it(tmp_path: Path) -> None:
    """Two write long values at once while a third one reads."""
    file, values = tmp_path / "found.json", [["a" * 50_000], ["b" * 50_000]]
    notes.write(file, values[0])
    writers = [threading.Thread(target=lambda one=one: [notes.write(file, one) for _ in range(20)]) for one in values]
    for writer in writers:
        writer.start()
    while any(writer.is_alive() for writer in writers):
        assert notes.read(file) in values
    assert [one.name for one in tmp_path.iterdir()] == ["found.json"]


def test_a_file_that_has_to_be_there_is_missed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        notes.read(tmp_path / "about.json")
    assert notes.read(tmp_path / "about.json", None) is None and notes.read(tmp_path / "about.json", {}) == {}


def test_a_folder_that_somebody_threw_away_does_not_come_back(tmp_path: Path) -> None:
    """A look at a video still writes what it has found when the video is gone already."""
    with pytest.raises(FileNotFoundError):
        notes.write(tmp_path / "gone" / "found.json", {})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("text", ["", "{", "\xff\xfe"])
def test_what_a_run_wrote_may_be_broken(tmp_path: Path, text: str) -> None:
    (tmp_path / "run.json").write_bytes(text.encode("latin-1"))
    assert notes.found(tmp_path / "run.json") is None and notes.found(tmp_path / "none.json") is None
