"""On the first page stand somebody's own videos, the example and finished scenes: all may show six wooden blocks, and none shares its name."""

from __future__ import annotations

import json
from pathlib import Path

import made_up_draft
import pytest

from real2sim.dashboard import drafts, notes
from real2sim.dashboard.drafts import looking
from real2sim.synth.truth import Truth


@pytest.fixture(autouse=True)
def nobody_looks(runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(looking, "start", lambda *_: made_up_draft.NOBODY)


def born(name: str | None) -> dict[str, str]:
    """The title of a new draft of this file, or of the example."""
    its = drafts._begin(drafts._place(name or "example"), "video.mp4", name)
    return its["title"]


def test_the_same_file_twice_gets_a_number() -> None:
    assert [born(name)["en"] for name in ("blocks", "blocks", "cat", "blocks")] == [
        "blocks",
        "blocks 2",
        "cat",
        "blocks 3",
    ]
    assert [born(None)["ko"] for _ in range(2)] == ["예제", "예제 2"]


def test_what_is_in_it_stands_beside_where_it_comes_from(runs: Path, truth_domino: Truth) -> None:
    own = made_up_draft.make(runs, truth_domino, "blocks-0001", made_up_draft.SAID)
    assert drafts.read(own.name)["title"] == {"en": "6 wooden blocks (My blocks)", "ko": "나무 블록 6개 (My blocks)"}
    notes.write(
        own / "about.json", notes.read(own / "about.json") | {"name": "0035_full-videos_30FPS_perspective-cente"}
    )
    assert drafts.read(own.name)["title"]["en"] == "6 wooden blocks (0035_full-videos_30FPS_p…)"
    example = made_up_draft.make(runs, truth_domino, "example-0002", made_up_draft.SAID)
    notes.write(example / "about.json", notes.read(example / "about.json") | {"name": None})
    assert drafts.read(example.name)["title"] == {"en": "Example: 6 wooden blocks", "ko": "예제: 나무 블록 6개"}


def test_a_second_scene_of_one_video_gets_a_number(runs: Path, truth_domino: Truth) -> None:
    draft = made_up_draft.make(runs, truth_domino, "blocks-0003", made_up_draft.SAID)
    names = []
    for hour, ended in enumerate(("done", "refused", "done"), 1):
        run = runs / f"blocks-0003-20261228T0{hour}0203.456Z"
        run.mkdir()
        (run / "run.json").write_text(json.dumps({"status": ended}))
        names.append(drafts.title(run.name)["en"])
    assert names[0] == "6 wooden blocks (My blocks)" and names[2] == "6 wooden blocks (My blocks), scene 2"
    assert drafts.title("no-draft-0009-20261228T010203.456Z") is None and draft.is_dir()
