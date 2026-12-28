"""`r2s fetch`, and what a recipe names and is not here yet. The downloads trust nothing but the hash in git."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from real2sim.cli import main
from real2sim.core import clips
from real2sim.core.recipe import RecipeError, load

Publish = Callable[..., None]


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder of the clip `falling`, in which nothing but its source.json lies."""
    monkeypatch.setattr(clips, "CLIPS", tmp_path / "clips")
    (tmp_path / "clips" / "falling").mkdir(parents=True)
    return tmp_path / "clips" / "falling"


@pytest.fixture
def publish(folder: Path, video: Path) -> Publish:
    """Writes that source.json: every name given is served with the same small video."""

    def write(*names: str, **changes: str) -> None:
        entry = {
            "url": video.as_uri(),
            "size": str(video.stat().st_size),
            "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
            "fetched_utc": "2026-12-27T13:22:19Z",
        }
        listed = {
            "files": [entry | {"path": name} | changes for name in names],
            "sources": [{"licence": {"name": "CC BY 4.0 (videos)"}}],
        }
        (folder / "source.json").write_text(json.dumps(listed))

    write("full/a.mp4")
    return write


def test_a_clip_is_brought_here_once(folder: Path, publish: Publish, video: Path, capsys) -> None:
    assert main(["fetch", "falling"]) == 0
    assert (folder / "full/a.mp4").read_bytes() == video.read_bytes()
    video.unlink()  # the second call needs no source
    assert main(["fetch", "falling"]) == 0
    assert capsys.readouterr().out.splitlines() == ["falling: 1 of 1 files here"] * 2
    assert main(["fetch"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split() == [
        "falling",
        "0.0",
        "MB",
        "1",
        "of",
        "1",
        "CC",
        "BY",
        "4.0",
    ]
    assert main(["fetch", "rising"]) == 2
    assert "there is no clip rising; there are falling" in capsys.readouterr().err


def test_other_content_is_refused_and_leaves_nothing(folder: Path, publish: Publish, video: Path, capsys) -> None:
    video.write_bytes(b"another video")
    assert main(["fetch", "falling"]) == 1
    assert "full/a.mp4: the source now serves other content than on 2026-12-27" in capsys.readouterr().err
    assert not list((folder / "full").iterdir())


def test_a_file_that_differs_is_not_replaced(folder: Path, publish: Publish, capsys) -> None:
    (folder / "full").mkdir()
    (folder / "full/a.mp4").write_bytes(b"mine")
    assert main(["fetch", "falling"]) == 1
    assert "move it away first" in capsys.readouterr().err
    assert (folder / "full/a.mp4").read_bytes() == b"mine"


def test_a_path_cannot_leave_the_folder(folder: Path, publish: Publish, capsys) -> None:
    publish("../outside.mp4")
    assert main(["fetch", "falling"]) == 1
    assert "outside the clip's folder" in capsys.readouterr().err
    assert not (folder.parent / "outside.mp4").exists()


def test_take_2_comes_only_when_it_is_asked_for(folder: Path, publish: Publish, capsys) -> None:
    publish(*(f"full/{name}.mp4" for name in ("take-1_a", "take-2_a", "take-20_a")))
    assert main(["fetch", "falling"]) == 0
    assert {file.name for file in (folder / "full").iterdir()} == {"take-1_a.mp4", "take-20_a.mp4"}
    assert "2 of 2 files here, 1 of take 2 left out (--held-out)" in capsys.readouterr().out
    assert main(["fetch", "--held-out", "falling"]) == 0
    assert (folder / "full/take-2_a.mp4").exists() and "3 of 3 files here\n" in capsys.readouterr().out


WATCH = '[inputs]\nclip = "clips/falling/take-1.mp4"\n[steps.watch]\nuse = "toy.watch"\ninputs.clip = "clip"\n'
EXAM = '[inputs]\ntake2 = %s\n[steps.exam]\nuse = "toy.watch"\ninputs.clip = "take2"\n'
TAKE_2 = {
    "silent.toml": '"clips/falling/take-2.mp4"',
    "said.toml": '{ path = "clips/falling/take-2.mp4", holdout = true }',
}


def test_a_run_fetches_what_its_recipe_names_and_no_more(
    folder: Path, publish: Publish, write: Callable[..., Path], capsys
) -> None:
    publish("take-1.mp4", "take-1_left.mp4", "take-2.mp4")
    recipe = str(write(WATCH))
    assert main(["check", recipe]) == 0
    assert f"clip = {folder / 'take-1.mp4'} (not here yet: `r2s run` fetches it)" in capsys.readouterr().out
    assert [file.name for file in folder.iterdir()] == ["source.json"]
    assert main(["run", recipe]) == 0
    assert capsys.readouterr().out.startswith("fetches take-1.mp4, 0.0 MB\n")
    assert {file.name for file in folder.iterdir()} == {"source.json", "take-1.mp4"}


def test_a_run_fetches_a_held_out_take_when_the_recipe_calls_it_so(
    folder: Path, publish: Publish, write: Callable[..., Path], capsys
) -> None:
    publish("take-2.mp4")
    silent, said = (str(write(EXAM % entry, name)) for name, entry in TAKE_2.items())
    assert main(["run", silent]) == 2
    assert "take2: is a second take, which is held out for scoring" in capsys.readouterr().err
    assert main(["run", said]) == 0
    assert (folder / "take-2.mp4").exists()
    assert main(["run", silent]) == 2  # and it stays held out when the file is here


def test_a_result_that_comes_with_a_clip(folder: Path, publish: Publish, write: Callable[..., Path], tmp_path) -> None:
    publish("prediction-1/report.json", "prediction-1/note.json")
    recipe = write('[inputs]\nsealed = "clips/falling/prediction-1"\n[steps.fit]\nuse = "toy.fit"\n')
    assert load(recipe).steps["fit"].inputs == {"report": ("sealed", "report")}
    with pytest.raises(RecipeError, match="none.mp4 is neither a video file nor"):
        load(write(WATCH.replace("take-1.mp4", "none.mp4")))


def test_a_file_that_does_not_come_ends_the_run(
    folder: Path, publish: Publish, write: Callable[..., Path], tmp_path: Path, capsys
) -> None:
    publish("take-1.mp4", url=(tmp_path / "gone.mp4").as_uri())
    assert main(["run", str(write(WATCH))]) == 1
    assert "take-1.mp4: " in capsys.readouterr().err and not (tmp_path / "runs").exists()
