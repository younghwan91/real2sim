from __future__ import annotations

import multiprocessing
import shutil
import sys
from pathlib import Path
from types import ModuleType

import core_toys
import pytest

from real2sim.contract import Clip, Module, Rollout, Runtime
from real2sim.core import store
from real2sim.core.store import NOTE, Store, code_key, content_key, is_holdout


def test_a_video_is_keyed_by_its_bytes(video: Path, tmp_path: Path) -> None:
    kept = Store()
    entry = kept.add_source(video)
    clip = Clip.load(entry.path / "clip")
    assert (len(clip), clip.size, clip.holdout) == (6, (48, 32), False)
    copied = shutil.copy(video, tmp_path / "same.mp4")
    assert kept.add_source(Path(copied)).path == entry.path
    with open(copied, "ab") as handle:
        handle.write(b"\0")
    assert kept.add_source(Path(copied)).path != entry.path


def test_holding_a_clip_out_makes_it_another_artifact(video: Path) -> None:
    kept = Store()
    free, held = kept.add_source(video), kept.add_source(video, holdout=True)
    assert Clip.load(held.path / "clip").holdout and not is_holdout(free.path / "clip")
    assert held.record["outputs"]["clip"]["key"] != free.record["outputs"]["clip"]["key"]
    again = kept.add_source(free.path / "clip", holdout=True)  # a clip that is an artifact already
    assert Clip.load(again.path / "clip").holdout


def test_an_artifact_from_outside_leaves_its_note_behind(tmp_path: Path) -> None:
    core_toys.rollout(1).save(tmp_path / "a")
    before = content_key(tmp_path / "a")
    (tmp_path / "a" / NOTE).write_text("{}")
    entry = Store().add_source(tmp_path / "a")
    assert entry.record["outputs"] == {"rollout": {"type": "rollout", "key": before}}
    assert not (entry.path / "rollout" / NOTE).exists()


@pytest.mark.parametrize("name", ["text.mp4", "missing.mp4", "folder"])
def test_what_is_no_video_and_no_artifact_is_refused(tmp_path: Path, name: str) -> None:
    (tmp_path / "text.mp4").write_text("no video")
    (tmp_path / "folder").mkdir()
    with pytest.raises(ValueError, match=name):
        Store().add_source(tmp_path / name)


def test_a_result_that_is_not_finished_leaves_nothing(tmp_path: Path) -> None:
    kept = Store()
    with pytest.raises(KeyboardInterrupt), kept.workdir() as work:
        core_toys.rollout(1).save(work / "made" / "rollout")
        raise KeyboardInterrupt
    assert not list(kept.root.rglob("*.json")) and not list((kept.root / ".tmp").iterdir())


def _commit(root: Path, meet, count: int) -> None:
    kept = Store(root)
    for number in range(count):
        with kept.workdir() as work:
            core_toys.rollout(number).save(work / "made" / "rollout")
            meet.wait(20)
            kept.commit(work / "made", "toy.make", f"k{number}", ["rollout"], {})


def test_two_processes_can_compute_the_same_key(tmp_path: Path) -> None:
    spawn = multiprocessing.get_context("spawn")
    meet = spawn.Barrier(2)
    pair = [spawn.Process(target=_commit, args=(tmp_path / "s", meet, 30)) for _ in range(2)]
    [process.start() for process in pair]
    [process.join(30) for process in pair]
    assert [process.exitcode for process in pair] == [0, 0]
    kept = Store(tmp_path / "s")
    for number in range(30):
        entry = kept.load("toy.make", f"k{number}")
        assert core_toys.value(Rollout.load(entry.path / "rollout")) == number
        assert entry.record["outputs"]["rollout"]["key"] == content_key(entry.path / "rollout")
    assert not list((kept.root / ".tmp").iterdir())


def test_the_code_a_result_depends_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = [
        "contract/a.py",
        "own/modules.py",
        "own/deep/work.py",
        "own/mesh.obj",
        "engines/x/run.py",
        "render/image.py",
        "draw/image.py",
    ]
    others = ["engines/y/run.py", "own/__pycache__/a.pyc", "own/.hidden"]
    for name in files + others:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("1")
    monkeypatch.setattr(store, "PACKAGE", tmp_path)
    python = ModuleType("own_work")
    python.__file__ = str(tmp_path / "own/deep/work.py")
    monkeypatch.setitem(sys.modules, "own_work", python)

    def fn(job) -> None: ...

    fn.__module__ = "own_work"
    uses, items = ("engines.{engine}",), Runtime(image="draw")
    mod = Module("own.work", {}, {}, frozenset(), {"engine": "y"}, Runtime(), uses, fn, items)

    def key() -> str:
        return code_key(mod, {"engine": "x"}, "render")

    before = key()
    for name in others:
        (tmp_path / name).write_text("2")
        assert key() == before, name
    for name in files:
        (tmp_path / name).write_text("2")
        assert key() != before, name
        before = key()
    with pytest.raises(LookupError, match="engines.z"):
        code_key(mod, {"engine": "z"}, "base")
