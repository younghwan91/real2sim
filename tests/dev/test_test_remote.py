"""Tests for scripts/dev/test_remote.py without Modal: a fake queue, a fake function and a temporary project."""

from __future__ import annotations

import fcntl
import importlib.util
import io
import json
import os
import queue
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("remote_runner", PROJECT / "scripts/dev/test_remote.py")
remote = importlib.util.module_from_spec(_spec)
sys.modules["remote_runner"] = remote  # dataclasses look their module up
_spec.loader.exec_module(remote)

PYPROJECT = """
[project]
name = "real2sim"
version = "0.0.0"
requires-python = ">=3.11"
dependencies = ["numpy>=2 ; python_version > '3'"]
[project.optional-dependencies]
host = ["scipy"]
other = ["torch"]
[project.scripts]
greet = "real2sim:greet"
[dependency-groups]
dev = ["pytest"]
gpu = ["warp-lang", {include-group = "dev"}]
[tool.uv.sources]
torch = { index = "cpu", marker = "sys_platform == 'linux'" }
[[tool.uv.index]]
name = "cpu"
url = "https://download.pytorch.org/whl/cpu"
[tool.pytest.ini_options]
addopts = "-m 'not gpu'"
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A small project with the real spend recorder and a cap of 1 USD."""
    folder = tmp_path.resolve() / "project"
    write(folder / "pyproject.toml", PYPROJECT)
    write(folder / "uv.lock", "version = 1\n")
    write(folder / "src/real2sim/__init__.py", "def greet():\n    print('hello')\n")
    write(folder / "docs/spend-caps.json", json.dumps({"total_usd": 5, "items": {"test-remote": 1.0}}))
    write(folder / "docs/spend-billed.json", "{}")  # fresh, so the recorder does not ask Modal for its bill
    write(folder / remote.SPEND, (PROJECT / remote.SPEND).read_text())
    return folder


def rows(root: Path) -> list[dict]:
    log = root / "docs/spend.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


# --- arguments ---------------------------------------------------------------------------------


def test_what_follows_the_dashes_belongs_to_pytest(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = remote.parse(["--root", str(root), "--gpu", "L4", "--", "tests/a", "-k", "x", "--", "--timeout", "1"])
    assert (args.root, args.gpu, args.cores, args.mem_gib, args.timeout) == (root, "L4", 4, 8, 300)
    assert args.pytest == ["tests/a", "-k", "x", "--", "--timeout", "1"]
    monkeypatch.setattr(remote, "__file__", str(root / "scripts/dev/test_remote.py"))
    assert remote.parse([]).root == root  # the project the script lies in


@pytest.mark.parametrize(
    "argv", [["tests/a"], ["--gpu", "RTX"], ["--timeout", "901"], ["--timeout", "10"], ["--root", "/nowhere"]]
)
def test_bad_options_are_refused(argv: list[str], root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "__file__", str(root / "scripts/dev/test_remote.py"))
    with pytest.raises(SystemExit) as stop:
        remote.parse(argv)
    assert stop.value.code == 2


def test_the_callers_pytest_arguments_come_last() -> None:
    assert remote.pytest_arguments(None, ["-n", "0", "tests/a"]) == ["-n", "auto", "-n", "0", "tests/a"]
    assert remote.pytest_arguments("T4", ["-m", "slow"]) == ["-n", "auto", "-m", "gpu and not modal", "-m", "slow"]


# --- source and environment --------------------------------------------------------------------


def test_the_source_leaves_out_heavy_generated_and_private_files(root: Path) -> None:
    sent = ["tests/data/kept.txt", "recipes/a.toml", "scripts/x.py", "tests/test_a.py"]
    left_out = [".venv/a", ".cache/a", "spikes/a", "runs/a", "docs/a.md", "src/__pycache__/a.pyc", "uv.lock"]
    left_out += [".env", "src/.env.local", "src/key.pem", ".lane.json", ".pytest_cache/a"]
    for path in sent + left_out:
        write(root / path, path)
    (root / "data").symlink_to("/")  # a lane's data folder is a link into the base
    with tarfile.open(fileobj=io.BytesIO(remote.pack(root))) as archive:
        names = set(archive.getnames())
        assert archive.extractfile("recipes/a.toml").read() == b"recipes/a.toml"
    assert names >= {*sent, "pyproject.toml", "src/real2sim/__init__.py"}
    assert not names & {*left_out, "data"}


def test_too_much_source_is_refused_by_name(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "SOURCE_LIMIT", 100_000)
    write(root / "out/render.bin", "x" * 200_000)
    with pytest.raises(remote.Refused, match=r"out/render\.bin"):
        remote.pack(root)


def test_only_dependencies_change_the_app(root: Path) -> None:
    before = remote.environment(root, gpu=False)
    assert remote.tomllib.loads(before.pyproject)["tool"]["uv"]["sources"]["torch"]["index"] == "cpu"
    assert (before.extras, before.groups) == (("host",), ("dev",))
    write(root / "pyproject.toml", PYPROJECT.replace("not gpu", "not slow") + "# a comment\n")
    assert remote.environment(root, gpu=False).app == before.app
    write(root / "pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy>=1.17"'))
    assert remote.environment(root, gpu=False).app != before.app
    write(root / "pyproject.toml", PYPROJECT)
    write(root / "uv.lock", "version = 1\nrevision = 3\n")
    assert remote.environment(root, gpu=False).app != before.app
    gpu = remote.environment(root, gpu=True)
    assert gpu.app.startswith("r2s-test-gpu-") and gpu.groups == ("dev", "gpu")


# --- in the container --------------------------------------------------------------------------


class Channel:
    """Stands in for a modal.Queue: one list per partition."""

    def __init__(self) -> None:
        self.items: dict[str, list] = {}
        self.change = threading.Condition()

    def put(self, item, *, partition: str, partition_ttl: int) -> None:
        with self.change:
            self.items.setdefault(partition, []).append(item)
            self.change.notify_all()

    def get_many(self, n: int, *, block: bool, timeout: float | None, partition: str) -> list:
        with self.change:
            if block and not self.change.wait_for(lambda: self.items.get(partition), timeout):
                raise queue.Empty
            taken, self.items[partition] = self.items.get(partition, [])[:n], self.items.get(partition, [])[n:]
            return taken

    def len(self, *, partition: str) -> int:
        return len(self.items.get(partition, []))


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch) -> Channel:
    made = Channel()
    fake = SimpleNamespace(Queue=SimpleNamespace(from_name=lambda name, create_if_missing: made))
    monkeypatch.setitem(sys.modules, "modal", fake)
    return made


@pytest.fixture
def container(root: Path, channel: Channel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run run_pytest here on `root` plus one test file; returns its verdict and what it sent."""
    programs = tmp_path / "bin"  # its own, because run_pytest puts the project's scripts beside python
    programs.mkdir()
    for name in ("python", "pytest"):
        (programs / name).symlink_to(Path(sys.executable).with_name(name))
    monkeypatch.setattr(sys, "executable", str(programs / "python"))
    monkeypatch.setenv("PATH", str(programs), prepend=os.pathsep)
    monkeypatch.setattr(remote, "WORK", tmp_path / "work")

    def run(test: str, *arguments: str, limit: float = 60) -> tuple[dict, list]:
        write(root / "tests/test_it.py", test)
        verdict = remote.run_pytest("run", remote.pack(root), ["-n", "0", *arguments], 2, 1, limit)
        return verdict, channel.items["run"]

    return run


def test_the_container_runs_pytest_on_the_source(container) -> None:
    test = """
import os, real2sim, subprocess
def test_ok():
    assert subprocess.run(["greet"], capture_output=True, text=True, check=True).stdout == "hello\\n"
    assert not [name for name in os.environ if name.startswith("MODAL_")]
def test_bad():
    assert "one" == "two"
"""
    verdict, items = container(test)
    assert (remote.exit_status(verdict), items[0], items[-1]) == (1, "start", "end")
    output = b"".join(item for item in items if isinstance(item, bytes)).decode()
    assert "1 failed, 1 passed" in output and "assert 'one' == 'two'" in output


def test_a_run_past_its_limit_is_interrupted_and_reported(container) -> None:
    verdict, items = container("import time\ndef test_slow():\n    time.sleep(60)\n", limit=2)
    assert remote.exit_status(verdict) == remote.EXIT_TIMEOUT
    assert b"KeyboardInterrupt" in b"".join(item for item in items if isinstance(item, bytes))


def test_a_run_nobody_reads_stops_itself(container, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "WATCH", 0.5)
    started = time.monotonic()
    verdict, _ = container("import time\ndef test_slow():\n    time.sleep(60)\n")
    assert time.monotonic() - started < 20
    assert remote.exit_status(verdict) == 128 + 9


# --- at home -----------------------------------------------------------------------------------


def test_output_is_printed_as_it_comes(channel: Channel, tmp_path: Path, capfdbinary, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(os.fdopen(os.dup(1), "wb", 0)))
    note = tmp_path / "run.json"
    note.touch()

    def function(run: str, *arguments) -> dict:
        assert (run, arguments) == ("run", ("source", 8))
        for item in ("start", b"lost ", "start", b"kept\n", b"", "end"):  # the container was replaced once
            channel.put(item, partition=run, partition_ttl=1)
        return {"code": 0, "timed_out": False}

    verdict, began = remote.follow(SimpleNamespace(remote=function), note, "source", 8)
    out, err = capfdbinary.readouterr()
    assert (verdict["code"], out) == (0, b"lost kept\n") and began
    assert b"starts again" in err


def test_a_broken_run_raises(channel: Channel, tmp_path: Path) -> None:
    note = tmp_path / "run.json"
    note.touch()

    def function(run: str) -> dict:
        raise RuntimeError("container out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        remote.follow(SimpleNamespace(remote=function), note)


# --- the spend log -----------------------------------------------------------------------------

ROW = {"gpu": "T4", "cores": 8.0, "mem-gib": 16.0, "note": "/lane tests/a"}


@pytest.fixture
def home(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`root` as the project the script lies in, with an image that is already built."""
    monkeypatch.setattr(remote, "__file__", str(root / "scripts/dev/test_remote.py"))
    monkeypatch.setattr(remote, "use_modal_python", lambda: None)
    monkeypatch.setattr(remote.Environment, "app", "r2s-test-cpu-0")
    monkeypatch.setattr(remote, "find", lambda env, state: "found")
    monkeypatch.setenv(remote.BEGAN, "0")
    return root


def cap(root: Path, usd: float) -> None:
    write(root / "docs/spend-caps.json", json.dumps({"total_usd": 5, "items": {"test-remote": usd}}))


def test_a_lane_records_in_its_base(root: Path, tmp_path: Path) -> None:
    write(tmp_path / "lane/.lane.json", json.dumps({"base": str(root)}))
    assert remote.base_of(tmp_path / "lane") == root == remote.base_of(root)


def test_a_finished_run_is_recorded_once(root: Path) -> None:
    row = dict(ROW)
    with remote.noted(root, row, worst=0.02) as note:
        assert remote.settle(root) == 0.02  # another invocation meanwhile leaves it alone, but counts it
        assert note.is_file() and not rows(root)
        row["seconds"] = 3.2  # what the container reports
    (logged,) = rows(root)
    assert (logged["spike"], logged["gpu"], logged["cores"], logged["mem_gib"]) == ("test-remote", "T4", 8.0, 16.0)
    assert (logged["note"], logged["seconds"]) == ("/lane tests/a", 3.2)
    assert remote.settle(root) == 0
    assert len(rows(root)) == 1 and not note.exists()


def test_a_broken_run_is_recorded_until_its_container_notices(root: Path) -> None:
    with pytest.raises(KeyboardInterrupt), remote.noted(root, dict(ROW), worst=0.02):
        raise KeyboardInterrupt
    assert rows(root)[0]["seconds"] >= 2 * remote.WATCH


def test_a_killed_run_is_recorded_by_the_next_invocation(root: Path) -> None:
    note = root / remote.STATE / "running/killed.json"
    write(note, json.dumps({"started": time.time() - 100, "row": ROW, "worst": 0.02}))
    os.utime(note, (time.time() - 40,) * 2)  # last seen alive 60 s after its start
    with open(note) as other:  # a second invocation got there first
        fcntl.flock(other, fcntl.LOCK_EX)
        remote.settle(root)
        assert not rows(root)
    remote.settle(root)
    assert rows(root)[0]["seconds"] == pytest.approx(60 + 2 * remote.WATCH, abs=1)
    assert not note.exists()


def test_the_worst_case_is_the_whole_timeout() -> None:
    assert remote.worst_case(PROJECT, "none", 4, 8, 300) == pytest.approx(0.02105, abs=1e-5)
    for gpu in remote.GPUS:
        assert remote.worst_case(PROJECT, gpu, 4, 8, 300) > 0.06


def test_a_run_starts_only_if_its_worst_case_fits(home: Path, capsys) -> None:
    cap(home, 0.03)
    assert remote.main(["--prewarm"]) == 0  # at most 0.021 USD
    assert remote.main(["--prewarm", "--gpu", "T4"]) == remote.EXIT_CAPPED  # 0.066
    assert "STOP" in capsys.readouterr().err
    with remote.noted(home, dict(ROW), worst=0.021):  # a run that goes on may still use most of the cap
        assert remote.main(["--prewarm"]) == remote.EXIT_CAPPED
        assert "0.021 USD of that is for runs still going" in capsys.readouterr().err
        assert remote.main(["--prewarm", "--timeout", "60"]) == 0


def test_nothing_starts_once_the_cap_is_reached(home: Path, capsys) -> None:
    remote.record(home, ROW | {"seconds": 5000})  # 1.45 USD: over the cap of 1
    assert "docs/spend-caps.json is changed" in capsys.readouterr().err
    assert remote.main(["--prewarm"]) == remote.EXIT_CAPPED
    assert "STOP" in capsys.readouterr().err
    cap(home, 2.0)
    assert remote.main(["--prewarm"]) == 0


def test_a_cost_that_cannot_be_recorded_is_an_error(root: Path) -> None:
    with pytest.raises(RuntimeError, match="not in the spend log"):
        remote.record(root, ROW | {"gpu": "unknown", "seconds": 1})
