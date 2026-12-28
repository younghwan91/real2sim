"""The first look is a process of its own, and there is never a second one at the same draft."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from real2sim.dashboard.drafts import look, looking

SLEEPS = "import time; time.sleep(60)"
ENDS = "import sys; sys.exit(1)"


@pytest.fixture
def begun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[subprocess.Popen]]:
    """The processes that were begun; `SLEEPS` or `ENDS` in the file `does` is what each of them does."""
    popen, processes = subprocess.Popen, []
    (tmp_path / "does").write_text(SLEEPS)

    def instead(command: list[str], **how) -> subprocess.Popen:
        assert command[1:3] == ["-m", "real2sim.dashboard.drafts.look"]
        processes.append(popen([sys.executable, "-c", (tmp_path / "does").read_text()], **how))
        return processes[-1]

    monkeypatch.setattr(looking.subprocess, "Popen", instead)
    yield processes
    for process in processes:
        process.kill()


def test_however_many_ask_one_looks(tmp_path: Path, begun: list) -> None:
    with ThreadPoolExecutor(8) as pool:  # threads of one server; each opens the lock anew, as another server would
        states = [found["stage"] for found in pool.map(lambda _: looking.found(tmp_path), range(24))]
    assert set(states) == {"waiting"} and len(begun) == 1


def test_one_that_ends_without_a_word_is_begun_once_more_and_then_given_up(tmp_path: Path, begun: list) -> None:
    (tmp_path / "does").write_text(ENDS)
    _until(lambda: looking.found(tmp_path)["stage"] == "over")
    assert len(begun) == looking.MOST and looking.found(tmp_path)["refused"]["code"] == "look_broke"
    _until(lambda: not any(Path(f"/proc/{process.pid}").exists() for process in begun))  # nor is there a zombie


def _until(true: Callable[[], bool]) -> None:
    end = time.monotonic() + 30
    while not true():
        assert time.monotonic() < end
        time.sleep(0.02)


def test_another_part_ends_the_look_at_the_first_one(tmp_path: Path, begun: list) -> None:
    looking.found(tmp_path)
    looking.again(tmp_path, lambda: (tmp_path / "said.json").write_text("{}"))
    first, second = begun
    assert first.wait(5) == -9 and second.poll() is None
    assert (tmp_path / "said.json").exists() and json.loads((tmp_path / "found.json").read_text()) == looking.WAITING


def test_a_look_ends_with_all_that_it_has_started(tmp_path: Path, begun: list) -> None:
    """An ffmpeg that went on would write into the clip of the next look."""
    child, told = "['sleep', '60']", str(tmp_path / "child")
    (tmp_path / "does").write_text(
        f"import subprocess, time; print(subprocess.Popen({child}).pid, file=open({told!r}, 'w'), flush=True); time.sleep(60)"
    )
    looking.found(tmp_path)
    _until(lambda: (tmp_path / "child").exists() and (tmp_path / "child").read_text().strip())
    looking.again(tmp_path, lambda: None)
    child = Path(f"/proc/{(tmp_path / 'child').read_text().strip()}/stat")
    _until(lambda: not child.exists() or child.read_text().split()[2] == "Z")


def test_ctrl_c_is_not_meant_for_the_look(tmp_path: Path, begun: list) -> None:
    looking.found(tmp_path)
    assert os.getsid(begun[0].pid) == begun[0].pid != os.getsid(0)


def test_nobody_kills_a_process_that_only_has_the_number_of_an_old_look(tmp_path: Path, begun: list) -> None:
    (tmp_path / looking.LOCK).write_text(f"{os.getpid()} 1")  # it is over, and its number was given to this one
    with looking.ended(tmp_path):
        assert looking.found(tmp_path) == looking.WAITING and not begun


def test_a_file_that_is_too_much_for_the_memory_is_an_answer(tmp_path: Path) -> None:
    code = "import sys; from pathlib import Path; from real2sim.dashboard.drafts import look; look.MOST_BYTES = 2**30; "
    code += "look.look = lambda folder: look.np.ones(2**31, look.np.uint8); look.main(Path(sys.argv[1]))"
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=False)
    assert done.returncode and "MemoryError" in done.stderr
    assert look.read(tmp_path / "found.json")["refused"]["code"] == "look_broke"
