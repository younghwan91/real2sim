"""The first look at a film as a process of its own: never more than one at a draft, however many pages and servers ask.

runs/drafts/<id>/.look    locked by the process as long as it lives; holds its number, and how often one was begun
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TextIO

from ..notes import read, write
from .look import BROKE

LOCK, FOUND = ".look", "found.json"
WAITING: dict[str, Any] = {"stage": "waiting", "refused": None, "pieces": []}
MOST = 2  # looks that end without a word, with the computer or for want of memory, before the film is given up


def found(folder: Path) -> dict[str, Any]:
    """What it has found so far. One that ended without a word is begun once more."""
    if read(folder / FOUND, WAITING)["stage"] != "over":
        begin(folder)
    return read(folder / FOUND, WAITING)


def begin(folder: Path) -> None:
    """Unless somebody looks already."""
    with open(folder / LOCK, "a+") as lock:
        if not _took(lock) or read(folder / FOUND, WAITING)["stage"] == "over":
            return
        begun = _said(lock)[1] + 1
        if begun <= MOST:
            _start(folder, lock, begun)
        else:
            write(folder / FOUND, WAITING | BROKE)


def again(folder: Path, change: Callable[[], None]) -> None:
    """From the beginning, after `change`: whoever looks at what is no longer wanted stops first."""
    with ended(folder) as lock:
        change()
        write(folder / FOUND, WAITING)
        _start(folder, lock, 1)


@contextlib.contextmanager
def ended(folder: Path) -> Iterator[TextIO]:
    """Nobody looks, and nobody begins to as long as this lasts."""
    with open(folder / LOCK, "a+") as lock:
        while not _took(lock):
            look, _ = _said(lock)
            if look is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(look, signal.SIGKILL)  # and the ffmpeg that it may have started
            time.sleep(0.02)
        yield lock


def start(folder: Path, lock: int) -> int:
    """The process takes the open file with the lock along, and leads a session of its own: Ctrl-C on the server is not meant for it. Its number."""
    command = [sys.executable, "-m", "real2sim.dashboard.drafts.look", str(folder)]
    with open(folder / "look.log", "ab") as log:
        its = {"stdin": subprocess.DEVNULL, "stdout": log, "stderr": log, "pass_fds": [lock], "start_new_session": True}
        process = subprocess.Popen(command, **its)
    threading.Thread(target=process.wait, daemon=True).start()  # so that it does not stay behind as a zombie
    return process.pid


def _start(folder: Path, lock: TextIO, begun: int) -> None:
    lock.truncate(0)  # nobody shall take the number of a process that is no more for that of this one
    process = start(folder, lock.fileno())
    lock.write(f"{process} {begun}")


def _took(lock: TextIO) -> bool:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _said(lock: TextIO) -> tuple[int | None, int]:
    """The number of the process, None as long as it is about to be started; and how many were begun."""
    lock.seek(0)
    words = lock.read().split()
    return (int(words[0]), int(words[1])) if len(words) == 2 else (None, 0)
