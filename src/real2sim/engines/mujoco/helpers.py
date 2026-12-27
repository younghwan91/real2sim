"""Other processes that work beside this one: a step of the engine is half Python, and Python runs one thread at a time.

They are plain interpreters that read their work from a pipe, because `multiprocessing` would import the caller's
script again, or fork a process that has threads. There is one team for the whole process, however many simulators
share it, and it stays ready until the process ends.
"""

from __future__ import annotations

import atexit
import os
import pickle
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Any

START = """
import pickle, sys
sys.path[:] = pickle.load(sys.stdin.buffer)
from real2sim.engines.mujoco.helpers import serve
serve()
"""
TEAM: list[subprocess.Popen] = []
TALK = threading.Lock()  # one question at a time: an answer does not say whose it is


def run(count: int, work: Callable[[Sequence[Any]], list[Any]], jobs: Sequence[Any]) -> list[Any]:
    """`work(jobs)`, shared out to `count` processes. `work` and `jobs` go through pickle."""
    made: list[Any] = [None] * len(jobs)
    with TALK:
        try:
            while len(TEAM) < count:
                TEAM.append(_helper())
            for k in range(count):
                _send(TEAM[k].stdin, (work, jobs[k::count]))
            for k in range(count):
                made[k::count] = pickle.load(TEAM[k].stdout)
        except (EOFError, BrokenPipeError):
            dismiss()
            raise RuntimeError("a helper process of the MuJoCo adapter died; its message stands above") from None
        except BaseException:
            dismiss()  # an answer left in a pipe would be taken for that of the next question
            raise
    return made


def serve() -> None:
    """What a helper does: its share of one question after another, until nobody asks any more."""
    answers = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # whatever a library prints must not get into the answers
    while True:
        try:
            work, share = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        _send(answers, work(share))


@atexit.register
def dismiss() -> None:
    while TEAM:
        helper = TEAM.pop()
        helper.kill()
        helper.communicate()


os.register_at_fork(after_in_child=TEAM.clear)  # a forked copy of this process must not talk into the same pipes


def _helper() -> subprocess.Popen:
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    pipe = subprocess.PIPE
    helper = subprocess.Popen([sys.executable, "-c", START], stdin=pipe, stdout=pipe, env=env)
    _send(helper.stdin, sys.path)
    return helper


def _send(pipe: Any, thing: object) -> None:
    pickle.dump(thing, pipe, pickle.HIGHEST_PROTOCOL)
    pipe.flush()
