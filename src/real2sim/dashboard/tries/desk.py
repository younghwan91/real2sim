"""Who computes what is tried out: two at a time on this computer, the rest in line, and any of them can be stopped.

A hand is a process of its own, so that a run that breaks or is stopped takes nothing else with it.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

HANDS = 2
IDLE_S = 60.0  # after so long without work a hand's process ends
LIMIT_S = 900.0  # no run may take longer
FIRST, LATER, LAST = range(3)  # what a person waits for, one of many, what can wait
THREADS = ("OMP", "OPENBLAS", "MKL", "NUMEXPR")

Task = dict[str, Any]


class Worker(Protocol):
    def work(self, task: Task) -> bool:
        """Does it. False: it was stopped, or its process died."""

    def stop(self) -> None: ...

    def rest(self) -> None:
        """Nothing to do for a while."""


@dataclass(order=True)
class _Job:
    rank: tuple[int, int]
    name: str = field(compare=False)
    task: Task = field(compare=False)
    after: str | None = field(compare=False)


class Desk:
    """`told(name, task, whole)` hears of everything that ends by itself, and whether it was done."""

    def __init__(self, hand: Callable[[], Worker], told: Callable[[str, Task, bool], None]) -> None:
        self._line: dict[str, _Job] = {}
        self._running: dict[str, tuple[_Job, Worker]] = {}
        self._stopped: set[str] = set()
        self._number, self._told, self._open = itertools.count(), told, True
        self._change = threading.Condition()
        self._threads = [threading.Thread(target=self._serve, args=(hand(),), name=f"tries-{k}") for k in range(HANDS)]
        for thread in self._threads:
            thread.start()

    def ask(self, name: str, task: Task, rank: int = LATER, after: str | None = None) -> None:
        """Puts it in line, unless it is there already or being done. `after`: it waits until that one is no longer here."""
        with self._change:
            if name in self._running and name not in self._stopped:
                return
            known = self._line.get(name)
            if known is None or rank < known.rank[0]:
                self._line[name] = _Job((rank, next(self._number)), name, task, after)
                self._make_way()
                self._change.notify_all()

    def state(self, name: str) -> str | None:
        with self._change:
            going = name in self._running and name not in self._stopped  # its process may still be about to end
            return "waiting" if name in self._line else "running" if going else None

    def stop(self, name: str) -> None:
        with self._change:
            self._line.pop(name, None)
            if name in self._running and name not in self._stopped:
                self._stopped.add(name)
                self._running[name][1].stop()

    def close(self) -> None:
        with self._change:
            self._open = False
            self._line.clear()
            self._stopped |= set(self._running)
            for _, hand in self._running.values():
                hand.stop()
            self._change.notify_all()
        for thread in self._threads:
            thread.join()

    def _serve(self, hand: Worker) -> None:
        while (job := self._next(hand)) is not None:
            whole = hand.work(job.task)
            with self._change:
                del self._running[job.name]
                told = job.name not in self._stopped
                self._stopped.discard(job.name)
                self._make_way()
                self._change.notify_all()
            if told:
                self._told(job.name, job.task, whole)
        hand.rest()

    def _next(self, hand: Worker) -> _Job | None:
        """The first in line that need not wait for another; None: it is over."""
        with self._change:
            while self._open:
                if ready := self._ready():
                    job = self._line.pop(ready[0].name)
                    self._running[job.name] = job, hand
                    return job
                if not self._change.wait(IDLE_S):
                    hand.rest()
            return None

    def _ready(self) -> list[_Job]:
        """What need not wait for another, the first in line first."""
        there = {*self._line, *self._running}
        return [j for j in sorted(self._line.values()) if j.after not in there and j.name not in self._running]

    def _make_way(self) -> None:
        """What can wait gives its hand to what somebody waits for, and is done anew afterwards."""
        wanted = sum(job.rank[0] < LAST for job in self._ready()) - (HANDS - len(self._running))
        for job, hand in list(self._running.values()):
            if wanted > 0 and job.rank[0] == LAST and job.name not in self._stopped:
                self._stopped.add(job.name)
                self._line[job.name] = job
                hand.stop()
                wanted -= 1


class Hand:
    """A process of `worker.py` that does one task after another. It starts with the first one."""

    def __init__(self, log: Path) -> None:
        self._log, self._process = log, None

    def work(self, task: Task) -> bool:
        process = self._process or self._start()
        late = threading.Timer(LIMIT_S, process.kill)
        late.start()
        try:
            process.stdin.write(json.dumps(task) + "\n")
            process.stdin.flush()
            done = process.stdout.readline() == "done\n"
        except (BrokenPipeError, ValueError):
            done = False
        finally:
            late.cancel()
        if not done:
            self.rest()
        return done

    def stop(self) -> None:
        if process := self._process:
            process.kill()

    def rest(self) -> None:
        if process := self._process:
            self._process = None
            process.kill()
            process.communicate()

    def _start(self) -> subprocess.Popen:
        self._log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ | {f"{library}_NUM_THREADS": "1" for library in THREADS}
        env |= {"PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
        command = [sys.executable, "-m", "real2sim.dashboard.tries.worker"]
        with self._log.open("ab") as log:
            pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": log}
            self._process = subprocess.Popen(command, env=env, text=True, **pipes)
        return self._process
