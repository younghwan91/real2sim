"""The process that computes: it reads one task per line, does it, and answers `done`. `desk.py` starts and ends it."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import json
import os
import signal
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

from ...contract import Refused, Rollout, load_engine
from ..notes import read, write
from .changes import Case, with_room
from .lab import Lab, case_of, lab, paced, rollout_of, took
from .words import BROKE, Say

LUCK_S, LUCK_RUNS = 40.0, (4, 16)


def compute(runs: str, scene: str, name: str, original: str) -> None:
    """One try, from what its engine is given to what is said about it."""
    begin, its = time.perf_counter(), lab(Path(runs), scene)
    case, unchanged = case_of(its, name), not read(its.folder / name / "asked.json")["changes"]
    run, why = _roll(its.engine_name, dataclasses.replace(case, room={}) if unchanged else case)
    said = {"state": "failed", "why": why} if run is None else _said(its, name, original, case, run)
    if run is not None and name == original:
        said["drift"] = its.ruler.apart(run, case, Rollout.load(its.parts["rollout"]))
    seconds = time.perf_counter() - begin
    took(its, seconds)
    write(its.folder / name / "done.json", said | {"seconds": round(seconds, 3)})


def measure(runs: str, scene: str, name: str, original: str, rollout: str) -> None:
    """A try that was computed elsewhere: only what is said about it."""
    its = lab(Path(runs), scene)
    write(its.folder / name / "done.json", _said(its, name, original, case_of(its, name), Rollout.load(rollout)))


def _said(its: Lab, name: str, original: str, case: Case, run: Rollout) -> dict[str, Any]:
    """The run is kept, and measured against the film and the scene as it was."""
    run.save(its.folder / name / "rollout")
    was = run if name == original else rollout_of(its, original)
    against = {"real": its.ruler.from_film(run, case), "original": its.ruler.apart(run, case, was)}
    return {"state": "done", "why": None, "facts": its.ruler.facts(run, case, was), "against": against}


def _roll(engine: str, case: Case) -> tuple[Rollout | None, Say | None]:
    """The run, without what only stands around, or why there is none."""
    with warnings.catch_warnings(record=True) as heard, tempfile.TemporaryDirectory() as here:
        warnings.simplefilter("always")
        whole = with_room(case, Path(here))
        try:
            [run] = load_engine(engine, whole.scene, whole.params, threads=1).run([{}])
        except Refused as refusal:
            en, ko = "The physics engine does not take this", "물리 엔진이 받아들이지 않습니다"
            return None, {"en": f"{en}: {refusal.detail}", "ko": f"{ko}: {refusal.detail}"}
    for warning in heard:
        print(warning.message, file=sys.stderr, flush=True)
    if run is None:
        return None, BROKE
    pos, quat = ({i: x for i, x in table.items() if i in case.scene.roles} for table in (run.pos, run.quat))
    return dataclasses.replace(run, pos=pos, quat=quat), None


def luck(runs: str, scene: str, original: str, file: str) -> None:
    """How much of a difference between two runs says nothing. The more a run costs, the fewer have to do; when each has to be paid for, the
    one that is there: then only the doubt of the film is known, and not what a slightly other start would do."""
    its = lab(Path(runs), scene)
    if not its.here:
        write(its.folder / file, its.ruler.luck(lambda _: [rollout_of(its, original)], its.case.params, 1))
        return
    count = min(max(int(LUCK_S / (paced(its) or LUCK_S)), LUCK_RUNS[0]), LUCK_RUNS[1])
    with tempfile.TemporaryDirectory() as here:
        whole = with_room(its.case, Path(here))
        engine = load_engine(its.engine_name, whole.scene, whole.params, threads=1)
        write(its.folder / file, its.ruler.luck(engine.run, whole.params, count))


DOES = {"compute": compute, "measure": measure, "luck": luck}


def main() -> None:
    with contextlib.suppress(AttributeError, OSError):
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: do not outlive the server
    with contextlib.suppress(OSError):
        os.nice(5)  # whoever sits at this computer comes first
    answers = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # what a library prints is no answer
    for line in sys.stdin:
        task = json.loads(line)
        DOES[task.pop("do")](**task)
        print("done", file=answers, flush=True)


if __name__ == "__main__":
    main()
