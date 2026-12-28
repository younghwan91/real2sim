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
from .changes import Case, with_room
from .lab import ENGINE, Lab, case_of, lab, paced, read, rollout_of, took, write
from .words import Say

LUCK_S, LUCK_RUNS = 40.0, (4, 16)
BROKE = {
    "en": "The simulation became unstable and was given up.",
    "ko": "시뮬레이션이 불안정해져 중간에 그만두었습니다.",
}


def compute(runs: str, scene: str, name: str, original: str) -> None:
    """One try, from what its engine is given to what is said about it."""
    begin, its = time.perf_counter(), lab(Path(runs), scene)
    folder = its.folder / name
    case, unchanged = case_of(its, name), not read(folder / "asked.json")["changes"]
    run, why = _roll(dataclasses.replace(case, room={}) if unchanged else case)
    said: dict[str, Any] = {"state": "failed", "why": why}
    if run is not None:
        run.save(folder / "rollout")
        was = run if name == original else rollout_of(its, original)
        said = {
            "state": "done",
            "why": None,
            "facts": its.ruler.facts(run, case, was),
            "against": _against(its, run, case, was),
        }
        if name == original:
            said["drift"] = its.ruler.apart(run, case, Rollout.load(its.parts["rollout"]))
    seconds = time.perf_counter() - begin
    took(its, seconds)
    write(folder / "done.json", said | {"seconds": round(seconds, 3)})


def _roll(case: Case) -> tuple[Rollout | None, Say | None]:
    """The run, without what only stands around, or why there is none."""
    with warnings.catch_warnings(record=True) as heard, tempfile.TemporaryDirectory() as here:
        warnings.simplefilter("always")
        whole = with_room(case, Path(here))
        try:
            [run] = load_engine(ENGINE, whole.scene, whole.params, threads=1).run([{}])
        except Refused as refusal:
            en, ko = "The physics engine does not take this", "물리 엔진이 받아들이지 않습니다"
            return None, {"en": f"{en}: {refusal.detail}", "ko": f"{ko}: {refusal.detail}"}
    for warning in heard:
        print(warning.message, file=sys.stderr, flush=True)
    if run is None:
        return None, BROKE
    pos, quat = ({i: x for i, x in table.items() if i in case.scene.roles} for table in (run.pos, run.quat))
    return dataclasses.replace(run, pos=pos, quat=quat), None


def _against(its: Lab, run: Rollout, case: Case, was: Rollout | None) -> dict[str, Any]:
    return {
        "real": its.ruler.from_film(run, case),
        "original": None if was is None else its.ruler.apart(run, case, was),
    }


def luck(runs: str, scene: str, file: str) -> None:
    """How much of a difference between two runs says nothing. The more a run costs, the fewer have to do."""
    its = lab(Path(runs), scene)
    count = min(max(int(LUCK_S / (paced(its) or LUCK_S)), LUCK_RUNS[0]), LUCK_RUNS[1])
    with tempfile.TemporaryDirectory() as here:
        whole = with_room(its.case, Path(here))
        engine = load_engine(ENGINE, whole.scene, whole.params, threads=1)
        write(its.folder / file, its.ruler.luck(engine.run, whole.params, count))


DOES = {"compute": compute, "luck": luck}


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
