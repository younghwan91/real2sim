"""Who computes a try, and how it stands: this computer, two at a time (`desk.py`), or one that is rented for it (`away.py`).

What stands around in the film holds things in every try, and in the unchanged scene that all of them are compared with: like with like. Only
whoever asks for a run without any change gets the scene as its film had it, without that.
"""

from __future__ import annotations

import atexit
import os
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import kept
from ..notes import read, write
from . import away
from . import desk as line
from .changes import changed
from .lab import Lab, forget, name_of, paced, shelve
from .words import BROKE, BROKE_OFF, Say

IN_ROOM = {
    "room": True
}  # the unchanged scene, where things can touch what stands around; `asked.plain` does not know it
WITHOUT_ASKING_S = 60.0  # what takes longer is not computed before somebody asks for it

_desk: line.Desk | None = None
_opening = threading.Lock()
_broken: set[str] = set()  # their process died; asked for again they run again


def unchanged(its: Lab) -> dict[str, Any]:
    """The scene as it was, as tries are compared with it."""
    return IN_ROOM if its.case.room else {}


def prepare(its: Lab, changes: dict[str, Any]) -> str:
    """The name of the try with these changes. What cannot be is refused, and what its engine needs is on the shelf."""
    name = name_of(its, changes)
    if (its.folder / name / "asked.json").exists():
        os.utime(its.folder / name)  # somebody wants it still, see `forget`
    else:
        its.folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=its.folder, prefix=".") as made:
            here = Path(made) / name
            shelve(its, here, changed(its.case, changes, here))
            write(here / "asked.json", {"changes": changes})
            try:
                here.rename(its.folder / name)
            except OSError:  # somebody who asked for the same at the same moment was first
                if not (its.folder / name / "asked.json").exists():
                    raise
    return name


def compute(its: Lab, first: Sequence[str], later: Sequence[str] = (), at_most_usd: Any = None) -> None:
    """Those of these tries that nobody has computed yet. `first`: somebody waits for just these. Renting a computer needs a sum."""
    original = as_it_was(its)
    ranks = dict.fromkeys(later, line.LATER) | dict.fromkeys(first, line.FIRST)
    if its.here:
        _ask(its, "compute", original, original)  # first, for the others wait only for what stands in line
        for name, rank in ranks.items():
            _ask(its, "compute", name, original, rank)
    elif left := [name for name in ranks if not _is_done(its, name) and state(its, name) in ("stopped", "failed")]:
        away.rent(its, left, at_most_usd)


def as_it_was(its: Lab, beforehand: bool = False) -> str:
    """The unchanged scene: computed at once when that is quick, or `beforehand`, when nobody waits for anything else. When the engine is
    elsewhere the run that is shown is that very one, and only has to be measured."""
    name = prepare(its, unchanged(its))
    if name in _broken:  # not again before somebody asks for a try
        return name
    rank = line.LAST if beforehand else line.FIRST
    if not its.here:
        _ask(its, "measure", name, name, rank, rollout=str(its.parts["rollout"]))
    elif (paced(its) or its.seconds) <= WITHOUT_ASKING_S:
        _ask(its, "compute", name, name, rank)
    else:
        return name
    if (
        not beforehand
        and its.ruler.real is not None
        and not (file := luck_file(its)).exists()
        and file.name not in _broken
    ):
        task = {"do": "luck", "runs": str(its.runs), "scene": its.id, "original": name, "file": file.name}
        _open().ask(file.name, task, line.LAST, after=name)
    return name


def luck_file(its: Lab) -> Path:
    return its.folder / f"luck-{name_of(its, unchanged(its))}.json"


def luck_to_come(its: Lab) -> bool:
    return _open().state(luck_file(its).name) is not None


def pace(its: Lab) -> float | None:
    """s that one try takes here; None: the first one is on its way, and then one knows."""
    return paced(its) or (its.seconds if its.seconds > WITHOUT_ASKING_S else None)


def state(its: Lab, name: str) -> str:
    """done, failed, waiting, running, or stopped: nobody is at it."""
    if done := read(its.folder / name / "done.json", None):
        return done["state"]
    if now := _open().state(name):
        return now
    if name in _broken:
        return "failed"
    there = None if its.here else away.state(its, name)
    if there != "done":
        return there or "stopped"
    _ask(its, "measure", name, as_it_was(its), rollout=str(away.rollout(its, name)))
    return "running"


def why(its: Lab, name: str) -> Say | None:
    """Why a try failed."""
    if done := read(its.folder / name / "done.json", None):
        return done["why"]
    if state(its, name) != "failed":
        return None
    return BROKE_OFF if name in _broken else BROKE


def stop(its: Lab, names: Sequence[str]) -> None:
    for name in names:
        _open().stop(name)
    if not its.here:
        away.stop(its, names)


def left_s(its: Lab, names: Sequence[str]) -> float:
    """About how long it takes until all of these are done."""
    left = [name for name in names if state(its, name) in ("waiting", "running")]
    if not its.here:
        return away.left_s(its, left)
    return -(-len(left) // line.HANDS) * (paced(its) or 0)


def close() -> None:
    """End all that is being computed on this computer."""
    global _desk
    with _opening:
        if _desk:
            _desk.close()
        _desk = None


atexit.register(close)


def _ask(its: Lab, do: str, name: str, original: str, rank: int = line.FIRST, **more: str) -> None:
    """Put it in line, behind the scene as it was, unless it is done."""
    if not _is_done(its, name):
        _broken.discard(name)
        task = {"do": do, "runs": str(its.runs), "scene": its.id, "name": name, "original": original} | more
        _open().ask(name, task, rank, after=None if name == original else original)


def _is_done(its: Lab, name: str) -> bool:
    return (its.folder / name / "done.json").exists()


def _open() -> line.Desk:
    global _desk
    with _opening:
        if _desk is None:
            forget()
            log = kept("tries", "worker.log")
            _desk = line.Desk(lambda: line.Hand(log), _ended)
        return _desk


def _ended(name: str, _: Mapping[str, Any], whole: bool) -> None:
    if not whole:
        _broken.add(name)
