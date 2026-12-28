"""The same scene with changes, computed by the scene's own engine: one try, or one number through a range.

Whatever decides a result decides its name (`lab.py`), so the same change is computed once and found again. Two are computed at a time on
this computer (`desk.py`). A scene whose engine needs another computer is not started here.

The scene as it was exists twice. Its film was computed without the furniture that stands around, and so is the try without any change. Every
other try has a room that holds things, and is compared with the unchanged scene in such a room: like with like.
"""

from __future__ import annotations

import asyncio
import atexit
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from starlette.requests import Request

from .. import Trouble, guard, kept
from . import desk as line
from . import take
from .asked import plain
from .changes import changed
from .knobs import knobs, spread, told, value_of, varied
from .lab import Lab, lab, name_of, paced, parts_of, read, shelve, write
from .measures import MEASURES, nearest
from .words import impossible, out_of_range

NAME = re.compile(r"[0-9a-f]{16}")
MANY = 2, 32  # so many values a range may have
LONG_NAME = 80
MOST_FILM_BYTES = 2 * 1024**3  # of the pictures of a film on their way here
WITHOUT_ASKING_S = 60.0  # what takes longer is not started before somebody asks for it

IN_ROOM = {"room": True}  # no change a person makes, so `asked.plain` does not know it

_desk: line.Desk | None = None
_opening = threading.Lock()
_broken: set[str] = set()  # their process died; asked for again they run again


# --- what the page asks for ------------------------------------------------------------------------


def about(runs: Path, scene: str) -> dict[str, Any]:
    """What can be tried in a scene, how long that takes, and what was kept. The scene as it was is computed on the way: every other run
    is compared with it, and it tells how long one takes."""
    its = lab(runs, scene)
    name, version = its.engine.split("@")
    pace, as_it_was = paced(its), name_of(its, {})
    if its.here and (pace or its.seconds) <= WITHOUT_ASKING_S:
        as_it_was = _put(runs, its, {}, line.FIRST)
        _measure_luck(runs, its, as_it_was)
    return {
        "scene": scene, "here": its.here, "engine": {"name": ENGINES.get(name, name), "version": version},
        "made": {"seconds": its.seconds, "usd": its.usd}, "at_once": line.HANDS, "pace": pace,
        "original": _short(its, as_it_was), "luck": _luck(its, as_it_was), "measured_from": "video" if its.ruler.real is not None else "original", "drift": _drift(its, as_it_was),
        "knobs": knobs(its.case), "kept": _kept(its),
    }  # fmt: skip


def start(runs: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    its = _computing(runs, body)
    name = _put(runs, its, plain(body.get("changes", {}), its.case), line.FIRST)
    return {"id": name, "state": _state(its, name)}


def sweep(runs: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    """`vary`: {name of a knob, low, high, count}. Every value is checked before the first one runs."""
    its = _computing(runs, body)
    base, vary = plain(body.get("changes", {}), its.case), dict(body.get("vary") or {})
    knob = next((knob for knob in knobs(its.case) if knob["name"] == vary.get("name")), None)
    if knob is None:
        raise impossible("no_such_number", "There is no such number to vary.", "바꿀 수 있는 값이 아닙니다.")
    values = _values(knob, vary)
    changes = [plain(varied(base, knob["name"], value, its.case), its.case) for value in values]
    name = name_of(its, base, knob["name"], values)
    own = {"id": _put(runs, its, base or _unchanged(its), line.FIRST), "value": value_of(base, knob, its.case)}
    ids = [_put(runs, its, change or _unchanged(its), line.LATER) for change in changes]
    tries = [{"id": i, "value": value} for i, value in zip(ids, values, strict=True)]
    write(its.folder / f"{name}.json", {"changes": base, "vary": knob, "own": own, "tries": tries})
    _measure_luck(runs, its, name_of(its, {}))
    return {"id": name, "tries": ids}


def find(runs: Path, name: str) -> dict[str, Any]:
    """One try."""
    its = _of(runs, name)
    changes = read(its.folder / name / "asked.json")["changes"]
    done = read(its.folder / name / "done.json", {})
    return {
        "id": name, "scene": its.id, "changes": changes, "say": told(changes, its.case), "name": _names(its).get(name),
        "state": _state(its, name), "seconds": done.get("seconds"), "why": _why(name, done),
        "facts": done.get("facts", []), "against": done.get("against"), "own_world": _has_own_things(changes),
    }  # fmt: skip


def find_sweep(runs: Path, name: str) -> dict[str, Any]:
    its = _of(runs, name, sweeps=True)
    asked = read(its.folder / f"{name}.json")
    tries = [_short(its, one["id"], one["value"]) for one in asked["tries"]]
    own = _short(its, asked["own"]["id"], asked["own"]["value"])
    states, knob = {one["state"] for one in tries}, asked["vary"]
    luck, known = _luck(its, name_of(its, {})), [one for one in [*tries, own] if one["far"]]
    near = {
        measure: nearest(
            [(one["value"], one["far"][measure]) for one in known],
            (luck or {}).get(measure),
            knob["least"],
            knob["most"],
        )
        for measure in MEASURES
    }
    going = states & {"waiting", "running"}
    left = sum(one["state"] in ("waiting", "running") for one in tries)
    return {
        "id": name, "scene": its.id, "name": _names(its).get(name), "vary": knob, "changes": asked["changes"],
        "say": told(asked["changes"], its.case), "tries": tries, "own": own, "luck": luck, "nearest": near,
        "state": "running" if going else "stopped" if "stopped" in states else "done",
        "left_s": -(-left // line.HANDS) * (paced(its) or 0) if left else 0,
    }  # fmt: skip


def stop(runs: Path, name: str) -> dict[str, Any]:
    its = _of(runs, name)
    _open().stop(name)
    return {"id": name, "state": _state(its, name)}


def stop_sweep(runs: Path, name: str) -> dict[str, Any]:
    its = _of(runs, name, sweeps=True)
    for one in read(its.folder / f"{name}.json")["tries"]:
        _open().stop(one["id"])
    return {"id": name}


def keep(runs: Path, name: str, body: Mapping[str, Any], sweeps: bool = False) -> dict[str, Any]:
    """With a name it is found again in the list of its scene; without one it is taken off that list."""
    its, called = _of(runs, name, sweeps), body.get("name")
    called = called.strip() if isinstance(called, str) else None
    if called and len(called) > LONG_NAME:
        said = f"이름은 {LONG_NAME}자까지 쓸 수 있습니다."
        raise impossible("long_name", f"A name can have {LONG_NAME} letters at most.", said)
    names = {known: it for known, it in _names(its).items() if known != name} | ({name: called} if called else {})
    write(its.folder / "names.json", names)
    return {"id": name, "name": called or None}


def parts(runs: Path, name: str) -> dict[str, Path]:
    """As `scenes.parts`, for a try that is done."""
    its = _of(runs, name)
    if _state(its, name) != "done":
        raise Trouble(409, "not_done", "This try is not done yet.", "아직 끝나지 않은 실험입니다.")
    return parts_of(its, name)


def as_model(runs: Path, name: str) -> bytes:
    """A try as a zip for MuJoCo."""
    its = _of(runs, name)
    return take.packed(its, name, told(read(its.folder / name / "asked.json")["changes"], its.case))


def as_table(runs: Path, name: str) -> str:
    """The numbers of a range as CSV."""
    its, swept = _of(runs, name, sweeps=True), find_sweep(runs, name)
    tries = {one["id"]: find(runs, one["id"]) for one in [*swept["tries"], swept["own"]]}
    return take.table(read(its.folder / f"{name}.json"), swept, tries, its)


async def receive_film(runs: Path, name: str, request: Request) -> dict[str, str]:
    """The page draws the pictures of a try, one for each of the video, and sends them all at once; here they become its film."""
    target, pictures = film(runs, name), kept("tries", f"{uuid.uuid4().hex}.pictures")
    try:
        await guard.received(request, pictures, MOST_FILM_BYTES)
        await asyncio.to_thread(take.film, _of(runs, name), pictures, target)
    finally:
        pictures.unlink(missing_ok=True)
    return {"film": f"/api/tries/{name}/{target.name}"}


def film(runs: Path, name: str) -> Path:
    """Where the film of a try lies, when the page has made one."""
    return _of(runs, name).folder / name / "film.mp4"


def close() -> None:
    """End all that is being computed."""
    global _desk
    with _opening:
        if _desk:
            _desk.close()
        _desk = None


atexit.register(close)


# --- behind it -------------------------------------------------------------------------------------

ENGINES = {"mujoco": "MuJoCo", "superdex": "SuperDex", "newton": "Newton", "zozo": "ZOZO"}


def _computing(runs: Path, body: Mapping[str, Any]) -> Lab:
    its = lab(runs, str(body.get("scene")))
    if not its.here:
        raise Trouble(
            409, "not_here", "The physics engine of this scene does not run on this computer.",
            "이 장면의 물리 엔진은 이 컴퓨터에서 돌아가지 않습니다.",
        )  # fmt: skip
    return its


def _open() -> line.Desk:
    global _desk
    with _opening:
        if _desk is None:
            log = kept("tries", "worker.log")
            _desk = line.Desk(lambda: line.Hand(log), _ended)
        return _desk


def _ended(name: str, task: line.Task, whole: bool) -> None:
    if not whole:
        _broken.add(name)


def _unchanged(its: Lab) -> dict[str, Any]:
    """The scene as it was, as tries are compared with it."""
    return IN_ROOM if its.case.room else {}


def _put(runs: Path, its: Lab, changes: dict[str, Any], rank: int) -> str:
    """The name of the try with these changes. What is not known yet is checked and put in line, behind the scene as it was."""
    name = name_of(its, changes)
    folder = its.folder / name
    if not (folder / "asked.json").exists():
        its.folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=its.folder, prefix=".") as made:
            here = Path(made) / name
            shelve(its, here, changed(its.case, changes, here))
            write(here / "asked.json", {"changes": changes})
            shutil.rmtree(folder, ignore_errors=True)
            here.rename(folder)
    if not (folder / "done.json").exists():
        is_original = changes in ({}, IN_ROOM)
        original = name if is_original else _put(runs, its, _unchanged(its), line.FIRST)
        _broken.discard(name)
        task = {"do": "compute", "runs": str(runs), "scene": its.id, "name": name, "original": original}
        _open().ask(name, task, rank, after=None if is_original else original)
    return name


def _measure_luck(runs: Path, its: Lab, original: str) -> None:
    file = f"luck-{original}.json"
    if its.ruler.real is not None and not (its.folder / file).exists():
        task = {"do": "luck", "runs": str(runs), "scene": its.id, "file": file}
        _open().ask(file, task, line.LAST, after=original)


def _luck(its: Lab, original: str) -> dict[str, float] | None:
    return read(its.folder / f"luck-{original}.json")


def _has_own_things(changes: Mapping[str, Any]) -> bool:
    """Whether it is drawn with other things than the scene: some were added, taken away or enlarged."""
    return "added" in changes or any({"gone", "scale"} & set(thing) for thing in changes.get("things", {}).values())


def _drift(its: Lab, original: str) -> float | None:
    """m by which the scene as it was ends elsewhere today than in the run that its film was drawn from: the engine may have changed since."""
    far = (read(its.folder / original / "done.json") or {}).get("drift")
    return far and far["rest"]


def _values(knob: Mapping[str, Any], vary: Mapping[str, Any]) -> list[float]:
    count, ends = vary.get("count"), (vary.get("low"), vary.get("high"))
    if not isinstance(count, int) or not MANY[0] <= count <= MANY[1]:
        raise out_of_range({"en": "the number of tries", "ko": "실험 횟수"}, *MANY)
    numbers = all(isinstance(end, (int, float)) and knob["least"] <= end <= knob["most"] for end in ends)
    if not numbers or not ends[0] < ends[1]:
        raise out_of_range({"en": "the range", "ko": "범위"}, knob["least"], knob["most"], knob["unit"])
    return spread(*ends, count, knob["factors"])


def _state(its: Lab, name: str) -> str:
    """done, failed, waiting, running, or stopped: nobody is at it."""
    if done := read(its.folder / name / "done.json"):
        return done["state"]
    return _open().state(name) or ("failed" if name in _broken else "stopped")


def _why(name: str, done: Mapping[str, Any]) -> Any:
    if name in _broken and not done:
        return {"en": "The computation broke off.", "ko": "계산이 도중에 끊겼습니다."}
    return done.get("why")


def _short(its: Lab, name: str, value: float | None = None) -> dict[str, Any]:
    """What a point on the chart needs. `far` is measured from the film, or from the scene as it was when nobody followed the film."""
    done = read(its.folder / name / "done.json", {})
    against = done.get("against") or {}
    far = against.get("real") or against.get("original")
    far = far and {measure: far[measure] for measure in MEASURES}
    return {"id": name, "value": value, "state": _state(its, name), "far": far, "why": _why(name, done)}


def _names(its: Lab) -> dict[str, str]:
    return read(its.folder / "names.json", {})


def _kept(its: Lab) -> list[dict[str, Any]]:
    """The newest first."""
    made = []
    for name, called in _names(its).items():
        alone = its.folder / name / "asked.json"
        asked = read(alone if alone.exists() else its.folder / f"{name}.json")
        if asked:
            made.append(
                {
                    "id": name,
                    "kind": "try" if alone.exists() else "sweep",
                    "name": called,
                    "say": told(asked["changes"], its.case),
                }
            )
    return made[::-1]


def _of(runs: Path, name: str, sweeps: bool = False) -> Lab:
    """The scene that this belongs to."""
    if NAME.fullmatch(name):
        for file in kept("tries").glob(f"*/{name}.json" if sweeps else f"*/{name}/asked.json"):
            return lab(runs, file.relative_to(kept("tries")).parts[0])
    raise Trouble(404, "no_such_try", "There is no such try.", "그런 실험이 없습니다.")
