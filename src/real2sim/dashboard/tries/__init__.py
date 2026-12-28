"""The same scene with changes, computed by the scene's own engine: one try, or one number through a range.

Whatever decides a result decides its name (`lab.py`), so the same change is computed once and found again. Two are computed at a time on this
computer; an engine that needs another one gets it for a sum that somebody has agreed to (`orders.py`).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from starlette.requests import Request

from .. import Trouble, guard, kept
from ..notes import read, write
from . import away, orders, take
from . import desk as line
from .asked import plain
from .knobs import knobs
from .lab import NAME, Lab, lab, name_of, parts_of
from .measures import MEASURES, SAME, farthest, nearest
from .tells import tells
from .turned import spread, told, value_of, varied
from .words import Say, impossible, named, out_of_range

MANY = 2, 32  # so many values a range may have
LONG_NAME = 80
EACH = {"way": "ways", "rest": "things"}  # where `measures.Far` has the same of each thing
STANDS_OUT, TELLS = 1.5, 1e-3  # times as far off as things are on average, and m at least
MOST_FILM_BYTES = 2 * 1024**3  # of the pictures of a film on their way here
ENGINES = {"mujoco": "MuJoCo", "superdex": "SuperDex", "newton": "Newton", "zozo": "ZOZO"}

close = orders.close


# --- what the page asks for ------------------------------------------------------------------------


def about(runs: Path, scene: str) -> dict[str, Any]:
    """What can be tried in a scene, how long that takes, and what was kept. The scene as it was is computed on the way: every other run
    is compared with it, and it tells how long one takes."""
    its = lab(runs, scene)
    as_it_was = orders.as_it_was(its)
    return {
        "scene": scene, "engine": {"name": ENGINES.get(its.engine_name, its.engine_name), "version": its.engine.partition("@")[2]},
        "price": None if its.here else _price(its), "at_once": line.HANDS, "pace": orders.pace(its),
        "original": _short(its, as_it_was, {}), "drift": _drift(its, as_it_was), "engine_changed": not its.here and not away.is_as_then(its),
        "luck": _luck(its), "luck_to_come": orders.luck_to_come(its), "measured_from": "original" if its.ruler.real is None else "video",
        "knobs": knobs(its.case), "kept": _kept(its),
    }  # fmt: skip


def own(runs: Path, scene: str) -> dict[str, Any] | None:
    """`facts` and `far` of the scene as the engine of today computes it, which is the run that every try is compared with. So every view can say
    the same of a scene. `drift`: how far it ends from the run that the film was drawn from. None: nobody has computed it yet."""
    its = lab(runs, scene)
    name = name_of(its, orders.unchanged(its))
    done = read(its.folder / name / "done.json", {})
    if done.get("state") != "done":
        return None
    return {"facts": done["facts"], "far": _far(done), "drift": _drift(its, name)}


def beforehand(runs: Path, scene: str) -> None:
    """Has that run computed while nobody waits for anything. Nothing is rented for it."""
    orders.as_it_was(lab(runs, scene), beforehand=True)


def start(runs: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    """`changes`, and `at_most_usd` when a computer has to be rented for it."""
    its = lab(runs, str(body.get("scene")))
    name = orders.prepare(its, plain(body.get("changes", {}), its.case))
    orders.compute(its, [name], at_most_usd=body.get("at_most_usd"))
    return {"id": name, "state": orders.state(its, name)}


def sweep(runs: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    """As `start`, with `vary`: {name of a knob, low, high, count}. Every value is checked before the first one runs."""
    its = lab(runs, str(body.get("scene")))
    base, vary = plain(body.get("changes", {}), its.case), dict(body.get("vary") or {})
    knob = next((knob for knob in knobs(its.case) if knob["name"] == vary.get("name")), None)
    if knob is None:
        raise impossible("no_such_number", "There is no such number to vary.", "바꿀 수 있는 값이 아닙니다.")
    own_value = value_of(base, knob, its.case)
    values = _values(knob, vary, own_value)
    changes = [plain(varied(base, knob["name"], value, its.case), its.case) for value in values]
    own, *ids = [orders.prepare(its, change or orders.unchanged(its)) for change in [base, *changes]]
    tries = [{"id": i, "value": value} for i, value in zip(ids, values, strict=True)]
    said = {"changes": base, "vary": knob, "own": {"id": own, "value": own_value}, "tries": tries}
    orders.compute(its, [own], ids, body.get("at_most_usd"))
    name = name_of(its, base, knob["name"], values)
    write(its.folder / f"{name}.json", said)
    return {"id": name, "tries": ids}


def find(runs: Path, name: str) -> dict[str, Any]:
    """One try."""
    its = _of(runs, name)
    changes = read(its.folder / name / "asked.json")["changes"]
    state = orders.state(its, name)  # before the results, or it is done and they are not there
    done = read(its.folder / name / "done.json", {})
    return {
        "id": name, "scene": its.id, "changes": changes, "say": told(changes, its.case), "name": _names(its).get(name),
        "state": state, "seconds": done.get("seconds"), "why": orders.why(its, name),
        "facts": done.get("facts", []), "against": done.get("against"), "own_world": _has_own_things(changes),
        "tells": _tells(its, done, changes),
    }  # fmt: skip


def find_sweep(runs: Path, name: str) -> dict[str, Any]:
    its = _of(runs, name, sweeps=True)
    asked = read(its.folder / f"{name}.json")
    tries = [_short(its, one["id"], asked["changes"], one["value"]) for one in asked["tries"]]
    own = _short(its, asked["own"]["id"], asked["changes"], asked["own"]["value"])
    states, knob = {one["state"] for one in tries}, asked["vary"]
    luck, known = _luck(its), {one["id"]: one for one in [*tries, own] if one["far"]}.values()
    near = {}
    for measure in MEASURES:
        points = [(one["value"], one["far"][measure]) for one in known]
        followed = its.ruler.real is not None
        near[measure] = (
            nearest(points, (luck or {}).get(measure), knob["least"], knob["most"]) if followed else farthest(points)
        )
        if near[measure]:
            best = next(one["id"] for one in known if one["far"][measure] == near[measure]["far"])
            near[measure]["most"] = _farthest_off(its, best, measure)
    going = states & {"waiting", "running"}
    return {
        "id": name, "scene": its.id, "name": _names(its).get(name), "vary": knob, "changes": asked["changes"],
        "say": told(asked["changes"], its.case), "tries": tries, "own": own, "nearest": near,
        "luck": luck, "luck_to_come": orders.luck_to_come(its), "strikes": _strikes(tries, luck),
        "state": "running" if going else "stopped" if "stopped" in states else "done",
        "left_s": orders.left_s(its, [one["id"] for one in tries]),
    }  # fmt: skip


def stop(runs: Path, name: str) -> dict[str, Any]:
    its = _of(runs, name)
    orders.stop(its, [name])
    return {"id": name, "state": orders.state(its, name)}


def stop_sweep(runs: Path, name: str) -> dict[str, Any]:
    its = _of(runs, name, sweeps=True)
    orders.stop(its, [one["id"] for one in read(its.folder / f"{name}.json")["tries"]])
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
    if orders.state(its, name) != "done":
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
    return {"film": f"api/tries/{name}/{target.name}"}


def film(runs: Path, name: str) -> Path:
    """Where the film of a try lies, when the page has made one."""
    return _of(runs, name).folder / name / "film.mp4"


# --- behind it -------------------------------------------------------------------------------------


def _price(its: Lab) -> dict[str, float]:
    """Of one try. Many take no longer than one: each gets a computer of its own."""
    cost = away.price(its)
    return {"usd": cost.usd, "at_most_usd": cost.at_most_usd, "minutes": cost.seconds / 60}


def _luck(its: Lab) -> dict[str, float] | None:
    return read(orders.luck_file(its), None)


def _has_own_things(changes: Mapping[str, Any]) -> bool:
    """Whether it is drawn with other things than the scene: some were added, taken away or enlarged."""
    return "added" in changes or any({"gone", "scale"} & set(thing) for thing in changes.get("things", {}).values())


def _drift(its: Lab, original: str) -> float | None:
    """m by which the scene as it was ends elsewhere today than in the film: the engine may have changed since. Move says it."""
    far = read(its.folder / original / "done.json", {}).get("drift")
    return far and far["rest"]


def _values(knob: Mapping[str, Any], vary: Mapping[str, Any], own: float) -> list[float]:
    count, ends = vary.get("count"), (vary.get("low"), vary.get("high"))
    if not isinstance(count, int) or not MANY[0] <= count <= MANY[1]:
        raise out_of_range({"en": "the number of tries", "ko": "실험 횟수"}, *MANY)
    numbers = all(isinstance(end, (int, float)) and knob["least"] <= end <= knob["most"] for end in ends)
    if not numbers or not ends[0] < ends[1]:
        raise out_of_range({"en": "the range", "ko": "범위"}, knob["least"], knob["most"], knob["unit"])
    return spread(*ends, count, knob["factors"], own)


def _short(its: Lab, name: str, changes: Mapping[str, Any], value: float | None = None) -> dict[str, Any]:
    """What a point on the chart needs. `off`: m on the way from the scene as it was, whatever the film says."""
    state = orders.state(its, name)  # before the results, as in `find`
    done = read(its.folder / name / "done.json", {})
    far = _far(done)
    far = far and {measure: far[measure] for measure in MEASURES}
    off = ((done.get("against") or {}).get("original") or {}).get("way")
    said = {"tells": _tells(its, done, changes), "off": off}
    return {"id": name, "value": value, "state": state, "far": far, "why": orders.why(its, name)} | said


def _strikes(tries: list[dict[str, Any]], luck: Mapping[str, float] | None) -> str | None:
    """The try in which most happens otherwise than in the scene as it was; None: nobody would see a difference in any of them."""
    done = [one for one in tries if one["state"] == "done"]
    most = max(done, key=lambda one: (len(one["tells"]), one["off"] or 0), default=None)
    seen = max(SAME, (luck or {}).get("way") or 0)
    return most["id"] if most and (most["tells"] or (most["off"] or 0) > seen) else None


def _tells(its: Lab, done: Mapping[str, Any], changes: Mapping[str, Any]) -> list[Say] | None:
    """What happens otherwise than in the scene as it was; None: nobody knows yet."""
    if done.get("state") != "done":
        return None
    gone = {i for i, one in changes.get("things", {}).items() if one.get("gone")}
    free = {i for i, role in its.case.scene.roles.items() if role == "dynamic"} - gone
    return tells(done["facts"], its.case.names, len(free) + len(changes.get("added", ())))


def _farthest_off(its: Lab, name: str, measure: str) -> dict[str, Any] | None:
    """The thing that is farthest from where it is in the film, when it stands out among the others."""
    far = _far(read(its.folder / name / "done.json"))
    each = far[EACH[measure]]
    if not each or (most := max(each.values())) < max(STANDS_OUT * far[measure], TELLS):
        return None
    return {"of": named(its.case.names, max(each, key=each.get)), "far": most}


def _far(done: Mapping[str, Any]) -> dict[str, Any] | None:
    """How far a run is from the film, or from the scene as it was when nobody followed the film."""
    against = done.get("against") or {}
    return against.get("real") or against.get("original")


def _names(its: Lab) -> dict[str, str]:
    return read(its.folder / "names.json", {})


def _kept(its: Lab) -> list[dict[str, Any]]:
    """The newest first."""
    made = []
    for name, called in _names(its).items():
        alone = its.folder / name / "asked.json"
        asked = read(alone if alone.exists() else its.folder / f"{name}.json", None)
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
