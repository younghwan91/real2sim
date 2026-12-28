"""What a person asks for, brought into one form: the same change always looks the same, and what cannot be is refused with a sentence.

    {"numbers": {name: value},                              by the names of `contract.PARAMETERS`
     "things": {id: {pos, quat, linvel, angvel, mass_kg, scale, speed, gone}},
     "added": [{id, kind: "box" | "ball" | "cylinder", size_m, pos, quat, linvel, angvel, mass_kg, like}],
     "gravity": m/s^2, "at": s, "seconds": s}

Places and speeds are those at the start of the run, in the world. A thing that is turned or enlarged and not placed keeps its lowest
point where it was, so that it stands on what it stood on. `speed` is for what is driven, let down by a hand, or on its way at the start: 2 is
twice as fast.
`size_m` is that of `contract.Shape`; an added thing touches others as the thing `like` it does, or as the first one that can move. One that is
round comes to rest besides.

`at` starts in the middle of the film, at that clip time: the drivers are where the film has them, and of everything that can move the
change has to say where it is, because only a run knows. `seconds` counts from there.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from ...contract import Scene, geom
from ...contract.artifacts import OBJECT_ID, PARAM_NAME
from ...contract.engine import SAME_AS_ABSENT
from ...engines.mujoco import POSSIBLE
from .changes import SHORTEST, Case, Pose, known_names, mass_of, names_in, places, settled
from .words import Say, impossible, named, out_of_range, particle, with_particle

LIMITS: dict[str, tuple[float, float, str, Say]] = {
    "mass_kg": (1e-5, 1e3, "kg", {"en": "the weight", "ko": "무게"}),
    "scale": (0.2, 5.0, "", {"en": "the size, as a multiple of what it is,", "ko": "크기의 배율"}),
    "speed": (0.1, 10.0, "", {"en": "the speed, as a multiple of what it is,", "ko": "빠르기의 배율"}),
    "gravity": (0.0, 100.0, "m/s²", {"en": "gravity", "ko": "중력"}),
    "seconds": (SHORTEST, 30.0, "s", {"en": "the length of a try", "ko": "실험 시간"}),
    "size_m": (1e-3, 2.0, "m", {"en": "the size of a new thing", "ko": "새 물건의 크기"}),
    "linvel": (-100.0, 100.0, "m/s", {"en": "the speed at the start", "ko": "시작할 때 빠르기"}),
    "angvel": (-1000.0, 1000.0, "rad/s", {"en": "the turning at the start", "ko": "시작할 때 도는 빠르기"}),
}
WORDS: dict[str, Say] = {  # by the end of a parameter's name
    "friction": {"en": "friction", "ko": "마찰"},
    "restitution": {"en": "bounce", "ko": "튀는 정도"},
    "rolling": {"en": "rolling resistance", "ko": "구름 저항"},
    "density": {"en": "density", "ko": "밀도"},
    "young": {"en": "stiffness", "ko": "단단함"},
}
SPEEDS = ("linvel", "angvel")
LENGTHS = {"box": 3, "ball": 1, "cylinder": 2}  # how many of them say its size
MOST_ADDED = 20
FAR = 10.0  # m; what is further away than this is out of the scene
CREEP = 0.02  # m/s; what is slower at the start lies still


def plain(raw: Mapping[str, Any], case: Case) -> dict[str, Any]:
    """The change without what changes nothing, every number with six digits. The same change gives the same answer."""
    _only(raw, {"numbers", "things", "added", "gravity", "at", "seconds"})
    numbers, things, added = raw.get("numbers", {}), raw.get("things", {}), raw.get("added", [])
    if not (isinstance(numbers, dict) and isinstance(things, dict) and isinstance(added, list)):
        raise _not_understood("changes")
    at, now, values = _moment(raw, case.scene), places(settled(case)), case.params.values
    asked = {name: _parameter(name, value, case) for name, value in numbers.items()}
    own = {
        name: values[name].value if name in values else SAME_AS_ABSENT.get(name.rpartition(":")[2]) for name in asked
    }
    made: dict[str, Any] = {
        "numbers": {name: _short(v) for name, v in asked.items() if own[name] is None or not _same(v, own[name])},
        "things": {i: its for i in things if (its := _thing(i, things[i], case, now if at is None else {}))},
        "added": _new_things(added, case),
        "at": at,
    }
    if at is not None:
        _check_places(made["things"], case)
    left = case.scene.duration if at is None else max(case.scene.t0 + case.scene.duration - at, SHORTEST)
    for name, own in (("gravity", geom.GRAVITY), ("seconds", left)):
        if name in raw and not _same(value := _within(name, raw[name]), own):
            made[name] = _short(value)
    return {name: its for name, its in made.items() if its or its == 0}


def _moment(raw: Mapping[str, Any], scene: Scene) -> float | None:
    """The clip time to start at; None: at the start of the scene."""
    if "at" not in raw or _same(at := _number(raw["at"]), scene.t0):
        return None
    if not scene.t0 < at < scene.t0 + scene.duration:
        what = {"en": "the moment to start at", "ko": "시작할 시각"}
        raise out_of_range(what, scene.t0, scene.t0 + scene.duration, "s")
    if scene.soft or scene.ropes:
        said = "부드러운 물건이나 끈에 매달린 물건이 있는 장면은 처음부터만 시작할 수 있습니다."
        raise impossible("soft", "A scene with something soft or on a strap can only start at its beginning.", said)
    return _short(at)


def _check_places(things: Mapping[str, Any], case: Case) -> None:
    movable = (i for i, role in case.scene.roles.items() if role == "dynamic")
    for i in movable:
        if "gone" not in things.get(i, {}) and not {"pos", "quat"} <= set(things.get(i, {})):
            en, ko = named(case.names, i).values()
            said = f"{with_particle(ko, '이', '가')} 그때 어디에 있는지 알 수 없습니다."
            raise impossible("no_place", f"Nobody says where the {en} is at that moment.", said)


def _parameter(name: str, value: Any, case: Case) -> float:
    if not PARAM_NAME.fullmatch(name) or not names_in(name) <= known_names(case.scene):
        raise impossible("no_such_number", f"This scene has no number {name}.", f"이 장면에는 {name} 값이 없습니다.")
    end = name.rpartition(":")[2]
    low, high = POSSIBLE.get(end, (-math.inf, math.inf))
    if not low <= (number := _number(value)) <= high:
        raise out_of_range(WORDS.get(end, {"en": end, "ko": end}), low, high)
    return number


def _thing(i: str, its: Any, case: Case, now: Mapping[str, Pose]) -> dict[str, Any]:
    scene = case.scene
    en, ko = named(case.names, i).values()
    ropes = {r.id for r in scene.ropes}
    if i not in scene.roles and i not in ropes:
        said = f"이 장면에는 {with_particle(ko, '이', '가')} 없습니다."
        raise impossible("no_such_thing", f"There is no {en} in this scene.", said)
    if not isinstance(its, dict):
        raise _not_understood(i)
    _only(its, {"pos", "quat", *SPEEDS, "mass_kg", "scale", "speed", "gone"})
    if its.get("gone"):
        return {"gone": True}
    subject = with_particle(ko, "은", "는")
    driven = i in ropes or scene.roles[i] == "driver"
    if "speed" in its and not driven and not (now and comes_in(scene, i)):
        said = f"{with_particle(ko, '이', '가')} 멈춘 채로 시작해서 빠르기를 정할 수 없습니다."
        raise impossible("not_driven", f"The {en} lies still at the start: it has no speed to set.", said)
    if "mass_kg" in its and driven:
        said = f"{subject} 밖에서 움직이므로 무게를 바꾸어도 달라지는 것이 없습니다."
        raise impossible("driven", f"The {en} is moved from outside: its weight would change nothing.", said)
    if driven and set(SPEEDS) & set(its):
        said = f"{subject} 밖에서 움직이므로 시작할 때의 빠르기를 정할 수 없습니다."
        raise impossible("driven", f"The {en} is moved from outside: it cannot be thrown.", said)
    if i in scene.soft and {"scale", "quat", *SPEEDS} & set(its):
        said = f"{subject} 부드러운 물건이라 옮길 수만 있고 돌리거나 키울 수는 없습니다."
        raise impossible("soft", f"The {en} is soft: here it can be moved, but not turned or enlarged.", said)
    made: dict[str, Any] = {k: _short(v) for k in ("scale", "speed") if k in its and (v := _within(k, its[k])) != 1}
    if "mass_kg" in its and not _same(mass := _within("mass_kg", its["mass_kg"]), mass_of(case, i)):
        made["mass_kg"] = _short(mass)
    pos, quat = now.get(i, (None, None))
    if "pos" in its and (pos is None or np.abs(_place(its["pos"]) - pos).max() > 1e-6):
        made["pos"] = np.round(_place(its["pos"]), 6).tolist()
    if "quat" in its and (quat is None or geom.quat_angle(_turn(its["quat"]), quat) > 1e-5):
        made["quat"] = np.round(_turn(its["quat"]), 7).tolist()
    was = {"linvel": scene.linvel0, "angvel": scene.angvel0} if now else {}
    return made | {name: v for name, v in _speeds(its).items() if v != was.get(name, {}).get(i, np.zeros(3)).tolist()}


def comes_in(scene: Scene, i: str) -> bool:
    """Whether a thing is on its way already when the run begins."""
    return i in scene.linvel0 and bool(np.linalg.norm(scene.linvel0[i]) > CREEP)


def _speeds(its: Mapping[str, Any]) -> dict[str, list[float]]:
    return {name: [_short(_within(name, x)) for x in _row(its[name], 3, name)] for name in SPEEDS if name in its}


def _new_things(raw: list[Any], case: Case) -> list[dict[str, Any]]:
    if len(raw) > MOST_ADDED:
        said = f"물건은 {MOST_ADDED}개까지 더할 수 있습니다."
        raise impossible("too_many", f"At most {MOST_ADDED} things can be added.", said)
    scene, made = case.scene, []
    taken = {a.id for a in case.assets.items} | known_names(scene) | {"world"}
    movable = [i for i, role in scene.roles.items() if role == "dynamic" and i not in scene.soft]
    for its in raw:
        if not isinstance(its, dict) or not {"id", "kind", "size_m", "pos"} <= set(its):
            raise _not_understood("added")
        _only(its, {"id", "kind", "size_m", "pos", "quat", *SPEEDS, "mass_kg", "like"})
        i, kind, like = str(its["id"]), its["kind"], its.get("like", next(iter(movable), None))
        if kind not in LENGTHS or not OBJECT_ID.fullmatch(i) or like not in movable:
            raise _not_understood("added")
        if i in taken:
            said = f"{i}라는 이름의 물건이 이미 있습니다."
            raise impossible("name_taken", f"There is already a thing with the name {i}.", said)
        taken.add(i)
        size = [_short(_within("size_m", x)) for x in _row(its["size_m"], LENGTHS[kind], "size_m")]
        pos, quat = _place(its["pos"]), _turn(its.get("quat", [1, 0, 0, 0]))
        new = {"id": i, "kind": kind, "size_m": size, "like": like}
        new |= {"pos": np.round(pos, 6).tolist(), "quat": np.round(quat, 7).tolist()}
        if "mass_kg" in its:
            new["mass_kg"] = _short(_within("mass_kg", its["mass_kg"]))
        made.append(new | {name: v for name, v in _speeds(its).items() if any(v)})
    return made


def _only(given: Mapping[str, Any], known: Collection[str]) -> None:
    if unknown := sorted(set(given) - set(known)):
        raise _not_understood(unknown[0])


def _not_understood(what: str) -> Exception:
    said = f"바꿀 내용 가운데 “{what}”{particle(what, '을', '를')} 이해하지 못했습니다."
    return impossible("not_understood", f"The part “{what}” of the change is not understood.", said)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise impossible("not_a_number", "A number is missing.", "숫자가 빠져 있습니다.")
    return float(value)


def _within(name: str, value: Any) -> float:
    low, high, unit, what = LIMITS[name]
    if not low <= (number := _number(value)) <= high:
        raise out_of_range(what, low, high, unit)
    return number


def _place(raw: Any) -> np.ndarray:
    place = np.array(_row(raw, 3, "pos"))
    if np.abs(place).max() > FAR:
        raise impossible("too_far", f"That is more than {FAR:g} m away.", f"{FAR:g} m보다 먼 곳입니다.")
    return place


def _turn(raw: Any) -> np.ndarray:
    turn = np.array(_row(raw, 4, "quat"))
    if (length := np.linalg.norm(turn)) < 1e-6:
        raise _not_understood("quat")
    return turn / length * (1 if turn[0] >= 0 else -1)


def _row(raw: Any, count: int, name: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != count:
        raise _not_understood(name)
    return [_number(x) for x in raw]


def _short(value: float) -> float:
    return float(f"{value:.6g}")


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6)
