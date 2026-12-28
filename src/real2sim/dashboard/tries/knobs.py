"""What a person can vary in a scene: one number each, in plain words, with the range around its value that is worth a look.

A knob is named like the parameter it turns (`/pairs/block__support:friction`), or after what it changes otherwise:

    /things/<id>:mass_kg      the weight of one thing          /surfaces/<surface>:mass_kg   the mean weight of all things of one kind
    /things/<id>:speed        how fast a driver or a hand is   /surfaces/<surface>:gap       from one thing of a row to the next, m
    /gravity                  m/s^2

`varied` says which change of the scene a value of it is.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from ...contract import Quantity, geom
from ...engines.mujoco import POSSIBLE
from ..scenes import WORDS as KNOWN
from .asked import LIMITS
from .changes import Case, mass_of, places, settled
from .words import Say, impossible, named, with_particle

KINDS: dict[str, tuple[Say, Say, Say, Say]] = {  # in words: what it is, its exact name, its low end, its high end
    "friction": ({"en": "Slipperiness", "ko": "미끄러움"}, {"en": "friction", "ko": "마찰계수"}, {"en": "slippery", "ko": "미끄러움"}, {"en": "grippy", "ko": "뻑뻑함"}),
    "stiffness": ({"en": "Stiffness", "ko": "단단함"}, {"en": "Young's modulus", "ko": "영률"}, {"en": "soft", "ko": "물렁함"}, {"en": "stiff", "ko": "단단함"}),
    "weight": ({"en": "Weight", "ko": "무게"}, {"en": "mass", "ko": "질량"}, {"en": "light", "ko": "가벼움"}, {"en": "heavy", "ko": "무거움"}),
    "gap": ({"en": "Gap", "ko": "간격"}, {"en": "middle to middle", "ko": "중심 사이 거리"}, {"en": "close", "ko": "촘촘함"}, {"en": "far apart", "ko": "듬성함"}),
    "speed": ({"en": "Speed", "ko": "빠르기"}, {"en": "against the film", "ko": "영상 대비"}, {"en": "slow", "ko": "느림"}, {"en": "fast", "ko": "빠름"}),
    "hand": ({"en": "Hand", "ko": "손"}, {"en": "share of the weight it keeps", "ko": "끝까지 받치는 무게의 몫"}, {"en": "lets go", "ko": "놓음"}, {"en": "keeps holding", "ko": "계속 받침"}),
    "bounce": ({"en": "Bounce", "ko": "튀는 정도"}, {"en": "restitution", "ko": "반발계수"}, {"en": "dead", "ko": "튀지 않음"}, {"en": "bouncy", "ko": "잘 튐"}),
    "gravity": ({"en": "Gravity", "ko": "중력"}, {"en": "acceleration", "ko": "가속도"}, {"en": "weak", "ko": "약함"}, {"en": "strong", "ko": "강함"}),
}  # fmt: skip
SURE = 2  # sigmas on either side: the band in which the fitted value lies in 95 of 100 cases
WIDE = 3.0, 6.0  # a range goes at least this many times below and above the value, and at most
MOON, JUPITER = 1.62, 24.8  # m/s^2
BOUNCE, HELD = 0.8, 0.6  # as far as the range of a rebound and of a hand that keeps holding goes
A_ROW = 0.3  # things stand in a row when they are off its line by less than this share of its length

Knob = dict[str, Any]


def knobs(case: Case) -> list[Knob]:
    """All that can be varied, the kinds in the order in which they stand above."""
    found = [*_numbers(case), *_weights(case), *_gaps(case), *_speeds(case), *_bounces(case)]
    found.append(_knob("/gravity", "gravity", None, geom.GRAVITY, "m/s²", MOON, JUPITER, 0.0, LIMITS["gravity"][1]))
    return sorted(found, key=lambda knob: list(KINDS).index(knob["kind"]))


def _knob(
    name: str, kind: str, of: Say | None, value: float, unit: str, low: float, high: float, least: float, most: float,
    factors: bool = True, fitted: Quantity | None = None, times: float = 1.0,
) -> Knob:  # fmt: skip
    """`low` to `high` is the range that is offered, `least` to `most` what is possible. `fitted` times `times` is the value."""
    say, exact, *ends = KINDS[kind]
    band = _band(fitted) if fitted else None
    return {
        "name": name, "kind": kind, "say": say, "exact": exact, "of": of, "ends": ends, "unit": unit, "value": value,
        "low": max(least, _digits(low)), "high": min(most, _digits(high)), "least": least, "most": most, "factors": factors,
        "band": band and [x * times for x in band],
        "provenance": fitted.provenance if fitted else None, "tells": fitted.identifiable if fitted else None,
    }  # fmt: skip


def _band(q: Quantity) -> list[float] | None:
    """Where the fitted value lies, as far as the fit is sure."""
    if not q.sigma > 0:
        return None
    ends = (q.value * math.exp(k * q.sigma) if q.log else q.value + k * q.sigma for k in (-SURE, SURE))
    return [min(max(end, q.lo), q.hi) for end in ends]


def _around(value: float, q: Quantity | None = None) -> tuple[float, float]:
    """A range around a value: the less is known about it, the wider."""
    times = min(max(math.exp(3 * q.sigma) if q and q.log else 0, WIDE[0]), WIDE[1])
    return value / times, value * times


def _numbers(case: Case) -> Iterator[Knob]:
    for name, q in case.params.values.items():
        what = name.rpartition(":")[2]
        of = name.rpartition(":")[0].rpartition("/")[2]
        if what == "friction":
            yield _knob(name, "friction", _between(case, of), q.value, "", *_around(q.value, q), 0.0, 5.0, fitted=q)
        elif what == "young":
            soft = next(i for i, s in case.scene.soft.items() if s.material == of)
            yield _knob(
                name, "stiffness", named(case.names, soft), q.value, "Pa", *_around(q.value, q), 1.0, 1e7, fitted=q
            )
        elif what == "let_go":
            most = POSSIBLE["let_go"][1]
            yield _knob(
                name, "hand", None, q.value, "", 0.0, max(HELD, 1.5 * q.value), 0.0, most, factors=False, fitted=q
            )


def _weights(case: Case) -> Iterator[Knob]:
    low, high, *_ = LIMITS["mass_kg"]
    for surface, things in _kinds(case).items():
        own = {i: mass_of(case, i) for i in things}
        if len(things) > 1:
            mean = float(np.mean(list(own.values())))
            of = {"en": f"every {_called(surface, case)['en']}", "ko": f"모든 {_called(surface, case)['ko']}"}
            yield _knob(f"/surfaces/{surface}:mass_kg", "weight", of, mean, "kg", *_around(mean), low, high)
        for i, mass in own.items():
            q = case.params.values.get(f"/objects/{i}:density")
            times = case.assets.get(i).volume
            around = _around(mass, q)
            yield _knob(
                f"/things/{i}:mass_kg",
                "weight",
                named(case.names, i),
                mass,
                "kg",
                *around,
                low,
                high,
                fitted=q,
                times=times,
            )


def _gaps(case: Case) -> Iterator[Knob]:
    for surface in _kinds(case):
        if row := _row(case, surface):
            gap, thick = _gap(row), _thickness(case, list(row))
            of = _called(surface, case)
            yield _knob(
                f"/surfaces/{surface}:gap",
                "gap",
                of,
                gap,
                "m",
                max(0.6 * gap, thick + 2e-3),
                2 * gap,
                thick + 1e-3,
                1.0,
            )


def _speeds(case: Case) -> Iterator[Knob]:
    low, high, *_ = LIMITS["speed"]
    for i in case.scene.driver_t:
        yield _knob(f"/things/{i}:speed", "speed", named(case.names, i), 1.0, "times", 0.5, 2.0, low, high)
    for rope in case.scene.ropes:
        yield _knob(f"/things/{rope.id}:speed", "speed", {"en": "hand", "ko": "손"}, 1.0, "times", 0.5, 2.0, low, high)


def _bounces(case: Case) -> Iterator[Knob]:
    scene = case.scene
    if scene.soft or scene.ropes:  # there the engine takes contacts without a rebound
        return
    driven = {scene.surfaces[i] for i in scene.driver_t}
    for name in case.params.values:
        pair, _, what = name.rpartition(":")
        if what == "friction" and not driven & set(pair.rpartition("/")[2].split("__")):
            q = case.params.values.get(bounce := f"{pair}:restitution")
            value, of = q.value if q else 0.0, _between(case, pair.rpartition("/")[2])
            most = POSSIBLE["restitution"][1]
            yield _knob(bounce, "bounce", of, value, "", 0.0, max(BOUNCE, value), 0.0, most, factors=False, fitted=q)


# --- what things are called ------------------------------------------------------------------------


def _between(case: Case, pair: str) -> Say:
    """Two surfaces that touch, the table last."""
    a, b = sorted(pair.split("__"), key=lambda s: s == "support")
    one, two = _called(a, case), _called(b, case)
    return {
        "en": f"{one['en']} on {'the table' if b == 'support' else two['en']}",
        "ko": f"{with_particle(one['ko'], '과', '와')} {two['ko']} 사이",
    }


def _called(surface: str, case: Case) -> Say:
    """A surface by the thing that has it; when several have it, by its own name, which is what they all are."""
    if surface == "support":
        return {"en": "table", "ko": "탁자"}
    things = [i for i, own in case.scene.surfaces.items() if own == surface]
    if len(things) == 1:
        return named(case.names, things[0])
    word = surface.replace("_", " ")
    return {"en": word, "ko": KNOWN.get(word, word)}


def _kinds(case: Case) -> dict[str, list[str]]:
    """The rigid things that can move, by their surface."""
    found: dict[str, list[str]] = {}
    for i, role in case.scene.roles.items():
        if role == "dynamic" and i not in case.scene.soft:
            found.setdefault(case.scene.surfaces[i], []).append(i)
    return found


# --- a row of things -------------------------------------------------------------------------------


def _row(case: Case, surface: str, changes: Mapping[str, Any] | None = None) -> dict[str, np.ndarray] | None:
    """Three or more things of one kind that stand in a line, {id: place}, the one first that the driver is nearest to."""
    now, asked = places(settled(case)), (changes or {}).get("things", {})
    there = {
        i: np.array(asked.get(i, {}).get("pos", now[i][0]))
        for i in _kinds(case).get(surface, ())
        if "gone" not in asked.get(i, {})
    }
    if len(there) < 3:
        return None
    flat = np.stack([x[:2] for x in there.values()])
    _, sizes, (line, *_) = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    if sizes[1] > A_ROW * sizes[0]:
        return None
    order = [list(there)[k] for k in np.argsort(flat @ line)]
    drivers = [now[i][0] for i in case.scene.driver_t]
    if drivers and np.linalg.norm(there[order[-1]] - drivers[0]) < np.linalg.norm(there[order[0]] - drivers[0]):
        order.reverse()
    return {i: there[i] for i in order}


def _gap(row: Mapping[str, np.ndarray]) -> float:
    """m from the middle of one to that of the next, on average."""
    return float(np.linalg.norm(np.diff(np.stack(list(row.values()))[:, :2], axis=0), axis=1).mean())


def _thickness(case: Case, things: list[str]) -> float:
    """m, the shortest side of the thickest of them."""
    return max(
        min(s.size) * (1 if s.kind == "box" else 2) if s.size else 0.0
        for i in things
        for s in case.assets.get(i).collision
    )


# --- a value of it, as a change --------------------------------------------------------------------


def varied(changes: Mapping[str, Any], name: str, value: float, case: Case) -> dict[str, Any]:
    """`changes`, and on top of them this knob at `value`."""
    of, _, what = name.rpartition(":")
    kind, _, which = of.strip("/").partition("/")
    if name == "/gravity":
        return {**changes, "gravity": value}
    if (
        kind == "things"
        and which in {*case.scene.roles, *(r.id for r in case.scene.ropes)}
        and what in ("mass_kg", "speed")
    ):
        return _with_things(changes, {which: {what: value}})
    if kind == "surfaces" and which in _kinds(case) and what == "mass_kg":
        own = _masses(changes, case, which)
        times = value / np.mean(list(own.values()))
        return _with_things(changes, {i: {"mass_kg": float(mass * times)} for i, mass in own.items()})
    if kind == "surfaces" and what == "gap" and (row := _row(case, which, changes)):
        first, times = next(iter(row.values())), value / _gap(row)
        apart = np.array([times, times, 1.0])
        return _with_things(changes, {i: {"pos": (first + (x - first) * apart).tolist()} for i, x in row.items()})
    if name in {knob["name"] for knob in knobs(case)}:
        return {**changes, "numbers": {**changes.get("numbers", {}), name: value}}
    raise impossible("no_such_number", f"This scene has no number {name}.", f"이 장면에는 {name} 값이 없습니다.")


def value_of(changes: Mapping[str, Any], knob: Knob, case: Case) -> float:
    """Where a knob stands in the scene with these changes."""
    of, _, what = knob["name"].rpartition(":")
    kind, _, which = of.strip("/").partition("/")
    if knob["name"] == "/gravity":
        return changes.get("gravity", knob["value"])
    if kind == "things":
        return changes.get("things", {}).get(which, {}).get(what, knob["value"])
    if kind == "surfaces" and what == "mass_kg":
        return float(np.mean(list(_masses(changes, case, which).values())))
    if kind == "surfaces" and what == "gap":
        row = _row(case, which, changes)
        return _gap(row) if row else knob["value"]
    return changes.get("numbers", {}).get(knob["name"], knob["value"])


def _masses(changes: Mapping[str, Any], case: Case, surface: str) -> dict[str, float]:
    """kg of all things of one kind that are still there."""
    asked = changes.get("things", {})
    there = [i for i in _kinds(case)[surface] if "gone" not in asked.get(i, {})]
    larger = {i: asked.get(i, {}).get("scale", 1.0) ** 3 for i in there}
    return {i: asked.get(i, {}).get("mass_kg", mass_of(case, i) * larger[i]) for i in there}


def _with_things(changes: Mapping[str, Any], new: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """What is gone stays gone."""
    things = dict(changes.get("things", {}))
    for i, its in new.items():
        if "gone" not in things.get(i, {}):
            things[i] = {**things.get(i, {}), **its}
    return {**changes, "things": things}


def spread(low: float, high: float, count: int, factors: bool) -> list[float]:
    """Values from end to end, evenly or by equal factors, as short as they can be written without two becoming one."""
    factors = factors and low > 0
    exact = np.geomspace(low, high, count) if factors else np.linspace(low, high, count)
    room = np.minimum(np.diff(exact, prepend=-np.inf), np.diff(exact, append=np.inf))  # to the nearest neighbour
    for digits in range(2, 12):
        short = [low, *(_digits(x, digits) for x in exact[1:-1]), high]
        if (np.abs(short - exact) <= 0.1 * room).all():
            return short
    return exact.tolist()


def _digits(value: float, digits: int = 2) -> float:
    return float(f"{value:.{digits}g}")


# --- a change in words -----------------------------------------------------------------------------


def told(changes: Mapping[str, Any], case: Case) -> list[Say]:
    """What is different, one line each."""
    lines, by_name = [], {knob["name"]: knob for knob in knobs(case)}
    if at := changes.get("at"):
        lines.append({"en": f"From {at:.3g} s of the film on", "ko": f"영상 {at:.3g}초부터"})
    for name, value in changes.get("numbers", {}).items():
        knob = by_name.get(name) or {"say": {"en": name, "ko": name}, "of": None, "value": None, "unit": ""}
        now, was = shown(value, knob["unit"]), None if knob["value"] is None else shown(knob["value"], knob["unit"])
        of = knob["of"] and {language: f", {knob['of'][language]}" for language in ("en", "ko")}
        said = {language: f"{knob['say'][language]}{of[language] if of else ''}" for language in ("en", "ko")}
        lines.append({language: f"{text}: {f'{was} → ' if was else ''}{now}" for language, text in said.items()})
    for i, its in changes.get("things", {}).items():
        lines += _told_of(i, its, case, moved="at" not in changes)  # in the middle of the film everything is elsewhere
    for new in changes.get("added", ()):
        kind = {"box": ("a box", "상자"), "ball": ("a ball", "공"), "cylinder": ("a cylinder", "원기둥")}[new["kind"]]
        lines.append({"en": f"With {kind[0]} more", "ko": f"{with_particle(kind[1], '을', '를')} 하나 더함"})
    if "gravity" in changes:
        value = shown(changes["gravity"], "m/s²")
        lines.append(
            {
                "en": f"Gravity: {shown(geom.GRAVITY, 'm/s²')} → {value}",
                "ko": f"중력: {shown(geom.GRAVITY, 'm/s²')} → {value}",
            }
        )
    if "seconds" in changes:
        lines.append({"en": f"{changes['seconds']:g} s long", "ko": f"{changes['seconds']:g}초 동안"})
    return lines


def _told_of(i: str, its: Mapping[str, Any], case: Case, moved: bool) -> list[Say]:
    en, ko = named(case.names, i).values()
    if "gone" in its:
        return [{"en": f"Without the {en}", "ko": f"{ko} 없이"}]
    lines = []
    pos, quat = places(settled(case)).get(i, (None, None))
    if "pos" in its and moved:
        far = shown(float(np.linalg.norm(np.subtract(its["pos"], pos))), "m")
        lines.append({"en": f"The {en} moved by {far}", "ko": f"{with_particle(ko, '을', '를')} {far} 옮김"})
    if "quat" in its and moved:
        turned = f"{np.degrees(geom.quat_angle(np.array(its['quat']), quat)):.0f}°"
        lines.append({"en": f"The {en} turned by {turned}", "ko": f"{with_particle(ko, '을', '를')} {turned} 돌림"})
    if "scale" in its:
        lines.append({"en": f"The {en} {its['scale']:g} times as large", "ko": f"{ko} 크기 {its['scale']:g}배"})
    if "mass_kg" in its:
        was, now = shown(mass_of(case, i), "kg"), shown(its["mass_kg"], "kg")
        lines.append({"en": f"Weight of the {en}: {was} → {now}", "ko": f"{ko} 무게: {was} → {now}"})
    if "speed" in its:
        lines.append({"en": f"The {en} {its['speed']:g} times as fast", "ko": f"{ko} 빠르기 {its['speed']:g}배"})
    return lines


def shown(value: float, unit: str) -> str:
    """A number as one reads it: three digits, and the unit that suits its size."""
    smaller = {"kg": ("g", 1e3), "m": ("mm", 1e3)}.get(unit)
    if smaller and abs(value) < 1:
        unit, value = smaller[0], value * smaller[1]
    if unit == "Pa" and abs(value) >= 1e3:
        unit, value = "kPa", value / 1e3
    return f"{_digits(value, 3):g}{f' {unit}' if unit else ''}"
