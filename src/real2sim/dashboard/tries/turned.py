"""A value of a knob as a change of the scene, the values of a range, and what a change is in words."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...contract import geom
from .changes import Case, mass_of, places, settled
from .knobs import Knob, gap_of, kinds, knobs, pairs_of, rounded, row_of
from .words import Say, impossible, named, with_particle

BESIDE = 0.25  # of the way to its neighbour: so near a value is nearly the scene's own
SHORTER = 0.2  # of that way a value may give way to one that is written shorter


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
    if what == "height" and name in _by_name(case):
        was, up = _place(changes, which, case), value - value_of(changes, _by_name(case)[name], case)
        return _with_things(changes, {which: {"pos": (was + [0.0, 0.0, up]).tolist()}})
    if kind == "surfaces" and what == "friction" and (pairs := pairs_of(case, which)):
        numbers = changes.get("numbers", {})
        names = {pair: f"/pairs/{pair}:friction" for pair in pairs}
        now = {names[pair]: numbers.get(names[pair], q.value) for pair, q in pairs.items()}
        times = value / next(iter(now.values()))
        return {**changes, "numbers": {**numbers, **{name: was * times for name, was in now.items()}}}
    if kind == "surfaces" and which in kinds(case) and what == "mass_kg":
        own = _masses(changes, case, which)
        times = value / np.mean(list(own.values()))
        return _with_things(changes, {i: {"mass_kg": float(mass * times)} for i, mass in own.items()})
    if kind == "surfaces" and what == "gap" and (row := row_of(case, which, changes)):
        first, times = next(iter(row.values())), value / gap_of(row)
        apart = np.array([times, times, 1.0])
        return _with_things(changes, {i: {"pos": (first + (x - first) * apart).tolist()} for i, x in row.items()})
    if name in _by_name(case):
        return {**changes, "numbers": {**changes.get("numbers", {}), name: value}}
    raise impossible("no_such_number", f"This scene has no number {name}.", f"이 장면에는 {name} 값이 없습니다.")


def value_of(changes: Mapping[str, Any], knob: Knob, case: Case) -> float:
    """Where a knob stands in the scene with these changes."""
    of, _, what = knob["name"].rpartition(":")
    kind, _, which = of.strip("/").partition("/")
    if knob["name"] == "/gravity":
        return changes.get("gravity", knob["value"])
    if kind == "things" and what == "height":
        return float(knob["value"] + (_place(changes, which, case) - _place({}, which, case))[2])
    if kind == "things":
        return changes.get("things", {}).get(which, {}).get(what, knob["value"])
    if kind == "surfaces" and what == "friction":
        return changes.get("numbers", {}).get(f"/pairs/{next(iter(pairs_of(case, which)))}:friction", knob["value"])
    if kind == "surfaces" and what == "mass_kg":
        return float(np.mean(list(_masses(changes, case, which).values())))
    if kind == "surfaces" and what == "gap":
        row = row_of(case, which, changes)
        return gap_of(row) if row else knob["value"]
    return changes.get("numbers", {}).get(knob["name"], knob["value"])


def _by_name(case: Case) -> dict[str, Knob]:
    return {knob["name"]: knob for knob in knobs(case)}


def _place(changes: Mapping[str, Any], i: str, case: Case) -> np.ndarray:
    return np.array(changes.get("things", {}).get(i, {}).get("pos", places(settled(case))[i][0]))


def _masses(changes: Mapping[str, Any], case: Case, surface: str) -> dict[str, float]:
    """kg of all things of one kind that are still there."""
    asked = changes.get("things", {})
    there = [i for i in kinds(case)[surface] if "gone" not in asked.get(i, {})]
    larger = {i: asked.get(i, {}).get("scale", 1.0) ** 3 for i in there}
    return {i: asked.get(i, {}).get("mass_kg", mass_of(case, i) * larger[i]) for i in there}


def _with_things(changes: Mapping[str, Any], new: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """What is gone stays gone."""
    things = dict(changes.get("things", {}))
    for i, its in new.items():
        if "gone" not in things.get(i, {}):
            things[i] = {**things.get(i, {}), **its}
    return {**changes, "things": things}


def spread(low: float, high: float, count: int, factors: bool, own: float | None = None) -> list[float]:
    """Values from end to end, evenly or by equal factors, as short as they can be written without two becoming one. The scene's `own` takes the
    place of one that is nearly the same: its run is there already."""
    factors = factors and low > 0
    exact = np.geomspace(low, high, count) if factors else np.linspace(low, high, count)
    room = np.minimum(np.diff(exact, prepend=-np.inf), np.diff(exact, append=np.inf))  # to the nearest neighbour
    found = exact.tolist()
    for digits in range(2, 12):
        short = [low, *(rounded(x, digits) for x in exact[1:-1]), high]
        if (np.abs(short - exact) <= SHORTER * room).all():
            found = short
            break
    if own is not None and low < own < high and count > 2:
        k = 1 + int(np.abs(exact[1:-1] - own).argmin())
        found[k] = own if abs(exact[k] - own) < BESIDE * room[k] else found[k]
    return found


# --- a change in words -----------------------------------------------------------------------------


def told(changes: Mapping[str, Any], case: Case) -> list[Say]:
    """What is different, one line each."""
    lines, by_name = [], _by_name(case)
    if at := changes.get("at"):
        lines.append({"en": f"From {at:.3g} s of the video on", "ko": f"영상 {at:.3g}초부터"})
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
    return f"{rounded(value, 3):g}{f' {unit}' if unit else ''}"
