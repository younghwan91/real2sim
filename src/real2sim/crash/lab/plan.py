"""Which crashes are computed for the page, and in which order.

One list, cut where the money ends: every beginning of it is already of use, because the next run is always the one that leaves the least of the page
unknown. The page opens with the crash of the film and people move one slider at a time, so what lies on a slider then counts more than all the
rest. Two facts make the list short. A fast crash passes through the shapes of the slower ones, so the first run at a new obstacle is the
fastest. And across the car only a few things carry load, so a block that hits more or less of the front matters most where its edge passes one
of them: the runs stand on both sides of the second rail.

Beside the runs to learn from there are some to check with. Each asks one of the questions on which the small model rests, far from the runs that it
has seen. Nobody learns from them until they have been asked, and what the page says about its errors comes from them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...contract import Impact, Load, Obstacle, Refused, Structure, geom
from .digest import RAILS, level, turned
from .small import BEYOND_M, FAMILY, SAME, apart, placed, weigh
from .types import Plan, Planned, Setting

KMH, KG = 1 / 3.6, 1270.6  # the car of the film as the laboratory weighed it
SLOWEST, FILM, FASTEST = 35 * KMH, 56.3 * KMH, 80 * KMH  # m/s
NARROWEST = 0.40  # share of the width, as in the tests of insurers
STEEL = (0.8, 1.25)  # times the thickness of the front rails
SPEEDS, WIDTHS = np.linspace(35, 80, 10) * KMH, np.linspace(NARROWEST, 1, 13)  # of the page, asked how well known
# Test 7145: where the axis of the pole passes the car's front axle, m ahead and to the left, sigma 15 mm, and by how much the car goes to its left of
# where it points; read off the film before the touch by the exam, which holds the test sealed
PASSES, ASKEW = (-0.777, 0.580), float(np.radians(7.0))
PLACES = np.linspace(0, 0.7, 6)  # of the pole, from the middle of the car to beside its left rail
SLIDER, STEEL_OR_POLE = 6, 3  # how much more a setting counts that one slider reaches from the film's crash
CHECK_AFTER = {2: 0, 4: 1, 6: 2, 9: 3, 12: 4, 16: 5}  # runs to learn from -> the question that follows

POLE_M, BLOCK_M = (0.254, 1.5), (0.5, 2.0, 1.5)  # diameter and height; depth, width and height
# Until the car stands still: against all of its front; against the narrowest part of it, or a pole in the middle; and against a pole as far to the side as
# the rail or farther, about which it turns, in NHTSA's test 7144 most of all after 0.15 s
ALL_S, NARROW_S, TURNS_S = 0.07, 0.105, 0.165
RAIL = 0.5  # of the way from the middle of the car to its side
BACK_S = 0.035  # after the standstill until the car has sprung back
# Of the crash. The first two courses took 11.4 core-hours for 0.13 s, on four cores; on 32 rented ones that is 0.7 to 0.9 USD by the engine's pace
USD_PER_MS, CORE_HOURS_PER_MS = 0.0062, 0.088


def plan(car: Structure, usd: float) -> Plan:
    """The film's own crash costs nothing here: it is computed for the film."""
    missed, hit = beside_the_rail(car)
    real = [
        ("film", Setting(FILM, 1.0, "wall", 1.0, KG), "the crash of the film", {"test": "5677"}),
        ("slow-real", Setting(39.8 * KMH, 1.0, "wall", 1.0, 1212.0), "a second speed; sealed: decides whether the page may be believed", {"test": "6069"}),
        ("pole-real", Setting(56.1 * KMH, of_the_pole_test(car), "pole", 1.0, 1268.0, ASKEW), "sealed: the same for an obstacle that is no wall", {"test": "7145"}),
    ]  # fmt: skip
    checks = [
        ("0.1 km/h faster than the film: what differs is chance, and no model can be better", replace(real[0][1], speed_mps=FILM + 0.1 * KMH)),
        ("slower than every run of this width: does a fast crash pass through the slow ones?", _hit(45 * KMH, 0.57)),
        ("between two widths and two speeds", _hit(68 * KMH, 0.48)),
        ("the edge runs along the second rail: here the page should not trust itself", _hit(50 * KMH, round((missed + hit) / 2, 2))),
        ("nearly all of the front", _hit(70 * KMH, 0.91)),
        ("a pole between two places and two speeds", Setting(65 * KMH, 0.25, "pole", 1.0, KG)),
    ]  # fmt: skip
    candidates = _candidates(missed, hit)
    asked, counts = _asked()
    done: list[Setting] = []
    runs: list[Planned] = []

    def add(name: str, setting: Setting, use: str, why: str, **more: str) -> None:
        if use != "check":
            done.append(setting)
        runs.append(_planned(name, setting, use, why, float(_unknown(done, asked) @ counts), **more))

    for name, setting, why, more in real:
        add(name, setting, "real", why, **more)
    runs[0].usd = runs[0].core_hours = 0.0
    number = 0
    while sum(run.usd for run in runs) < usd and candidates:
        candidates = [(why, its) for why, its in candidates if min(apart(its, other) for other in done) > SAME]
        rest = [_unknown([*done, setting], asked) @ counts for _, setting in candidates]
        why, best = candidates.pop(int(np.argmin(rest)))
        number += 1
        add(f"learn-{number:02d}", best, "learn", why)
        if number in CHECK_AFTER:
            why, setting = checks[CHECK_AFTER[number]]
            add(f"check-{CHECK_AFTER[number] + 1}", setting, "check", why)
    spent = np.cumsum([run.usd for run in runs])
    return Plan([run for run, sum_ in zip(runs, spent) if sum_ <= usd])


def _candidates(missed: float, hit: float) -> list[tuple[str, Setting]]:
    widths = {
        NARROWEST: "the least of the front", 0.48: "between", 0.57: "between", 0.65: "between", missed: "just misses the second rail",
        hit: "just hits the second rail", 0.91: "nearly all of the front", 1.0: "all of the front",
    }  # fmt: skip
    speeds = {
        FASTEST: "faster than all others: passes through the slower ones",
        FILM: "at the film's speed",
        SLOWEST: "slow: does speed change the folds?",
    }
    poles = {0.0: "in the middle", 0.25: "beside the middle", 0.5: "before the left rail", 0.7: "beside the rail"}
    made = [(f"{where}; {how}", _hit(speed, width)) for speed, how in speeds.items() for width, where in widths.items()]
    made += [
        (f"a pole {where}; {how}", Setting(speed, place, "pole", 1.0, KG))
        for speed, how in speeds.items()
        for place, where in poles.items()
    ]
    made += [
        (f"rails of {steel:g} times the steel", _hit(speed, width, steel))
        for steel in STEEL
        for speed, width in ((FILM, 1.0), (FILM, NARROWEST), (FASTEST, 1.0))
    ]
    return [one for one in made if one[1] != _hit(FILM, 1.0)]


def _asked() -> tuple[list[Setting], np.ndarray]:
    """Settings of the page, and how much each counts; together 1."""
    sliders = [_hit(speed, 1.0) for speed in SPEEDS] + [_hit(FILM, width) for width in WIDTHS]
    second = [_hit(FILM, 1.0, steel) for steel in np.linspace(*STEEL, 7)]
    second += [Setting(speed, 0.0, "pole", 1.0, KG) for speed in SPEEDS[::3]] + [
        Setting(FILM, place, "pole", 1.0, KG) for place in PLACES
    ]
    others = [_hit(speed, width) for speed in SPEEDS for width in WIDTHS[:-1]]
    counts = np.r_[np.full(len(sliders), SLIDER), np.full(len(second), STEEL_OR_POLE), np.ones(len(others))]
    return [*sliders, *second, *others], counts / counts.sum()


def _hit(speed: float, width: float, steel: float = 1.0) -> Setting:
    return Setting(speed, width, "wall" if width == 1 else "block", steel, KG)


def beside_the_rail(car: Structure) -> tuple[float, float]:
    """The shares of the front at which a block from the car's left side just misses its right rail, and just hits all of it."""
    y = car.nodes[:, 1]
    rails = car.nodes[car.nodes_of(car.rows("front rails"))]
    front = rails[(rails[:, 1] < 0) & (rails[:, 0] > rails[:, 0].max() - 0.2), 1]
    return tuple(round(float((y.max() - edge) / np.ptp(y)), 2) for edge in (front.max() + 0.02, front.min() - 0.02))


def of_the_pole_test(car: Structure) -> float:
    """Where the pole of NHTSA's test 7145 stands when the car touches it, as `Setting.overlap`: on the line past the front axle, along the car's way."""
    left, across = float(car.nodes[:, 1].max()), PASSES[1]
    for _ in range(4):  # the farther to the side it stands, the farther back it touches
        across = PASSES[1] + (_touches(car.nodes, across) - PASSES[0]) * np.tan(ASKEW)
    return round(float(across / left), 3)


def _touches(nodes: np.ndarray, across: float) -> float:
    """m along the car, where the axis of a pole stands that just touches these nodes, so far to the car's left."""
    x, y, _ = nodes.T
    radius = POLE_M[0] / 2
    near = np.abs(y - across) < radius
    return float(np.max(x[near] + np.sqrt(radius**2 - (y[near] - across) ** 2)))


def impact(car: Structure, film: Impact, run: Planned) -> Impact:
    """What the engine is told for a run: the film's crash with another speed, obstacle, weight or steel."""
    setting, carried = run.setting, sum(load.kg for load in film.load)
    if setting.kg < KG - carried:
        raise Refused(
            "too_light",
            f"the model alone weighs {KG - carried:.0f} kg, and this car {setting.kg:.0f}: another recipe takes something out",
        )
    speed = replace(film.speed, value=setting.speed_mps, sigma=0.0, provenance="default", source="crash.lab.plan")
    share = (carried + setting.kg - KG) / max(carried, 1e-9)
    load = [Load(its.name, its.kg * share, its.place) for its in film.load]
    change = {} if setting.thickness == 1 else {RAILS: setting.thickness}
    # In NHTSA's pole tests the car stands on a platform that is towed, and its wheels do not turn
    comes = "carried" if run.test and setting.obstacle == "pole" else "rolling"
    told = replace(film, speed=speed, load=load, end_s=run.end_s, change=change, askew=setting.askew, comes=comes)
    return replace(told, obstacle=_obstacle(car, told, setting))


def _obstacle(car: Structure, told: Impact, setting: Setting) -> Obstacle:
    """Where the car as it stands at the first touch just touches it."""
    if setting.obstacle == "wall":
        return told.obstacle
    page, place = level(told), turned(setting.askew)
    nodes = geom.transform(geom.invert(page), told.before(car, 0.0))
    left = car.nodes[:, 1].max()
    if setting.obstacle == "pole":
        size, across = POLE_M, setting.overlap * left
        place[:2, 3] = [_touches(nodes, across), across] - size[0] / 2 * place[:2, 0]
    else:
        size = BLOCK_M
        across = left - setting.overlap * np.ptp(car.nodes[:, 1]) + size[1] / 2
        place[:2, 3] = nodes[np.abs(nodes[:, 1] - across) < size[1] / 2, 0].max(), across
    return Obstacle(setting.obstacle, (page @ place).tolist(), list(size), told.obstacle.friction)


def _planned(name: str, setting: Setting, use: str, why: str, unknown: float, **more: str) -> Planned:
    if setting.obstacle == "pole":
        still = NARROW_S + (TURNS_S - NARROW_S) * min(1.0, setting.overlap / RAIL)
    else:
        still = ALL_S + (NARROW_S - ALL_S) * (1 - setting.overlap) / (1 - NARROWEST)
    end_ms = 1000 * (still + BACK_S)
    costs = {"usd": round(end_ms * USD_PER_MS, 2), "core_hours": round(end_ms * CORE_HOURS_PER_MS, 1)}
    return Planned(name, setting, use, why, round(end_ms / 1000, 3), unknown=round(unknown, 3), **costs, **more)


def _unknown(runs: list[Setting], asked: list[Setting]) -> np.ndarray:
    """(len(asked),) 0 to 1: how little the runs say about each setting, as the mean over its way, where only those count that come so far."""
    found = np.ones(len(asked))
    ways, needed = np.array([_top(its) for its in runs]), np.array([_top(its) for its in asked])
    kinds, wanted = (np.array([FAMILY[its.obstacle] for its in some]) for some in (runs, asked))
    points, places = placed(runs), placed(asked)
    for kind in np.unique(wanted):
        mine, begin, ends = np.flatnonzero(wanted == kind), 0.0, np.unique(ways[kinds == kind])
        total = np.zeros(len(mine))
        for end in ends:
            far = weigh(points[(kinds == kind) & (ways >= end)], places[mine])[1]
            total += far * np.clip(needed[mine] - begin, 0, end - begin) / needed[mine]
            begin = end
        found[mine] = np.where(needed[mine] <= begin + BEYOND_M, np.minimum(1.0, total), 1.0)
    return found


def _top(setting: Setting) -> float:
    """m, about how far the cabin goes: 0.6 m at the film's crash, more when less of the front holds it."""
    share = {"wall": 1.0, "pole": 0.4}.get(setting.obstacle, setting.overlap)
    return 0.6 * setting.speed_mps / FILM * (1.5 - 0.5 * share)
