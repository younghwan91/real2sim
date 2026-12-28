"""Which crashes are computed for the page, and in which order.

Every beginning of the list is already of use: the next run is always the one that leaves the least of the page unknown. The page opens with the crash of
the film and people move one slider at a time, so what lies on a slider then counts more than all the rest. Two facts make the list short.
A fast crash passes through the shapes of the slower ones, so the first run at a new obstacle is the fastest. And across the car only a few things
carry load, so a block that hits more or less of the front matters most where its edge passes one of them: the runs stand on both
sides of the second rail.

Beside the runs to learn from there are some to check with. Each asks one of the questions on which the small model rests, far from the runs that it
has seen. Nobody learns from them until they have been asked, and what the page says about its errors comes from them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...contract import Impact, Load, Obstacle, Structure, geom
from .digest import RAILS
from .small import FAMILY, REACH, Run, Small
from .types import Plan, Planned, Setting

KMH, KG = 1 / 3.6, 1270.6  # the car of the film as the laboratory weighed it
SLOWEST, FILM, FASTEST = 35 * KMH, 56.3 * KMH, 80 * KMH  # m/s
NARROWEST = 0.40  # share of the width, as in the tests of insurers
STEEL = (0.8, 1.25)  # times the thickness of the front rails
LEARN = 14  # runs beside those with a real car as judge; after every third one comes a check, as long as there are any
SPEEDS, WIDTHS = (
    np.linspace(35, 80, 10) * KMH,
    np.linspace(NARROWEST, 1, 13),
)  # of the page, asked for how well they are known
SLIDER = 6  # times as much as another setting counts one that a single slider reaches from the film's
BACK_S = 0.035  # after the standstill until the car has sprung back
STANDSTILL_S = 0.07, 0.105  # that all of the front hits, and the narrowest part of it
CORE_HOURS_PER_MS = (
    0.9  # the coarse car at steps of 0.5 us: 90.8 core-hours for a crash of about 0.1 s (CarCrashNet, arXiv 2605.07098)
)


def plan(car: Structure) -> Plan:
    missed, hit = beside_the_rail(car)
    judged = [
        ("film", Setting(FILM, 1.0, "wall", 1.0, KG), "the crash of the film", {"test": "5677"}),
        ("slow-real", Setting(39.8 * KMH, 1.0, "wall", 1.0, 1212.0), "sealed: decides whether the page may be believed", {"test": "6069"}),
        ("pole-real", Setting(56.1 * KMH, 0.0, "pole", 1.0, 1268.0), "sealed: the same for an obstacle that is no wall", {"yaw_deg": 7.0, "test": "7145"}),
    ]  # fmt: skip
    widths = {
        NARROWEST: "the least of the front",
        0.57: "between",
        missed: "just misses the second rail",
        hit: "just hits the second rail",
        1.0: "all of the front",
    }
    learn = [_hit(speed, width) for speed in (FASTEST, FILM, SLOWEST) for width in widths]
    learn += [Setting(speed, 0.0, "pole", 1.0, KG) for speed in (FASTEST, SLOWEST)]
    learn += [
        _hit(speed, width, steel)
        for steel in STEEL
        for speed, width in ((FILM, 1.0), (FILM, NARROWEST), (FASTEST, 1.0))
    ]
    asked, counts = _asked()

    checks = [
        (_hit(45 * KMH, 0.57), "slower than every run of this width: does a fast crash pass through the slow ones?"),
        (_hit(68 * KMH, 0.48), "between two widths and two speeds"),
        (
            _hit(50 * KMH, round((missed + hit) / 2, 2)),
            "the edge runs along the second rail: here the page should not trust itself",
        ),
        (_hit(70 * KMH, 0.91), "nearly all of the front"),
    ]
    twin = replace(judged[0][1], speed_mps=FILM + 0.1 * KMH)
    done = [setting for _, setting, _, _ in judged]
    runs = [
        _planned(name, setting, "real", why, _unknown(done[: i + 1], asked) @ counts, **more)
        for i, (name, setting, why, more) in enumerate(judged)
    ]
    for number in range(LEARN):
        left = [setting for setting in learn if setting not in done]
        rest = [_unknown([*done, setting], asked) @ counts for setting in left]
        best = left[int(np.argmin(rest))]
        done.append(best)
        runs.append(_planned(f"learn-{number + 1:02d}", best, "learn", _why(best, widths), min(rest)))
        if number == 1:
            runs.append(
                _planned(
                    "twin",
                    twin,
                    "check",
                    "0.1 km/h faster than the film: what differs is chance, and no model can be better",
                    min(rest),
                )
            )
        if number % 3 == 2 and number // 3 < len(checks):
            setting, why = checks[number // 3]
            runs.append(_planned(f"check-{number // 3 + 1}", setting, "check", why, min(rest)))
    return Plan(runs)


def _asked() -> tuple[list[Setting], np.ndarray]:
    """Settings of the page, and how much each counts; together 1."""
    sliders = [_hit(speed, 1.0) for speed in SPEEDS] + [_hit(FILM, width) for width in WIDTHS]
    sliders += [_hit(FILM, 1.0, steel) for steel in np.linspace(*STEEL, 7)] + [
        Setting(speed, 0.0, "pole", 1.0, KG) for speed in SPEEDS[::3]
    ]
    others = [_hit(speed, width) for speed in SPEEDS for width in WIDTHS[:-1]]
    counts = np.r_[np.full(len(sliders), SLIDER), np.ones(len(others))]
    return sliders + others, counts / counts.sum()


def _hit(speed: float, width: float, steel: float = 1.0) -> Setting:
    return Setting(speed, width, "wall" if width == 1 else "block", steel, KG)


def beside_the_rail(car: Structure) -> tuple[float, float]:
    """The shares of the front at which a block from the car's left side just misses its right rail, and just hits all of it."""
    y = car.nodes[:, 1]
    rails = car.nodes[car.nodes_of(car.rows("front rails"))]
    front = rails[(rails[:, 1] < 0) & (rails[:, 0] > rails[:, 0].max() - 0.2), 1]
    return tuple(round(float((y.max() - edge) / np.ptp(y)), 2) for edge in (front.max() + 0.02, front.min() - 0.02))


def impact(car: Structure, film: Impact, run: Planned) -> Impact:
    """What the engine is told for a run: the film's crash with another speed, obstacle, weight or steel."""
    setting, y, front = run.setting, car.nodes[:, 1], float(car.nodes[:, 0].max())
    if setting.obstacle == "wall":
        obstacle = film.obstacle
    else:
        deep, high = 0.5, 1.5
        size = [0.254, high] if setting.obstacle == "pole" else [deep, 2.0, high]
        across = (
            0.0 if setting.obstacle == "pole" else float(y.max()) - setting.overlap * float(np.ptp(y)) + size[1] / 2
        )
        level = film.T_world_car.copy()
        level[:3, :3] = geom.quat_to_mat(geom.rotvec_to_quat([0, 0, np.arctan2(level[1, 0], level[0, 0])]))
        place = np.eye(4)
        place[:3, 3] = front, across, 0
        obstacle = Obstacle(setting.obstacle, (level @ place).tolist(), size, film.obstacle.friction)
    speed = replace(film.speed, value=setting.speed_mps, sigma=0.0, provenance="default", source="crash.lab.plan")
    lighter = (setting.kg - KG) / max(sum(load.kg for load in film.load), 1e-9)
    load = [Load(its.name, its.kg * (1 + lighter), its.place) for its in film.load]
    return replace(
        film,
        speed=speed,
        obstacle=obstacle,
        load=load,
        end_s=run.end_s,
        change={} if setting.thickness == 1 else {RAILS: setting.thickness},
    )


def _planned(name: str, setting: Setting, use: str, why: str, unknown: float, **more) -> Planned:
    share = (
        1.0
        if setting.obstacle == "wall"
        else 0.0
        if setting.obstacle == "pole"
        else (setting.overlap - NARROWEST) / (1 - NARROWEST)
    )
    end = round(STANDSTILL_S[1] + (STANDSTILL_S[0] - STANDSTILL_S[1]) * share + BACK_S, 3)
    return Planned(
        name, setting, use, why, end, round(1000 * end * CORE_HOURS_PER_MS, 1), round(float(unknown), 3), **more
    )


def _why(setting: Setting, widths: dict[float, str]) -> str:
    if setting.thickness != 1:
        return f"rails of {setting.thickness:g} times the steel"
    if setting.obstacle == "pole":
        return "the pole, faster and slower than the real one"
    speed = {
        FASTEST: "faster than all others: passes through the slower ones",
        FILM: "at the film's speed",
        SLOWEST: "slow: does speed change the folds?",
    }[setting.speed_mps]
    return f"{widths[setting.overlap]}; {speed}"


def _unknown(runs: list[Setting], asked: list[Setting]) -> np.ndarray:
    """(len(asked),) 0 to 1: how little the runs say about each setting at the end of its crash, where only those count that came so far."""
    small = Small.__new__(Small)
    small.runs, small.reach = [_guess(setting) for setting in runs], REACH
    found = []
    for setting in asked:
        among = [
            i
            for i, run in enumerate(small.runs)
            if FAMILY[run.setting.obstacle] == FAMILY[setting.obstacle] and run.top >= _top(setting) - 1e-6
        ]
        found.append(min(1.0, small.weights(among, setting)[1]) if among else 1.0)
    return np.array(found)


def _guess(setting: Setting) -> Run:
    run = Run.__new__(Run)
    run.setting, run.top = setting, _top(setting)
    return run


def _top(setting: Setting) -> float:
    """m, about how far the cabin goes: 0.6 m at the film's crash, more when less of the front holds it."""
    share = 1.0 if setting.obstacle == "wall" else 0.4 if setting.obstacle == "pole" else setting.overlap
    return 0.6 * setting.speed_mps / FILM * (1.5 - 0.5 * share)
