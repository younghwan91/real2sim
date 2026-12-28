"""Whether a computation holds together by itself: what becomes of its energy and its mass. Nothing here needs a film."""

from __future__ import annotations

import numpy as np

from ...contract import Course, Structure
from ...contract.crash import STEP
from .lab import DT, SEATS, Record, published

KEPT = ("internal", "contact", "hourglass")  # where the kinetic energy may go
ENOUGH = 0.1  # s after the touch: then the wall is free


def energy(course: Course) -> tuple[dict[str, np.ndarray | None], np.ndarray | None]:
    """Each energy over the kinetic one at the start, and what they add up to, without what came from outside. None where the course does not say it."""
    signals = {name: x.astype(float) for name, x in course.signals.items()}
    share = {name: _share(signals, f"energy:{name}") for name in (*KEPT, "kinetic", "external")}
    if any(share[name] is None for name in ("kinetic", *KEPT)):
        return share, None
    outside = 0.0 if share["external"] is None else share["external"]
    return share, sum(share[name] for name in ("kinetic", *KEPT)) - outside


def made_share(course: Course) -> float | None:
    """The energy that a run has made: by how much what went into contact and friction falls at most, for nothing else gives any back."""
    share, whole = energy(course)
    if whole is None:
        return None
    lost = share["contact"] - whole
    return float((np.maximum.accumulate(lost) - lost).max())


def compare(car: Structure, course: Course, made: Record) -> dict[str, float | None]:
    """The numbers of `[[run]]` and what is told beside them. A course that does not say where its energy went has not shown that it keeps it."""
    signals = {name: x.astype(float) for name, x in course.signals.items()}
    share, whole = energy(course)
    return {
        "energy_off_share": None if whole is None else _most(whole - whole[0]),
        "made_share": made_share(course),
        "impulse_off_share": _impulse_off(course, made),
        "hourglass_share": _most(share["hourglass"]),
        "contact_share": _most(share["contact"]),
        "added_mass_share": _most(signals["added_mass"][1]) if "added_mass" in signals else None,
        "gone_share": float((course.gone <= course.t[-1]).mean()),
        "fastest": _fastest(car, course),
        "sensor_off_mm": _sensor_off(car, course, made),
        "makers_off_share": _makers_off(made),
    }


def _impulse_off(course: Course, made: Record) -> float | None:
    """How far the force on the wall, summed up to `ENOUGH`, is off the momentum that the car has lost, as if all of it went as the cabin does."""
    kg, end = course.settings.get("mass_kg"), np.searchsorted(made.t, ENOUGH)
    if kg is None or made.force is None or end >= len(made.t) or any(name not in made.speed for name in SEATS):
        return None
    begins = np.searchsorted(made.t, 0.0)
    slower = np.mean([made.speed[name][begins] - made.speed[name][end] for name in SEATS])
    return abs(float(made.force[begins:end].sum() * DT / (kg * slower)) - 1)


def _fastest(car: Structure, course: Course) -> float:
    """The highest speed of a node that still belongs to the car, over the car's speed before the touch: a node that shoots away is a sign of a
    contact that went wrong."""
    held = np.zeros(len(car.nodes), bool)
    held[car.shells[~np.isfinite(course.gone)]], held[car.solids] = True, True
    before = np.linalg.norm((course.nodes(course.t[1]) - course.nodes(course.t[0]))[held], axis=1).mean() / (
        course.t[1] - course.t[0]
    )
    fastest = 0.0
    for a, b in zip(range(len(course.t) - 1), range(1, len(course.t))):
        step = course.move[b][held].astype(np.float32) - course.move[a][held]
        fastest = max(fastest, float(np.sqrt((step**2).sum(1).max())) * STEP / (course.t[b] - course.t[a]))
    return fastest / float(before)


def _sensor_off(car: Structure, course: Course, made: Record) -> float | None:
    """mm between the way of a sensor by its acceleration and the way of its node, at most: more than a few say that the engine wrote its
    signals too thinly, and that their integral means nothing."""
    name = SEATS[0]
    if name not in made.speed or name not in car.sensors:
        return None
    x = course.nodes(np.append(course.t, (0.0, 0.01)), np.array([car.sensors[name]]))[:, 0].astype(float)
    ahead = (x[-1] - x[-2]) / np.linalg.norm(x[-1] - x[-2])  # an engine may begin at the touch
    after = (course.t >= 0) & (course.t <= made.t[-1])
    way = lambda t: np.interp(t, made.t, np.cumsum(made.speed[name]) * DT)
    return float(np.abs(way(course.t[after]) - way(0.0) - ((x[:-2] - x[-2]) @ ahead)[after]).max()) * 1e3


def _makers_off(made: Record) -> float | None:
    """The cabin's way against that of the makers' own run, rms over 0.1 s, over its largest. No film is asked."""
    if any(name not in made.speed for name in SEATS):
        return None
    makers = published(float(made.speed[SEATS[0]][np.searchsorted(made.t, 0.0)]))
    clock = np.arange(1000) * DT
    if made.t[-1] < clock[-1]:
        return None
    off = np.interp(clock, made.t, made.way) - np.interp(clock, makers.t, makers.way)
    return float(np.sqrt((off**2).mean()) / makers.way.max())


def _share(signals: dict[str, np.ndarray], name: str) -> np.ndarray | None:
    """An energy over the kinetic one at the start, on the clock of that."""
    if name not in signals or "energy:kinetic" not in signals:
        return None
    t, kinetic = signals["energy:kinetic"]
    return np.interp(t, *signals[name]) / kinetic[0]


def _most(x: np.ndarray | None) -> float | None:
    return None if x is None else float(np.abs(x).max())
