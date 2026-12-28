"""One run of the engine: its files, and what is needed to read what comes out of it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...contract import Impact, Structure, geom
from . import deck, foams, native, obstacle, settling, sheets

GAP = 10.0  # mm between the obstacle and a car that starts as in its deck


@dataclass(frozen=True)
class Plan:
    touch: float  # s after the engine's start
    first_picture: float
    to_world: np.ndarray  # (4, 4) the engine's frame, in m, -> world
    shells: np.ndarray  # the deck's numbers of the structure's shells
    sensors: dict[int, str]  # the engine's number of an accelerometer -> its name in the structure
    step: float  # s, the makers'
    gravity: float  # mm/s^2, the deck's
    still_kg: float  # of the obstacle
    settings: dict  # what changes the result beside what the engine was told
    settled: settling.Times | None


def write(
    folder: Path, archive: Path, structure: Structure, impact: Impact, springs: dict[int, float], parameters: dict[str, float],
    times: settling.Times = settling.TIMES,
) -> Plan:  # fmt: skip
    """The files of the run into `folder`. `springs`: see `deck.springs`; `parameters`: see `deck.set_parameters`; `times`: of the settling, if the
    car has to."""
    car, speed, comes = deck.read(archive), 1e3 * impact.speed.value, going(impact)
    deck.load(car, impact.load)
    deck.springs(car, springs)
    deck.set_parameters(car, parameters)
    factors = {
        what: dict(zip((p.id for p in structure.parts), f.tolist())) for what, f in impact.factors(structure).items()
    }
    x, origin, touch, first, more = 1e3 * structure.nodes.astype(np.float64), np.zeros(3), GAP / speed, GAP / speed, ""
    if impact.stance:
        body = settling.held(car, structure)
        roll = float(np.arcsin(np.asarray(impact.T_world_car)[2, 1]))
        stands = settling.pose(structure, impact.stance, settling.centre(car, structure, body), roll)
        x, origin, touch, first = stands.of(x), stands.of(origin), times.touch, times.release
        brakes = {name: settling.braked(car, structure, name) for name in settling.BRAKES}
        more = settling.cards(body, brakes, stands, comes, times)
    at = to_world(impact, x / 1e3, origin / 1e3, speed * touch / 1e3)
    stands_there, its_kg = obstacle.cards(impact, at, x / 1e3, car)
    text = deck.main_file(car, comes, factors["thickness"], factors["yield"], stands_there, more)
    (folder / f"{deck.RUN}_0000.rad").write_text(text)
    (folder / deck.MAKERS).write_text(deck.makers_file(car, comes))
    names = {int(structure.node_ids[row]): name for name, row in structure.sensors.items()}
    return Plan(
        touch,
        first,
        at,
        car.shells[:, 0],
        {deck.SENSORS + number: names[nodes[0]] for number, nodes in car.accelerometers.items()},
        car.step,
        car.gravity,
        its_kg,
        {"reading": f"{sheets.READING}; {foams.READING}", "contact": native.CONTACT, "gap_mm": round(speed * touch, 3),
         "touch_after_start_ms": round(1e3 * touch, 4), "settled": bool(impact.stance),
         "springs_n": {str(number): force for number, force in springs.items()}, "parameters": parameters},
        times if impact.stance else None,
    )  # fmt: skip


def going(impact: Impact) -> deck.Going:
    speed = 1e3 * impact.speed.value
    return deck.Going(
        speed * float(np.cos(impact.askew)), speed * float(np.sin(impact.askew)), impact.comes == "rolling"
    )


def to_world(impact: Impact, x: np.ndarray, origin: np.ndarray, way: float) -> np.ndarray:
    """(4, 4) of the engine's frame, which lies on the floor with x where the car points, m. There the foremost of the nodes `x` meets the
    obstacle after `way`. Across its way the car, whose own frame begins at `origin`, is where it was filmed."""
    points = np.asarray(impact.T_world_car)[:3, 0] * [1.0, 1.0, 0.0]
    points, T = points / np.linalg.norm(points), np.eye(4)
    T[:3, :3] = np.stack([points, np.cross([0.0, 0.0, 1.0], points), [0.0, 0.0, 1.0]], 1)
    T[:2, 3] = (np.asarray(impact.T_world_car)[:3, 3] - T[:3, :3] @ origin)[:2]
    far = obstacle.ahead_of(impact.obstacle, geom.transform(T, x), impact.ahead()).min()
    T[:3, 3] += (far - way) * impact.ahead()
    return T
