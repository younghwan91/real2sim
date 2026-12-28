"""One run of the engine: its files, and what is needed to read what comes out of it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ...contract import Impact, Obstacle, Refused, Structure, geom
from . import deck, native, settling
from .files import read_histories

WALL = deck.OWN + 80_000
GAP = 10.0  # mm between the obstacle and a car that starts as in its deck


@dataclass(frozen=True)
class Plan:
    touch: float  # s after the engine's start
    first_picture: float
    to_world: np.ndarray  # (4, 4) the engine's frame, in m, -> world
    shells: np.ndarray  # the deck's numbers of the structure's shells
    sensors: dict[int, str]  # the engine's number of an accelerometer -> its name in the structure
    step: float  # s, the makers'
    settings: dict  # what changes the result beside what the engine was told
    settled: settling.Times | None

    def held(self, folder: Path) -> dict[str, float]:
        """What a car that had to settle was held with before it was let go, see `settling.held_with`."""
        return settling.held_with(read_histories(folder / f"{deck.RUN}T01"), self.settled) if self.settled else {}


def write(
    folder: Path, archive: Path, structure: Structure, impact: Impact, springs: dict[int, float],
    times: settling.Times = settling.TIMES,
) -> Plan:  # fmt: skip
    """The files of the run into `folder`. `springs`: see `deck.springs`; `times`: of the settling, if the car has to."""
    car, speed = deck.read(archive), 1e3 * impact.speed.value
    deck.load(car, impact.load)
    deck.springs(car, springs)
    factors = {
        what: dict(zip((p.id for p in structure.parts), f.tolist())) for what, f in impact.factors(structure).items()
    }
    x, origin, touch, first, more = 1e3 * structure.nodes.astype(np.float64), np.zeros(3), GAP / speed, GAP / speed, ""
    if impact.stance:
        body = settling.held(car, structure)
        stands = settling.pose(structure, impact.stance, settling.centre(structure, body))
        x, origin, touch, first = stands.of(x), stands.of(origin), times.touch, times.release
        more = settling.cards(body, stands, speed, times)
    at = to_world(impact, x / 1e3, origin / 1e3, speed * touch / 1e3)
    text = deck.main_file(car, speed, factors["thickness"], factors["yield"], obstacle_cards(impact, at, x / 1e3), more)
    (folder / f"{deck.RUN}_0000.rad").write_text(text)
    (folder / deck.MAKERS).write_text(deck.makers_file(car, speed))
    names = {int(structure.node_ids[row]): name for name, row in structure.sensors.items()}
    return Plan(
        touch,
        first,
        at,
        car.shells[:, 0],
        {deck.SENSORS + number: names[nodes[0]] for number, nodes in car.accelerometers.items()},
        car.step,
        {"gap_mm": round(speed * touch, 3), "touch_after_start_ms": round(1e3 * touch, 4), "settled": bool(impact.stance),
         "springs_n": {str(number): force for number, force in springs.items()}},
        times if impact.stance else None,
    )  # fmt: skip


def to_world(impact: Impact, x: np.ndarray, origin: np.ndarray, way: float) -> np.ndarray:
    """(4, 4) of the engine's frame, which lies on the floor with x along the way of the car, m. There the foremost of the nodes `x` meets the
    obstacle after `way`. Across its way the car, whose own frame begins at `origin`, is where it was filmed."""
    ahead, T = impact.ahead(), np.eye(4)
    T[:3, :3] = np.stack([ahead, np.cross([0.0, 0.0, 1.0], ahead), [0.0, 0.0, 1.0]], 1)
    T[:2, 3] = (np.asarray(impact.T_world_car)[:3, 3] - T[:3, :3] @ origin)[:2]
    T[:3, 3] += (ahead_of(impact.obstacle, geom.transform(T, x), ahead).min() - way) * ahead
    return T


def ahead_of(obstacle: Obstacle, x: np.ndarray, way: np.ndarray) -> np.ndarray:
    """(N,) m from each place, world, along `way` to the front of the obstacle; inf where it goes past."""
    T = geom.invert(np.asarray(obstacle.T_world))
    at, way = geom.transform(T, x), T[:3, :3] @ way
    if obstacle.kind == "pole":  # its axis stands a radius behind its front
        radius = obstacle.size_m[0] / 2
        across = at[:, :2] - [radius, 0.0]
        a, b, c = way[:2] @ way[:2], across @ way[:2], (across**2).sum(1) - radius**2
        with np.errstate(invalid="ignore"):
            far = (-b - np.sqrt(b * b - a * c)) / a
        beside = np.zeros(len(x))
    else:
        far = -at[:, 0] / way[0]
        beside = np.abs(at[:, 1] + far * way[1]) - obstacle.size_m[1] / 2
    return np.where((beside <= 0) & (at[:, 2] + far * way[2] <= obstacle.size_m[-1]), far, np.inf)


def obstacle_cards(impact: Impact, at: np.ndarray, x: np.ndarray) -> str:
    """The obstacle in the engine's frame, which is at `at` in the world, for a car whose nodes are at `x` in it, m. The cards are in mm."""
    obstacle, high = impact.obstacle, [*impact.obstacle.size_m[:-1], np.inf]  # what is higher than a wall goes over it
    missed = np.isinf(ahead_of(replace(obstacle, size_m=high), geom.transform(at, x), impact.ahead()))
    if obstacle.kind != "wall" or missed.any():
        raise Refused(
            "no_such_obstacle",
            f"a {obstacle.kind} of {obstacle.size_m} m: only a wall wider than the car is computed so far",
        )
    _, width, height = obstacle.size_m
    corners = np.array([[0, width / 2, 0], [0, -width / 2, 0], [0, width / 2, height]])
    corners = 1e3 * geom.transform(geom.invert(at) @ np.asarray(obstacle.T_world), corners)
    text = native.flat_wall(WALL, "the wall", *corners, obstacle.friction, 1e3 * np.ptp(x[:, 0]), True)
    return text + native.history("RWALL", WALL, "the wall", "DEF", [WALL])
