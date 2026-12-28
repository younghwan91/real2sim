"""A car of a few plates, and crashes of it that obey what the small model rests on: how the front is folded depends on how far the cabin has gone, the
force too, and Newton's law gives the clock. On these the model has to be right, and whatever is wrong is a mistake of the code."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from real2sim.contract import Axle, Course, Impact, Obstacle, Part, Quantity, Structure, geom
from real2sim.crash.lab.digest import RAILS, digest
from real2sim.crash.lab.types import Digest

FRONT = 1.2  # m of the car that fold up
KG = 1200.0
CABIN = np.array([-2.4, 0.0, 0.25])  # its middle, about which the car leans


def plate(corner: list[float], along: list[float], up: list[float], n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    nodes = np.array(corner) + u[..., None] * along + v[..., None] * up
    k = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    return nodes.reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


@pytest.fixture(scope="session")
def car() -> Structure:
    """4.2 m long and 1.6 m wide: name, look, group, corner, two edges, how many elements along them."""
    plates = [
        ("hood", "paint", "outer panels", [0, -0.8, 0.9], [-1, 0, 0], [0, 1.6, 0], 30, 16),
        ("bumperplastic", "paint", "outer panels", [0, -0.8, 0.3], [0, 1.6, 0], [0, 0, 0.5], 16, 5),
        ("railinner", "bare", "front rails", [0, 0.4, 0.4], [-1, 0, 0], [0, 0, 0.1], 30, 2),
        ("railinnerRight", "bare", "front rails", [0, -0.4, 0.4], [-1, 0, 0], [0, 0, 0.1], 30, 2),
        ("firewall", "bare", "firewall", [-1.1, -0.7, 0.3], [0, 1.4, 0], [0, 0, 0.6], 14, 6),
        ("floorrear", "bare", "floor", [-1.2, -0.8, 0.25], [-3, 0, 0], [0, 1.6, 0], 30, 8),
        ("windshield", "glass", "glass", [-1, -0.7, 0.9], [-0.7, 0, 0.5], [0, 1.4, 0], 7, 8),
        ("seat_cover", "seat", "seats", [-2.2, 0.1, 0.4], [0.5, 0, 0], [0, 0.5, 0], 5, 5),
        ("tirefrontleft", "rubber", "wheels", [-1.1, 0.75, 0], [0.6, 0, 0], [0, 0, 0.6], 4, 4),
    ]
    made = [plate(*its[3:]) for its in plates]
    starts = np.cumsum([0, *(len(nodes) for nodes, _ in made)])
    sensors = {
        "driver_seat_front": [-1.75, 0.35, 0.33],
        "left_rear_seat": [-2.9, 0.5, 0.4],
        "right_rear_seat": [-2.9, -0.5, 0.4],
    }
    nodes = np.concatenate([*(nodes for nodes, _ in made), np.array([*sensors.values()])])
    groups: dict[str, list[int]] = {}
    for row, its in enumerate(plates):
        groups.setdefault(its[2], []).append(row)
    return Structure(
        nodes=nodes.astype(np.float32),
        node_ids=np.arange(len(nodes)),
        shells=np.concatenate([shells + start for (_, shells), start in zip(made, starts)]).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(shells) for _, shells in made]).astype(np.int32),
        solids=np.empty((0, 8), np.int32),
        solid_part=np.empty(0, np.int32),
        parts=[Part(row + 1, its[0], its[1], True, 0.001, 7890.0, 2e8, 10.0) for row, its in enumerate(plates)],
        groups=groups | {"pillars": groups["floor"]},
        axles=[Axle([8], [-0.8, 0.0, 0.3])],
        sensors={name: starts[-1] + k for k, name in enumerate(sensors)},
        source={},
    )


Crash = Callable[..., tuple[Impact, Course]]


@pytest.fixture(scope="session")
def crash(car: Structure) -> Crash:
    """A crash by speed in m/s, share of the front from the left, steel of the rails and weight. `slips`: m of the way after which the obstacle has
    slid off the car's side and hardly holds it."""

    def made(
        speed: float,
        overlap: float = 1.0,
        steel: float = 1.0,
        kg: float = KG,
        end: float = 0.16,
        slips: float = np.inf,
    ) -> tuple[Impact, Course]:
        width = float(np.ptp(car.nodes[:, 1]))
        face, size = np.eye(4), [0.5, 4.0 if overlap == 1 else 2.0, 1.5]
        face[1, 3] = 0.0 if overlap == 1 else car.nodes[:, 1].max() - overlap * width + size[1] / 2
        kind = "wall" if overlap == 1 else "block"
        impact = Impact(
            Quantity(speed, "m/s", 0.0, 0.0, 40.0, "default", "a test"), np.eye(4), Obstacle(kind, face.tolist(), size, 0.3), [], end,
            {} if steel == 1 else {RAILS: steel},
        )  # fmt: skip
        fine = np.arange(round(end * 1e5) + 1) / 1e5
        way, force, now, k = np.zeros(len(fine)), np.zeros(len(fine)), speed, 0
        while now > 0 and k + 1 < len(fine):
            k += 1
            holds = 1 / (1 + np.exp((way[k - 1] - slips) / 0.01))
            force[k] = KG * (120 + 500 * way[k - 1]) * (0.4 + 0.6 * overlap) * steel * (0.05 + 0.95 * holds)
            now -= force[k] / kg * 1e-5
            way[k] = way[k - 1] + now * 1e-5
        if now <= 0:
            after = fine[k:] - fine[k]
            way[k:] = way[k] - 0.03 * (1 - np.exp(-after / 0.02))
            force[k:] = force[k] * np.exp(-after / 0.004)
        deepest = np.maximum.accumulate(way)
        t = np.round(np.arange(-0.01, end + 5e-4, 1e-3), 6)
        x = [
            _folded(car, speed * min(at, 0) + np.interp(at, fine, way), np.interp(at, fine, deepest), overlap)
            for at in t
        ]
        clock = fine[::10]
        speeds = np.gradient(way, fine)[::10]
        signals = {
            "wall_force_x": np.stack([clock, force[::10]]),
            "energy:kinetic": np.stack([clock, 0.5 * kg * np.r_[speed, speeds[1:]] ** 2]),
            **{
                f"accel:{name}:x": np.stack([clock, -force[::10] / kg])
                for name in ("left_rear_seat", "right_rear_seat")
            },
        }
        course = Course(
            t=t,
            x0=x[0].astype(np.float32),
            move=Course.way(np.stack(x), x[0]),
            strain=np.stack(
                [
                    np.full(len(car.shells), min(255, int(200 * np.interp(at, fine, deepest))), np.uint8)
                    for at in t[10::10]
                ]
            ),
            t_strain=t[10::10],
            gone=np.where(np.arange(len(car.shells)) == 0, 0.02, np.inf).astype(np.float32),
            signals={name: values.astype(np.float32) for name, values in signals.items()},
            engine="mock@tests",
        )
        return impact, course

    return made


def _folded(car: Structure, ahead: float, crush: float, overlap: float) -> np.ndarray:
    """(N, 3) m: seen from the cabin all of it depends on how far the front has been pressed, and on nothing else."""
    x, y, _ = car.nodes.astype(np.float64).T
    share = np.clip((x + FRONT) / FRONT, 0, 1)
    hit = 1 / (1 + np.exp(-(y - (0.8 - 1.6 * overlap)) / 0.1)) if overlap < 1 else 1.0
    out = car.nodes.astype(np.float64)
    out[:, 0] -= crush * share**2 * hit
    out[:, 2] += 0.12 * np.sin(9 * crush) * share * (1 - share) * hit
    nose_down = geom.quat_to_mat(geom.rotvec_to_quat([0, 0.04 * crush, 0]))
    out = (out - CABIN) @ nose_down.T + CABIN
    out[:, 0] += ahead
    return out


@pytest.fixture(scope="session")
def digested(car: Structure, crash: Crash) -> Callable[..., Digest]:
    kept: dict[tuple, Digest] = {}

    def made(*args: float, **more: float) -> Digest:
        key = (*args, *sorted(more.items()))
        if key not in kept:
            impact, course = crash(*args, **more)
            kept[key] = digest(car, course, impact)
        return kept[key]

    return made
