"""A cabin of plates that bear the names of a car's parts, in the places where a small car has them."""

import numpy as np

from real2sim.contract import Course, Impact, Obstacle, Part, Quantity, Structure
from real2sim.riders.hybrid3 import turn

SEATED = {
    "driver": {"hip": (-1.93, 0.33, 0.529), "pelvis": 24.0, "chest": -12.3, "neck": -4.0, "thigh": 20.1, "shin": 48.5, "knees": 0.32, "ankles": 0.32,
               "foot": 30.0, "cell": 0.185, "axis": (0.72, 0.28, -0.64), "roof": (-2.145, 0.47, 1.37)},
    "passenger": {"hip": (-1.954, -0.33, 0.546), "pelvis": 20.7, "chest": -8.3, "neck": -4.0, "thigh": 21.0, "shin": 50.4, "knees": 0.274,
                  "ankles": 0.217, "foot": 30.0, "cell": 0.185, "axis": (0.72, -0.62, -0.32), "roof": (-2.145, -0.47, 1.37)},
}  # fmt: skip
HUB, COLUMN = np.array([-1.604, 0.313, 0.903]), 25.3  # m; degrees below level, away from the driver
CLOCK = np.arange(-2, 41) / 1000.0
SPEED, SLOWS = 15.0, 250.0  # m/s, m/s2


def _plate(middle: tuple, wide: tuple, across: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Flat, with one of its three widths 0."""
    u, v = (axis for axis in range(3) if wide[axis])
    a, b = np.meshgrid(np.linspace(-0.5, 0.5, across + 1), np.linspace(-0.5, 0.5, across + 1), indexing="ij")
    x = np.tile(np.array(middle, float), ((across + 1) ** 2, 1))
    x[:, u] += a.ravel() * wide[u]
    x[:, v] += b.ravel() * wide[v]
    k = np.arange((across + 1) ** 2).reshape(across + 1, across + 1)
    return x, np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


def _rim(around: int = 48) -> tuple[np.ndarray, np.ndarray]:
    a, tube = (
        2 * np.pi * np.arange(around) / around,
        np.array([[0.158, 0], [0.171, 0.013], [0.184, 0], [0.171, -0.013]]),
    )
    ring = np.stack([0 * a, np.sin(a), np.cos(a)], 1)
    x = np.concatenate([r * ring + [h, 0, 0] for r, h in tube])
    k, j = (v.ravel() for v in np.meshgrid(np.arange(4), np.arange(around), indexing="ij"))
    n, m = (j + 1) % around, (k + 1) % 4
    return x @ turn("y", np.radians(COLUMN)).T + HUB, np.stack(
        [k * around + j, k * around + n, m * around + n, m * around + j], 1
    )


def cabin() -> Structure:
    made = [
        ("steeringcolmwheel", _rim()),
        ("steeringcolmairbagcover", _plate(tuple(HUB - [0.02, 0, 0]), (0, 0.16, 0.12))),
    ]
    places = [
        ("dashairbagframe", (-1.25, -0.33, 0.93), (0.15, 0.24, 0)), ("dashuppermain", (-1.25, 0.0, 0.92), (0.40, 1.3, 0)),
        ("dashmain", (-1.42, 0.0, 0.75), (0, 1.3, 0.3)), ("windshield", (-1.1, 0.0, 1.15), (0, 1.3, 0.4)),
        ("floorleft1", (-1.6, 0.0, 0.18), (1.2, 1.3, 0)), ("firewall", (-1.0, 0.0, 0.4), (0, 1.3, 0.4)),
    ]  # fmt: skip
    for side in (-1, 1):
        rails = "seatfrontglideR" if side < 0 else "seatfrontglide"
        places += [
            ("seat_cover_cushion", (-1.85, 0.33 * side, 0.36), (0.45, 0.45, 0)), ("seat_cover_back", (-2.25, 0.33 * side, 0.75), (0, 0.45, 0.6)),
            (rails, (-1.9, 0.33 * side, 0.25), (0.4, 0.3, 0)), ("doorfronttrim", (-1.8, 0.68 * side, 0.6), (1.0, 0, 0.5)),
            ("bpillaruppertrim", (-2.3, 0.62 * side, 1.2), (0.1, 0, 0.4)), ("seatbeltbpillarbrktslide", (-2.268, 0.612 * side, 1.149), (0.02, 0, 0.02)),
        ]  # fmt: skip
    made += [(name, _plate(middle, wide)) for name, middle, wide in places]
    names = list(dict.fromkeys(name for name, _ in made))
    start = np.cumsum([0, *(len(x) for _, (x, _) in made)])
    return Structure(
        nodes=np.concatenate([x for _, (x, _) in made]).astype(np.float32),
        node_ids=np.arange(1, start[-1] + 1),
        shells=np.concatenate([faces + first for (_, (_, faces)), first in zip(made, start)]).astype(np.int32),
        shell_part=np.repeat([names.index(name) for name, _ in made], [len(faces) for _, (_, faces) in made]).astype(
            np.int32
        ),
        solids=np.zeros((0, 8), np.int32),
        solid_part=np.zeros(0, np.int32),
        parts=[Part(k, name, "trim", True, 0.001, 1000.0, None, 1.0) for k, name in enumerate(names, 1)],
    )


def impact() -> Impact:
    T, wall = np.eye(4), np.eye(4)
    T[:3, :3], T[:3, 3], wall[:3, 3] = turn("y", -0.0104), [1.56, 6.0, -0.02], [1.6, 6.0, 0]
    return Impact(
        Quantity(SPEED, "m/s", 0.1, 10, 20, "truth", "a toy"),
        T,
        Obstacle("wall", wall.tolist(), [0.5, 2.0, 1.4], 0.5),
        end_s=0.04,
    )


def moved(x: np.ndarray, told: Impact, t: float) -> np.ndarray:
    """Places in the own frame of the car, in the world: it slows down and its tail lifts."""
    s = max(t, 0.0)
    here = x @ (turn("y", 0.3 * s) @ told.T_world_car[:3, :3]).T + told.T_world_car[:3, 3]
    return here + [SPEED * t - SLOWS / 2 * s * s, 0, 0]


def course(car: Structure, told: Impact) -> Course:
    x = np.stack([moved(car.nodes.astype(float), told, t) for t in CLOCK])
    cells = len(car.shells)
    return Course(
        t=CLOCK, x0=x[0].astype(np.float32), move=np.stack([Course.way(p, x[0]) for p in x]), engine="mock@1",
        strain=np.zeros((1, cells), np.uint8), t_strain=np.zeros(1), gone=np.full(cells, np.inf, np.float32),
        car=car.digest(), told=told.plain(), origin="a toy",
    )  # fmt: skip
