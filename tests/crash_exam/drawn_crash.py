"""A crash whose truth is known: a small car of plates, a course by a formula, its film with round targets, and the channels a laboratory would write."""

from __future__ import annotations

import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from real2sim.contract import (
    Appearance,
    Axle,
    Camera,
    Clip,
    Course,
    Impact,
    Load,
    Obstacle,
    Part,
    Quantity,
    Structure,
    geom,
    media,
)
from real2sim.crash import mock

RATE = 1000.0
SIZE = (1024, 640)
TRIGGER, LATE = 0.020, 0.0008  # s on the clip's clock, and the touch so long after it
CALM, EVERY = (
    0.12,
    4,
)  # from that time of the clip on, s, only every fourth picture is drawn: the car rolls back slowly, and drawing takes long
RADIUS = 0.066  # m
PARTS = {  # name: (look, corner, two edges in m, elements along them); own frame, the camera looks at the car's right side
    "hood": ("paint", [0, -0.7, 0.92], [-1.1, 0, 0.03], [0, 1.4, 0], 22, 6),
    "bumperplastic": ("paint", [0.0, -0.75, 0.25], [0, 1.5, 0], [0, 0, 0.6], 12, 6),
    "railinner": ("bare", [0, 0.4, 0.4], [-1, 0, 0], [0, 0, 0.1], 40, 2),
    "enginetransmission": ("engine", [-0.4, -0.4, 0.3], [0, 0.8, 0], [0, 0, 0.4], 6, 4),
    "fenderright": ("paint", [0, -0.8, 0.35], [-1.2, 0, 0], [0, 0, 0.55], 30, 14),
    "doorfrontouterR": ("paint", [-1.2, -0.8, 0.25], [-1.1, 0, 0], [0, 0, 0.7], 22, 14),
    "doorfrontouter": ("paint", [-1.2, 0.8, 0.25], [-1.1, 0, 0], [0, 0, 0.7], 22, 14),
    "sidepanelR": ("paint", [-2.3, -0.8, 0.25], [-1.95, 0, 0], [0, 0, 0.7], 40, 14),
    "roof": ("paint", [-1.7, -0.6, 1.45], [-1.5, 0, 0], [0, 1.2, 0], 20, 12),
    "windshield": ("glass", [-1.1, -0.65, 0.95], [-0.6, 0.05, 0.5], [0, 1.25, 0], 8, 12),
    "doorfrontwindowR": ("glass", [-1.7, -0.74, 0.94], [-1.5, 0, 0], [0, 0.15, 0.51], 16, 6),
    "tirefrontright": ("rubber", [-1.1, -0.78, 0], [0.6, 0, 0], [0, 0, 0.6], 4, 4),
    "tirerearright": ("rubber", [-3.6, -0.78, 0], [0.6, 0, 0], [0, 0, 0.6], 4, 4),
    "pillarR": ("paint", [-1.1, -0.75, 0.94], [-0.6, 0.15, 0.51], [-0.6, 0, 0], 8, 6),  # it fills the corner below the windscreen
}  # fmt: skip
COLOURS = {
    "paint": (150, 25, 35),
    "glass": (120, 128, 135),  # it mirrors the lamps, or nobody could tell it from the dark hall
    "rubber": (20, 20, 20),
    "engine": (90, 90, 90),
    "bare": (120, 120, 120),
}
# (x, z) m in the own frame, on the car's right side, and one that stands on a box 7 cm above the roof
ON_SIDE = [
    (-4.0, 0.74),
    (-3.4, 0.74),
    (-2.8, 0.74),
    (-2.0, 0.74),
    (-1.5, 0.74),
    (-3.0, 0.42),
    (-0.9, 0.74),
    (-0.55, 0.72),
]
ON_BOX = (-2.4, -0.3, 1.52)


def car() -> Structure:
    made = [_plate(*place) for _, *place in PARTS.values()]
    starts = np.cumsum([0, *(len(nodes) for nodes, _ in made)])
    sensors = {
        "left_rear_seat": [-2.95, 0.47, 0.44],
        "right_rear_seat": [-2.95, -0.5, 0.44],
        "engine_top": [-0.62, 0, 0.77],
    }
    nodes = np.concatenate([*(nodes for nodes, _ in made), list(sensors.values())])
    names = list(PARTS)
    return Structure(
        nodes=nodes.astype(np.float32),
        node_ids=np.arange(len(nodes)),
        shells=np.concatenate([shells + start for (_, shells), start in zip(made, starts)]).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(shells) for _, shells in made]).astype(np.int32),
        solids=np.empty((0, 8), np.int32),
        solid_part=np.empty(0, np.int32),
        parts=[
            Part(i + 1, n, look, look != "bare", 0.001, 7890.0, 2e8, 20.0)
            for i, (n, (look, *_)) in enumerate(PARTS.items())
        ],
        groups={"front rails": [names.index("railinner")], "engine and gearbox": [names.index("enginetransmission")]},
        axles=[
            Axle([names.index("tirefrontright")], [-0.8, 0, 0.3]),
            Axle([names.index("tirerearright")], [-3.3, 0, 0.3]),
        ],
        sensors={name: starts[-1] + n for n, name in enumerate(sensors)},
    )


def _plate(corner: list[float], along: list[float], up: list[float], n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    nodes = np.array(corner) + u[..., None] * along + v[..., None] * up
    k = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    return nodes.reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


def impact(**change: object) -> Impact:
    at, face = np.eye(4), np.eye(4)
    at[:3, 3], face[:3, 3] = [1.6, 6.04, 0], [1.6, 6.04, 0]
    measured = lambda value, unit, sigma: Quantity(value, unit, sigma, 0, 40, "measured", "a drawn film")
    its = Impact(
        measured(15.6, "m/s", 0.02), at, Obstacle("wall", face.tolist(), [0.5, 2.1, 1.4], 0.6), [Load("dummy", 80.0, [-2, 0, 0.5])], 0.3,
        touch_s=measured(TRIGGER + LATE, "s", 0.0003),
    )  # fmt: skip
    return replace(its, **change)


def course(structure: Structure, its: Impact) -> Course:
    t = np.round(np.arange(round((its.end_s + 0.02) * RATE) + 1) / RATE - 0.02, 9)
    return mock.course(structure, its, t, np.arange(round(its.end_s * 100) + 1) / 100)


def clock(its: Impact) -> np.ndarray:
    """s: when the pictures of the film were taken."""
    t = np.arange(round((LATE + its.end_s) * RATE) + 19) / RATE
    return t[(t < CALM) | (np.arange(len(t)) % EVERY == 0)]


def camera(t: np.ndarray) -> Camera:
    K = np.array([[1150.0, 0, SIZE[0] / 2], [0, 1150.0, SIZE[1] / 2], [0, 0, 1]])
    looks = geom.look_at([0, 0, 1.45], [0, 6.0, 0.95])
    looks[:3, 3] = [-0.3, 0, 1.45]
    return Camera(
        size=SIZE, K=K, T_world_cam=looks, t=t, dist=np.array([-0.05, 0, 0, 0, 0]), metric=True,
        scale_anchor="known_size", scale_sigma=0.002, residual_px=0.05,
    )  # fmt: skip


def places(structure: Structure, went: Course, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) middles of the targets and (N, 2, 3) their half axes, m, world: each on the element below it, whatever becomes of that."""
    x = went.nodes(t).astype(float)
    rest = structure.nodes.astype(float)
    names = [part.name for part in structure.parts]
    middles, axes = [], []
    for place, parts in [((px, -0.8, pz), ("fenderright", "doorfrontouterR", "sidepanelR")) for px, pz in ON_SIDE] + [
        (ON_BOX, ("roof",))
    ]:
        its = structure.shells[np.isin(structure.shell_part, [names.index(p) for p in parts])]
        corners = rest[its]
        flat = [0, 2] if parts != ("roof",) else [0, 1]
        low, high = corners[..., flat].min(1), corners[..., flat].max(1)
        at = np.array(place)[flat]
        face = its[np.flatnonzero((low <= at + 1e-6).all(1) & (high >= at - 1e-6).all(1))[0]]
        a, b, d = rest[face[0]], rest[face[1]] - rest[face[0]], rest[face[3]] - rest[face[0]]
        u, v = np.linalg.lstsq(np.stack([b, d], 1), np.array(place) - a, rcond=None)[0]
        A, B, D = x[face[0]], x[face[1]] - x[face[0]], x[face[3]] - x[face[0]]
        ahead, side = -B / np.linalg.norm(B), D / np.linalg.norm(D)
        out = np.cross(ahead, side)
        off = (np.array(place) - a - u * b - v * d) @ (np.cross(-b, d) / np.linalg.norm(np.cross(b, d)))
        middles.append(A + u * B + v * D + off * out)
        axes.append(
            [ahead * RADIUS, (side if parts != ("roof",) else out) * RADIUS * (1 if parts != ("roof",) else 0.6)]
        )
    return np.array(middles), np.array(axes)


def film(structure: Structure, went: Course, its: Impact, folder: Path) -> tuple[Clip, Camera]:
    """The course as a camera would have seen it, from 20 ms before the trigger on, with noise."""
    looks = camera(clock(its))
    faces, part = structure.faces([row for row, p in enumerate(structure.parts) if p.outside])
    colour = np.array([COLOURS[structure.parts[k].look] for k in part], float)
    hall = _hall()
    noise = np.random.default_rng(0).normal(0, 1.5, (8, *SIZE[::-1], 1))

    def pictures():
        for k, t in enumerate(looks.t):
            shown = _picture(structure, went, looks, faces, colour, hall, float(its.since(t))) + noise[k % len(noise)]
            yield np.clip(shown, 0, 255).astype(np.uint8)

    path = folder / "drawn.mp4"
    media.write_video(path, pictures(), RATE, crf=8)
    return Clip(video=path, size=SIZE, t=looks.t), looks


def hall() -> Appearance:
    """The hall without the car, as a lane that has cleared the film would give it."""
    return Appearance(plate=geom.srgb_to_linear(_hall() / 255), plate_count=np.ones(SIZE[::-1], int))


def _hall() -> np.ndarray:
    """A dark hall with a lighter wall on the right and a floor."""
    high, wide = SIZE[::-1]
    y, x = np.mgrid[:high, :wide]
    hall = np.full((high, wide, 3), 38.0) + 12 * np.sin(x / 37)[..., None]
    hall[x > 0.82 * wide] = 190.0
    hall[y > 0.78 * high] = 120.0
    return hall


def _picture(
    structure: Structure, went: Course, looks: Camera, faces: np.ndarray, colour: np.ndarray, hall: np.ndarray, t: float
) -> np.ndarray:
    from real2sim.shapes import draw

    x = went.nodes(t).astype(float)
    shown = draw.picture(x[faces], colour, looks.project, hall)
    for middle, (ahead, up) in zip(*places(structure, went, t)):
        _target(shown, *(looks.project(p[None])[0][0] for p in (middle, middle + ahead, middle + up)))
    return cv2.GaussianBlur(shown, (0, 0), 0.8)


def _target(shown: np.ndarray, middle: np.ndarray, ahead: np.ndarray, up: np.ndarray, fine: int = 4) -> None:
    """Four quarters, light and dark by turns, in a disc."""
    A = np.linalg.inv(np.stack([ahead - middle, up - middle], 1))
    reach = int(np.ceil(np.abs(np.stack([ahead, up]) - middle).sum(0).max())) + 2
    x0, y0 = np.floor(middle).astype(int) - reach
    if min(x0, y0) < 0 or x0 + 2 * reach >= shown.shape[1] or y0 + 2 * reach >= shown.shape[0]:
        return
    s = (np.arange(2 * reach * fine) + 0.5) / fine
    a, b = np.einsum(
        "ij,j...->i...", A, np.stack(np.broadcast_arrays(s[None] + x0 - middle[0], s[:, None] + y0 - middle[1]))
    )
    small = lambda q: q.reshape(2 * reach, fine, 2 * reach, fine).mean((1, 3))[..., None]
    inside, light = small((a**2 + b**2 <= 1).astype(float)), small(((a**2 + b**2 <= 1) & (a * b > 0)).astype(float))
    window = shown[y0 : y0 + 2 * reach, x0 : x0 + 2 * reach]
    window[:] = window * (1 - inside) + light * [225, 230, 120] + (inside - light) * [15, 15, 15]


def making(went: Course, share: float) -> Course:
    """The same course from a run whose contact has made this share of the energy that it began with: what was lost to it comes back by so much."""
    t = np.linspace(0, 0.2, 201)
    lost = 0.05 * np.clip(t / 0.05, 0, 1) - share * np.clip((t - 0.1) / 0.05, 0, 1)
    kinetic = 1 - 0.9 * np.clip(t / 0.08, 0, 1)
    energies = {
        "kinetic": kinetic,
        "internal": 1 - kinetic - lost,
        "contact": np.full_like(t, 0.05),
        "hourglass": 0 * t,
    }
    signals = {f"energy:{name}": np.stack([t, 1.5e5 * x]).astype(np.float32) for name, x in energies.items()}
    return replace(went, signals=went.signals | signals, engine="courant@test")


HEAD = """\
Test object number          :1
Channel code                :{number}
Unit                        :m/(s*s)
Data status                 :ok
Sampling interval           :1.0E-4
Comments                    :{words}
Time of first sample        :-0.020000
Number of samples           :{count}
"""
WORDS = {
    "left_rear_seat": "LEFT REAR SEAT CROSSMEMBER X",
    "right_rear_seat": "RIGHT REAR SEAT CROSSMEMBER X",
    "engine_top": "TOP OF ENGINE X",
}


def channels(went: Course, folder: Path, offset: float = 3.0) -> Path:
    """What the laboratory would write down of this course, from its trigger on: every accelerometer with an `offset`, the wall in six groups of cells."""
    path = folder / "channels.zip"
    t = np.arange(3200) * 1e-4 - 0.02
    at = lambda name: np.interp(t - LATE, *went.signals[name].astype(float), left=0, right=0)
    written = [(words, at(f"accel:{name}:x") + offset) for name, words in WORDS.items()]
    shares = {
        "UPPER LEFT": 0.05,
        "UPPER CENTER": 0.1,
        "UPPER RIGHT": 0.05,
        "LOWER LEFT": 0.2,
        "LOWER CENTER": 0.4,
        "LOWER RIGHT": 0.2,
    }
    written += [(f"BARRIER FORCE - {name}", -share * at("wall_force_x")) for name, share in shares.items()]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("1\\1.mme", "Laboratory name             :A TEST\n")
        for number, (words, x) in enumerate(written, 1):
            text = HEAD.format(number=number, words=words, count=len(x)) + "\n".join(f"{v:.6f}" for v in x) + "\n"
            archive.writestr(f"1\\Channel\\1.{number:03d}", text)
    return path
