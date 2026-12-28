"""The scenes. A builder draws every size, pose, number and colour from two random streams.

`seed` decides everything but the start positions; `take` decides those, like filming the same things again.
Builders work in the frame of the table, with the main camera on the -y side; `build` moves the result into the
contract's world.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import cv2
import numpy as np

from ..contract import Light, Shape, geom
from ..contract.mesh import Mesh, box, cylinder, hull, sphere
from .stage import Body, Color, Stage, View, body

Rng = np.random.Generator

BLOCKS = {  # in the order in which they fall, right to left; linear colours
    "purple": (0.10, 0.03, 0.17),
    "blue": (0.01, 0.15, 0.36),
    "green": (0.01, 0.10, 0.02),
    "pink": (0.78, 0.24, 0.26),
    "red": (0.55, 0.04, 0.01),
    "yellow": (0.80, 0.52, 0.01),
}
BLACK, PINE, GREY = (0.02, 0.02, 0.022), (0.55, 0.38, 0.20), (0.62, 0.62, 0.6)
TEAL, ORANGE, WHITE = (0.02, 0.22, 0.20), (0.80, 0.22, 0.02), (0.75, 0.75, 0.72)


def domino(rng: Rng, take: Rng) -> Stage:
    """Six painted blocks in a row. A stick on a slow turntable tips the right one, and the others follow; then the
    leaning stack slides apart on its feet."""
    size = np.array([0.015, 0.025, 0.075]) + rng.normal(0, [0.0004, 0.0007, 0.0015])
    sizes = size + np.clip(rng.normal(0, 0.0005, (6, 3)), -0.001, 0.001)
    gaps = rng.uniform(0.015, 0.023, 5)
    x = -np.cumsum([0, *(gaps + (sizes[:-1, 0] + sizes[1:, 0]) / 2)])
    x -= x.mean()
    radius, density = rng.uniform(0.0008, 0.0012), rng.uniform(550, 700)
    bodies = []
    for i, (name, color) in enumerate(BLOCKS.items()):
        shape = Shape("box", list(sizes[i]), rounding=radius)
        pos = np.array([x[i], 0, sizes[i, 2] / 2]) + [*take.normal(0, 0.0007, 2), 0]
        quat = geom.rotvec_to_quat([0, 0, np.radians(take.uniform(-1, 1))])
        bodies.append(body(name, f"{name} wooden block", "dynamic", [(box(sizes[i], radius), shape)], surface="block",
                           color=color, symmetry="box", density=density * rng.uniform(0.97, 1.03), pos=pos,
                           quat=quat))  # fmt: skip
    disc, stick = _turntable(rng, take, x[0] + sizes[0, 0] / 2)
    friction = {
        ("block", "block"): rng.uniform(0.12, 0.2),
        ("block", "stick"): rng.uniform(0.2, 0.4),
        ("block", "support"): rng.uniform(0.18, 0.26),
    }
    views = _views(rng, (0.018, 0.0, 0.042), 0.46)
    return Stage("domino", 2.0, [*bodies, stick], friction, views, _lights(rng), _wood(rng),
                 {"disc": disc, "wall": _wall()})  # fmt: skip


def _turntable(rng: Rng, take: Rng, face: float, hit: float = 0.3) -> tuple[tuple[Mesh, Color], Body]:
    """A black disc and the stick on it, which turns clockwise (seen from above) and reaches the plane x = `face` at
    time `hit`. The disc looks the same however it turns, and nothing touches it: it belongs to the background."""
    radius, height, reach, width, thick = 0.066, 0.044, 0.0955, 0.004, 0.003
    axis = np.array([face + 0.058, 0.07, 0.0])
    rate = -np.radians(rng.uniform(22, 27))
    at_hit = -np.arccos((face + width / 2 - axis[0]) / reach) + take.normal(0, 0.015)
    shape = Shape("box", [reach + 0.01, width, thick], [reach / 2 - 0.005, 0, height + thick / 2])

    def motion(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        turn = np.zeros((len(t), 3))
        turn[:, 2] = at_hit + rate * (np.asarray(t) - hit)
        return np.broadcast_to(axis, (len(t), 3)), geom.rotvec_to_quat(turn)

    stick = body("stick", "wooden stick on a black turntable", "driver", [(box(shape.size).moved(shape.pos), shape)],
                 motion=motion, surface="stick", color=PINE, symmetry="none")  # fmt: skip
    return (cylinder(radius, height).moved(axis + [0, 0, height / 2]), BLACK), stick


def slide_bounce(rng: Rng, take: Rng) -> Stage:
    """A box slides to rest, which shows its friction, and a ball bounces, which shows its restitution."""
    size = np.array([0.050, 0.040, 0.030]) * rng.uniform(0.95, 1.05, 3)
    corner, radius = rng.uniform(0.001, 0.002), rng.uniform(0.016, 0.020)
    speed, turn = rng.uniform(0.9, 1.0) * take.uniform(0.97, 1.03), np.radians(rng.uniform(-8, 8) + take.uniform(-1, 1))
    start, drop = np.array([-0.13, -0.045, 0]), np.array([0.08, 0.05, 0.2])
    slider = body("box", "wooden box", "dynamic", [(box(size, corner), Shape("box", list(size), rounding=corner))],
                  surface="box", color=TEAL, symmetry="box", density=rng.uniform(550, 750),
                  pos=start + [*take.normal(0, 0.002, 2), size[2] / 2], quat=geom.rotvec_to_quat([0, 0, turn]),
                  linvel=np.array([speed, 0, 0]))  # fmt: skip
    ball = body("ball", "rubber ball", "dynamic", [(sphere(radius), Shape("sphere", [radius]))], surface="ball",
                color=ORANGE, symmetry="sphere", density=rng.uniform(900, 1200),
                pos=drop + [*take.normal(0, 0.002, 2), radius + take.normal(0, 0.002)])  # fmt: skip
    friction = {
        ("ball", "box"): rng.uniform(0.3, 0.5),
        ("ball", "support"): rng.uniform(0.3, 0.5),
        ("box", "support"): rng.uniform(0.2, 0.3),
    }
    return Stage("slide_bounce", 1.4, [slider, ball], friction, _views(rng, (0, 0, 0.095), 0.75), _lights(rng, 0.4),
                 _wood(rng), {"wall": _wall()}, restitution={("ball", "support"): rng.uniform(0.6, 0.75)})  # fmt: skip


def stack_push(rng: Rng, take: Rng) -> Stage:
    """A pusher shoves a bracket that carries a small can. It pushes beside the middle, so the bracket turns as well. It
    is on its way when the clip begins and never stops: what it does then can be told from the frames before it touches."""
    length, width, height, thick = np.array([0.060, 0.044, 0.050, 0.011]) * rng.uniform(0.95, 1.05, 4)
    wall = length / 2 - thick
    rib = [(0.002, thick), (wall, thick), (wall, 0.75 * height)]  # a triangle in the xz plane
    pieces = [
        box((length, width, thick)).moved((0, 0, thick / 2)),
        box((thick, width, height - thick)).moved(((length - thick) / 2, 0, (height + thick) / 2)),
        hull(np.array([[x, y, z] for x, z in rib for y in (-0.004, 0.004)])),
    ]
    place = np.array([-0.045, 0, 0]) + [*take.normal(0, 0.001, 2), 0]
    turn = geom.rotvec_to_quat([0, 0, np.radians(rng.uniform(-6, 6) + take.uniform(-1, 1))])
    bracket = body("bracket", "printed plastic bracket", "dynamic",
                   [(p, Shape("convex", mesh=f"bracket_{i}.obj")) for i, p in enumerate(pieces)], surface="bracket",
                   color=(1, 1, 1), texture=_patches(rng), density=rng.uniform(1000, 1300), pos=place,
                   quat=turn)  # fmt: skip
    radius, tall = 0.0105 * rng.uniform(0.95, 1.05), 0.028 * rng.uniform(0.95, 1.05)
    stands = np.array([radius + 0.003 - length / 2, 0, thick + tall / 2])  # on the plate, in front of the rib
    can = body("can", "small white plastic can", "dynamic", [(cylinder(radius, tall), Shape("cylinder", [radius, tall]))],
               surface="can", color=WHITE, symmetry="axis_z", density=rng.uniform(600, 900),
               pos=place + geom.quat_to_mat(turn) @ stands)  # fmt: skip
    speed, beside = rng.uniform(0.07, 0.09), rng.choice([-1, 1]) * rng.uniform(0.006, 0.010)
    begin = place + [-length / 2 - 0.028, beside, 0.0]

    def motion(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return begin + np.outer(t, [speed, 0, 0]), np.broadcast_to([1.0, 0, 0, 0], (len(t), 4))

    blade = Shape("box", [0.006, 0.040, 0.030], [0, 0, 0.017])
    rod = Shape("box", [0.5, 0.008, 0.008], [-0.253, 0, 0.022])
    pusher = body("pusher", "black pusher on a rod", "driver", [(box(s.size).moved(s.pos), s) for s in (blade, rod)],
                  motion=motion, surface="pusher", color=BLACK)  # fmt: skip
    friction = {
        ("bracket", "can"): rng.uniform(0.35, 0.5),
        ("bracket", "pusher"): rng.uniform(0.2, 0.35),
        ("bracket", "support"): rng.uniform(0.25, 0.4),
        ("can", "pusher"): rng.uniform(0.2, 0.35),
        ("can", "support"): rng.uniform(0.25, 0.4),
    }
    return Stage("stack_push", 1.4, [bracket, can, pusher], friction, _views(rng, (0, 0, 0.03), 0.46), _lights(rng),
                 _wood(rng), {"wall": _wall()})  # fmt: skip


def roll_into(rng: Rng, take: Rng) -> Stage:
    """A ball rolls in from outside the picture, into a cup and on to a book that never moves. The cup is hollow, and wider at
    the top."""
    radius, speed = rng.uniform(0.019, 0.022), rng.uniform(0.60, 0.70) * take.uniform(0.97, 1.03)
    start = np.array([-0.30, -0.022, radius]) + [*take.normal(0, 0.002, 2), 0]
    ball = body("ball", "rubber ball", "dynamic", [(sphere(radius), Shape("sphere", [radius]))], surface="ball",
                color=ORANGE, symmetry="sphere", density=rng.uniform(900, 1200), pos=start,
                linvel=np.array([speed, 0, 0]), angvel=np.array([0, speed / radius, 0]))  # fmt: skip
    rim, foot, high = np.array([0.031, 0.023, 0.068]) * rng.uniform(0.95, 1.05, 3)
    pieces, skin = _cup(rim, foot, high, 0.0025)
    cup = body("cup", "plastic cup", "dynamic", pieces, skin=skin, surface="cup", color=TEAL, symmetry="axis_z",
               density=rng.uniform(900, 1200), pos=np.array([0.01, 0, 0]) + [*take.normal(0, 0.001, 2), 0])  # fmt: skip
    size = np.array([0.075, 0.110, 0.022]) * rng.uniform(0.95, 1.05, 3)
    book = body("book", "small book", "static", [(box(size), Shape("box", list(size)))], surface="book", texture=_patches(rng),
                color=WHITE, symmetry="box", pos=np.array([0.13, -0.01, size[2] / 2]),
                quat=geom.rotvec_to_quat([0, 0, np.radians(rng.uniform(-12, 12))]))  # fmt: skip
    friction = {("ball", "book"): rng.uniform(0.3, 0.5), ("ball", "cup"): rng.uniform(0.2, 0.4)}
    friction |= {("ball", "support"): rng.uniform(0.4, 0.6), ("book", "cup"): rng.uniform(0.2, 0.4)}
    friction |= {("cup", "support"): rng.uniform(0.2, 0.3)}
    bounce = {("ball", "cup"): rng.uniform(0.4, 0.6), ("ball", "book"): rng.uniform(0.4, 0.6)}
    return Stage("roll_into", 2.4, [ball, cup, book], friction, _views(rng, (0, 0, 0.02), 0.66), _lights(rng), _wood(rng),
                 {"wall": _wall()}, restitution=bounce, rolling={("ball", "support"): rng.uniform(5e-4, 8e-4)})  # fmt: skip


def _cup(rim: float, foot: float, high: float, wall: float, staves: int = 32) -> tuple[list[tuple[Mesh, Shape]], Mesh]:
    """Convex pieces, standing on z = 0: the staves of a wall that leans outwards, and the bottom. And its surface, from the middle of the foot
    over the rim to the middle of the bottom inside."""
    turn = 2 * np.pi / staves
    ring = lambda k, r, z: [r * np.cos(k * turn), r * np.sin(k * turn), z]
    sides = [(foot, 0), (rim, high), (rim - wall, high), (foot - wall, wall)]
    corners = [*sides[:3], (foot - wall, 0)]
    pieces = [hull(np.array([ring(j, *corner) for j in (k, k + 1) for corner in corners])) for k in range(staves)]
    pieces.append(hull(np.array([ring(k, foot - wall, z) for k in range(staves) for z in (0, wall)])))
    way = [(1e-6, 0), *sides, (1e-6, wall)]
    points = np.array([ring(k, *corner) for corner in way for k in range(staves)])
    at = lambda n, k: n * staves + k % staves
    faces = [face for n in range(len(way) - 1) for k in range(staves)
             for face in ((at(n, k), at(n, k + 1), at(n + 1, k + 1)), (at(n, k), at(n + 1, k + 1), at(n + 1, k)))]  # fmt: skip
    return [(piece, Shape("convex", mesh=f"cup_{k}.obj")) for k, piece in enumerate(pieces)], Mesh(
        points, np.array(faces), np.zeros((len(faces), 3, 2))
    )


def edge_drop(rng: Rng, take: Rng) -> Stage:
    """A box is dropped beside a brick that never moves, lands on one of its edges and falls flat: it turns in the air, so its free way has a
    spin."""
    brick_size = np.array([0.080, 0.055, 0.050]) * rng.uniform(0.95, 1.05, 3)
    brick = body("brick", "wooden brick", "static", [(box(brick_size), Shape("box", list(brick_size)))], surface="brick",
                 color=PINE, symmetry="box", pos=np.array([0.085, 0.03, brick_size[2] / 2]))  # fmt: skip
    size, corner = np.array([0.070, 0.045, 0.030]) * rng.uniform(0.95, 1.05, 3), rng.uniform(0.001, 0.002)
    tilt = np.radians([take.uniform(-2, 2), rng.uniform(20, 26), take.uniform(-3, 3)])
    dropped = body("box", "painted box", "dynamic", [(box(size, corner), Shape("box", list(size), rounding=corner))],
                   surface="box", color=WHITE, texture=_patches(rng), symmetry="box", density=rng.uniform(550, 750),
                   pos=np.array([-0.04, 0, rng.uniform(0.17, 0.19)]) + [*take.normal(0, 0.001, 2), 0],
                   quat=geom.rotvec_to_quat(tilt), angvel=np.array([0, -rng.uniform(1.0, 2.0), 0]))  # fmt: skip
    friction = {("box", "brick"): rng.uniform(0.25, 0.4), ("box", "support"): rng.uniform(0.25, 0.4)}
    bounce = {("box", "support"): rng.uniform(0.2, 0.35)}
    return Stage("edge_drop", 1.4, [dropped, brick], friction, _views(rng, (0, 0, 0.07), 0.66), _lights(rng), _wood(rng),
                 {"wall": _wall()}, restitution=bounce)  # fmt: skip


def _patches(rng: Rng, size: int = 512, cells: int = 16) -> np.ndarray:
    """Soft patches of random colours, sRGB: a thing on which every turn shows."""
    colors = rng.uniform(0.15, 0.95, (cells, cells, 3)).astype(np.float32)
    image = cv2.resize(colors, (size, size), interpolation=cv2.INTER_CUBIC)
    return np.round(255 * np.clip(image, 0, 1)).astype(np.uint8)


def _wall() -> tuple[Mesh, Color]:
    """0.15 m behind the back edge of the table."""
    return box((4.0, 0.02, 3.0)).moved((0, 0.41, 0)), GREY


SCENES: dict[str, Callable[[Rng, Rng], Stage]] = {
    "domino": domino,
    "slide_bounce": slide_bounce,
    "stack_push": stack_push,
    "roll_into": roll_into,
    "edge_drop": edge_drop,
}


def build(name: str, seed: int = 0, take: int = 0, sun: Sequence[float] | None = None) -> Stage:
    """`sun`: see `lit_from`; None leaves it to `seed`."""
    if name not in SCENES:
        raise ValueError(f"no scene {name!r}; there are {sorted(SCENES)}")
    index = list(SCENES).index(name)
    stage = SCENES[name](np.random.default_rng([index, seed]), np.random.default_rng([index, seed, 1 + take]))
    return lit_from(stage, sun).in_world()


# --- light, table, cameras -------------------------------------------------------------------------


def _lights(rng: Rng, softness: float = 1.0) -> list[Light]:
    """Mostly one soft key light from the camera's side, so that shadows fall away from the camera."""
    quat = _shining(rng.uniform(215, 240), rng.uniform(48, 60))
    angle = softness * rng.uniform(0.12, 0.2)
    irradiance = np.pi * rng.uniform(0.75, 0.9) * np.array([1.0, rng.uniform(0.94, 0.98), rng.uniform(0.86, 0.94)])
    key = Light("sun", list(irradiance / solid_angle(angle)), quat=quat, size=[angle])
    return [Light("world", [rng.uniform(0.16, 0.24)] * 3), key]


def _shining(azimuth: float, height: float) -> list[float]:
    """Orientation of a `sun` that stands there, in degrees."""
    around, up = np.radians([azimuth, height])
    z = np.array([np.cos(around) * np.cos(up), np.sin(around) * np.cos(up), np.sin(up)])
    x = np.cross([0.0, 1.0, 0.0], z) / np.linalg.norm(np.cross([0.0, 1.0, 0.0], z))
    return geom.mat_to_quat(np.stack([x, np.cross(z, x), z], -1)).tolist()


def lit_from(stage: Stage, sun: Sequence[float] | None) -> Stage:
    """With the key light where `sun` has it: azimuth and height in degrees, the camera looks from 270. From low at the side it throws
    shadows that the camera sees, and by them a real clip tells its lamps."""
    if sun is None:
        return stage
    return replace(stage, lights=[replace(x, quat=_shining(*sun)) if x.kind == "sun" else x for x in stage.lights])


def solid_angle(angle: float) -> float:
    """Of a round light that is `angle` radians wide."""
    return 2 * np.pi * (1 - np.cos(angle / 2))


def _wood(rng: Rng, width: int = 1536, height: int = 768, boards: int = 7) -> np.ndarray:
    """Oak boards along the image's x axis, sRGB."""

    def noise(rows: int, columns: int) -> np.ndarray:
        cells = rng.standard_normal((rows, columns)).astype(np.float32)
        return cv2.resize(cells, (width, height), interpolation=cv2.INTER_CUBIC)

    row = np.arange(height) * boards / height
    tone = 0.10 * noise(height // 2, 16) + 0.10 * noise(height // 8, 8) + 0.06 * noise(8, 6)
    tone += rng.normal(0, 0.10, boards)[row.astype(int)][:, None]
    tone -= 0.8 * (np.minimum(row % 1, 1 - row % 1) < 0.012)[:, None]
    linear = np.array([0.42, 0.26, 0.13]) * np.exp(tone)[..., None] ** [0.9, 1.0, 1.15]
    return np.round(geom.linear_to_srgb(np.clip(linear, 0, 1)) * 255).astype(np.uint8)


def _views(rng: Rng, target: tuple[float, float, float], distance: float) -> dict[str, View]:
    """The main camera in front of the scene and one to each side, all looking down at about 24 degrees."""
    aim = np.asarray(target) + rng.normal(0, 0.004, 3)
    views = {}
    for name, side in (("main", 0), ("left", -32), ("right", 32)):
        azimuth, elevation = np.radians(-90 + side + rng.uniform(-3, 3)), np.radians(rng.uniform(21, 27))
        back = np.array([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
        T = geom.look_at(aim + distance * rng.uniform(0.95, 1.05) * back, aim)
        views[name] = View(rng.uniform(1.2, 1.35), tuple(rng.uniform(-0.008, 0.008, 2)), T)
    return views
