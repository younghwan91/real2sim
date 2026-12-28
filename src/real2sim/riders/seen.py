"""What somebody sees of the riders, as a `Structure` of many parts, and where all of it is at any time: the clothes on the bodies, the belts,
the bags with their seams, stickers and vents, and the tape on the wheel."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..contract import Structure, geom
from ..contract.crash import Part
from . import belt
from .bag import Sewn
from .crew import Member, Wheel
from .dressed import BLACK, STICKER, Piece, dressed

GREY, WHITE, PINK = (0.45, 0.45, 0.43), (0.86, 0.86, 0.84), (0.87, 0.76, 0.74)
RED, GREEN, DARK, CREAM = (0.72, 0.12, 0.12), (0.25, 0.45, 0.30), (0.03, 0.03, 0.03), (0.84, 0.82, 0.72)
KG_M3 = {"vinyl": 1200.0, "cloth": 300.0, "rubber": 1100.0, "bare": 2700.0, "belt": 1064.0, "bag": 638.0}


@dataclass
class Sheet:
    """A part that lies on cloth which the engine moves: every corner is a mean of three of its nodes, and `off` it by so much."""

    name: str
    look: str
    color: tuple[float, float, float]
    cloth: str  # "belt driver shoulder", "bag passenger", ...
    nodes: np.ndarray  # (V, 3) rows of that cloth
    share: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 4)
    off: float = 0.0


@dataclass
class Fixed:
    """A part that a piece of the cabin carries."""

    name: str
    look: str
    color: tuple[float, float, float]
    x: np.ndarray  # (V, 3) m, own frame of the car
    faces: np.ndarray
    piece: str


def parts(members: list[Member], wheel: Wheel) -> list[Piece | Sheet | Fixed]:
    made: list[Piece | Sheet | Fixed] = []
    for m in members:
        for piece in dressed(m.at, m.outfit):
            piece.name = f"{m.name} {piece.name}"
            made.append(piece)
        for title, line in (("shoulder", m.shoulder), ("lap", m.lap)):
            made.append(
                _plain(
                    f"{m.name} {title} belt",
                    "belt",
                    GREY,
                    f"belt {m.name} {title}",
                    _rows_of_a_band(_kept(title, line)),
                )
            )
        made += _driver_bag(m) if m.name == "driver" else _passenger_bag(m)
    return made + _wheel_tape(wheel)


def _kept(title: str, line: np.ndarray) -> int:
    """How many rows of the belt there are: its first 6 cm at the ring are a spring in the engine, and drawn as one row at the ring."""
    return int((np.linalg.norm(line - line[0], axis=1) > 0.06).sum()) + 1 if title == "shoulder" else len(line)


def _rows_of_a_band(rows: int, across: int = 4) -> np.ndarray:
    row, step = np.meshgrid(np.arange(rows - 1), np.arange(across), indexing="ij")
    first = (row * (across + 1) + step).ravel()
    return np.stack([first, first + 1, first + across + 2, first + across + 1], 1)


def _plain(name: str, look: str, color: tuple, cloth: str, faces: np.ndarray) -> Sheet:
    """The cloth itself, corner by corner."""
    used, number = np.unique(faces, return_inverse=True)
    share = np.tile([1.0, 0.0, 0.0], (len(used), 1))
    return Sheet(name, look, color, cloth, np.repeat(used[:, None], 3, 1), share, _four(number.reshape(faces.shape)))


def _four(faces: np.ndarray) -> np.ndarray:
    return faces if faces.shape[1] == 4 else faces[:, [0, 1, 2, 2]]


# On the bags: drawn on the flat pieces of cloth as they were cut, so that they go wherever the cloth goes


def _driver_bag(m: Member) -> list[Sheet]:
    bag, name = m.bag, f"bag {m.name}"
    front = bag.panel == 0
    rings = [_ring(radius, 0.0022) for radius in (0.128, 0.149)]
    return [
        _plain(name, "bag", WHITE, name, bag.faces),
        *(
            _drawn(f"{name} stitch {k}", GREEN, bag, front, lambda x: x[:, :2], name, *ring)
            for k, ring in enumerate(rings, 1)
        ),
    ]


def _passenger_bag(m: Member) -> list[Sheet]:
    bag, name = m.bag, f"bag {m.name}"
    edge = float(np.abs(bag.x[:, 1]).max())
    side_of = lambda x: x[:, [0, 2]]
    made = [_plain(name, "bag", PINK, name, bag.faces)]
    for number, word in ((1, "right"), (2, "left")):  # the bag looks back: its -y is the car's left
        on = bag.panel == number
        made.append(_drawn(f"{name} vent {word}", DARK, bag, on, side_of, name, *_disc((0.38, 0.07), 0.035)))
    top = (bag.panel == 0) & (bag.x[bag.faces].mean(1)[:, 2] > 0.12)
    from_above = lambda x: x[:, :2]
    for word, color, keep in (("yellow", STICKER, (1, 3)), ("black", BLACK, (0, 2))):
        x, faces = _disc((0.36, 0.07), 0.022)
        quarter = np.arctan2(*(x[faces].mean(1) - [0.36, 0.07])[:, ::-1].T) // (np.pi / 2) % 4
        made.append(
            _drawn(f"{name} sticker {word}", color, bag, top, from_above, name, x, faces[np.isin(quarter, keep)])
        )
    for y in (edge - 0.007, edge - 0.017, -edge + 0.007, -edge + 0.017):
        x, faces = _line(np.linspace(0.08, 0.66, 60), y, 0.0020)
        made.append(_drawn(f"{name} seam {y:+.3f}", RED, bag, top, from_above, name, x, faces))
    return made


def _drawn(
    name: str, color: tuple, bag: Sewn, on: np.ndarray, flat: Callable, cloth: str, x: np.ndarray, faces: np.ndarray
) -> Sheet:
    """Corners (V, 2) given on a flat piece of the bag, tied to the triangle that they lie in."""
    cells = bag.faces[on]
    a, b, c = (flat(bag.x[cells[:, k]]) for k in range(3))
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    good = np.abs(det) > 1e-9
    w = x[:, None] - a
    s = (w[..., 0] * v[:, 1] - w[..., 1] * v[:, 0]) / np.where(good, det, 1)
    t = (u[:, 0] * w[..., 1] - u[:, 1] * w[..., 0]) / np.where(good, det, 1)
    inside = np.where(good, np.minimum(np.minimum(s, t), 1 - s - t), -np.inf)
    best = inside.argmax(1)
    row = np.arange(len(x))
    s, t = s[row, best], t[row, best]
    held = inside[row, best] > -0.05
    keep = held[faces].all(1)
    used, number = np.unique(faces[keep], return_inverse=True)
    share = np.stack([1 - s - t, s, t], 1)
    return Sheet(
        name, "bag", color, cloth, cells[best][used], share[used], _four(number.reshape(-1, faces.shape[1])), 0.0008
    )


def _disc(
    middle: tuple[float, float], radius: float, spokes: int = 32, rings: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    turn = 2 * np.pi * np.arange(spokes) / spokes
    x = [
        np.zeros((1, 2)),
        *(radius * r / rings * np.stack([np.cos(turn), np.sin(turn)], 1) for r in range(1, rings + 1)),
    ]
    a = np.arange(spokes)
    b = (a + 1) % spokes
    inner = np.stack([0 * a, 1 + a, 1 + b, 1 + b], 1)
    outer = [
        np.stack([1 + k * spokes + a, 1 + (k + 1) * spokes + a, 1 + (k + 1) * spokes + b, 1 + k * spokes + b], 1)
        for k in range(rings - 1)
    ]
    return np.concatenate(x) + middle, np.concatenate([inner, *outer])


def _ring(radius: float, wide: float, spokes: int = 120) -> tuple[np.ndarray, np.ndarray]:
    turn = 2 * np.pi * np.arange(spokes) / spokes
    way = np.stack([np.cos(turn), np.sin(turn)], 1)
    a = np.arange(spokes)
    b = (a + 1) % spokes
    return np.concatenate([(radius - wide / 2) * way, (radius + wide / 2) * way]), np.stack(
        [a, spokes + a, spokes + b, b], 1
    )


def _line(x: np.ndarray, y: float, wide: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.arange(len(x) - 1)
    places = np.concatenate([np.stack([x, np.full(len(x), y + s * wide / 2)], 1) for s in (-1, 1)])
    return places, np.stack([a, a + 1, len(x) + a + 1, len(x) + a], 1)


def _wheel_tape(wheel: Wheel) -> list[Fixed]:
    """Red and yellow checks over the top of the rim, white where the hands were taped to it, as the photographs show."""
    made = []
    checks = np.linspace(-33, 33, 23)
    for word, color, first in (("red", RED, 0), ("yellow", STICKER, 1)):
        x, faces = zip(*(_sleeve(wheel, a, b, 0.0155) for a, b in zip(checks[first:-1:2], checks[first + 1 :: 2])))
        made.append(_joined(f"wheel tape {word}", color, x, faces))
    x, faces = zip(*(_sleeve(wheel, a - 4, a + 4, 0.0160) for a in (-58.0, 58.0)))
    return [*made, _joined("wheel tape white", (0.88, 0.88, 0.85), x, faces)]


def _joined(name: str, color: tuple, x: tuple, faces: tuple) -> Fixed:
    start = np.r_[0, np.cumsum([len(p) for p in x])]
    return Fixed(
        name, "cloth", color, np.concatenate(x), np.concatenate([f + s for f, s in zip(faces, start)]), "wheel"
    )


def _sleeve(wheel: Wheel, begin: float, end: float, radius: float, around: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """A piece of tube around the rim."""
    turns = np.linspace(begin, end, max(2, round(abs(end - begin) / 1.5) + 1))
    a = 2 * np.pi * np.arange(around) / around
    x = []
    for degrees in turns:
        middle = wheel.on_rim(degrees)
        out = (middle - wheel.centre) / wheel.radius
        x.append(middle + radius * (np.cos(a)[:, None] * out + np.sin(a)[:, None] * wheel.ahead))
    k, j = np.meshgrid(np.arange(len(turns) - 1), np.arange(around), indexing="ij")
    n = (j + 1) % around
    return np.concatenate(x), np.stack(
        [k * around + j, k * around + n, (k + 1) * around + n, (k + 1) * around + j], -1
    ).reshape(-1, 4)


# Where it is


Bodies = dict[str, tuple[np.ndarray, np.ndarray]]  # body -> (3, 3) and (3,)


def placed(
    part: Piece | Sheet | Fixed, start: Bodies, now: Bodies, cloth: dict[str, np.ndarray], cabin: dict[str, np.ndarray]
) -> np.ndarray:
    """(V, 3) of a part. `start` and `now`: the bodies of its rider, in the car's frame as seated and where they are; `cloth`: corners of belts and
    bags now; `cabin`: (4, 4) from the car's own frame to where each piece has gone."""
    if isinstance(part, Fixed):
        return geom.transform(cabin[part.piece], part.x)
    if isinstance(part, Sheet):
        x = np.einsum("vk,vkc->vc", part.share, cloth[part.cloth][part.nodes])
        if not part.off:
            return x
        a, b, c = (cloth[part.cloth][part.nodes[:, k]] for k in range(3))
        out = np.cross(b - a, c - a)
        return x + part.off * out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    x = np.zeros_like(part.x)
    for k, body in enumerate(part.bodies):
        (R0, p0), (R, p) = start[body], now[body]
        x += part.share[:, k : k + 1] * ((part.x - p0) @ R0 @ R.T + p)
    return x


def structure(made: list[Piece | Sheet | Fixed], places: list[np.ndarray], source: dict) -> Structure:
    """All parts in the car's own frame as they are before the touch, one after the other."""
    start = np.r_[0, np.cumsum([len(x) for x in places])]
    faces = [part.faces + first for part, first in zip(made, start)]
    look = [part.look for part in made]
    listed = [
        Part(k, part.name, its, True, belt.THICK if its == "belt" else 0.001, KG_M3[its], None, 0.0)
        for k, (part, its) in enumerate(zip(made, look), 1)
    ]
    nodes = np.concatenate(places).astype(np.float32)
    return Structure(
        nodes=nodes,
        node_ids=np.arange(1, len(nodes) + 1),
        shells=np.concatenate(faces).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(f) for f in faces]).astype(np.int32),
        solids=np.zeros((0, 8), np.int32),
        solid_part=np.zeros(0, np.int32),
        parts=listed,
        groups={
            word: [
                k for k, part in enumerate(made) if part.name.startswith(word) or part.name.startswith(f"bag {word}")
            ]
            for word in ("driver", "passenger")
        },
        source=source,
    )


def colors(made: list[Piece | Sheet | Fixed]) -> dict[str, tuple[float, float, float]]:
    """Part -> its colour as a screen shows it in white light."""
    return {part.name: part.color for part in made}
