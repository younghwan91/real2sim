"""What somebody sees of the riders, as a `Structure` of many parts, and where all of it is at any time: the clothes on the bodies, the belts,
the bags with their seams, stickers and vents, and the tape on the wheel."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..contract import Course, Skin, Structure, geom
from ..contract.crash import Part
from . import belt
from .bag import Sewn
from .crew import Member, Wheel
from .dressed import Piece, dressed
from .model import CELL_LONG, CELL_RADIUS, TAPE_CELLS
from .paint import PAINTS

TAPE_WIDE = 0.012  # m
KG_M3 = {"vinyl": 1200.0, "cloth": 300.0, "rubber": 1100.0, "bare": 2700.0, "belt": 1064.0, "bag": 638.0}
THICK = {"vinyl": 0.005, "cloth": 0.001, "rubber": 0.005, "bare": 0.005, "belt": belt.THICK, "bag": 0.00029}  # m
SENSED = ("head", "chest", "pelvis")  # the bodies whose speed is kept, as a laboratory does


@dataclass
class Sheet:
    """A part that lies on cloth which the engine moves: every corner is a mean of three of its nodes, and `off` it by so much."""

    name: str
    paint: str  # of `paint.PAINTS`
    cloth: str  # "belt driver shoulder", "bag passenger", ...
    nodes: np.ndarray  # (V, 3) rows of that cloth
    share: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 4)
    off: np.ndarray | float = 0.0  # m, (V,) or for all


@dataclass
class Ribbon:
    """Tape along a row of nodes, its broad side to whoever stands beside the car."""

    name: str
    paint: str  # of `paint.PAINTS`
    cloth: str
    faces: np.ndarray


@dataclass
class Fixed:
    """A part that a piece of the cabin carries."""

    name: str
    paint: str  # of `paint.PAINTS`
    x: np.ndarray  # (V, 3) m, own frame of the car
    faces: np.ndarray
    piece: str


Seen = Piece | Sheet | Ribbon | Fixed


def parts(members: list[Member], wheel: Wheel) -> list[Seen]:
    made: list[Seen] = []
    for m in members:
        for piece in dressed(m.at, m.outfit):
            piece.name = f"{m.name} {piece.name}"
            made.append(piece)
        for title, rows in (
            ("shoulder", len(m.shoulder.x) // 5 + 1),
            ("lap", len(m.lap.x) // 5),
        ):  # one more at the ring
            made.append(_plain(f"{m.name} {title} belt", "belt", f"belt {m.name} {title}", belt.cells(rows)))
        made.append(_load_cell(m))
        for number in (1, 2):
            name, faces = f"tape {m.name} {number}", belt.cells(TAPE_CELLS + 1, 1)
            made.append(Ribbon(f"{m.name} tape {number}", "paper_tape", name, faces))
        made += _driver_bag(m) if m.name == "driver" else _passenger_bag(m)
    return made + _wheel_tape(wheel)


def _load_cell(m: Member, around: int = 16) -> Sheet:
    """A cylinder that rides on three corners of the shoulder belt."""
    front, back = m.cell
    axis = (front - back) / CELL_LONG
    across = np.cross(axis, [0, 0, 1.0])
    across /= np.linalg.norm(across)
    turn = 2 * np.pi * np.arange(around) / around
    ring = CELL_RADIUS * (np.cos(turn)[:, None] * across + np.sin(turn)[:, None] * np.cross(across, axis))
    x = np.concatenate([end + share * ring for end, share in ((back, 0), (back, 1), (front, 1), (front, 0))])
    row = int(np.linalg.norm(m.shoulder.x[2::5] - m.cell.mean(0), axis=1).argmin())
    corners = 5 * row + np.array([0, 4, 10])
    a, b, c = m.shoulder.x[corners]
    out = np.cross(b - a, c - a)
    s, t, off = np.linalg.solve(np.stack([b - a, c - a, out / np.linalg.norm(out)], 1), (x - a).T)
    k, j = (v.ravel() for v in np.meshgrid(np.arange(3), np.arange(around), indexing="ij"))
    n = (j + 1) % around
    faces = np.stack([k * around + j, (k + 1) * around + j, (k + 1) * around + n, k * around + n], 1)
    drawn = np.tile(corners + 5, (len(x), 1))  # the drawn belt has one row more, at the ring
    return Sheet(
        f"{m.name} load cell", "load_cell", f"belt {m.name} shoulder", drawn, np.stack([1 - s - t, s, t], 1), faces, off
    )  # fmt: skip


def _plain(name: str, paint: str, cloth: str, faces: np.ndarray) -> Sheet:
    """The cloth itself, corner by corner."""
    used, number = np.unique(faces, return_inverse=True)
    share = np.tile([1.0, 0.0, 0.0], (len(used), 1))
    return Sheet(name, paint, cloth, np.repeat(used[:, None], 3, 1), share, _four(number.reshape(faces.shape)))


def _four(faces: np.ndarray) -> np.ndarray:
    return faces if faces.shape[1] == 4 else faces[:, [0, 1, 2, 2]]


# On the bags: drawn on the flat pieces of cloth as they were cut, so that they go wherever the cloth goes


def _driver_bag(m: Member) -> list[Sheet]:
    bag, name = m.bag, f"bag {m.name}"
    front = bag.panel == 0
    rings = [_ring(radius, 0.0022) for radius in (0.128, 0.149)]
    return [
        _plain(name, "bag_white", name, bag.faces),
        *(
            _drawn(f"{name} stitch {k}", "bag_stitch", bag, front, lambda x: x[:, :2], name, *ring)
            for k, ring in enumerate(rings, 1)
        ),
    ]


def _passenger_bag(m: Member) -> list[Sheet]:
    bag, name = m.bag, f"bag {m.name}"
    edge = float(np.abs(bag.x[:, 1]).max())
    side_of = lambda x: x[:, [0, 2]]
    made = [_plain(name, "bag_pink", name, bag.faces)]
    for number, word in ((1, "right"), (2, "left")):  # the bag looks back: its -y is the car's left
        on = bag.panel == number
        made.append(_drawn(f"{name} vent {word}", "bag_vent", bag, on, side_of, name, *_disc((0.38, 0.07), 0.035)))
    top = (bag.panel == 0) & (bag.x[bag.faces].mean(1)[:, 2] > 0.12)
    from_above = lambda x: x[:, :2]
    for word, keep in (("yellow", (1, 3)), ("black", (0, 2))):
        x, faces = _disc((0.36, 0.07), 0.022)
        quarter = np.arctan2(*(x[faces].mean(1) - [0.36, 0.07])[:, ::-1].T) // (np.pi / 2) % 4
        made.append(
            _drawn(
                f"{name} sticker {word}",
                f"sticker_{word}",
                bag,
                top,
                from_above,
                name,
                x,
                faces[np.isin(quarter, keep)],
            )
        )
    for y in (edge - 0.007, edge - 0.017, -edge + 0.007, -edge + 0.017):
        x, faces = _line(np.linspace(0.08, 0.66, 60), y, 0.0020)
        made.append(_drawn(f"{name} seam {y:+.3f}", "bag_seam", bag, top, from_above, name, x, faces))
    return made


def _drawn(
    name: str, paint: str, bag: Sewn, on: np.ndarray, flat: Callable, cloth: str, x: np.ndarray, faces: np.ndarray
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
    share, faces = np.stack([1 - s - t, s, t], 1), _four(number.reshape(-1, faces.shape[1]))
    if np.median(det) < 0:  # this piece of the bag is seen from its other side
        faces = faces[:, ::-1]
    return Sheet(name, paint, cloth, cells[best][used], share[used], faces, 0.0008)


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
    """Fifteen checks of an inch, red and yellow, from hand to hand on the side of the rim that faces ahead, and white where the hands were taped
    to it, as the photographs show."""
    made = []
    checks = np.linspace(-60, 60, 16)
    for word, first in (("red", 0), ("yellow", 1)):
        x, faces = zip(
            *(_sleeve(wheel, a, b, 0.0155, (-50, 100)) for a, b in zip(checks[first:-1:2], checks[first + 1 :: 2]))
        )
        made.append(_joined(f"wheel tape {word}", f"wheel_{word}", x, faces))
    x, faces = zip(*(_sleeve(wheel, a - 3.5, a + 3.5, 0.0160, (0, 360)) for a in (-65.5, 65.5)))
    return [*made, _joined("wheel tape white", "wheel_white", x, faces)]


def _joined(name: str, paint: str, x: tuple, faces: tuple) -> Fixed:
    start = np.r_[0, np.cumsum([len(p) for p in x])]
    return Fixed(name, paint, np.concatenate(x), np.concatenate([f + s for f, s in zip(faces, start)]), "wheel")


def _sleeve(
    wheel: Wheel, begin: float, end: float, radius: float, covers: tuple[float, float], around: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """A piece of tube around the rim. `covers`: degrees around it, 0 is outwards, 90 ahead."""
    turns = np.linspace(begin, end, max(2, round(abs(end - begin) / 1.5) + 1))
    a, x = np.radians(np.linspace(*covers, around + 1)), []
    for degrees in turns:
        middle = wheel.on_rim(degrees)
        out = (middle - wheel.centre) / wheel.radius
        x.append(middle + radius * (np.cos(a)[:, None] * out + np.sin(a)[:, None] * wheel.ahead))
    return np.concatenate(x), belt.cells(len(turns), around)


# Where it is


Bodies = dict[str, tuple[np.ndarray, np.ndarray]]  # body -> (3, 3) and (3,)


def placed(
    part: Seen, start: Bodies, now: Bodies, cloth: dict[str, np.ndarray], cabin: dict[str, np.ndarray]
) -> np.ndarray:
    """(V, 3) of a part. `start` and `now`: the bodies of its rider, in the car's frame as seated and where they are; `cloth`: corners of belts and
    bags now; `cabin`: (4, 4) from the car's own frame to where each piece has gone."""
    if isinstance(part, Fixed):
        return geom.transform(cabin[part.piece], part.x)
    if isinstance(part, Sheet):
        x = np.einsum("vk,vkc->vc", part.share, cloth[part.cloth][part.nodes])
        if np.ndim(part.off) == 0 and not part.off:
            return x
        a, b, c = (cloth[part.cloth][part.nodes[:, k]] for k in range(3))
        out = np.cross(b - a, c - a)
        return x + np.reshape(part.off, (-1, 1)) * out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    if isinstance(part, Ribbon):
        side = np.array([TAPE_WIDE / 2, 0, 0])
        return np.stack([cloth[part.cloth] - side, cloth[part.cloth] + side], 1).reshape(-1, 3)
    x = np.zeros_like(part.x)
    for k, body in enumerate(part.bodies):
        (R0, p0), (R, p) = start[body], now[body]
        x += part.share[:, k : k + 1] * ((part.x - p0) @ R0 @ R.T + p)
    return x


def structure(made: list[Seen], places: list[np.ndarray], members: list[Member], source: dict) -> Structure:
    """All parts in the own frame of the car as they are before the touch, one after the other, and at last the sensors, see `outcome.at_rest`."""
    start = np.r_[0, np.cumsum([len(x) for x in places])]
    nodes = np.concatenate(places).astype(np.float32)
    return Structure(
        nodes=nodes,
        node_ids=np.arange(1, len(nodes) + 1),
        shells=np.concatenate([part.faces + first for part, first in zip(made, start)]).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(part.faces) for part in made]).astype(np.int32),
        solids=np.zeros((0, 8), np.int32),
        solid_part=np.zeros(0, np.int32),
        parts=[_listed(k, part) for k, part in enumerate(made, 1)],
        groups={
            m.name: [k for k, part in enumerate(made) if part.name.startswith((m.name, f"bag {m.name}"))]
            for m in members
        },
        sensors={
            f"{who}_{body}": int(start[len(made)]) + k
            for k, (who, body) in enumerate((m.name, b) for m in members for b in SENSED)
        },
        source=source | {"paint": {part.name: part.paint for part in made}},
    )


def _listed(number: int, part: Seen) -> Part:
    look = PAINTS[part.paint].look
    return Part(number, part.name, look, True, THICK[look], KG_M3[look], None, 0.0)


def skin(riders: Structure, ride: Course) -> Skin:
    """The riders as somebody paints them: one group for each of their paints. Every corner is a node of its own."""
    paint = riders.source["paint"]
    groups = sorted(set(paint.values()))
    row = np.array([groups.index(paint[part.name]) for part in riders.parts], np.int16)
    a, b, c, d = riders.shells.T
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    element = np.tile(np.arange(len(riders.shells), dtype=np.int32), 2)
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces, element = faces[whole].astype(np.int32), element[whole]
    many = len(riders.nodes)
    return Skin(
        rest=riders.nodes, faces=faces, uv=np.zeros((many, 2), np.float32), group=row[riders.shell_part[element]], element=element, groups=groups,
        on=np.arange(many, dtype=np.int32)[:, None], shares=np.ones((many, 1), np.float32),
        since=np.full(len(faces), -np.inf, np.float32), until=ride.gone[element].astype(np.float32),
        stiff=np.full(many, -1, np.int16), source=riders.source,
    )  # fmt: skip
