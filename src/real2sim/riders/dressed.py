"""One dummy as somebody sees it: skin, paint, stickers, a shirt and shorts over it, and which bodies carry every corner of that."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import figure
from .hybrid3 import JOINTS
from .seating import Placed
from .solid import Solid, below, bone, carve, melt, placed, skin, slope

VINYL, BLUE, YELLOW, BLACK = (0.62, 0.31, 0.23), (0.27, 0.45, 0.80), (0.83, 0.60, 0.14), (0.05, 0.05, 0.05)
STICKER = (0.93, 0.80, 0.08)


@dataclass(frozen=True)
class Outfit:
    """Colours as a screen shows them, 0 to 1."""

    shirt: tuple[float, float, float]
    limbs: tuple[float, float, float]
    paint: dict[str, tuple[float, float, float]]  # "cap", "crown", "strip" and "cheeks" of the head
    curl: float  # degrees, of the fingers


DRIVER = Outfit((0.80, 0.55, 0.13), (0.60, 0.35, 0.27), {"crown": YELLOW, "cheeks": BLUE}, 48.0)
PASSENGER = Outfit((0.10, 0.27, 0.62), (0.72, 0.44, 0.28), {"cap": YELLOW, "crown": BLUE, "strip": YELLOW}, 22.0)


@dataclass
class Piece:
    """Corners as the dummy sits, and how much of each one every body in `bodies` carries: rows of `share` add up to 1."""

    name: str
    look: str
    color: tuple[float, float, float]
    x: np.ndarray  # (V, 3) m
    faces: np.ndarray  # (F, 4), a triangle repeats its last corner
    bodies: list[str]
    share: np.ndarray  # (V, len(bodies))


def dressed(at: Placed, outfit: Outfit) -> list[Piece]:
    pieces = [*_head(at["head"], outfit), *_neck(at), _shirt(at, outfit), _shorts(at)]
    for side in "rl":
        hand = lambda: figure.hand(outfit.curl)
        for name, solid, color, step in (
            ("arm", figure.arm, outfit.limbs, 0.007),
            ("forearm", figure.forearm, outfit.limbs, 0.007),
            ("hand", hand, outfit.limbs, 0.004),
            ("thigh", figure.thigh, VINYL, 0.016),
            ("shin", figure.shin, VINYL, 0.016),
        ):
            pieces.append(_limb(name, side, at, solid(), "vinyl", color, step))
        pieces.append(_limb("foot", side, at, figure.foot(), "rubber", (0.06, 0.06, 0.06), 0.012))
        pieces += _sticker(f"arm_{side}", at, figure.arm(), [0, -0.05, 0.075], 0.0375, side)
    return pieces


def _limb(name: str, side: str, at: Placed, solid: Solid, look: str, color: tuple, step: float) -> Piece:
    far = figure.reach(f"{name}_r")
    x, faces = skin(solid, [-far] * 3, [far] * 3, step)
    x, faces = _mirrored(x, faces, side)
    return _rigid(f"{name}_{side}", look, color, x, faces, f"{name}_{side}", at)


def _mirrored(x: np.ndarray, faces: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    return (x * [1, -1, 1], faces[:, ::-1]) if side == "l" else (x, faces)


def _rigid(name: str, look: str, color: tuple, x: np.ndarray, faces: np.ndarray, body: str, at: Placed) -> Piece:
    R, p = at[body]
    return Piece(name, look, color, x @ R.T + p, faces, [body], np.ones((len(x), 1)))


# The head


def _head(at: tuple, outfit: Outfit) -> list[Piece]:
    solid = figure.head()
    x, faces = skin(solid, [-0.12, -0.10, -0.13], [0.14, 0.10, 0.12], 0.004)
    for border in _BORDERS:
        x = _snapped(x, border, 0.0021)
    zone, room, pieces = _zones(x[faces].mean(1)), {"head": at}, []
    for color in (VINYL, BLUE, YELLOW):
        its = [z for z in ("cap", "crown", "strip", "cheeks") if outfit.paint.get(z, VINYL) == color]
        mine, name = np.isin(zone, its), {VINYL: "head", BLUE: "head blue", YELLOW: "head yellow"}[color]
        if mine.any():
            pieces.append(_rigid(name, "vinyl", color, *_only(x, faces[mine]), "head", room))
    for side, y in (("r", -0.08), ("l", 0.08)):
        pieces += _sticker("head", room, solid, [0.0, y, -0.004], 0.0375, side)
    return pieces + _sticker("head", room, solid, [0.12, 0, 0.022], 0.013, "front")


_BORDERS: list[Callable[[np.ndarray], np.ndarray]] = [
    lambda x: x[:, 0] - figure.SEAM,
    lambda x: x[:, 2] - 0.036 + 0.05 * x[:, 0],  # the crown, from the brows to the seam
    lambda x: np.where(
        x[:, 0] > 0.05, np.abs(x[:, 1]) - 0.020 - 0.12 * np.clip(-x[:, 2], 0, 0.08), 1.0
    ),  # nose and mouth
]


def _zones(x: np.ndarray) -> np.ndarray:
    cap, crown, strip = (border(x) for border in _BORDERS)
    return np.select([cap < 0, crown > 0, (strip < 0) & (x[:, 2] > -0.086)], ["cap", "crown", "strip"], "cheeks")


def _snapped(x: np.ndarray, border: Callable, near: float) -> np.ndarray:
    """Corners closer to a border than this on to it, so that the paint ends in a line and not in steps."""
    d = border(x)
    rise = np.stack([(border(x + 1e-5 * e) - border(x - 1e-5 * e)) / 2e-5 for e in np.eye(3)], 1)
    size = np.maximum((rise**2).sum(1), 1e-9)
    return np.where((np.abs(d) < near)[:, None], x - (d / size)[:, None] * rise, x)


def _only(x: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, number = np.unique(faces, return_inverse=True)
    return x[used], number.reshape(-1, 4)


def _sticker(body: str, at: Placed, solid: Solid, above: list[float], radius: float, side: str) -> list[Piece]:
    """A round one with quarters, seen from outside yellow at the upper left. It lies on the solid below the point `above`, a side is +y or -y."""
    sign = {"r": -1.0, "l": 1.0, "front": 1.0}[side]
    limb = side == "l" and body.endswith("_l")
    middle = np.array(above, float)
    out = np.array([1.0, 0, 0]) if side == "front" else np.array([0, -1.0 if limb else sign, 0])
    up = np.array([0, 0, 1.0])
    right = np.cross(up, out)
    rings, spokes = np.linspace(0, radius, max(3, round(radius / 0.004)) + 1), 32
    turn = 2 * np.pi * np.arange(spokes) / spokes
    flat = np.concatenate([[[0.0, 0.0]], *(r * np.stack([np.cos(turn), np.sin(turn)], 1) for r in rings[1:])])
    x = middle + flat[:, :1] * right + flat[:, 1:] * up
    for _ in range(40):
        x = x - np.maximum(solid(x), -0.004)[:, None] * out * 0.9
    x = x + 0.0008 * slope(solid, x)
    k, a = np.meshgrid(np.arange(len(rings) - 2), np.arange(spokes), indexing="ij")
    b, start = (a + 1) % spokes, 1 + spokes * k
    outer = np.stack([start + a, start + spokes + a, start + spokes + b, start + b], -1).reshape(-1, 4)
    a = np.arange(spokes)
    faces = np.concatenate([np.stack([0 * a, 1 + a, 1 + (a + 1) % spokes, 1 + (a + 1) % spokes], 1), outer])
    if limb:
        x, faces = x * [1, -1, 1], faces[:, ::-1]
    quarter = np.concatenate([a, np.tile(a, len(rings) - 2)]) * 4 // spokes  # from the right over the top
    bright = np.isin(quarter, [1, 3]) if not limb else np.isin(quarter, [0, 2])
    return [
        _rigid(f"sticker {body} {side} {word}", "vinyl", color, *_only(x, faces[mine]), body, at)
        for word, color, mine in (("yellow", STICKER, bright), ("black", BLACK, ~bright))
    ]


# The neck: four rubber rings between five plates of aluminium, a block of steel on top


def _neck(at: Placed) -> list[Piece]:
    low, high, wide = figure.NECK_LOW, figure.NECK_HIGH, figure.NECK_RADIUS
    pitch, plate = (high - low) / 4, 0.0085
    rubber, plates = [], []
    for k in range(5):
        z = low + k * pitch
        plates.append(
            [
                (0.0, z),
                (wide - 0.002, z),
                (wide, z + 0.003),
                (wide, z + plate - 0.003),
                (wide - 0.002, z + plate),
                (0.0, z + plate),
            ]
        )
        if k < 4:
            rubber.append(
                [
                    (wide - 0.006, z + plate),
                    (wide - 0.0025, z + plate + 0.005),
                    (wide - 0.0025, z + pitch - 0.005),
                    (wide - 0.006, z + pitch),
                ]
            )
    top = high + plate
    block = [
        (0.0, top),
        (0.034, top),
        (0.036, top + 0.003),
        (0.036, top + 0.020),
        (0.026, top + 0.023),
        (0.022, 0.078),
        (0.0, 0.078),
    ]
    collar = [(0.036, low + 0.012), (0.046, low + 0.016), (0.056, low + 0.010), (0.060, low - 0.004)]
    pieces = [
        _turned("neck rubber", "rubber", (0.05, 0.05, 0.055), rubber, at),
        _turned("neck plates", "bare", (0.72, 0.73, 0.74), plates, at),
        _turned("neck block", "bare", (0.55, 0.55, 0.56), [block], at),
    ]
    return [*pieces, _turned("collar", "vinyl", VINYL, [collar], at, only="chest")]


def _turned(name: str, look: str, color: tuple, profiles: list, at: Placed, only: str = "") -> Piece:
    """Profiles (radius, height) turned about the axis of the neck. Each ring keeps its shape while the neck bends."""
    spokes, corners, faces, height, count = 36, [], [], [], 0
    turn = 2 * np.pi * np.arange(spokes) / spokes
    for profile in profiles:
        r, z = np.array(profile).T
        corners.append(
            np.stack(
                [np.outer(r, np.cos(turn)), np.outer(r, np.sin(turn)), np.repeat(z[:, None], spokes, 1)], -1
            ).reshape(-1, 3)
        )
        k, a = np.meshgrid(np.arange(len(r) - 1), np.arange(spokes), indexing="ij")
        b = (a + 1) % spokes
        faces.append(
            count
            + np.stack([k * spokes + a, k * spokes + b, (k + 1) * spokes + b, (k + 1) * spokes + a], -1).reshape(-1, 4)
        )
        height.append(np.full(len(r) * spokes, z.mean()))
        count += len(r) * spokes
    x, faces, z = np.concatenate(corners), np.concatenate(faces), np.concatenate(height)
    foot, head = JOINTS["neck"].in_child[2], JOINTS["head"].in_parent[2]
    s = np.clip(2 * (z - foot) / (head - foot) - 1, -1, 1)
    share = np.stack([np.clip(-s, 0, 1), 1 - np.abs(s), np.clip(s, 0, 1)], 1)
    R, p = at["neck"]
    if only:
        return Piece(name, look, color, x @ R.T + p, faces, [only], np.ones((len(x), 1)))
    return Piece(name, look, color, x @ R.T + p, faces, ["chest", "neck", "head"], share)


# Clothes


def _shirt(at: Placed, outfit: Outfit) -> Piece:
    """Over chest and belly, with short sleeves; its hem lies on the lap."""
    trunk = {n: placed(getattr(figure, n)(), *at[n]) for n in ("chest", "abdomen", "pelvis")}
    sleeves = {}
    for side in "rl":
        R, p = at[f"arm_{side}"]
        top = JOINTS["shoulder_r"].in_child[2]
        sleeve = carve(
            0.006, bone([0, 0, top - 0.004], [0, 0, 0.07], 0.057, 0.058), below([0, 0, top - 0.044], [0, 0, 1])
        )
        sleeves[f"arm_{side}"] = placed(sleeve, R, p)
    R, p = at["chest"]
    neck = placed(bone([0.006, 0, 0.205], [-0.006, 0, 0.36], 0.056), R, p)
    R, p = at["pelvis"]
    hem = placed(below([0.0, 0, 0.020], [-0.10, 0, 1.0]), R, p)
    body = melt(0.07, *trunk.values())
    uncut = melt(0.035, lambda x: body(x) - 0.006, *sleeves.values())
    x, faces = _around(carve(0.001, uncut, neck, hem), [at[n][1] for n in trunk], 0.38, 0.010, uncut)
    return Piece(
        "shirt", "cloth", outfit.shirt, x, faces, [*trunk, *sleeves], _shares(x, [*trunk.values(), *sleeves.values()])
    )


def _shorts(at: Placed) -> Piece:
    names, knee = ("pelvis", "thigh_r", "thigh_l"), JOINTS["knee_r"].in_parent[2]
    parts = [placed(figure.pelvis() if n == "pelvis" else figure.thigh(), *at[n]) for n in names]
    ends = [placed(below([0, 0, knee + 0.09], [0, 0, 1]), *at[n]) for n in names[1:]]
    one = melt(0.05, *parts)
    legs = [placed(below([0, 0, knee + 0.30], [0, 0, 1]), *at[n]) for n in names[1:]]
    cut = lambda x: np.minimum(np.maximum(ends[0](x), legs[0](x)), np.maximum(ends[1](x), legs[1](x)))
    uncut = lambda x: one(x) - 0.005
    x, faces = _around(carve(0.001, uncut, cut), [at[n][1] for n in names], 0.36, 0.014, uncut)
    return Piece("shorts", "cloth", (0.90, 0.80, 0.79), x, faces, list(names), _shares(x, parts))


def _around(
    solid: Solid, middles: list[np.ndarray], spare: float, step: float, uncut: Solid
) -> tuple[np.ndarray, np.ndarray]:
    """Cloth is open where it was cut: only what lies on the uncut solid stays, and of that the largest piece."""
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    x, faces = skin(solid, np.min(middles, 0) - spare, np.max(middles, 0) + spare, step)
    faces = faces[(uncut(x) > -0.004)[faces].all(1)]
    sides = np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)])
    _, piece = connected_components(coo_array((np.ones(len(sides)), sides.T), (len(x), len(x))), directed=False)
    return _only(x, faces[piece[faces[:, 0]] == np.bincount(piece[faces[:, 0]]).argmax()])


def _shares(x: np.ndarray, solids: list[Solid]) -> np.ndarray:
    """A corner belongs to the bodies that it lies on, and between two of them to both."""
    closeness = np.stack([1 / (0.012 + np.maximum(solid(x), 0)) ** 3 for solid in solids], 1)
    return closeness / closeness.sum(1, keepdims=True)
