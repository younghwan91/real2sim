"""What the model of a car leaves out, set on it as stiff pieces: mirrors, handles, plates, cables, the nuts of its wheels."""

from __future__ import annotations

from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ...contract import Refused, Structure
from . import pieces
from .draft import Draft, Field, disc
from .outside import lie

REACH = 0.06  # m around the foot of a piece
WHEEL = 0.31  # m, a little more than the radius of the tyre
HOLES, HOLES_AT, HOLE = 16, 0.147, 0.0135  # of a steel wheel: how many, and m, their circle and their radius
NUTS, NUTS_AT = 4, 0.050  # and those that hold it
<<<<<<< HEAD


class Piece(NamedTuple):
    """What goes as one with the nodes around its foot, a place or several (P, 3) for what touches the car all over."""

    foot: np.ndarray
    shapes: list[tuple[str, pieces.Shape]]  # with their materials
    name: str = ""  # by which it can come loose
=======
# The foot, one place or several (P, 3) for what touches the car all over, and shapes with their materials
Made = list[tuple[np.ndarray, list[tuple[str, pieces.Shape]]]]
>>>>>>> origin/develop


def turn_out(draft: Draft, car: Structure, wheel: dict[str, Any], number: int) -> None:
    """A steel wheel as it comes from the works: {part, holes, nuts}, the part of its face, and the angles of the first hole and the first
    nut, degrees from straight ahead, counter-clockwise for somebody who looks at that side of the car, when the car touches. Tyre, rim
    and brake get a place in a picture of 2 x 2 wheels."""
    foot = np.unique(car.shells[np.isin(car.shell_part, car.rows(wheel["part"]))])
    face = car.nodes[foot].astype(float)
    out, axle = np.sign(face[:, 1].mean()), min(car.axles, key=lambda axle: abs(axle.place[0] - face[:, 0].mean()))
    axis = np.array(axle.place)

    def around(degrees: float, radius: float) -> np.ndarray:
        angle = np.radians(degrees)
        return axis * [1, 0, 1] + radius * np.array([-out * np.cos(angle), 0, np.sin(angle)])

    def its(group: str, middle: np.ndarray, reach: float) -> np.ndarray:
        rows = draft.of_group(group)
        at = draft.rest[draft.faces[rows]].mean(1)
        return rows[(np.linalg.norm((at - middle)[:, [0, 2]], axis=1) < reach) & (out * at[:, 1] > 0)]

    for degrees in wheel["holes"] + np.arange(HOLES) * 360 / HOLES:
        middle = around(degrees, HOLES_AT)
        draft.drop(draft.cut(its("rim", middle, 2.5 * HOLE), *disc(middle, HOLE, along=1)))
    tile = np.array([number % 2, number // 2])
    for name in ("rim", "tyre", "brake"):
        if name in draft.groups:
            draft.dress(its(name, axis, WHEEL), name,
                        lambda x: (tile + 0.5 + (x - axis)[:, [0, 2]] * [-out, 1] / WHEEL / 2) / 2)  # fmt: skip
    flat = np.abs(face[np.linalg.norm((face - axis)[:, [0, 2]], axis=1) < NUTS_AT + 0.01][:, 1]).max()
    shapes = [
        pieces.swollen(axis * [1, 0, 1] + [0, out * (flat + 0.006), 0], [0.056, 0.05, 0.056], square=2.6, steps=10)
    ]
    for degrees in wheel["nuts"] + np.arange(NUTS) * 360 / NUTS:
        ends = around(degrees, NUTS_AT) + np.outer([flat, flat + 0.017], [0, out, 0])
        shapes.append(pieces.tube(ends, 0.021, sides=6))
    _join(draft, [("steel_bright", shape) for shape in shapes], foot)


def fix(draft: Draft, piece: dict[str, Any]) -> None:
    """One of the pieces that the model leaves out: `kind` is one of `MAKE`, the other keys are what it takes. It goes as one with the nodes
    around its foot; a cable, a cover and a liner are cut in lengths, each of which goes with those along it."""
    make = MAKE.get(piece["kind"])
    if make is None:
        raise Refused("unknown_piece", f"{piece['kind']} is none of {', '.join(MAKE)}")
    wheels = np.unique(draft.faces[draft.of_group("tyre", "rim", "brake", "suspension")])
    body = np.setdiff1d(draft.held, draft.hang[wheels].indices)
    tree = cKDTree(draft.nodes[body])
<<<<<<< HEAD
    for foot, shapes, name in make(draft, **{k: v for k, v in piece.items() if k != "kind"}):
=======
    for foot, shapes in make(draft, **{k: v for k, v in piece.items() if k != "kind"}):
>>>>>>> origin/develop
        if np.ndim(foot) == 1:
            near = np.union1d(tree.query(foot, k=25)[1], tree.query_ball_point(foot, REACH)).astype(int)
        else:
            near = np.unique(tree.query(foot, k=8)[1])
<<<<<<< HEAD
        if name:
            draft.names[name] = int(draft.stiff.max()) + 1
=======
>>>>>>> origin/develop
        _join(draft, shapes, body[near])


def _join(draft: Draft, shapes: list[tuple[str, pieces.Shape]], foot: np.ndarray) -> None:
    """Adds these shapes as one stiff piece."""
    first = draft.stiff.max() + 1
    for group, shape in shapes:
        draft.add(shape.vertices, shape.faces, group, foot, shape.uv)
    draft.stiff[draft.stiff >= first] = first


def _mirror(draft: Draft, middle, size, arm) -> list[Piece]:
    """A door mirror in four pieces, so that it can fold and lose its cap: the foot with the hinge, at the door where `arm` is; the housing,
    black, with the rest of the bar; the glass; and the painted cap in front, below which the housing goes on."""
    middle, size, arm = (np.asarray(x, float) for x in (middle, size, arm))
<<<<<<< HEAD
    glass, front = _halves(pieces.housing(middle, size), lambda x: x[:, 0] - middle[0] + 0.36 * size[0])
    low, cap = _halves(front, lambda x: x[:, 2] - middle[2] + 0.36 * size[2])
=======
    shell = pieces.housing(middle, size)
    glass, front = _halves(shell, lambda x: x[:, 0] - middle[0] + 0.36 * size[0])
    low, high = _halves(front, lambda x: x[:, 2] - middle[2] + 0.36 * size[2])
>>>>>>> origin/develop
    glass.vertices[:, 0] = glass.vertices[:, 0].min() + 0.004
    under = pieces.Shape(middle + 0.95 * (cap.vertices - middle), cap.faces)
    inner = middle + [0.02, np.sign(arm[1] - middle[1]) * size[1] * 0.42, -0.25 * size[2]]
    bar = pieces.smooth_path([inner, (inner + arm) / 2, arm], 0.01)
<<<<<<< HEAD
    rod = lambda path: pieces.tube(path, np.full((len(path), 2), [0.045, 0.03]), sides=14)
    sleeve = pieces.swollen(bar[-3], [0.05, 0.05, 0.045], square=2.0, steps=10)
    name = f"mirror_{'right' if middle[1] < 0 else 'left'}"
    draft.hinges[name] = {"at": bar[-3].round(4).tolist(), "axis": [0.0, 0.0, 1.0]}
    made = {"foot": [("black", rod(bar[-3:])), ("black", sleeve)], "housing": [("black", low), ("black", under), ("black", rod(bar[:-2]))],
            "glass": [("mirror", glass)], "cap": [("paint", cap)]}  # fmt: skip
    return [Piece(arm, shapes, f"{name}_{part}") for part, shapes in made.items()]
=======
    bar = pieces.tube(bar, np.full((len(bar), 2), [0.045, 0.03]), sides=14)
    return [(arm, [("paint", high), ("black", low), ("mirror", glass), ("black", bar)])]


def _halves(shape: pieces.Shape, outline: Field) -> tuple[pieces.Shape, pieces.Shape]:
    """A shape cut where `outline` is 0: what lies below, and what lies above."""
    many = len(shape.faces)
    whole = Draft(
        shape.vertices,
        sparse.identity(len(shape.vertices), format="csr"),
        shape.faces,
        [""],
        np.zeros(many),
        np.full(many, -1),
    )
    inside = whole.cut(np.arange(many), outline)
    below = np.isin(np.arange(len(whole.faces)), inside)
    cut = pieces.Shape(whole.rest, whole.faces)
    return cut.only(below & whole.there), cut.only(~below & whole.there)
>>>>>>> origin/develop


def _halves(shape: pieces.Shape, outline: Field) -> tuple[pieces.Shape, pieces.Shape]:
    """A shape cut where `outline` is 0: what lies below, and what lies above."""
    many = len(shape.faces)
    whole = Draft(
        shape.vertices,
        sparse.identity(len(shape.vertices), format="csr"),
        shape.faces,
        [""],
        np.zeros(many),
        np.full(many, -1),
    )
    inside = whole.cut(np.arange(many), outline)
    below = np.isin(np.arange(len(whole.faces)), inside)
    cut = pieces.Shape(whole.rest, whole.faces)
    return cut.only(below & whole.there), cut.only(~below & whole.there)


def _handle(draft: Draft, side, start, end, high=0.03, deep=0.03, lock=False) -> list[Piece]:
    """A bar to pull at, `lock`: with a keyhole at its rear end."""
    (start, end), normals = lie(draft, side, [start, end])
    made = [("paint", pieces.handle(start, end, normals.mean(0), high, deep))]
    if lock:
        behind = start if start[0] < end[0] else end
        made.append(("chrome", pieces.swollen(behind + 0.012 * normals[0], [0.014, 0.008, 0.014], square=2.0, steps=8)))
    return [Piece((start + end) / 2, made)]


def _plate(draft: Draft, corner, right, up, picture="", thick=0.002) -> list[Piece]:
    """An upright plate; its front shows a picture, as a sticker does."""
    whole, face = pieces.plate(corner, right, up, thick), np.arange(12) < 2
    front = f"sticker_{picture}" if picture else "plate"
    foot = np.asarray(corner, float) + np.asarray(right) / 2
    return [Piece(foot, [(front, whole.only(face)), ("plate", whole.only(~face))])]


def _cable(draft: Draft, places, side="", width=0.005, group="cable") -> list[Piece]:
    """A cable or a bar in short pieces: through places in space, or on a side of the car, by the two coordinates that it shows."""
    line = np.asarray(places, float)
    if side:
        line, normals = lie(draft, side, places)
        line = line + 0.5 * width * normals
    path = pieces.smooth_path(line, 0.015)
    cuts = np.linspace(0, len(path) - 1, max(2, round(len(path) / 8))).round().astype(int)
    lengths = [path[a : b + 1] for a, b in pairwise(cuts)]
    return [Piece(part.mean(0), [(group, pieces.tube(part, width, sides=8))]) for part in lengths]


<<<<<<< HEAD
def _liner(draft: Draft, axle, radius, across, start, end) -> list[Piece]:
    """What closes a wheel house around its wheel, see `pieces.arch`: eight pieces, each of which goes with the edge of the arch beside it."""
    made = [pieces.arch(axle, radius, across, a, b, steps=6) for a, b in pairwise(np.linspace(start, end, 9))]
    return [Piece(shape.vertices, [("liner", shape)]) for shape in made]


def _cover(draft: Draft, lines, group="black_plastic") -> list[Piece]:
    """A sheet between two lines of places, as below the windscreen: eight pieces, each of which goes with what is beside the second line."""
    grid = pieces.loft(lines)
    return [Piece(grid[-1, a : a + 6], [(group, pieces.net(grid[:, a : a + 6]))]) for a in range(0, 40, 5)]
=======
def _liner(draft: Draft, axle, radius, across, start, end) -> Made:
    """What closes a wheel house around its wheel, see `pieces.arch`: eight pieces, each of which goes with the edge of the arch beside it."""
    made = [pieces.arch(axle, radius, across, a, b, steps=6) for a, b in pairwise(np.linspace(start, end, 9))]
    return [(shape.vertices, [("liner", shape)]) for shape in made]


def _cover(draft: Draft, lines, group="black_plastic") -> Made:
    """A sheet between two lines of places, as below the windscreen: eight pieces, each of which goes with what is beside the second line."""
    grid = pieces.loft(lines)
    return [(grid[-1, a : a + 6], [(group, pieces.net(grid[:, a : a + 6]))]) for a in range(0, 40, 5)]
>>>>>>> origin/develop


MAKE = {"mirror": _mirror, "handle": _handle, "plate": _plate, "cable": _cable, "liner": _liner, "cover": _cover}
