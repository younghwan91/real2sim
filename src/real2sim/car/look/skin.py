"""From a structure to the car that one sees: fine panels, black window frames, stickers, and the pieces that the model leaves out."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ...contract import Refused, Structure
from . import parts, pieces
from .draft import Draft, band, disc, polygon, strip
from .surface import refine

# side of the car -> the axis along which it is seen, right and up of its picture
SIDES = {"right": (1, (1, 0, 0), (0, 0, 1)), "left": (1, (-1, 0, 0), (0, 0, 1)), "top": (2, (0, -1, 0), (1, 0, 0)),
         "front": (0, (0, 1, 0), (0, 0, 1)), "rear": (0, (0, -1, 0), (0, 0, 1))}  # fmt: skip
FRAME = 0.013  # m, the black rubber around a window
EDGE = {"window_front": 0.045, "window_rear": 0.05}  # m, the black print along the edge of a glued window
CELL, BEHIND = (
    0.005,
    0.004,
)  # m: places that are told apart when looking from one side, and how far a sheet lies behind another
# On what something may lie, beside stickers
OUTER = (
    "paint",
    "window",
    "window_front",
    "window_rear",
    "frit",
    "rubber",
    "black",
    "black_plastic",
    "silver",
    "lamp_cover",
)


def dressed(car: Structure, gone: np.ndarray, p: dict[str, Any]) -> Draft:
    """`gone` (F,) s, when a shell breaks away, inf: never. `p`: the params of `car.look.skin`."""
    draft = bare(car, gone, p["sprayed"], p["left_out"])
    for part in car.parts:
        if part.look == "paint":
            for line in windows(car, part.name):
                side = "right" if line[..., 1].mean() < 0 else "left"
                draft.dress(draft.cut(_seen(draft, side, ("paint",)), *band(line, FRAME, along=1)), "rubber")
    for number, wheel in enumerate(p["wheels"]):
        turn_out(draft, car, wheel, number)
    for name, width in EDGE.items():
        for line in rims(car, [row for row, its in enumerate(parts.materials(car)) if its == name]):
            draft.dress(draft.cut(draft.of_group(name), *band(line, width)), "frit")
    for area in p["areas"]:
        along = SIDES[area["side"]][0]
        its = draft.cut(_seen(draft, area["side"]), *polygon(_put(area["points"], along), along))
        draft.dress(its, area["material"])
    for sticker in p["stickers"]:
        stick(draft, sticker)
    for piece in p["pieces"]:
        fix(draft, piece)
    return draft


def bare(car: Structure, gone: np.ndarray, sprayed: list[dict], left_out: list[str]) -> Draft:
    """The parts of the model alone, each with its material."""
    named = parts.materials(car, sprayed)
    kept = np.flatnonzero(parts.shown(car, named, left_out))
    faces, part = car.faces(kept)
    groups = sorted({named[row] for row in kept})
    number = np.array([groups.index(name) if name in groups else -1 for name in named])
    # `Structure.faces` gives the shells first, in their order
    shells = np.flatnonzero(np.isin(car.shell_part, kept))
    element = np.r_[shells, np.full(len(faces) - len(shells), -1)]
    until = np.where(element >= 0, gone[element], np.inf)
    middle = car.nodes[np.unique(faces)].mean(0)
    fine = refine(car.nodes, faces, sheet=part, fine=np.isin(part, [r for r in kept if named[r] in parts.SMOOTH]),
                  lost=np.isfinite(until), inside=middle)  # fmt: skip
    draft = Draft.of(car.nodes, fine, groups, number[part[fine.owner]], element[fine.owner])
    draft.until = until[fine.owner]
    return draft


def windows(car: Structure, name: str) -> list[np.ndarray]:
    """The rims (S, 2, 3) of the openings in a panel through which one looks at glass."""
    whole = car.nodes[car.shells[np.isin(car.shell_part, car.rows(name))]].reshape(-1, 3)
    found = []
    for line in rims(car, car.rows(name)):
        low, high = line.reshape(-1, 3).min(0), line.reshape(-1, 3).max(0)
        inner = low[0] > whole[:, 0].min() + 0.01 and high[0] < whole[:, 0].max() - 0.01
        if inner and any(
            (np.abs(low - a) < ROUND).all() and (np.abs(high - b) < ROUND).all() for a, b in _panes(car, low, high)
        ):
            found.append(line)
    return found


def rims(car: Structure, rows: np.ndarray) -> list[np.ndarray]:
    """The lines (S, 2, 3) along which these parts, taken together, end: one for every closed line."""
    faces = car.shells[np.isin(car.shell_part, rows)]
    sides = np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)])
    sides, count = np.unique(np.sort(sides[sides[:, 0] != sides[:, 1]], 1), axis=0, return_counts=True)
    rim = sides[count == 1]
    nodes, row = np.unique(rim, return_inverse=True)
    row = row.reshape(-1, 2)
    links = sparse.coo_matrix((np.ones(len(row)), row.T), (len(nodes), len(nodes)))
    line = connected_components(links, directed=False)[1][row[:, 0]]
    return [car.nodes[rim[line == number]].astype(float) for number in np.unique(line)]


ROUND = 0.12  # m by which a pane and its opening may differ on each side


def _panes(car: Structure, low: np.ndarray, high: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The boxes of the panes, and of all together that lie in this one: a rear door has a small one beside the large one."""
    boxes = []
    for k, part in enumerate(car.parts):
        if part.look == "glass":
            x = car.nodes[car.shells[car.shell_part == k]].reshape(-1, 3)
            boxes.append((x.min(0), x.max(0)))
    here = [(a, b) for a, b in boxes if (a > low - ROUND).all() and (b < high + ROUND).all()]
    return boxes + ([(np.min([a for a, _ in here], 0), np.max([b for _, b in here], 0))] if here else [])


def _seen(draft: Draft, side: str, groups: tuple[str, ...] | None = None) -> np.ndarray:
    """The numbers of the triangles of these materials, or of all that carry stickers, that somebody beside the car sees: on that side of
    it, facing out, and with no other sheet of the kind in front, as a door has in front of the flange that it shuts against."""
    along, right, up = SIDES[side]
    out = np.cross(right, up)[along]
    its = draft.of_group(*(groups or (*OUTER, *(g for g in draft.groups if g.startswith("sticker")))))
    middle = (draft.nodes[:, along].min() + draft.nodes[:, along].max()) / 2
    its = its[out * (draft.rest[draft.faces[its, 0], along] - middle) > 0]
    corners = draft.rest[draft.faces[its]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    facing = out * normal[:, along] / np.maximum(np.linalg.norm(normal, axis=1), 1e-30)
    its, corners, facing = its[facing > 0.2], corners[facing > 0.2], facing[facing > 0.2]
    spots = np.concatenate([corners.mean(1)[:, None], (corners + corners.mean(1)[:, None]) / 2], 1)
    cell = np.floor(np.delete(spots, along, 2) / CELL).astype(np.int64)
    cell = (cell[..., 0] - cell[..., 0].min()) * (np.ptp(cell[..., 1]) + 1) + cell[..., 1] - cell[..., 1].min()
    front = np.full(cell.max(initial=-1) + 1, -np.inf)
    np.maximum.at(front, cell, out * spots[..., along])
    slope = np.sqrt(1 - np.minimum(facing, 1) ** 2) / facing
    return its[out * spots[:, 0, along] > front[cell[:, 0]] - BEHIND - CELL * slope]


def _put(points, along: int) -> np.ndarray:
    """(P, 3) from the two coordinates (P, 2) that a side shows; the third one is 0."""
    return np.insert(np.asarray(points, float).reshape(-1, 2), along, 0.0, axis=1)


def stick(draft: Draft, sticker: dict[str, Any]) -> None:
    """{picture, side, outline: "disc" | "strip", places, size, turn, every}. `places`: middles, in the two coordinates that the side
    shows. `size`: the diameter, or length and width. `turn`: degrees counter-clockwise. `every`: the picture comes again after so many m."""
    along, right, up = SIDES[sticker["side"]]
    angle = np.radians(sticker.get("turn", 0.0))
    right, up = (np.cos(angle) * np.array(right) + np.sin(angle) * np.array(up),
                 np.cos(angle) * np.array(up) - np.sin(angle) * np.array(right))  # fmt: skip
    size = (
        np.broadcast_to(np.asarray(sticker["size"], float), 2)
        if np.size(sticker["size"]) == 1
        else np.array(sticker["size"], float)
    )
    for middle in _put(sticker["places"], along):
        if sticker["outline"] == "disc":
            outline = disc(middle, size[0] / 2, along)
        elif sticker["outline"] == "strip":
            outline = strip(middle - right * size[0] / 2, middle + right * size[0] / 2, size[1], along)
        else:
            raise Refused("unknown_outline", f"{sticker['outline']} is neither disc nor strip")
        long = sticker.get("every", size[0])

        def place(x: np.ndarray, middle: np.ndarray = middle, long: float = long) -> np.ndarray:
            away = x - middle
            away[:, along] = 0
            return np.stack([(away @ right + size[0] / 2) / long, away @ up / size[1] + 0.5], 1)

        draft.dress(draft.cut(_seen(draft, sticker["side"]), *outline), f"sticker_{sticker['picture']}", place)


def lie(draft: Draft, side: str, places) -> tuple[np.ndarray, np.ndarray]:
    """(P, 3) places on the outside of the car, given by the two coordinates that a side shows, and the normals there."""
    along, right, up = SIDES[side]
    across = [k for k in range(3) if k != along]
    corners = draft.rest[draft.faces[_seen(draft, side)]]
    a, b, c = np.moveaxis(corners[:, :, across], 1, 0)
    size = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = np.cross(right, up)[along]
    points, normals = [], []
    for u, v in np.asarray(places, float).reshape(-1, 2):
        s = ((u - a[:, 0]) * (c[:, 1] - a[:, 1]) - (v - a[:, 1]) * (c[:, 0] - a[:, 0])) / size
        t = ((b[:, 0] - a[:, 0]) * (v - a[:, 1]) - (b[:, 1] - a[:, 1]) * (u - a[:, 0])) / size
        over = np.flatnonzero(np.minimum(np.minimum(s, t), 1 - s - t) > -1e-6)
        if not len(over):
            raise Refused("beside_the_car", f"nothing of the car is at {u}, {v} on its {side} side")
        on = (
            corners[over, 0]
            + s[over, None] * (corners[over, 1] - corners[over, 0])
            + t[over, None] * (corners[over, 2] - corners[over, 0])
        )
        best = (out * on[:, along]).argmax()
        points.append(on[best])
        normals.append(normal[over[best]] / np.linalg.norm(normal[over[best]]))
    return np.array(points), np.array(normals)


def turn_out(draft: Draft, car: Structure, wheel: dict[str, Any], number: int) -> None:
    """A steel wheel as from the lathe: {part, holes, nuts}: the part of its face, and the angles of the first hole and the first nut, degrees
    from straight ahead, counter-clockwise for somebody who looks at that side of the car, when the car touches. Tyre and rim get a place
    in a picture of 2 x 2 wheels."""
    face = car.nodes[np.unique(car.shells[np.isin(car.shell_part, car.rows(wheel["part"]))])].astype(float)
    out = np.sign(face[:, 1].mean())
    axis = min(car.axles, key=lambda axle: abs(axle.place[0] - face[:, 0].mean())).place
    around = lambda degrees, radius: [
        axis[0] - out * radius * np.cos(np.radians(degrees)),
        0,
        axis[2] + radius * np.sin(np.radians(degrees)),
    ]
    its = draft.of_group("rim", "tyre", "brake")
    corners = draft.rest[draft.faces[its]].mean(1)
    its = its[(np.hypot(corners[:, 0] - axis[0], corners[:, 2] - axis[2]) < WHEEL) & (out * corners[:, 1] > 0)]
    rim = its[draft.group[its] == draft.groups.index("rim")]
    for degrees in wheel["holes"] + np.arange(HOLES) * 360 / HOLES:
        near = (
            np.linalg.norm(
                draft.rest[draft.faces[rim]].mean(1)[:, [0, 2]] - np.delete(around(degrees, HOLES_AT), 1), axis=1
            )
            < 0.03
        )
        hole = draft.cut(rim[near], *disc(around(degrees, HOLES_AT), HOLE, along=1))
        draft.drop(hole)
    corner, row = np.array([number % 2, number // 2]), draft.of_group("rim", "tyre", "brake")
    middles = draft.rest[draft.faces[row]].mean(1)
    row = row[(np.hypot(middles[:, 0] - axis[0], middles[:, 2] - axis[2]) < WHEEL) & (out * middles[:, 1] > 0)]
    for name in ("rim", "tyre", "brake"):
        which = row[draft.group[row] == draft.groups.index(name)]
        draft.dress(
            which,
            name,
            lambda x: (corner + 0.5 + np.stack([-out * (x[:, 0] - axis[0]), x[:, 2] - axis[2]], 1) / WHEEL / 2) / 2,
        )
    flat = out * np.abs(face[np.hypot(face[:, 0] - axis[0], face[:, 2] - axis[2]) < 0.06][:, 1]).max()
    foot = np.unique(car.shells[np.isin(car.shell_part, car.rows(wheel["part"]))])
    first = draft.stiff.max() + 1
    for degrees in wheel["nuts"] + np.arange(4) * 90.0:
        place = np.array(around(degrees, NUTS_AT))
        nut = pieces.tube(np.stack([place + [0, flat, 0], place + [0, flat + out * 0.017, 0]]), 0.021, sides=6)
        draft.add(nut.vertices, nut.faces, "steel_bright", foot)
    cap = pieces.swollen([axis[0], flat + out * 0.006, axis[2]], [0.056, 0.05, 0.056], square=2.6, steps=10)
    draft.add(cap.vertices, cap.faces, "steel_bright", foot)
    draft.stiff[draft.stiff >= first] = first


WHEEL = 0.31  # m, a little more than the radius of the tyre
HOLES, HOLES_AT, HOLE, NUTS_AT = (
    16,
    0.147,
    0.0135,
    0.050,
)  # how many, and m: their circle, their radius, the circle of the nuts


def fix(draft: Draft, piece: dict[str, Any]) -> None:
    """One of the pieces that the model leaves out: `kind` is one of `MAKE`, the other keys are what it takes. The piece goes as one with
    the nodes around its foot, a cable with those along it."""
    make = MAKE.get(piece["kind"])
    if make is None:
        raise Refused("unknown_piece", f"{piece['kind']} is none of {', '.join(MAKE)}")
    for foot, shapes in make(draft, **{k: v for k, v in piece.items() if k != "kind"}):
        away = np.linalg.norm(draft.nodes[draft.held] - foot, axis=1)
        near = draft.held[away <= max(REACH, np.partition(away, 24)[24])]
        first = draft.stiff.max() + 1
        for group, shape in shapes:
            draft.add(shape.vertices, shape.faces, group, near, shape.uv)
        draft.stiff[draft.stiff >= first] = first


REACH = 0.06  # m around the foot of a piece
Made = list[tuple[np.ndarray, list[tuple[str, pieces.Shape]]]]  # foot, and shapes with their materials


def _mirror(draft: Draft, middle, size, arm) -> Made:
    """A door mirror: painted in front, black below and at the back, where its glass sits; `arm` is where it is fixed to the door."""
    middle, size, arm = (np.asarray(x, float) for x in (middle, size, arm))
    shell = pieces.swollen(middle, size, square=4.5)
    at = (shell.middles() - middle) / size
    back = at[:, 0] < -0.36
    low = (at[:, 2] < -0.36) & ~back
    glass = shell.only(back)
    glass.vertices[:, 0] = glass.vertices[:, 0].min() + 0.004
    inner = middle + [0.02, np.sign(arm[1] - middle[1]) * size[1] * 0.42, -0.25 * size[2]]
    bar = pieces.smooth_path([inner, (inner + arm) / 2, arm], 0.01)
    bar = pieces.tube(bar, np.full((len(bar), 2), [0.055, 0.04]), sides=14)
    return [(arm, [("paint", shell.only(~back & ~low)), ("black", shell.only(low)), ("mirror", glass), ("black", bar)])]


def _handle(draft: Draft, side, start, end, high=0.03, deep=0.03, lock=False) -> Made:
    """A bar to pull at, `lock`: with a keyhole at its rear end."""
    (start, end), normals = lie(draft, side, [start, end])
    made = [("paint", pieces.handle(start, end, normals.mean(0), high, deep))]
    if lock:
        behind = start if start[0] < end[0] else end
        made.append(("chrome", pieces.swollen(behind + 0.012 * normals[0], [0.014, 0.008, 0.014], square=2.0, steps=8)))
    return [((start + end) / 2, made)]


def _plate(draft: Draft, corner, right, up, picture="", thick=0.002) -> Made:
    """An upright plate; its front shows a picture, as a sticker does."""
    whole, face = pieces.plate(corner, right, up, thick), np.arange(12) < 2
    front = f"sticker_{picture}" if picture else "plate"
    return [
        (np.asarray(corner, float) + np.asarray(right) / 2, [(front, whole.only(face)), ("plate", whole.only(~face))])
    ]


def _cable(draft: Draft, places, side="", width=0.005, group="cable") -> Made:
    """A cable or a bar in short pieces: through places in space, or on a side of the car, by the two coordinates that it shows."""
    line = np.asarray(places, float)
    if side:
        line, normals = lie(draft, side, places)
        line = line + 0.5 * width * normals
    path = pieces.smooth_path(line, 0.015)
    cuts = np.linspace(0, len(path) - 1, max(2, round(len(path) / 8))).round().astype(int)
    return [(path[a : b + 1].mean(0), [(group, pieces.tube(path[a : b + 1], width, sides=8))]) for a, b in pairwise(cuts)]


MAKE = {"mirror": _mirror, "handle": _handle, "plate": _plate, "cable": _cable}
