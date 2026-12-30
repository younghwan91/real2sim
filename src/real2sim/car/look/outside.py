"""The outside of a car as somebody sees it who stands beside it, and what is put there: stickers, tape, black film."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...contract import Refused
from .draft import Draft, disc, polygon, strip

# side of the car -> the axis along which it is seen, right and up of its picture
SIDES = {"right": (1, (1, 0, 0), (0, 0, 1)), "left": (1, (-1, 0, 0), (0, 0, 1)), "top": (2, (0, -1, 0), (1, 0, 0)),
         "front": (0, (0, 1, 0), (0, 0, 1)), "rear": (0, (0, -1, 0), (0, 0, 1))}  # fmt: skip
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
    "black_film",
    "black_plastic",
    "silver",
    "lamp_cover",
)


def beside(draft: Draft, side: str, groups: tuple[str, ...] | None = None) -> np.ndarray:
    """The numbers of the triangles of these materials, or of all that carry stickers, in this half of the car."""
    along, right, up = SIDES[side]
    out = np.cross(right, up)[along]
    its = draft.of_group(*(groups or (*OUTER, *(g for g in draft.groups if g.startswith("sticker")))))
    middle = (draft.nodes[:, along].min() + draft.nodes[:, along].max()) / 2
    return its[out * (draft.rest[draft.faces[its, 0], along] - middle) > 0]


def foremost(draft: Draft, side: str, groups: tuple[str, ...] | None = None) -> np.ndarray:
    """Those `beside` that somebody there sees: facing out, and with no other sheet of the kind in front, as a door has in front of the
    flange that it shuts against."""
    along, right, up = SIDES[side]
    out = np.cross(right, up)[along]
    its = beside(draft, side, groups)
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


def cover(draft: Draft, area: dict[str, Any]) -> None:
    """{side, points, material, on, deep}: the corners of a polygon without dents, in the two coordinates that the side shows. `on`: the
    materials that it covers; everything outside when it is not given. `deep`: the sheets behind as well, which a gap would show."""
    along, which = SIDES[area["side"]][0], beside if area.get("deep") else foremost
    its = which(draft, area["side"], tuple(area.get("on", ())))
    draft.dress(draft.cut(its, *polygon(_put(area["points"], along), along)), area["material"])


def stick(draft: Draft, sticker: dict[str, Any]) -> None:
    """{picture, side, outline: "disc" | "strip", places, size, turn, every, on, mirrored}. `places`: middles, in the two coordinates that the
    side shows. `size`: the diameter, or length and width. `turn`: degrees counter-clockwise. `every`: the picture comes again after so many m.
    `on`: the materials whose place it takes, as in `cover`. `mirrored`: turned round, as the lamp of the other side is."""
    along, right, up = SIDES[sticker["side"]]
    angle = np.radians(sticker.get("turn", 0.0))
    right, up = (np.cos(angle) * np.array(right) + np.sin(angle) * np.array(up),
                 np.cos(angle) * np.array(up) - np.sin(angle) * np.array(right))  # fmt: skip
    size = np.broadcast_to(np.asarray(sticker["size"], float), 2)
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
            ahead = -(away @ right) if sticker.get("mirrored") else away @ right
            return np.stack([(ahead + size[0] / 2) / long, away @ up / size[1] + 0.5], 1)

        its = foremost(draft, sticker["side"], tuple(sticker.get("on", ())))
        draft.dress(draft.cut(its, *outline), f"sticker_{sticker['picture']}", place)


def lie(draft: Draft, side: str, places) -> tuple[np.ndarray, np.ndarray]:
    """(P, 3) places on the outside of the car, given by the two coordinates that a side shows, and the normals there."""
    along, right, up = SIDES[side]
    across = [k for k in range(3) if k != along]
    corners = draft.rest[draft.faces[foremost(draft, side)]]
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
        sides = corners[over, 1:] - corners[over, :1]
        on = corners[over, 0] + s[over, None] * sides[:, 0] + t[over, None] * sides[:, 1]
        best = (out * on[:, along]).argmax()
        points.append(on[best])
        normals.append(normal[over[best]] / np.linalg.norm(normal[over[best]]))
    return np.array(points), np.array(normals)


def _put(points, along: int) -> np.ndarray:
    """(P, 3) from the two coordinates (P, 2) that a side shows; the third one is 0."""
    return np.insert(np.asarray(points, float).reshape(-1, 2), along, 0.0, axis=1)
