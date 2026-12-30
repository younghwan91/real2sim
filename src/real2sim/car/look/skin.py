"""From a structure to the car that one sees: fine panels with black window frames, and all that the model leaves out."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ...contract import Structure
from . import parts
from .draft import Draft, band
from .fittings import fix, turn_out
from .openings import rims, windows
from .outside import cover, foremost, stick
from .surface import refine

FRAME = 0.013  # m, the black rubber around a window
BELOW = (
    -4.4,
    0.2,
    -1.0,
    1.0,
)  # m, own frame: from where to where the picture of the car from below goes, along it and across
EDGE = {"window_front": 0.045, "window_rear": 0.05}  # m, the black print along the edge of a glued window


def dressed(car: Structure, gone: np.ndarray, p: dict[str, Any]) -> Draft:
    """`gone` (F,) s, when a shell breaks away, inf: never. `p`: the params of `car.look.skin`."""
    draft = bare(car, gone, p["sprayed"], p["left_out"])
    for name, width in EDGE.items():
        for line in rims(car, [row for row, its in enumerate(parts.materials(car)) if its == name]):
            draft.dress(draft.cut(draft.of_group(name), *band(line, width)), "frit")
    for number, wheel in enumerate(p["wheels"]):
        turn_out(draft, car, wheel, number)
    for area in p["areas"]:
        cover(draft, area)
    for part in car.parts:
        for line in windows(car, part.name) if part.look == "paint" else ():
            side = "right" if line[..., 1].mean() < 0 else "left"
            around = foremost(draft, side, ("paint", "black_plastic"))
            draft.dress(draft.cut(around, *band(line, FRAME, along=1)), "rubber")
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
    fine = refine(car.nodes, faces, sheet=part, fine=np.isin(part, [r for r in kept if named[r] in parts.SMOOTH]),
                  lost=np.isfinite(until), inside=car.nodes[np.unique(faces)].mean(0))  # fmt: skip
    draft = Draft.of(car.nodes, fine, groups, number[part[fine.owner]], _in_front(car)[element][fine.owner])
    draft.firm = np.unique(car.shells[parts.firm(car)[car.shell_part]])
    draft.until = until[fine.owner]
    draft.uv[:] = below(draft.rest[draft.faces])
    for row in kept:
        if named[row] == "window":
            draft.even_out(np.flatnonzero(part[fine.owner] == row))
    return draft


def _in_front(car: Structure) -> np.ndarray:
    """(F + 1,) for every shell the one whose strain and cracks it shows: itself, or the nearest of the pane before it. The last is -1."""
    shows = np.r_[np.arange(len(car.shells)), -1]
    middle = car.nodes[car.shells].mean(1)
    names = [part.name for part in car.parts]
    for behind, before in parts.IN_FRONT.items():
        its, panes = (np.flatnonzero(car.shell_part == names.index(n)) if n in names else [] for n in (behind, before))
        if len(its) and len(panes):
            shows[its] = panes[cKDTree(middle[panes]).query(middle[its])[1]]
    return shows


def below(places: np.ndarray) -> np.ndarray:
    """(..., 2) where places (..., 3) lie in a picture of the whole car seen from below, its front to the right: for all that has no other."""
    return np.stack([places[..., 0] - BELOW[0], places[..., 1] - BELOW[2]], -1) / [
        BELOW[1] - BELOW[0],
        BELOW[3] - BELOW[2],
    ]
