"""From the cards of a model to a `Structure`: SI, rows in the place of numbers, and what each part weighs."""

from __future__ import annotations

import re

import numpy as np

from ..contract import Axle, Part, Refused, Structure
from .deck import Model

MM, TONNE_MM3, MPA = 1e-3, 1e12, 1e6  # the units of the deck, in m, kg/m^3 and Pa
STEEL = (
    (7700, 8000),
    (1.9e11, 2.15e11),
)  # kg/m^3 and Pa. What the makers gave another density stands for more than its steel


def structure(model: Model) -> Structure:
    """Nodes, elements, parts, axles and sensors. What a part looks like and which group it is in comes later."""
    shells, solids = np.array(model.shells).reshape(-1, 5), np.array(model.solids).reshape(-1, 9)
    node_ids = np.unique(np.r_[shells[:, 1:].ravel(), solids[:, 1:].ravel(), [*model.recorded.values()]])
    part_ids = np.unique(np.r_[shells[:, 0], solids[:, 0]])
    if missing := set(part_ids.tolist()) - set(model.parts):
        raise Refused("missing_part", f"there are elements of the part {min(missing)}, and no such part")
    nodes = _places(model, node_ids)
    shell_part, solid_part = np.searchsorted(part_ids, shells[:, 0]), np.searchsorted(part_ids, solids[:, 0])
    shells, solids = np.searchsorted(node_ids, shells[:, 1:]), np.searchsorted(node_ids, solids[:, 1:])
    size = np.bincount(shell_part, areas(nodes[shells]), len(part_ids))
    size += np.bincount(solid_part, volumes(nodes[solids]), len(part_ids))
    sheets, row_of = set(shell_part.tolist()), {number: row for row, number in enumerate(part_ids.tolist())}
    parts = []
    for number, row in row_of.items():
        name, section, material = model.parts[number]
        thick = model.thickness[section] * MM if row in sheets else 0.0
        density, strength = model.density[material] * TONNE_MM3, model.strength.get(material)
        kg = float(size[row]) * density * (thick or 1.0)
        parts.append(Part(number, _plain(name), "bare", False, thick, density, strength and strength * MPA, kg))
    cards = [(part.density, model.modulus.get(model.parts[part.id][2], 0.0) * MPA) for part in parts]
    steel = [row for row, card in enumerate(cards) if all(lo <= x <= hi for x, (lo, hi) in zip(card, STEEL))]
    return Structure(
        nodes=nodes.astype(np.float32),
        node_ids=node_ids,
        shells=shells.astype(np.int32),
        shell_part=shell_part.astype(np.int32),
        solids=solids.astype(np.int32),
        solid_part=solid_part.astype(np.int32),
        parts=parts,
        groups={"steel": steel} if steel else {},
        axles=[
            Axle([row_of[number] for number in model.part_sets[rolling] if number in row_of], [x * MM for x in place])
            for rolling, place in model.turning
        ],
        sensors={_word(name): int(np.searchsorted(node_ids, node)) for name, node in model.recorded.items()},
        source={"title": model.title},
    )


def _places(model: Model, node_ids: np.ndarray) -> np.ndarray:
    """(N, 3) m, of the nodes with these numbers."""
    table = np.array(model.nodes, np.float64).reshape(-1, 4)
    table = table[np.argsort(table[:, 0], kind="stable")]
    at = np.minimum(np.searchsorted(table[:, 0], node_ids), len(table) - 1)
    if missing := np.flatnonzero(table[at, 0] != node_ids).tolist():
        raise Refused("missing_node", f"{len(missing)} nodes of elements have no place, such as {node_ids[missing[0]]}")
    return table[at, 1:] * MM


def _plain(name: str) -> str:
    """A part's name without the number that its makers put before it."""
    return re.sub(r"^\d+[_-]?", "", name).strip("_ ") or name


def _word(heading: str) -> str:
    """`C.G. Global` -> `cg_global`"""
    return re.sub(r"[^a-z0-9]+", "_", heading.lower().replace(".", "")).strip("_")


def areas(corners: np.ndarray) -> np.ndarray:
    """(F,) of quadrilaterals (F, 4, 3), half the cross product of the diagonals."""
    return np.linalg.norm(np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]), axis=1) / 2


def volumes(corners: np.ndarray) -> np.ndarray:
    """(S,) of solids with eight corners (S, 8, 3), six tetrahedra around one diagonal each. Repeated corners do no harm."""
    around = [(1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)]
    end = corners[:, 6] - corners[:, 0]
    return (
        sum(
            np.linalg.det(np.stack([corners[:, a] - corners[:, 0], corners[:, b] - corners[:, 0], end], 1))
            for a, b in around
        )
        / 6
    )
