"""Where the panels of a car end, and the openings in them through which one looks at glass."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ...contract import Structure

ROUND = 0.12  # m by which a pane and its opening may differ on each side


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


def _panes(car: Structure, low: np.ndarray, high: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The boxes of the panes, and of all together that lie in this one: a rear door has a small one beside the large one."""
    boxes = []
    for k, part in enumerate(car.parts):
        if part.look == "glass":
            x = car.nodes[car.shells[car.shell_part == k]].reshape(-1, 3)
            boxes.append((x.min(0), x.max(0)))
    here = [(a, b) for a, b in boxes if (a > low - ROUND).all() and (b < high + ROUND).all()]
    return boxes + ([(np.min([a for a, _ in here], 0), np.max([b for _, b in here], 0))] if here else [])
