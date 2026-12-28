"""What of a car the page draws, and in which order: its surfaces with one side out, and how deep each part lies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...contract import Structure

HIDDEN = {"Windshield_Adhesive", "ACCELEROMETER"}  # glue, a block of the makers
# Three sheets are one pane: the glass on both sides may break, the one between them holds
GLASS, BETWEEN = {"windshield", "windshield_Top"}, "windshield-midlayer"

# How deep a part lies. The page takes the car apart in this order; what carries and drives it stays to the end
OUTSIDE, CABIN, BODY, CORE = range(4)
GROUPS = {
    CORE: ("front rails", "bumper beam", "engine and gearbox", "engine mounts", "radiator", "subframe", "front suspension", "rear axle",
           "exhaust", "tank", "wheels"),
    CABIN: ("doors", "seats", "dashboard"),
    OUTSIDE: ("outer panels", "glass"),
}  # fmt: skip
LOOKS = {"trim": CABIN, "seat": CABIN, "engine": CORE, "plastic": CORE}  # of a part that is in none of these groups


@dataclass
class Drawn:
    node: np.ndarray  # (V,) int32, rows of `Structure.nodes`; a node that two parts share is there twice
    part: np.ndarray  # (V,) int32, rows of `Structure.parts`
    # (F, 4) int32, rows of the vertices, sorted by part, neighbours turned alike; a triangle repeats its last corner
    faces: np.ndarray
    face_part: np.ndarray  # (F,) int32
    shell: np.ndarray  # (F,) int32, rows of `Structure.shells`, -1 for the side of a solid


def drawn(car: Structure) -> Drawn:
    corners, part = car.faces()
    shell = np.where(np.arange(len(corners)) < len(car.shells), np.arange(len(corners)), -1)
    names = [its.name for its in car.parts]
    hidden = HIDDEN | (GLASS if BETWEEN in names else set())
    shown = np.array([name not in hidden for name in names])[part]
    corners, part, shell = _turned_alike(corners[shown], part[shown]), part[shown], shell[shown]
    order = np.argsort(part, kind="stable")
    corners, part, shell = corners[order], part[order], shell[order]
    key = np.repeat(part, 4).astype(np.int64) * len(car.nodes) + corners.ravel()
    pairs, faces = np.unique(key, return_inverse=True)
    its_part, node = np.divmod(pairs, len(car.nodes))
    return Drawn(
        node.astype(np.int32),
        its_part.astype(np.int32),
        faces.reshape(-1, 4).astype(np.int32),
        part.astype(np.int32),
        shell.astype(np.int32),
    )


def depths(car: Structure) -> np.ndarray:
    """(P,) how deep each part lies: OUTSIDE, CABIN, BODY or CORE."""
    found = np.array([LOOKS.get(its.look, BODY) for its in car.parts])
    for depth, names in GROUPS.items():
        for name in names:
            found[car.groups.get(name, [])] = depth
    return found


def _turned_alike(corners: np.ndarray, part: np.ndarray) -> np.ndarray:
    """The same faces, with the corners of neighbours in one part in the same sense: then their shared edge is run through once each way."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order

    count = len(corners)
    begin, end = corners.ravel(), np.roll(corners, -1, 1).ravel()
    owner = np.repeat(np.arange(count), 4)
    real = begin != end
    begin, end, owner = begin[real].astype(np.int64), end[real].astype(np.int64), owner[real]
    low, high = np.minimum(begin, end), np.maximum(begin, end)
    order = np.lexsort((high, low, part[owner]))
    begin, low, high, owner = begin[order], low[order], high[order], owner[order]
    same = (low[1:] == low[:-1]) & (high[1:] == high[:-1]) & (part[owner[1:]] == part[owner[:-1]])
    pair = np.flatnonzero(same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False])  # edges with exactly two faces
    a, b, against = owner[pair], owner[pair + 1], begin[pair] == begin[pair + 1]
    # Every connected piece is reached from one more node, `count`
    graph = coo_matrix((np.where(against, 2, 1), (a, b)), (count + 1, count + 1)).tocsr()
    graph = graph.maximum(graph.T)
    from scipy.sparse.csgraph import connected_components

    pieces, label = connected_components(graph[:count, :count], directed=False)
    first = np.unique(label, return_index=True)[1]
    start = coo_matrix((np.ones(pieces, int), (np.full(pieces, count), first)), graph.shape)
    graph = (graph + start + start.T).tocsr()
    order, before = breadth_first_order(graph, count, directed=False)
    turn = np.zeros(count + 1, bool)
    flips = np.asarray(graph[order[1:], before[order[1:]]]).ravel() == 2
    for face, its, flip in zip(order[1:].tolist(), before[order[1:]].tolist(), flips.tolist()):
        turn[face] = turn[its] != flip
    made = corners.copy()
    turned = turn[:count]
    made[turned] = corners[turned][:, ::-1]
    # a triangle repeats its last corner; turned round, it repeats its first one
    first_twice = made[:, 0] == made[:, 1]
    made[first_twice] = made[first_twice][:, [1, 2, 3, 3]]
    return made
