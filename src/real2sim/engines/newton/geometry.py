"""The small geometry of this adapter: numpy and scipy only, so that it is tested without Newton."""

from __future__ import annotations

import numpy as np

from ...contract import Assets, mesh
from .cover import Cloth


def normals(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    turned, out = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]]), np.zeros_like(x)
    for k in range(3):
        np.add.at(out, faces[:, k], turned)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def panels(flat: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of every triangle where it was cut: two of its edges as columns, (F, 2, 2), and its area. The rows are the
    panel's x and y, along which its yarns run; y is turned round on the lower panel, or Newton would see areas below
    0."""
    p = flat[faces]
    edges = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], -1)
    size = np.linalg.det(edges)
    edges[size < 0, 1] *= -1
    return edges, np.abs(size) / 2


def sides(faces: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """(N,) 1 for the nodes of the upper panel, -1 for those of the lower one, 0 for the seam's."""
    upper = mesh.turned(flat, faces) > 0
    out = np.zeros(len(flat), int)
    out[np.unique(faces[upper])] += 1
    out[np.unique(faces[~upper])] -= 1
    return out


def tie(flat: np.ndarray, side: np.ndarray, cloth: Cloth) -> tuple[np.ndarray, np.ndarray]:
    """How places on the cut cloth hang on the nodes of ours, for `mesh.carry`, one panel at a time."""
    which, weights = np.zeros((len(flat), 12), int), np.zeros((len(flat), 12))
    for own, panel in ((side >= 0, cloth.side >= 0), (side < 0, cloth.side <= 0)):
        there = np.flatnonzero(panel)
        if own.any():
            near, weights[own] = mesh.hang(flat[own], cloth.flat[there], 12)
            which[own] = there[near]
    return which, weights


def draw(assets: Assets, i: str, first: np.ndarray, cloth: Cloth, shots: np.ndarray) -> np.ndarray:
    """(S, V, 3) the vertices of the visual mesh when they hang on our cloth, whose nodes are at `shots`, and not on the
    scene's, which is coarser. `first` (V, 3): where they are at the start."""
    on, weights = assets.follow_nodes[i], assets.follow_weights[i]
    flat = np.einsum("vk,vkj->vj", weights, assets.cover_flat[i][on])
    side = np.sign(sides(assets.cover_faces[i], assets.cover_flat[i])[on].sum(1))
    ties = tie(flat, side, cloth)
    return np.stack([first + mesh.carry(x - shots[0], *ties) for x in shots]).astype(np.float32)


def between(times: np.ndarray, x: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Straight lines between the samples; before the first and after the last one it stays."""
    x = np.asarray(x)
    k = np.clip(np.searchsorted(times, when + 1e-9, "right") - 1, 0, len(times) - 2)
    u = np.clip((when - times[k]) / (times[k + 1] - times[k]), 0, 1).reshape(-1, *[1] * (x.ndim - 1))
    return x[k] * (1 - u) + x[k + 1] * u


def one_side(quat: np.ndarray) -> np.ndarray:
    """q and -q are the same turn; here each is the one that lies nearer to the one before."""
    return quat * np.cumprod(np.append(1, np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1, 1)))[:, None]


def earliest(first: np.ndarray, things: list[str], shapes: list[str]) -> dict[tuple[str, str], int]:
    """The first step in which each pair touched: `first` has a row for every thing and a column for every shape, and
    2^30 where they never did. Several shapes may belong to one body."""
    out: dict[tuple[str, str], int] = {}
    for a, row in zip(things, first):
        for b, k in zip(shapes, row):
            if k < 2**30:
                out[a, b] = min(int(k), out.get((a, b), 2**30))
    return out
