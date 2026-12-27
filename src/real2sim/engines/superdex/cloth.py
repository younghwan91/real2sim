"""Finer meshes of a cloth."""

from __future__ import annotations

import numpy as np


def finer(places: list[np.ndarray], faces: np.ndarray, times: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Every triangle becomes four, `times` over; the same new points on each of the given shapes, after the old ones."""
    for _ in range(times):
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
        edges, which = np.unique(edges, axis=0, return_inverse=True)
        a, b, c = faces.T
        ab, bc, ca = (which.reshape(-1, 3) + len(places[0])).T
        places = [np.concatenate([x, x[edges].mean(1)]) for x in places]
        faces = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return places, faces
