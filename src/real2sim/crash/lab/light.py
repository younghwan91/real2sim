"""How much light reaches every place of the car, so that what lies deep looks deep without a lamp being followed in the browser."""

from __future__ import annotations

import numpy as np

DIRECTIONS = 40
PIXEL = 0.012  # m
SHEET = 0.02  # m: so much deeper than what lies before it a place still counts as seen


def openness(places: np.ndarray, faces: np.ndarray, deep: np.ndarray) -> np.ndarray:
    """(2, V) uint8, 255 is a place under the open sky: on the side to which its faces turn, and on the other. Only what lies as `deep` (V,) as a
    place or deeper takes light from it, because the page takes away what lies before."""
    across = _across(places, faces)
    lit, all_of_it = np.zeros((2, len(places))), np.full((2, len(places)), 1e-9)
    for depth in np.unique(deep):
        its = np.flatnonzero(deep == depth)
        shade = _points(places[faces[deep[faces[:, 0]] >= depth]])
        for right, up, toward in _views():
            corner = np.array([(shade @ axis).min() for axis in (right, up)]) - PIXEL
            wide = int((shade @ right).max() / PIXEL - corner[0] / PIXEL) + 2

            def pixel(points: np.ndarray, axes=(right, up), corner=corner, wide=wide) -> np.ndarray:
                u, v = (((points @ axis - low) / PIXEL).astype(np.int64) for axis, low in zip(axes, corner))
                return v * wide + u

            at = pixel(shade)
            nearest = np.full(at.max() + wide + 2, -np.inf, np.float32)
            np.maximum.at(nearest, at, shade @ toward)
            seen = places[its] @ toward > nearest[pixel(places[its])] - SHEET
            facing = across[its] @ toward
            for side, share in enumerate((facing, -facing)):
                share = np.maximum(share, 0)
                lit[side, its] += share * seen
                all_of_it[side, its] += share
    return np.rint(255 * lit / all_of_it).astype(np.uint8)


def _across(places: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V, 3) across the sheet at every place."""
    corners = places[faces]
    normal = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    total = np.stack([np.bincount(faces.ravel(), np.repeat(normal[:, k], 4), len(places)) for k in range(3)], 1)
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _points(corners: np.ndarray) -> np.ndarray:
    """Points all over faces (M, 4, 3), about a pixel apart."""
    longest = np.linalg.norm(np.roll(corners, -1, 1) - corners, axis=2).max(1)
    across = np.maximum(1, np.ceil(longest / PIXEL)).astype(int)
    points = []
    for n in np.unique(across):
        s = (np.arange(n) + 0.5) / n
        u, v = (x.ravel() for x in np.meshgrid(s, s))
        weight = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1).astype(np.float32)
        points.append(np.einsum("kc,fcd->fkd", weight, corners[across == n]).reshape(-1, 3))
    return np.concatenate(points)


def _views() -> np.ndarray:
    """(DIRECTIONS, 3, 3): right, up and towards the eye, spread evenly over all sides."""
    k = np.arange(DIRECTIONS) + 0.5
    z, turn = 1 - 2 * k / DIRECTIONS, k * np.pi * (1 + 5**0.5)
    toward = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], 1)
    right = np.cross([0.0, 0.0, 1.0], toward)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.stack([right, np.cross(toward, right), toward], 1).astype(np.float32)
