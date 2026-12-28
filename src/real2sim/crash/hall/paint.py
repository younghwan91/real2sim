"""What the car's paint and glass mirror before the first touch: for every pixel that shows them the place, and the way on which the light
that they throw into the camera came."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...contract import Camera, Impact, Structure
from .cover import Hull, view

SMOOTH = ("paint", "glass")  # looks that mirror sharply


@dataclass(frozen=True)
class Mirror:
    """One picture's worth of small mirrors; every array has a row for each pixel that shows one."""

    at: tuple[np.ndarray, np.ndarray]  # rows and columns of the picture
    place: np.ndarray  # (N, 3) m, world
    way: np.ndarray  # (N, 3) unit, from the place to what is mirrored there
    share: np.ndarray  # (N,) of the light that is thrown back
    part: np.ndarray  # (N,) rows of `Structure.parts`

    def picked(self, keep: np.ndarray) -> Mirror:
        return Mirror(
            tuple(a[keep] for a in self.at), self.place[keep], self.way[keep], self.share[keep], self.part[keep]
        )


def mirror(camera: Camera, structure: Structure, impact: Impact, hull: Hull, t: float) -> Mirror:
    """At a clip time up to the first touch."""
    nodes = impact.before(structure, float(impact.since(t)))[hull.nodes]
    shown = view(camera, nodes, hull.faces)
    looks = np.array([part.look for part in structure.parts])[hull.part]
    smooth = np.isin(looks, SMOOTH)
    face = shown.face
    at = np.nonzero((face >= 0) & smooth[face])
    corner, share = hull.faces[face[at]], shown.shares[at][..., None]
    place = (nodes[corner] * share).sum(1)
    row = np.cumsum(smooth) - 1
    normal = (_normals(nodes, hull.faces[smooth], hull.part[smooth])[row[face[at]]] * share).sum(1)
    look = place - camera.T()[:3, 3]
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    toward = -(look * normal).sum(1)
    normal *= np.sign(toward)[:, None]
    toward = np.abs(toward)
    way = look + 2 * toward[:, None] * normal
    once = fresnel(np.maximum(toward, 0.02))
    clear = looks[face[at]] == "glass"
    return Mirror(at, place, way, np.where(clear, 2 * once / (1 + once), once), hull.part[face[at]])


def fresnel(cosine: np.ndarray, ior: float = 1.5) -> np.ndarray:
    """Share of light that a clear surface throws back; a pane does it twice, at its front and at its back."""
    g = np.sqrt(ior**2 - 1 + cosine**2)
    return (
        0.5
        * ((g - cosine) / (g + cosine)) ** 2
        * (1 + ((cosine * (g + cosine) - 1) / (cosine * (g - cosine) + 1)) ** 2)
    )


def _normals(nodes: np.ndarray, faces: np.ndarray, part: np.ndarray) -> np.ndarray:
    """(F, 3, 3) one per corner: the mean over the faces of the same part around it, each by its area. The faces of a deck turn either way,
    so the mean is the direction on which most of the area agrees, whichever way it points."""
    corners = nodes[faces]
    big = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    _, spot = np.unique(part[:, None].astype(np.int64) * len(nodes) + faces, return_inverse=True)
    spot = spot.reshape(-1, 3)
    outer = big[:, :, None] * big[:, None, :] / np.maximum(np.linalg.norm(big, axis=1), 1e-12)[:, None, None]
    total = np.stack([np.bincount(spot.ravel(), np.repeat(outer[:, i, j], 3)) for i in range(3) for j in range(3)], -1)
    main = np.linalg.eigh(total.reshape(-1, 3, 3))[1][..., 2][spot]
    along = np.sign((main * big[:, None]).sum(-1, keepdims=True))
    return main * np.where(along == 0, 1, along)
