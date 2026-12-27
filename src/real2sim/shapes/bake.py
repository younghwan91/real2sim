"""The colours of a surface from the frames that see each part of it best."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import cv2
import numpy as np

from .film import Film, sample
from .patch import Patch, Surface
from .turn import LUMA, Bare, Turn

NEAR = 1.5e-3  # m by which a point may lie behind what is drawn there and still count as seen, more on a coarse grid
GLOSS = 13  # px of the camera's grid: width of the brush that widens a mirror image, which a matt gloss smears
FAR = 1e3  # m, the depth of a pixel in which nothing is drawn
EDGE = 1.0e-3  # m next to the outline of a sheet where the frames show a mixture with what lies below, at least 2 px
GRAZING = 0.3  # cosine between view and surface below which a pixel also holds what lies beside the surface
SPREAD = {
    "tape": 6.0,
    "wood": 14.0,
}  # levels by which a frame may differ from the others before it counts as an outlier


def cloud(patches: Sequence[Patch], per_metre: float = 5e3, least: float = -1.0) -> np.ndarray:
    """(N, 3) points all over the patches, closer to each other than a pixel; only those higher than `least` above the disc."""
    out = []
    for patch in patches:
        width, height = (max(2, round(x * per_metre)) for x in patch.size)
        points, _, inside = replace(patch, chart=(0, 0, width, height)).texels()
        out.append(points[(inside > 0) & (points[..., 2] > least)])
    return np.concatenate(out)


def front(film: Film, turn: Turn, points: np.ndarray, i: int, wide: int) -> np.ndarray:
    """(h, w) on the camera's grid: depth of the nearest of these points in frame `i` within `wide` px; far where none is."""
    pixel, depth = film.pixels(turn.world(points, film.t[i]))
    height, width = film.others.shape[1:]
    column, row = np.floor(np.nan_to_num(pixel, nan=-1e6) / film.scale).astype(int).T
    on = (column >= 0) & (row >= 0) & (column < width) & (row < height)
    near = np.full(height * width, FAR, np.float32)
    np.minimum.at(near, row[on] * width + column[on], depth[on].astype(np.float32))
    return cv2.erode(near.reshape(height, width), np.ones((wide, wide)))


def hider(film: Film, points: np.ndarray, glossy: int = GLOSS) -> Callable[[Turn, np.ndarray], np.ndarray]:
    """hidden(turn, places) -> (F, N) bool: which places on the disc lie behind the cloud `points`, or within 2 px of that. On a
    `glossy` disc also those that show the mirror image of the cloud: it turns with the thing, but it seems to lie as deep below the
    disc as the thing stands above it, and would pull the axis away from the camera."""
    mirrored = points * [1, 1, -1]

    def hidden(turn: Turn, places: np.ndarray) -> np.ndarray:
        out = []
        for i, t in enumerate(film.t):
            pixel, depth = film.pixels(turn.world(places, t))
            near = np.nan_to_num(sample(front(film, turn, points, i, 5), pixel / film.scale), nan=0.0)
            covered = near < depth - 1e-3
            if glossy:
                covered |= (
                    np.nan_to_num(sample(front(film, turn, mirrored, i, glossy), pixel / film.scale), nan=0.0) < FAR / 2
                )
            out.append(covered)
        return np.stack(out)

    return hidden


def bake(film: Film, turn: Turn, surface: Surface, clean: Bare | None, shift: dict[str, np.ndarray]) -> np.ndarray:
    """The texture (H, W, 3) in display levels, float32, with the light of the clip in it. `clean`: brightness of the bare disc; tape
    is brought to the disc's mean brightness, so that the sheen, which moves over the disc, does not stay in it.
    `shift[group]` (F, 2): px of the film by which the group lies beside its place in each frame."""
    points = cloud(surface.patches)
    near = [front(film, turn, points, i, 3) for i in range(len(film.t))]
    texture = np.zeros((*surface.texture[::-1], 3), np.float32)
    for patch in surface.patches:
        picture = _patch(film, turn, patch, near, clean, shift.get(patch.group))
        x, y, width, height = patch.chart
        texture[y - 3 : y + height + 3, x - 3 : x + width + 3] = cv2.copyMakeBorder(
            picture, 3, 3, 3, 3, cv2.BORDER_REPLICATE
        )
    return texture


def _patch(
    film: Film, turn: Turn, patch: Patch, near: Sequence[np.ndarray], clean: Bare | None, shift: np.ndarray | None
) -> np.ndarray:
    points, normals, inside = patch.texels()
    eye = film.camera.T()[:3, 3]
    colours, weights = [], []
    for i, t in enumerate(film.t):
        world = turn.world(points, t)
        pixel, depth = film.pixels(world)
        view = eye - world
        facing = (view * turn.directions(normals, t)).sum(-1) / np.linalg.norm(view, axis=-1)
        facing = np.abs(facing) if patch.inside is not None else facing  # a sheet has two sides
        steep = np.clip(facing, GRAZING, 1)
        within = (
            2 * depth / film.camera.K[0, 0] * np.sqrt(1 - steep**2) / steep
        )  # m that a slant changes in depth over 2 px
        free = np.nan_to_num(sample(near[i], pixel / film.scale), nan=0.0) > depth - np.maximum(NEAR, within)
        free &= np.nan_to_num(sample(film.others[i].astype(np.float32), pixel / film.scale), nan=1.0) < 0.01
        colour = sample(film.images[i], pixel if shift is None else pixel + shift[i])
        if patch.group == "tape" and clean is not None:
            colour *= (clean.level / np.maximum(clean(world) @ LUMA, 0.3 * clean.level))[..., None]
        good = free & (facing > 0.08) & np.isfinite(colour).all(-1)
        colours.append(np.nan_to_num(colour))
        weights.append(np.where(good, facing**2, 0).astype(np.float32))
    colours, weights = np.stack(colours), np.stack(weights)
    spread = SPREAD.get(patch.group, 14.0)
    weight = weights
    for _ in range(5):
        mean = (colours * weight[..., None]).sum(0) / np.maximum(weight.sum(0), 1e-6)[..., None]
        weight = weights / (1 + (np.abs(colours - mean).max(-1) / spread) ** 2) ** 2
    known = weights.max(0) > GRAZING**2
    if patch.inside is not None:
        # The cosine between the view and the normal of a sheet that lies flat tells how much of it a pixel covers.
        flat = max(abs(film.camera.T()[2, 2]), GRAZING)
        known &= inside > max(EDGE, 2 * float(np.median(depth)) / film.camera.K[0, 0] / flat)
    return _filled(mean.astype(np.float32), known)


def _filled(picture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Texels that no frame shows take the colour of the nearest one that some frame shows."""
    if known.all() or not known.any():
        return picture
    _, label = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    table = np.zeros((label.max() + 1, 3), np.float32)
    table[label[known]] = picture[known]
    return np.where(known[..., None], picture, table[label])
