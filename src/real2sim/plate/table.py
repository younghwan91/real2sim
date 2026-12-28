"""The table without the light that the things throw on it, guessed without knowing the lamps.

The picture is taken apart into scales: log light minus the same, blurred. What the table is painted with is the same in
every picture of it, and a shadow is not: it moves with the thing that throws it, and it is the softer the further that
thing is away. So every scale takes the median over the pictures in which the next thing is far enough away for it
(Weiss, "Deriving intrinsic images from image sequences", ICCV 2001). The even part that is left continues smoothly from
the table around. The `light` area, which knows the lamps, can do better.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

import cv2
import numpy as np

from ..contract import Assets, Camera, Poses
from ..contract.mesh import read_obj
from .fill import away_from, carry_over, continued, smooth

# Lengths as shares of the picture's width.
FAR = 0.055  # so far from a thing its shadow, its glow and the wall it hides no longer count
COARSEST = 0.02  # larger patterns belong to the even part
FINEST = 1.5  # px
ASIDE = 3.0  # a scale needs its thing this many times its own size away
CONTRAST = 1.5  # times what 99 % of the free table shows at a scale: more than that is the edge of a shadow
SPOT = 0.025  # a strong spot no larger than this, or than 16 px, is a mark on the table, not a shadow
CLOSE = 0.02  # nearer to a thing it may lie in its shadow in every state
EQUAL = 0.015  # a share: two states that differ by less show the same light
FITS = 0.1  # a share: light that differs by more from its surroundings may lie in a shadow
STEADY = 3.0  # px, at least: the light of two states is compared after so much blur, or their noise decides
RIM = 6  # px of the known table on which the evened light is matched to it
BLACK = 1e-3  # added to light before its logarithm


@dataclass
class View:
    """One picture of the scene."""

    light: np.ndarray  # (H, W, 3) linear
    valid: np.ndarray  # (H, W) bool: nothing covers the background
    away: np.ndarray  # (H, W) px to the next thing


def _right_light(a: View, b: View, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) light that no thing changes, and (H, W) where on the table it is known, from the last and the first state
    at rest. A shadow makes a place darker in one of the two, all colours alike: the brighter one is right. Where the
    colours differ a thing glows on it, and neither is. What only one state shows is right when both agree on the places
    around it and its light goes on from theirs."""
    width = table.shape[1]
    both = a.valid & b.valid
    sigma = max(0.003 * width, STEADY)
    levels = [smooth(v.light, both, sigma) + BLACK for v in (a, b)]
    ratio = np.log(levels[0] / levels[1])
    plain, brighter = both & (np.ptp(ratio, -1) < 2 * EQUAL), ratio.mean(-1)
    holds = [plain & (brighter > -EQUAL), plain & (brighter < EQUAL)]
    right = [good & (view.away > CLOSE * width) for good, view in zip(holds, (a, b))]
    right[0] |= a.valid & (a.away > FAR * width)
    light, known = np.where(right[0][..., None], a.light, b.light), (right[0] | right[1]) & table
    if not known.any():
        return light, known

    even = np.log(smooth(light, known, 3 * sigma) + BLACK)
    even = continued(even.astype(np.float64), table & ~known, known)
    for view, good, least in ((a, holds[0], CLOSE), (b, holds[1], FAR)):
        agreed = smooth(good[..., None], both, CLOSE * width)[..., 0] > 0.8
        alone = view.valid & ~both & table & agreed & (view.away > least * width)
        apart = np.log(smooth(view.light, view.valid & table, 3 * sigma) + BLACK) - even
        alone &= ~known & (apart.min(-1) > -FITS)
        light, known = np.where(alone[..., None], view.light, light), known | alone
    return light, _opened(known | ~table, 0.01 * width) & table


def _opened(mask: np.ndarray, reach: float) -> np.ndarray:
    """Without the parts of a mask that are narrower than twice `reach` px."""
    return away_from(away_from(~mask) > reach) <= reach


def top_of(camera: Camera, assets: Assets) -> np.ndarray:
    """(H, W) bool: pixels that look at the table top, or at the plane z = 0 when nobody has said where that ends."""
    width, height = camera.size
    y, x = np.mgrid[:height, :width] + 0.5
    rays = np.stack([x, y, np.ones_like(x)], -1) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    seen = rays[..., 2] < 0
    if assets.support:
        eye, corners = camera.T()[:3, 3], np.array(assets.support)
        places = eye[:2] - rays[..., :2] * (eye[2] / np.where(seen, rays[..., 2], -1))[..., None]
        for corner, along in zip(
            corners, np.roll(corners, -1, 0) - corners
        ):  # counter-clockwise: the table lies to the left
            seen &= along[0] * (places[..., 1] - corner[1]) > along[1] * (places[..., 0] - corner[0])
    return seen


def table_of(camera: Camera, assets: Assets, poses: Poses | None) -> np.ndarray:
    """(H, W) bool: pixels that show the table and not, or nearly, one of the fixed things that stand on it."""
    width, height = camera.size
    hidden = np.zeros((height, width), np.uint8)
    for asset in assets.items:
        if asset.role not in ("background", "static"):
            continue
        solid = read_obj(assets.visual_path(asset.id))
        if poses is not None and asset.id in poses.pos:
            solid = solid.moved(poses.pos[asset.id][0], poses.quat[asset.id][0])
        for face in solid.vertices[solid.faces]:
            pixel, _ = camera.project(_above(face))
            if len(pixel) and np.isfinite(pixel).all():
                cv2.fillConvexPoly(hidden, np.round(np.clip(pixel, -1e4, 1e4) - 0.5).astype(np.int32), 1)
    return top_of(camera, assets) & (away_from(hidden > 0) > max(0.005 * width, 2))


def wall_of(camera: Camera, assets: Assets, table: np.ndarray) -> np.ndarray:
    """(H, W) bool: pixels whose background is a flat `background` object and not the table."""
    width, height = camera.size
    shown = np.zeros((height, width), np.uint8)
    for asset in assets.items:
        if asset.role == "background":
            solid = read_obj(assets.visual_path(asset.id))
            for face in solid.vertices[solid.faces]:
                pixel, depth = camera.project(_above(face))
                if len(pixel) and depth.min() > 0:
                    cv2.fillConvexPoly(shown, np.round(np.clip(pixel, -1e4, 1e4) - 0.5).astype(np.int32), 1)
    return (shown > 0) & ~(top_of(camera, assets) if assets.support else table)


def _above(face: np.ndarray) -> np.ndarray:
    """The part of a flat face with z >= 0."""
    kept = []
    for a, b in zip(face, np.roll(face, -1, 0)):
        kept += [a] if a[2] >= 0 else []
        if (a[2] >= 0) != (b[2] >= 0):
            kept.append(a + (b - a) * a[2] / (a[2] - b[2]))
    return np.array(kept).reshape(-1, 3)


def evened(views: Iterable[View], table: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The light of the table, and where some view shows its grain; both mean nothing off the table. None when there is no
    table to go by. The first two views are the rest states, the last one first."""
    views = iter(views)
    first, second = next(views), next(views)
    width = table.shape[1]
    right, known = _right_light(first, second, table)
    known &= table
    band = table & ~known
    if not band.any() or known.sum() < 0.2 * band.sum():
        return None
    scales = [FINEST * 2**k for k in range(int(np.log2(max(COARSEST * width / FINEST, 1))) + 1)]
    margin, (y, x) = int(3 * scales[-1]), np.nonzero(band)
    rows, columns = (slice(max(int(i.min()) - margin, 0), int(i.max()) + margin + 1) for i in (y, x))
    here, shown = (rows, columns), np.ones(table.shape, bool)
    table, known, band = table[here], known[here], band[here]
    around, made = known & (away_from(band) < margin), band | (known & (away_from(band) < RIM))

    if not around.any():
        return None
    details, even = _apart(np.log(np.maximum(right[here], 0) + BLACK), known, scales)
    limits = [CONTRAST * np.quantile(np.abs(d[around]).max(-1), 0.99) for d in details]
    votes: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in scales]
    for view in chain([first, second], views):
        valid, away = view.valid[here] & table, view.away[here][made]
        details, _ = _apart(np.log(np.maximum(view.light[here], 0) + BLACK), valid, scales)
        shaded = np.zeros(valid.shape, bool)
        for scale, detail, limit in zip(scales[1:], details[1:], limits[1:]):
            strong = np.abs(detail).max(-1) > limit
            shaded |= away_from(strong & ~_marks(strong, valid, max(SPOT * width, 16))) <= scale
        free = (valid & ~shaded)[made]
        for scale, detail, given in zip(scales, details, votes):
            given.append((detail[made].astype(np.float16), np.clip(away / (ASIDE * scale) - 0.5, 0, 1) * free))

    total, seen = continued(even.astype(np.float64), band, known)[made], np.ones(int(made.sum()), bool)
    for scale, given in zip(scales, votes):
        weights = np.stack([w for _, w in given]).astype(np.float32)
        total += _median(np.stack([d for d, _ in given]), weights) * np.minimum(weights.sum(0), 1)[:, None]
        seen &= (weights.sum(0) >= 0.5) | (scale > 2 * FINEST)
    light = np.zeros((*band.shape, 3), np.float32)
    light[made], shown[here][made] = np.maximum(np.exp(total) - BLACK, 0), seen
    # Next to its edge a mean over known pixels lies to one side: the rim, where both are there, says by how much.
    right[here], _ = carry_over(right[here], known, light, made, fade=np.inf)
    shown[here][known] = True
    return right, shown


def _marks(strong: np.ndarray, valid: np.ndarray, most: float) -> np.ndarray:
    """Spots of a mask of at most so many px that touch nothing covered. A shadow is as large as its thing or lies at its
    foot, so these belong to the table: a scratch, a knot, a crumb. On a table without a pattern a dark one spreads over
    more than that in the coarser scales and is lost."""
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8))
    spot = boxes[:, 2:4].max(1) <= most
    spot[np.unique(labels[away_from(~valid) < 3])] = False
    return spot[labels] & strong


def _apart(tone: np.ndarray, valid: np.ndarray, scales: list[float]) -> tuple[list[np.ndarray], np.ndarray]:
    """What each scale adds to the next coarser one, and what is left after all; blurred over valid pixels only."""
    details, fine = [], np.where(valid[..., None], tone, 0).astype(np.float32)
    for scale in scales:
        coarse = np.where(valid[..., None], smooth(fine, valid, scale), 0)
        details.append(fine - coarse)
        fine = coarse
    return details, fine


def _median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Over the first axis of (N, P, 3), with weights (N, P)."""
    order = np.argsort(values, 0)
    reached = np.cumsum(np.take_along_axis(np.broadcast_to(weights[..., None], values.shape), order, 0), 0)
    middle = (reached >= 0.5 * reached[-1:]).argmax(0)[None]
    return np.take_along_axis(np.take_along_axis(values, order, 0), middle, 0)[0].astype(np.float32)
