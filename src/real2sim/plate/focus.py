"""Where the lens is focused and how wide it is open, from edges at known depths: the further from the focus, the softer."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..contract import Assets, Camera, Poses
from ..contract.mesh import read_obj
from .edges import CLEAN, PIXEL, Edge, measure

NEAR = 3.0  # px between an outline found in the picture and the drawn one it belongs to
OFF = 1.0  # px that a drawn crease may be off: what is further away is another edge
PIECE = 20.0  # px: the length over which an edge is measured
CREASE = 0.7  # rad between two faces: where a surface bends less, its shine changes gradually and looks like blur
SPREAD = (
    0.08  # by which share the widths of edges at one depth differ, pixel included; those further off lose their say
)
DISC = 0.265  # sigma that `edges` reads off an edge blurred by a disc, as a share of its diameter; 1 to 5 px, tried out
FLOOR = 0.002  # m over the table: an edge lower than this lies in its own contact shadow


@dataclass(frozen=True)
class Focus:
    focus_m: float
    aperture_m: float  # diameter
    psf_px: float  # what blurs in the focus too
    scatter: float  # of measured / fitted width, from the median: a few edges are not what they seem


def focus(
    plate: np.ndarray, resting: list[tuple[str, float, Edge]], camera: Camera, assets: Assets, poses: Poses | None
) -> tuple[Focus | None, list[list[float]]]:
    """The lens, and (depth, width) of the edges that show it: `resting` are outlines of dynamic things (their
    name, the time, the edge); the creases of fixed things are looked for in `plate`, a picture of display levels."""
    found = []
    for name, t, edge in resting:
        ring = outline(name, assets, camera, poses, t) if poses is not None and name in poses.pos else None
        depth = None if ring is None else depth_of(edge, ring)
        found += [(depth, edge)] if depth else []
    for asset in assets.items:
        if asset.role in ("background", "static"):
            found += [one for ends in creases(asset.id, assets, camera, poses) for one in along(plate, ends)]
    rows = np.array([(z, e.sigma) for z, e in found if e.error < CLEAN]).reshape(-1, 2)
    return fit(*rows.T, float(camera.K[0, 0])), rows.round(3).tolist()


def fit(depth: np.ndarray, sigma: np.ndarray, focal_px: float) -> Focus | None:
    """The lens that draws edges at these depths (m) this wide (px, gaussian). None when one width fits nearly as well.

    A point at depth z becomes a disc `aperture * focal * |1 / focus - 1 / z|` wide."""
    if len(depth) < 8:
        return None
    near = 1 / depth

    def width(p: np.ndarray) -> np.ndarray:
        return np.hypot(p[2], p[1] * (near - p[0]))

    def off(p: np.ndarray) -> np.ndarray:
        return (np.log(np.square(width(p)) + PIXEL) - np.log(np.square(sigma) + PIXEL)) / 2 / SPREAD

    def cost(p: np.ndarray) -> float:
        return float(np.log1p(off(p) ** 2).sum())

    low, high = near.min(), near.max()
    reach = max(high - low, 1e-6)
    bounds = ([low - 0.2 * reach, 0, 0], [high + 0.2 * reach, 50 / reach, 5])
    starts = [(low + share * reach, 1.0, 0.4) for share in (0.1, 0.5, 0.9)]
    found = min((least_squares(off, s, bounds=bounds, loss="cauchy").x for s in starts), key=cost)
    flat = least_squares(lambda p: off(np.array([low, 0, p[0]])), [0.5], bounds=(0, 5), loss="cauchy").x[0]
    if cost(found) > 0.6 * cost(np.array([low, 0, flat])):
        return None
    scatter = 1.48 * np.median(np.abs(sigma / width(found) - 1))
    return Focus(1 / float(found[0]), float(found[1]) / (DISC * focal_px), float(found[2]), float(scatter))


def outline(asset: str, assets: Assets, camera: Camera, poses: Poses, t: float) -> np.ndarray | None:
    """(N, 3) the outline of a convex thing in the picture, closed: x and y in px, and the depth in m."""
    pixel, depth = camera.project(read_obj(assets.visual_path(asset)).moved(*poses.at(asset, t)).vertices)
    if not np.isfinite(pixel).all():
        return None
    ring = cv2.convexHull(pixel.astype(np.float32), returnPoints=False)[:, 0]
    return np.column_stack([pixel, depth])[np.r_[ring, ring[0]]]


def depth_of(edge: Edge, ring: np.ndarray) -> float | None:
    """The depth of an outline where an edge runs along it, None when it does not."""
    middle = (np.array(edge.a) + edge.b) / 2
    a, b = ring[:-1], ring[1:]
    along = b[:, :2] - a[:, :2]
    share = np.clip(((middle - a[:, :2]) * along).sum(1) / np.maximum((along**2).sum(1), 1e-9), 0, 1)
    gap = np.linalg.norm(a[:, :2] + share[:, None] * along - middle, axis=1)
    i = int(np.argmin(gap))
    return float(1 / ((1 - share[i]) / a[i, 2] + share[i] / b[i, 2])) if gap[i] < NEAR else None


def creases(asset: str, assets: Assets, camera: Camera, poses: Poses | None) -> np.ndarray:
    """(E, 2, 3) the sharp edges of a fixed thing that the camera can see: both ends as x and y in px and depth in m."""
    solid = read_obj(assets.visual_path(asset))
    if poses is not None and asset in poses.pos:
        solid = solid.moved(poses.pos[asset][0], poses.quat[asset][0])
    corners, same = np.unique(np.round(solid.vertices, 7), axis=0, return_inverse=True)
    faces = same.reshape(-1)[solid.faces]
    a, b, c = np.moveaxis(corners[faces], 1, 0)
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    shown = ((camera.T()[:3, 3] - a) * normal).sum(1) > 0
    beside: dict[tuple[int, int], list[int]] = {}
    for i, face in enumerate(faces.tolist()):
        for pair in zip(face, face[1:] + face[:1]):
            beside.setdefault((min(pair), max(pair)), []).append(i)
    sharp = [
        pair
        for pair, at in beside.items()
        if len(at) == 2 and shown[at].any() and normal[at[0]] @ normal[at[1]] < np.cos(CREASE)
    ]
    ends = corners[np.array(sharp, int).reshape(-1, 2)]
    pixel, depth = camera.project(ends)
    good = np.isfinite(pixel).all((1, 2)) & (ends[..., 2].max(1) > FLOOR)
    return np.concatenate([pixel, depth[..., None]], -1)[good]


def along(picture: np.ndarray, ends: np.ndarray) -> list[tuple[float, Edge]]:
    """(depth, edge) of a crease, in pieces."""
    a, b = ends
    length = float(np.linalg.norm(b[:2] - a[:2]))
    if length < 0.4 * PIECE:
        return []
    count, found = max(int(length / PIECE), 1), []
    half = max(length / count, PIECE) / 2 * (b[:2] - a[:2]) / length
    for share in (np.arange(count) + 0.5) / count:
        middle = a[:2] + share * (b[:2] - a[:2])
        edge = measure(picture, middle - half, middle + half)
        if edge and np.linalg.norm((np.array(edge.a) + edge.b) / 2 - middle) < OFF:
            found.append((float(1 / ((1 - share) / a[2] + share / b[2])), edge))
    return found
