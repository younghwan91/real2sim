"""Metres, from one known length. Nothing else in a picture tells them.

It is `size_m` of a named thing in the recipe: the three edges of a box (`kind = "box"`) that stands on the support, the
diameter of a ball (`"sphere"`), or the largest one of a thing that is round about the vertical, such as a cup
(`"round"`). Or it is the distance between two points of the picture, which lie on the support or are the two sides of
something round.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np

from ..contract import Camera, Refused, geom
from ..register.start import outline, standing

SIGMA = 0.04  # of a size, when the recipe does not say
FACTORS = np.geomspace(0.02, 5, 60)  # a point map that knows no lengths is off by this much at most
NOWHERE = 100.0  # px^2 on 1280 px width: boxes of the right size stay below 7, even seen through a poor first camera
MAPPED = 0.15  # by how much, relatively, a height in the point map is wrong against the distance


def in_metres(
    camera: Camera, xyz: np.ndarray, seen: dict[str, np.ndarray], on: Sequence[str], objects: Sequence[dict],
    known: Sequence[dict],
) -> tuple[Camera, np.ndarray, list[float]]:  # fmt: skip
    """The camera and its point map, both with the lengths that the recipe knows, and the factor that each of these
    asked for; unchanged when it knows none. `xyz` (h, w, 3) is in the camera's axes, `seen` maps the named things to
    (H, W) bool, and those in `on` stand on the support. `objects` and `known` are the params of `geometry.start`."""
    T = camera.T().copy()
    world = (xyz @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
    fine = cv2.resize(world, camera.size, interpolation=cv2.INTER_LINEAR)
    sized = {o["id"]: o for o in objects if "size_m" in o and o["id"] in seen}
    cut = [i for i in sized if _cut_off(seen[i])]
    whole = {i: o for i, o in sized.items() if i not in cut}
    ways = {"sphere": ball, "round": round_thing}
    found = [
        (ways[o["kind"]](camera, seen[i], fine, o["size_m"][0]), o.get("size_sigma", SIGMA))
        for i, o in whole.items()
        if o.get("kind") in ways
    ]
    if standing_boxes := [i for i in on if whole.get(i, {}).get("kind") == "box"]:
        sizes = np.array([whole[i]["size_m"] for i in standing_boxes], float)
        sigma = max(whole[i].get("size_sigma", SIGMA) for i in standing_boxes)
        found.append((boxes(camera, [seen[i] for i in standing_boxes], sizes, fine), sigma))
    for k in known:
        ends = np.array(k["px"], float)
        factor = across(camera, ends, fine, k["m"]) if k.get("round") else on_support(camera, ends, k["m"])
        found.append((factor, k.get("sigma", SIGMA)))
    if not found and cut:
        raise Refused(
            "cut_off",
            f"{', '.join(cut)}: the picture's border cuts it off, so its size tells nothing here; choose a `frame` that shows it whole, "
            "or say a length in `known`",
        )
    if not found:
        return camera, xyz, []
    factors, sigmas = (np.array(x) for x in zip(*found))
    factor = float(np.median(factors))
    if np.ptp(np.log(factors)) > 3 * MAPPED:
        raise Refused(
            "sizes_disagree",
            f"the known lengths ask for {np.round(factors, 3).tolist()} times the model's: one is wrong",
        )
    T[2, 3] *= factor
    unsure = float(np.hypot(sigmas.min(), np.std(np.log(factors))))
    camera = replace(camera, T_world_cam=T, metric=True, scale_anchor="known_size", scale_sigma=unsure)
    return camera, xyz * factor, np.round(factors, 4).tolist()


def _cut_off(mask: np.ndarray) -> bool:
    return bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())


def _rays(camera: Camera, pixels: np.ndarray) -> np.ndarray:
    """(N, 3) where pixels (N, 2) look in the world, of length 1 along the camera's axis."""
    xy = (pixels - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]]
    return np.concatenate([xy, np.ones((len(xy), 1))], 1) @ camera.T()[:3, :3].T


def _pixels(mask: np.ndarray) -> np.ndarray:
    return np.argwhere(mask)[:, ::-1] + 0.5


def ball(camera: Camera, mask: np.ndarray, xyz: np.ndarray, diameter: float) -> float:
    """The factor by which the lengths of `camera` and of `xyz` (H, W, 3), places in the world, grow to be metres.

    The part of the view that a ball fills says how far its middle is, the point map how far its nearest side is."""
    way = _rays(camera, _pixels(mask))
    long = np.linalg.norm(way, axis=1, keepdims=True)
    share = long**-3 / (camera.K[0, 0] * camera.K[1, 1])  # solid angle of a pixel
    axis = (way / long * share).sum(0)
    half = np.arccos(1 - share.sum() / (2 * np.pi))
    middle = (way / long) @ (axis / np.linalg.norm(axis)) > np.cos(0.2 * half)
    near = np.median(np.linalg.norm(xyz[mask][middle] - camera.T()[:3, 3], axis=1))
    return diameter / 2 * (1 / np.sin(half) - 1) / near


def round_thing(camera: Camera, mask: np.ndarray, xyz: np.ndarray, diameter: float) -> float:
    pixels = _pixels(mask)
    side = np.arctan2(*_rays(camera, pixels)[:, :2].T)
    ends = pixels[[np.argmin(side), np.argmax(side)]] + [[-0.5, 0], [0.5, 0]]
    return across(camera, ends, xyz, diameter)


def across(camera: Camera, ends: np.ndarray, xyz: np.ndarray, diameter: float) -> float:
    """`ends` (2, 2) px: its left and right side where it is widest. Seen from above, the two lines of sight that touch
    the largest circle leave an angle between them; the point map says how far its nearest side is."""
    left, right = np.arctan2(*_rays(camera, ends)[:, :2].T)
    half = abs(right - left) / 2
    (x, y), reach = ends.mean(0), max(1, int(0.05 * np.linalg.norm(ends[1] - ends[0])))
    front = xyz[int(y) - reach : int(y) + reach + 1, int(x) - reach : int(x) + reach + 1, :2]
    return diameter / 2 * (1 / np.sin(half) - 1) / float(np.median(np.linalg.norm(front, axis=-1)))


def on_support(camera: Camera, ends: np.ndarray, length: float) -> float:
    """`ends` (2, 2) px: two points of the support that are `length` apart."""
    way = _rays(camera, ends)
    a, b = way[:, :2] * (-camera.T()[2, 3] / way[:, 2:])
    return length / float(np.linalg.norm(a - b))


def boxes(camera: Camera, masks: list[np.ndarray], sizes: np.ndarray, xyz: np.ndarray) -> float:
    """The same from boxes on the support, whichever of their sides is down: of all heights of the camera the one from
    which they look as they do. Lying and closer, or standing and further away, a box can have nearly the same outline;
    then the point map decides, which knows how tall the boxes are against their distance."""
    seen = [outline(m, np.any([o for o in masks if o is not m], 0) if len(masks) > 1 else 0 * m > 0) for m in masks]
    tops = np.array([np.percentile(xyz[m][:, 2], 97) for m in masks])

    def look(factor: float) -> tuple[float, float]:
        T = camera.T().copy()
        T[2, 3] *= factor
        placed = standing(seen, sizes, camera.size, replace(camera, T_world_cam=T))[0]
        tall = (np.abs(geom.quat_to_mat(placed.turn)[:, 2]) * sizes).sum(-1)
        return placed.cost, float(np.median(np.log(np.maximum(tops * factor, 1e-6) / tall)))

    cost = np.array([look(f)[0] for f in FACTORS])
    found = []
    for k in range(1, len(FACTORS) - 1):
        if cost[k] <= min(cost[k - 1], cost[k + 1]):
            around = FACTORS[[k - 1, k + 1]]
            for _ in range(3):
                tried = np.geomspace(*around, 9)
                j = int(np.clip(np.argmin([look(f)[0] for f in tried]), 1, 7))
                around = tried[[j - 1, j + 1]]
            misfit, apart = look(tried[j])
            if misfit < NOWHERE * (camera.size[0] / 1280) ** 2:
                found.append((misfit + (apart / MAPPED) ** 2, tried[j]))
    if not found:
        raise Refused("no_scale", "from no height do the boxes look as they do; is `size_m` in metres?")
    return float(min(found)[1])
