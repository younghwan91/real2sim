"""Grain for table that nobody saw, laid piece by piece on the table seen from above.

Seen from above the grain has one direction and one scale everywhere, so a piece of any place fits any other; in the picture neither
is so. Each piece is the one that continues best what lies there already (Efros and Freeman, "Image Quilting for Texture Synthesis
and Transfer", SIGGRAPH 2001). The grain itself is read from the picture once, so it stays as sharp as it is there.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..contract import Camera

STEP = 5e-4  # m of table per px of the view from above
PIECE, OVER = 34, 10  # px of a piece, and of its border that has to fit what lies there already
REACH = 160  # px around the nearest place with grain in which a piece is looked for
MARKED = 0.7  # share of all places that have no mark of their own


def laid(grain: np.ndarray, known: np.ndarray, wanted: np.ndarray, camera: Camera) -> np.ndarray:
    """`grain` (H, W, 3) in the picture of `camera`, given where `known` (H, W) shows the plane z = 0, also where it is
    `wanted` (H, W) on that plane."""
    to_pixel = camera.K @ np.linalg.inv(camera.T())[:3][:, [0, 1, 3]]
    rows, columns = np.nonzero(wanted & ~known)
    if not len(rows):
        return grain
    place = _through(np.linalg.inv(to_pixel), columns + 0.5, rows + 0.5)
    low = place.min(0) - REACH * STEP
    width, height = np.ceil((place.max(0) - low) / STEP + REACH).astype(int)
    x, y = np.meshgrid(low[0] + (np.arange(width) + 0.5) * STEP, low[1] + (np.arange(height) + 0.5) * STEP)
    at = (_through(to_pixel, x, y) - 0.5).astype(np.float32)
    above, done, hole = (
        cv2.remap(v.astype(np.float32), at, None, cv2.INTER_LINEAR) for v in (grain.mean(-1), known, wanted & ~known)
    )
    moved = _pieces(above, done > 0.999, hole > 0, at[..., 1])
    index = np.clip(((place - low) / STEP).astype(int), 0, [width - 1, height - 1])
    donor = place + moved[index[:, 1], index[:, 0]] * STEP
    pixel = (_through(to_pixel, donor[:, 0], donor[:, 1]) - 0.5).astype(np.float32)
    out = grain.copy()
    for part in np.array_split(np.arange(len(rows)), len(rows) // 30000 + 1):  # OpenCV takes at most 32767 at a time
        out[rows[part], columns[part]] = cv2.remap(grain, pixel[part][None], None, cv2.INTER_LINEAR)[0]
    return out


def _pieces(above: np.ndarray, done: np.ndarray, hole: np.ndarray, line: np.ndarray) -> np.ndarray:
    """(V, U, 2) px from each place of the view from above to the one its grain comes from. `line`: the row of the picture that
    shows a place."""
    height, width = done.shape
    corner = {"anchor": (0, 0), "borderType": cv2.BORDER_CONSTANT}
    donors = cv2.erode(done.astype(np.uint8), np.ones((PIECE, PIECE)), **corner, borderValue=0) > 0
    donors = donors[: height - PIECE + 1, : width - PIECE + 1]  # by the first corner of a piece
    moved = np.zeros((height, width, 2), np.float32)
    if not donors.any():
        return moved
    # The best fit alone picks smooth places, and what lies farther away is less sharp in the picture: a piece is as rough as
    # such places are on the whole, and it comes from no farther away than where it goes to, if there is one. A place with a
    # mark, of which one spot stands out from all the rest, is no donor: the mark would be seen again and again.
    fine = (above - cv2.GaussianBlur(above, (0, 0), 3)) ** 2
    rough = cv2.boxFilter(fine, -1, (PIECE, PIECE), **corner)
    spot = cv2.dilate(cv2.blur(fine, (3, 3)), np.ones((PIECE, PIECE)), **corner) / np.maximum(rough, 1e-9)
    rough, spot = (x[: donors.shape[0], : donors.shape[1]] for x in (np.log(np.maximum(rough, 1e-9)), spot))
    donors &= spot <= np.quantile(spot[donors], MARKED)
    _, label = cv2.distanceTransformWithLabels(
        (~donors).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.zeros((label.max() + 1, 2), int)
    nearest[label[donors]] = np.argwhere(donors)
    above, done = np.where(done, above, 0), done.copy()
    for v in range(0, height - PIECE + 1, PIECE - OVER):
        for u in range(0, width - PIECE + 1, PIECE - OVER):
            here = np.s_[v : v + PIECE, u : u + PIECE]
            new = hole[here] & ~done[here]
            if not new.any():
                continue
            b, a = np.maximum(nearest[label[min(v, donors.shape[0] - 1), min(u, donors.shape[1] - 1)]] - REACH, 0)
            area = np.s_[b : b + 2 * REACH, a : a + 2 * REACH]
            near = donors[area] & (line[: donors.shape[0], : donors.shape[1]][area] >= line[v, u])
            near = near if near.any() else donors[area]
            usual = float(np.median(rough[area][near]))
            cost, there = (rough[area] - usual) ** 2, float(done[here].sum())
            if there > PIECE:
                around = above[b : b + near.shape[0] + PIECE - 1, a : a + near.shape[1] + PIECE - 1]
                misfit = cv2.matchTemplate(around, above[here], cv2.TM_SQDIFF, mask=done[here].astype(np.float32))
                cost = cost + misfit / (there * np.exp(usual))
            q, p = np.unravel_index(int(np.argmin(np.where(near, cost, np.inf))), near.shape)
            piece = above[b + q : b + q + PIECE, a + p : a + p + PIECE]
            moved[here][~done[here]] = a + p - u, b + q - v
            above[here] = np.where(done[here], above[here], piece)
            done[here] = True
    return moved


def _through(homography: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.stack([x, y, np.ones_like(x)], -1) @ homography.T
    return q[..., :2] / q[..., 2:]
