"""What the sheet and its holder look like, as photographed, with the light still in it.

The sheet gets the still picture thrown on its plane, its own colour where the holder covers it. The holder is a flat cut-out of a
picture, upright at the distance of its axis: its outline row by row, the picture on it. How it goes on above the picture nobody has seen
before the sheet touched. So there are two ways, and the recipe names one: `bar`, from a frame before the touch, with a black bar of the
width of its darkest part above; or `film`, from a later frame that shows more of it. A film that is judged as a prediction needs `bar`.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..contract import Camera, Refused, geom, mesh
from .holder import rays
from .outline import tinted
from .shape import Flat

TEXELS = 768  # along the longer side of the sheet
OTHER = 24.0  # levels by which the holder differs from the wall beside it
BLACK = np.array([22, 22, 24], np.uint8)  # of a part that nobody has seen
DARK = 40  # levels; the darkest part of the holder is below this
FRONT = 0.006  # m, by which the cut-out stands before the axis of the holder, and so before the sheet
ROWS = 2.0  # px of the clip's grid between the rows of the cut-out


def on_sheet(
    picture: np.ndarray, made: Flat, camera: Camera, scale: float, hidden: list[float], colour: np.ndarray
) -> np.ndarray:
    """(S, S, 3) uint8 on the texture coordinates of its skin. `hidden`: x0, y0, x1, y1 px of the clip's grid that the holder covers."""
    flat = made.skin.vertices[:, [0, 2]]
    low, size = flat.min(0), np.ptp(flat, axis=0).max()
    u, v = np.meshgrid((np.arange(TEXELS) + 0.5) / TEXELS, 1 - (np.arange(TEXELS) + 0.5) / TEXELS)
    own = np.stack([low[0] + u * size, 0 * u, low[1] + v * size], -1)
    pixels = camera.project(own.reshape(-1, 3) @ geom.quat_to_mat(made.quat).T + made.pos)[0]
    where = (pixels * scale - 0.5).astype(np.float32).reshape(TEXELS, TEXELS, 2)
    out = cv2.remap(picture, where[..., 0], where[..., 1], cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    x, y = pixels.T.reshape(2, TEXELS, TEXELS)
    other = (
        cv2.dilate((tinted(out, colour) < 0.85).astype(np.uint8), np.ones((7, 7))) > 0
    )  # the holder, and the rim of the sheet
    own = cv2.inpaint(out, other.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    covered = other & (x > hidden[0]) & (x < hidden[2]) & (y < hidden[3])
    own[covered] = np.round(colour).astype(np.uint8)  # too wide a hole to be filled from its rim
    return own


def cut_out(
    picture: np.ndarray, tip: np.ndarray, colour: np.ndarray, camera: Camera, scale: float, wide: float, bar: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R, 2, 2) px of the clip's grid, the left and the right end of the holder in rows from its lower end up; (R, 2, 2) texture
    coordinates of them; and the texture. `tip`: px, its lower end; `wide`: px, more than it is wide. With a `bar` two more rows go on
    above the picture, straight on from the last one."""
    rows = np.arange(0, round(tip[1] * scale))
    x0, x1 = (round((tip[0] + side * 1.5 * wide) * scale) for side in (-1, 1))
    if x0 < 0 or x1 >= picture.shape[1] or len(rows) < 20:
        raise Refused("holder_at_border", "the holder stands too close to the border of the picture to be cut out")
    part = picture[rows, x0:x1].astype(np.float32)
    edge = max(4, (x1 - x0) // 10)
    wall = np.stack([np.median(part[:, :edge], 1), np.median(part[:, -edge:], 1)], 1)
    share = np.linspace(0, 1, x1 - x0)[None, :, None]
    other = np.abs(part - wall[:, :1] * (1 - share) - wall[:, 1:] * share).max(-1) > OTHER
    other &= tinted(part, colour) < 0.4
    # The blurred rim of the sheet is neither green nor wall, a level line of a few pixels beside the holder.
    upright = cv2.morphologyEx(other.astype(np.uint8), cv2.MORPH_OPEN, np.ones((round(4 * scale), 3), np.uint8))
    _, label, stats, _ = cv2.connectedComponentsWithStats(upright, connectivity=8)
    mask = label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    seen = np.flatnonzero(mask.any(1))
    left, right = mask.argmax(1), mask.shape[1] - mask[:, ::-1].argmax(1)
    pick = seen[:: -max(1, round(ROWS * scale))]
    smooth = [np.convolve(np.pad(side[seen], 4, "edge"), np.ones(9) / 9, "valid") for side in (left, right)]
    at = np.searchsorted(seen, pick)
    ends = np.stack([np.stack([side[at] + x0, pick + 0.5], 1) for side in smooth], 1) / scale

    image, above = picture[: rows[-1] + 1, x0:x1].copy(), 0
    if bar:
        dark = np.flatnonzero(part[pick[-1]].max(-1) < DARK)
        if len(dark) < 3:
            raise Refused(
                "no_dark_part", "the holder has no dark part at the upper border from which a bar could go on"
            )
        above = 16
        image = np.concatenate([np.tile(BLACK, (above, image.shape[1], 1)), image])
        low, high = (dark[0] + x0) / scale, (dark[-1] + 1 + x0) / scale
        ends = np.concatenate([ends, [[[low, -0.5], [high, -0.5]], [[low, -1e3], [high, -1e3]]]])
    corner = np.array([x0, -above])
    uv = (np.maximum(ends * scale, [0, -above / 2]) - corner) / [image.shape[1], image.shape[0]]
    return ends, uv * [1, -1] + [0, 1], image


def standing(
    ends: np.ndarray,
    uv: np.ndarray,
    pos: np.ndarray,
    quat: np.ndarray,
    long: float,
    camera: Camera,
    lower: np.ndarray,
    size: float,
) -> mesh.Mesh:
    """The cut-out as a mesh in the frame of the holder, whose z goes up along it and whose middle is `long` / 2 above its lower end. The
    lower end of the cut-out comes to the pixel `lower` of the still picture, everything `size` times as large as it was photographed."""
    tip = ends[0].mean(0)
    pixels = lower + size * (ends - tip)
    ray = rays(pixels.reshape(-1, 2), camera)
    eye = camera.T()[:3, 3]
    turn = geom.quat_to_mat(quat)
    foot = pos - turn[:, 2] * long / 2 - [0, FRONT, 0]
    there = eye + ray * ((foot[1] - eye[1]) / ray[:, 1:2])
    own = (there - pos) @ turn
    # Rows far above the picture are only told by their direction: they end where the holder ends.
    last = own[-4:].reshape(2, 2, 3)
    if own[-1, 2] > long / 2:
        way = (long / 2 - last[0, :, 2]) / (last[1, :, 2] - last[0, :, 2])
        own[-2:] = last[0] + way[:, None] * (last[1] - last[0])
    n = 2 * np.arange(len(ends) - 1)
    faces = np.concatenate([np.stack([n, n + 1, n + 3], 1), np.stack([n, n + 3, n + 2], 1)])
    return mesh.Mesh(own, faces, uv.reshape(-1, 2)[faces])
