"""What holds the sheet, tongs or a clip: how it moves until the sheet touches something, and how far away the two are."""

from __future__ import annotations

import cv2
import numpy as np

from ..contract import Camera, Refused, geom, mesh
from .outline import LUMA

ALIKE = 0.95  # correlation with its first picture below which the holder counts as lost


def follow(pictures: dict[int, np.ndarray], box: tuple[int, int, int, int]) -> dict[int, np.ndarray]:
    """{frame: (3,)}: by how many px of the full picture the middle of `box`, x0 y0 x1 y1 in the first of the `pictures`, has moved, and by
    how many rad it has turned, clockwise. The holder keeps its look, so its first picture is laid over the later ones (Evangelidis and
    Psarakis 2008, in OpenCV)."""
    first, *later = pictures
    x0, y0, x1, y1 = box
    look = pictures[first][y0:y1, x0:x1].astype(np.float32) @ LUMA
    middle = np.array([(x1 - x0) / 2, (y1 - y0) / 2, 1.0])
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    at, out = np.array([[1, 0, x0], [0, 1, y0]], np.float32), {first: np.zeros(3)}
    for k in later:
        light = pictures[k].astype(np.float32) @ LUMA
        alike, at = cv2.findTransformECC(look, light, at.copy(), cv2.MOTION_EUCLIDEAN, stop, None, 5)
        if alike < ALIKE:
            raise Refused("holder_lost", f"what holds the sheet does not look as before in frame {k}: {alike:.3f}")
        out[k] = np.append(at @ middle - middle[:2] - [x0, y0], np.arctan2(at[1, 0], at[0, 0]))
    return out


def ways(moved: np.ndarray, at: np.ndarray, distance: float, camera: Camera) -> np.ndarray:
    """(F, 3) m in the world: how far the holder has gone when its picture has moved by (F, 2) px from the pixel `at`. One camera does not see
    a way along the view, so there is none: the holder keeps its distance in the world's y."""
    first, now = distance * rays(at, camera), rays(at + moved, camera)
    return now * (first[1] / now[:, 1:2]) - first


def rays(pixels: np.ndarray, camera: Camera) -> np.ndarray:
    """(..., 3) world directions from the camera through pixels, with a depth of 1."""
    flat = (pixels - camera.K[:2, 2]) / np.diag(camera.K)[:2]
    return np.concatenate([flat, np.ones((*flat.shape[:-1], 1))], -1) @ camera.T()[:3, :3].T


def distance_at_touch(
    side: np.ndarray,
    normal: np.ndarray,
    middle: np.ndarray,
    moved: np.ndarray,
    at: np.ndarray,
    below: mesh.Mesh,
    camera: Camera,
) -> float:
    """m along the view from the camera to the middle of the sheet, such that its lower side, (N, 2) px in the still picture, just touches
    `below` when the holder has moved by (2,) px. `normal` (3,): of the sheet; `middle` (2,) px: of its picture."""
    eye, centre, along = camera.T()[:3, 3], rays(middle[None], camera)[0], rays(side, camera)

    def gap(distance: float) -> float:
        edge = eye + along * (distance * (centre @ normal) / (along @ normal))[:, None]
        edge = edge + ways(moved[None], at, distance, camera)[0]
        return float((edge[:, 2] - height(below, edge[:, :2])).min())

    # A sheet that is nearer is smaller and hangs higher over the thing, until it hangs before it.
    tried = np.arange(0.3, 3.0, 0.05)
    n = next((n for n, d in enumerate(tried) if gap(d) <= 0), 0)
    if not n:
        raise Refused(
            "never_touches", "at no distance does the sheet touch what lies below it in the frame that was named"
        )
    near, far = tried[n - 1], tried[n]
    while far - near > 1e-4:
        half = (near + far) / 2
        near, far = (half, far) if gap(half) > 0 else (near, half)
    return float((near + far) / 2)


def height(below: mesh.Mesh, places: np.ndarray) -> np.ndarray:
    """(N,) m, the top of a closed mesh over places (N, 2), -inf beside it."""
    a, b, c = np.moveaxis(below.vertices[below.faces], 1, 0)
    e, f = (b - a)[:, :2], (c - a)[:, :2]
    area = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    up = area > 1e-12
    a, b, c, e, f, area = (x[up] for x in (a, b, c, e, f, area))
    out = np.full(len(places), -np.inf)
    for n, place in enumerate(places):
        g = place - a[:, :2]
        u, v = (g[:, 0] * f[:, 1] - g[:, 1] * f[:, 0]) / area, (e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) / area
        over = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        if over.any():
            out[n] = (a[:, 2] + u * (b - a)[:, 2] + v * (c - a)[:, 2])[over].max()
    return out


def turned(angle: float, camera: Camera) -> np.ndarray:
    """(4,) a turn in the picture, clockwise by `angle` rad, as a turn in the world about the view."""
    return geom.rotvec_to_quat(angle * camera.T()[:3, 2])
