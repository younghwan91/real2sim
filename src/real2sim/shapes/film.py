"""The part of the clip in which the turning thing is, at the resolution of the file."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Camera, Clip, Masks, Refused, media

BLOCK = 1024  # cv2.remap takes at most 32767 rows or columns


@dataclass
class Film:
    """`frames` (F,) numbers and `t` (F,) s of the pictures `images` (F, h, w, 3) uint8. A pixel of theirs is
    `scale` times finer than the camera's grid, and the first one lies at `corner` (px of the finer grid)."""

    camera: Camera
    frames: np.ndarray
    t: np.ndarray
    images: np.ndarray
    corner: tuple[int, int]
    scale: int
    others: np.ndarray  # (F, h', w') bool on the camera's grid: objects in front that are not the thing

    @property
    def shape(self) -> tuple[int, int]:
        return self.images.shape[1:3]

    def pixels(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (..., 3) to places in the pictures (..., 2) and depths (...)."""
        pixel, depth = self.camera.project(world)
        return pixel * self.scale - self.corner, depth

    def part(self, keep: np.ndarray) -> Film:
        return Film(self.camera, self.frames[keep], self.t[keep], self.images[keep], self.corner, self.scale,
                    self.others[keep])  # fmt: skip


def film(clip: Clip, camera: Camera, masks: Masks, thing: str, frames: np.ndarray, places: np.ndarray) -> Film:
    """The pictures `frames` (evenly spaced), cut to where the world points `places` (N, 3) are."""
    if tuple(camera.size) != tuple(clip.size) or camera.T_world_cam.ndim != 2:
        raise Refused("other_camera", "the camera must have the size of the clip and stand still")
    scale = int(np.clip(media.probe(clip.video)["width"] // clip.size[0], 1, 3))
    pixel, _ = camera.project(places)
    low = np.clip(np.floor(np.nanmin(pixel, 0)) - 12, 0, np.array(clip.size) - 2).astype(int)
    high = np.clip(np.ceil(np.nanmax(pixel, 0)) + 12, low + 2, clip.size).astype(int)
    step = int(frames[1] - frames[0]) if len(frames) > 1 else 1
    size = (clip.size[0] * scale, clip.size[1] * scale)
    window = np.s_[:, low[1] * scale : high[1] * scale, low[0] * scale : high[0] * scale]
    images = np.array(clip.read(int(frames[0]), int(frames[-1]) + 1, step, size=size)[window])
    rows = np.searchsorted(masks.frames, frames).clip(0, len(masks.frames) - 1)
    others = np.zeros((len(frames), high[1] - low[1], high[0] - low[0]), bool)
    for i in masks.ids():
        if i != thing:
            others |= masks.mask(i)[rows][:, low[1] : high[1], low[0] : high[0]]
    return Film(camera, frames, clip.t[frames], images, (int(low[0] * scale), int(low[1] * scale)), scale, others)


def sample(image: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    """An (H, W) or (H, W, C) picture at places (..., 2) with pixel centres at 0.5, as float32; NaN outside."""
    where = pixel.reshape(-1, 2).astype(np.float32) - 0.5
    inside = ((where >= 0) & (where <= np.float32(image.shape[1::-1]) - 1)).all(1)  # False for NaN as well
    where[~inside] = 0
    pad = -len(where) % BLOCK
    found = cv2.remap(image, np.pad(where, ((0, pad), (0, 0))).reshape(-1, BLOCK, 2), None, cv2.INTER_LINEAR)
    found = found.reshape(-1, *image.shape[2:])[: len(where)].astype(np.float32)
    found[~inside] = np.nan
    return found.reshape(*pixel.shape[:-1], *image.shape[2:])
