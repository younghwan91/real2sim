"""A small film of a green sheet that tongs hold over a mound and let down, with everything that is true about it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from real2sim.contract import Asset, Assets, Camera, Clip, Poses, Shape, media, mesh

SIZE, SCALE, FRAMES, STILL = (640, 360), 3, 34, 3  # of the clip's grid, of the film itself, frames, of them still
READOUT = 0.6  # of a frame
WALL, GREEN, DARK = (150, 150, 152), (4, 92, 14), (24, 24, 26)
HIGH, WIDE = 0.16, (0.12, 0.13)  # m, of the sheet, its upper and its lower side
ROUND, HILL = (0.30, 0.30), 0.14  # m, half axes of the mound


@dataclass
class Film:
    clip: Clip
    camera: Camera
    assets: Assets
    poses: Poses
    normal: np.ndarray
    corners: np.ndarray  # (4, 3) m, of the sheet in the still picture, from the upper left one clockwise
    distance: float
    touch: float  # frame
    way: np.ndarray  # (F, 3) m, of the hand
    params: dict


def film(folder: Path, tilt: float = 0.22, turn: float = 0.05) -> Film:
    """It touches the mound at the end. The right and the lower side of the sheet are torn."""
    camera = Camera(SIZE, np.array([[535.0, 0, 320], [0, 535, 180], [0, 0, 1]]), _looks(), np.arange(FRAMES) / 30, metric=True,
                    scale_sigma=0.02, scale_anchor="known_size")  # fmt: skip
    normal = np.array([np.cos(tilt) * np.sin(turn), np.cos(tilt) * np.cos(turn), -np.sin(tilt)])
    right = np.cross([0, 0, 1.0], -normal)
    right /= np.linalg.norm(right)
    axes = np.stack([right, normal, np.cross(right, normal)], 1)
    middle = np.array([0.20, 0.86, 0.32])
    rng = np.random.default_rng(5)
    torn = np.cumsum(rng.normal(0, 3e-4, (2, 81)), 1)
    torn -= np.linspace(torn[:, 0], torn[:, -1], 81, axis=1)
    down, along = np.linspace(HIGH / 2, -HIGH / 2, 81), np.linspace(0.5, -0.5, 81)
    half = np.interp(
        down, [-HIGH / 2, HIGH / 2], [WIDE[1] - WIDE[0] / 2, WIDE[0] / 2]
    )  # the left side is cut straight up
    outline = np.concatenate([
        [[-WIDE[0] / 2, HIGH / 2]], np.stack([half + torn[0], down], 1),
        np.stack([(along + 0.5) * (half[-1] + WIDE[0] / 2) - WIDE[0] / 2, -HIGH / 2 + torn[1]], 1),
    ])  # fmt: skip
    flat = np.stack([outline[:, 0], 0 * outline[:, 0], outline[:, 1]], 1)
    k = np.maximum(np.arange(FRAMES + 2.0) - STILL + 1, 0)
    way = np.stack([2e-3 * np.sin(k / 9), 0 * k, -2.0e-3 * k + 4e-3 * (1 - np.exp(-k / 4))], 1)

    mound = mesh.sphere(1.0, 4000)
    mound.vertices *= [*ROUND, HILL]
    edge = flat[82:] @ axes.T + middle
    ball = np.array([0.17, 0.87, 0.0])
    last = np.array([np.interp(FRAMES - 1.5, np.arange(FRAMES + 2), x) for x in way.T])
    over = (((edge + last - ball)[:, :2] / ROUND) ** 2).sum(1)
    ball[2] = (
        (edge + last)[:, 2] - HILL * np.sqrt(1 - over)
    ).min()  # so that it touches half a frame before the last one
    assets, poses = _things(folder, mound, ball, camera)

    centre = int(_seen(camera, middle[None], 0 * way, 0)[0, 0] * SCALE)
    near = slice(centre - 330, centre + 330)  # where something is measured: noise all over takes long to encode
    noise = rng.normal(0, 1.2, (SIZE[1] * SCALE, near.stop - near.start, 3)).astype(np.float32)
    pictures = []
    for n in range(FRAMES):
        picture = np.empty((SIZE[1] * SCALE, SIZE[0] * SCALE, 3), np.float32)
        picture[:] = WALL + np.linspace(0, 8, SIZE[0] * SCALE)[:, None]
        _fill(picture, _hull(camera, mound.vertices + ball), (118, 118, 116))
        pixels = _seen(camera, flat @ axes.T + middle, way, n)
        _fill(picture, pixels, GREEN)
        tip = _seen(camera, (axes @ [[0.0], [0.0], [HIGH / 2 - 0.018]])[:, 0][None] + middle, way, n)[0]
        for wide, light in ((11, DARK), (5, (70, 90, 160))):
            corners = np.array([[-wide, 0], [wide, 0], [wide, -400], [-wide, -400]]) / 2 * [1, 2]
            _fill(picture, tip + corners, light)
        cv2.circle(picture, tuple(int(x) for x in np.round(tip * SCALE - [0, 12])), 5, (170, 170, 168), -1, cv2.LINE_AA)
        picture[:, near] += np.roll(noise, (97 * n, 41 * n), (0, 1))
        pictures.append(np.clip(picture, 0, 255).astype(np.uint8))
    media.write_video(folder / "film.mp4", pictures, 30.0, crf=10)
    clip = Clip(folder / "film.mp4", SIZE, camera.t.copy(), readout_s=READOUT / 30)

    seat = _seen(camera, (axes @ [[0.0], [0.0], [HIGH / 2 - 0.018]])[:, 0][None] + middle, 0 * way, 0)[0]
    params = {
        "colour_at": (_seen(camera, middle[None], 0 * way, 0)[0]).round(1).tolist(),
        "holder": [float(round(seat[0] - 12)), float(round(seat[1] - 26)), float(round(seat[0] + 12)), float(round(seat[1] + 8))],
        "jaws": [float(seat[0] - 5.5), float(seat[0] + 5.5), float(seat[1])],
        "axis": [seat.tolist(), [float(seat[0]), float(seat[1] - 30)]],
        "below": "mound", "still_until": STILL - 1, "flat_until": FRAMES - 10, "last": FRAMES - 4, "touch": FRAMES - 1.5,
    }  # fmt: skip
    corners = flat[[0, 1, 81, -1]] @ axes.T + middle
    return Film(
        clip,
        camera,
        assets,
        poses,
        normal,
        corners,
        float(camera.project(middle[None])[1][0]),
        FRAMES - 1.5,
        way,
        params,
    )


def _looks() -> np.ndarray:
    """Down by 11 degrees along +y from 31 cm above the table."""
    c, s = np.cos(np.radians(11)), np.sin(np.radians(11))
    out = np.eye(4)
    out[:3, :3] = np.array([[1, 0, 0], [0, -s, c], [0, -c, -s]])
    out[2, 3] = 0.31
    return out


def _seen(camera: Camera, points: np.ndarray, way: np.ndarray, n: int) -> np.ndarray:
    """(N, 2) px of the clip's grid in frame n, every place at the time in which its row is read."""
    pixels = camera.project(points + way[n])[0]
    for _ in range(3):
        late = READOUT * (pixels[:, 1] / SIZE[1] - 0.5)
        there = np.stack([np.interp(n + late, np.arange(len(way)), x) for x in way.T], 1)
        pixels = camera.project(points + there)[0]
    return pixels


def _fill(picture: np.ndarray, pixels: np.ndarray, light: tuple[int, int, int]) -> None:
    """A polygon with even edges: its share of every pixel from 4 x 4 finer ones."""
    low = np.maximum(np.floor(pixels.min(0) * SCALE).astype(int) - 2, 0)
    high = np.minimum(np.ceil(pixels.max(0) * SCALE).astype(int) + 2, [picture.shape[1], picture.shape[0]])
    wide, tall = high - low
    fine = np.zeros((tall * 4, wide * 4), np.uint8)
    cv2.fillPoly(fine, [np.round(((pixels * SCALE - low) * 4 - 0.5) * 16).astype(np.int32)], 255, shift=4)
    share = fine.reshape(tall, 4, wide, 4).mean((1, 3))[..., None] / 255
    part = picture[low[1] : high[1], low[0] : high[0]]
    part[:] = part * (1 - share) + np.array(light, np.float32) * share


def _hull(camera: Camera, points: np.ndarray) -> np.ndarray:
    return cv2.convexHull(camera.project(points)[0].astype(np.float32))[:, 0]


def _things(folder: Path, mound: mesh.Mesh, ball: np.ndarray, camera: Camera) -> tuple[Assets, Poses]:
    (folder / "meshes").mkdir()
    mesh.write_obj(folder / "meshes" / "mound.obj", mound)
    item = Asset(
        "mound",
        "static",
        [Shape("convex", mesh="mound.obj")],
        "mound.obj",
        mesh.solid(mound)[0],
        [1e-3] * 3,
        surface="cotton",
    )
    assets = Assets([item], folder / "meshes", metric=True)
    still = np.tile(np.eye(6) * 1e6, (FRAMES, 1, 1))
    poses = Poses(np.arange(FRAMES), camera.t, {"mound": np.tile(ball, (FRAMES, 1))}, {"mound": np.tile([1.0, 0, 0, 0], (FRAMES, 1))},
                  {"mound": still}, {"mound": np.zeros(FRAMES, int)}, metric=True)  # fmt: skip
    assert assets.problems() == [] and poses.problems() == []
    return assets, poses
