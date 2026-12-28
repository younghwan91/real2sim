"""A sheet that passes over a camera in a pit, seen through a dirty pane, with every part of the picture known.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from real2sim.contract import Camera, CameraProfile, Impact, Obstacle, Part, Quantity, Structure

SIZE = 320, 200
HIGH = 0.25  # m, the sheet over the floor
SPEED, TOUCH = 10.0, 0.02
SEAM, SPECK, IMAGE = np.s_[:, 100:105], np.s_[40:46, 200:206], np.s_[140:156, 230:262]
ROPE = [[0, 96], [160, 100], [319, 104]]
HAZE = 0.02


def underside() -> tuple[Structure, Impact, Camera]:
    u, v = np.meshgrid(np.linspace(-2.4, 0, 25), np.linspace(-0.6, 0.6, 13), indexing="ij")
    k = np.arange(u.size).reshape(u.shape)
    shells = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    sheet = Structure(np.stack([u, v, np.full_like(u, HIGH)], -1).reshape(-1, 3).astype(np.float32), np.arange(u.size) + 1,
                      shells.astype(np.int32), np.zeros(len(shells), np.int32), np.empty((0, 8), np.int32), np.empty(0, np.int32),
                      [Part(1, "floor", "bare", True, 0.001, 7890.0, 2e8, 20.0)])  # fmt: skip
    at, wall = np.eye(4), Obstacle("wall", np.eye(4).tolist(), [0.5, 2.0, 1.4], 0.6)
    impact = Impact(Quantity(SPEED, "m/s", 0.05, 0, 40, "measured", "a test"), at, wall, end_s=0.1,
                    touch_s=Quantity(TOUCH + 0.0004, "s", 0.001, 0, 1, "measured", "a test"))  # fmt: skip
    pose = np.eye(4)
    pose[:3, 3] = -1.7, 0.0, -1.0
    K = np.array([[500.0, 0, 160], [0, 500, 100], [0, 0, 1]])
    return sheet, impact, Camera(size=SIZE, K=K, T_world_cam=pose, t=np.arange(36) / 1000)


@dataclass
class Glass:
    through: np.ndarray  # (H, W)
    own: np.ndarray  # (H, W, 3)

    def before(self, light: np.ndarray) -> np.ndarray:
        return light * self.through[..., None] + self.own


def glass() -> Glass:
    height, width = SIZE[::-1]
    through, own = np.ones((height, width), np.float32), np.zeros((height, width, 3), np.float32)
    through[SEAM], own[SEAM] = 0.35, [0.12, 0.10, 0.08]
    through[120:180, 100:105], own[120:180, 100:105] = 0.9, 0.0  # there it hardly shows
    through[SPECK], through[IMAGE], own[IMAGE] = 0.1, 0.9, 0.2
    through[120:126, 200:206] = 0.1  # another speck below the first
    x, y = np.arange(width), np.arange(height)[:, None]
    off = np.abs(y - np.interp(x, *np.transpose(ROPE)))
    through *= np.clip(off - 1.5, 0.15, 1)
    own[off < 2] = 0.05
    soft = lambda values: cv2.GaussianBlur(values, (0, 0), 0.8)
    return Glass(soft(through), soft(own) + HAZE)


def lamps() -> np.ndarray:
    """(W,) how the light of the pit grows along the way."""
    return np.exp(np.linspace(-0.3, 0.3, SIZE[0]))


def paint() -> np.ndarray:
    """(480, 1400, 3) a sheet with stains, stripes and black holes."""
    chance = np.random.default_rng(0)
    stains = cv2.GaussianBlur(chance.normal(0, 1, (480, 1400, 1)).astype(np.float32), (0, 0), 7)[..., None]
    made = np.clip(0.3 + 0.15 * stains / stains.std(), 0.02, 0.6) * [1.0, 0.95, 0.9]
    for row in range(0, 480, 60):
        made[row : row + 24, (row * 7) % 200 :: 230] = 0.5
        made[row : row + 30, 140 + row :: 330] = 0.0
    for start in range(20, 1400, 110):
        made[:, start : start + 14] = 0.0
    return cv2.GaussianBlur(made, (0, 0), 1.0).astype(np.float32)


def behind(sheet: np.ndarray, metres: float) -> np.ndarray:
    """(H, W, 3) the light of the sheet with this `paint` when it has gone so far, as if there were no glass."""
    x, y = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
    way = float(500 / (1 + HIGH) * metres)  # px
    return cv2.remap(sheet, x + 500 - way, y + 140, cv2.INTER_LINEAR) * lamps()[None, :, None]


def film(camera: CameraProfile, way: np.ndarray | None = None) -> np.ndarray:
    """A picture for each place of the sheet on its `way`, m: 20 before the first touch, and more after it. None: it goes on
    as before."""
    way = SPEED * np.arange(36) / 1000 if way is None else way
    chance, pane, sheet, pictures = np.random.default_rng(1), glass(), paint(), []
    for metres in way:
        levels = 255 * camera.to_display(pane.before(behind(sheet, metres)).astype(np.float32))
        pictures.append(np.clip(levels + chance.normal(0, 0.7, levels.shape), 0, 255).round().astype(np.uint8))
    return np.array(pictures)
