"""A drawn clip of a weight that is let down on a rubber band, with the pull of the band known at every moment. The band is laid
around the handle, so two layers hang one behind the other, and the near one ends in a thin light line before the other. Numpy
only, and none of the code it is there to test: every row is painted at its own times, so rolling shutter and motion blur are
exact, and a codec that keeps little of the dark spoils it as it spoils a real film."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from real2sim.contract import Asset, Assets, Camera, Clip, Masks, ObjectInfo, Poses, Shape, geom, media, mesh

SIZE, FINE, FRAMES = (256, 176), 3, 84  # working grid, pixels of the file for one of it, pictures
EXPOSURE, READOUT = 0.011, 0.031  # s
TOUCH, SLOWS = 11.5, 1.2  # the frame of the first contact, and s from there to rest
SPEED, WAVE, BOBS = 0.095, 0.0012, 2 * np.pi * 1.15  # m/s down, m and rad/s of the bouncing
# Share of the weight that something soft carries by then; how much more it takes up from there on, 1/s, while the weight sinks, m/s
CARRIED, CREEPS, SINKS = 0.36, 0.05, 0.002
BAR, HIGH = 0.0169, 0.133  # m: radius of the handle's bar, and its middle above the centre of mass
LEFT, SKEW = (
    -0.013,
    0.005,
)  # m along the bar: left edge of the near layer, and by how much the far one lies farther right
LEAN = geom.rotvec_to_quat(np.radians([1.0, 4.0, 0.0]))
WALL, FAR, LINE, SHINE, NEAR, IRON = (0.254, 0.342), 0.0045, 0.013, 0.0062, 0.0036, 0.0030  # linear light


@dataclass(frozen=True)
class Rubber:
    """What a band is: `wide` and `long` without a load, m; its width goes as length^-`exponent`; when it is let go within
    seconds it loses `stiffer` times the pull that it would lose at rest; and `stretch` under the whole weight."""

    wide: float = 0.0210
    long: float = 0.49
    exponent: float = 0.48
    stiffer: float = 1.1
    stretch: float = 1.34

    def width(self, share: np.ndarray) -> np.ndarray:
        """m, of a layer when the band pulls with this share of the weight."""
        full = self.stretch - self.stretch**-2
        pull = full * (1 - (1 - np.asarray(share)) / self.stiffer)
        times = np.linspace(1, 3, 20001)
        return self.wide * np.interp(pull, times - times**-2, times) ** -self.exponent


@dataclass
class Drawn:
    folder: Path
    rubber: Rubber
    t: np.ndarray  # (F,) s

    def dir(self, name: str) -> Path:
        return self.folder / name

    def mean(self, frames: np.ndarray, what: str) -> np.ndarray:
        """(R,) true `share`, `rest` or `width` over the frames (R, 2) of every reading."""
        share, rest = carried(self.t)
        value = {"share": share, "rest": rest, "width": self.rubber.width(share)}[what]
        return np.array([value[a : b + 1].mean() for a, b in frames])


def fall(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """m and m/s^2: how far the weight has come down, and its acceleration upwards."""
    since = np.clip(t - TOUCH / 30, 0, SLOWS)
    way = np.minimum(t, TOUCH / 30) + since / 2 + SLOWS / (2 * np.pi) * np.sin(np.pi * since / SLOWS)
    slows = SPEED * np.pi / (2 * SLOWS) * np.sin(np.pi * since / SLOWS)
    creeps = SINKS * np.clip(t - TOUCH / 30 - SLOWS, 0, None)
    bobs = WAVE * np.exp(-3 * np.clip(t - TOUCH / 30, 0, None))
    return SPEED * way + creeps + bobs * np.sin(BOBS * t), slows + bobs * BOBS**2 * np.sin(BOBS * t)


def carried(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shares of the weight on the band and on the soft thing: together what it takes to move the weight as it moves."""
    since = np.clip(t - TOUCH / 30, 0, None)
    rest = CARRIED * np.minimum(since / SLOWS, 1) ** 2 + CREEPS * np.clip(since - SLOWS, 0, None)
    return 1 + fall(t)[1] / geom.GRAVITY - rest, rest


def way(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., 3), (..., 4): the weight sinks and turns, first fast and hardly any more once it lies on something."""
    pos = np.stack([-0.132 + 0.004 * t, 0.907 - 0.03 * t, 0.290 - fall(t)[0]], -1)
    turn = np.radians(25.5 - 8 * np.exp(-t / 0.2))
    return pos, geom.quat_mul(geom.rotvec_to_quat(turn[..., None] * [0.0, 0.0, 1.0]), LEAN)


def camera(frames: int = FRAMES) -> Camera:
    eye = np.array([0.0, 0.0, 0.3146])
    T = geom.look_at(eye, eye + [0, np.cos(np.radians(11)), -np.sin(np.radians(11))])
    K = np.array([[1070.0, 0, 285], [0, 1070, 340], [0, 0, 1]])
    return Camera(SIZE, K, T, np.arange(frames) / 30, metric=True, scale_anchor="known_size")


def make(
    folder: Path, *, rubber: Rubber = Rubber(), layers: int = 2, crf: int = 28, seed: int = 0, turn: float = 0.08
) -> Drawn:
    """`turn`: degrees by which the poses are off in the turn, for a while and from frame to frame; `crf`: of the codec."""
    rng, eye = np.random.default_rng(seed), camera()
    painted, shown = zip(*(_picture(eye, rubber, layers, float(t), rng) for t in eye.t))
    folder.mkdir(parents=True, exist_ok=True)
    media.write_video(folder / "film.mp4", np.stack(painted), 30, crf=crf)
    Clip(folder / "film.mp4", SIZE, eye.t, static_camera=True, exposure_s=EXPOSURE, readout_s=READOUT).save(
        folder / "clip"
    )
    eye.save(folder / "camera")
    things = [ObjectInfo("weight", "a weight", "dynamic"), ObjectInfo("strap", "a band", "drawn")]
    bits = {o.id: Masks.pack(np.stack([s == k + 1 for s in shown])) for k, o in enumerate(things)}
    Masks(things, SIZE, np.arange(FRAMES), bits).save(folder / "masks")
    _assets(folder)
    _poses(eye.t, np.radians(turn), rng).save(folder / "poses")
    return Drawn(folder, rubber, eye.t)


def _poses(t: np.ndarray, turn: float, rng: np.random.Generator) -> Poses:
    """What a tracker would say: right within hundredths of a millimetre, and in the turn within `turn` (rad)."""
    pos, quat = way(t)
    knots = np.arange(0, len(t) + 8, 8)
    slow = np.interp(np.arange(len(t)), knots, rng.normal(0, turn, len(knots)))
    off = (slow + rng.normal(0, turn, len(t)))[:, None] * [0.0, 0.0, 1.0]
    pos, quat = pos + rng.normal(0, 3e-5, pos.shape), geom.quat_mul(geom.rotvec_to_quat(off), quat)
    info = np.tile(np.diag([1e9] * 3 + [1e5] * 3), (len(t), 1, 1))
    return Poses(np.arange(len(t)), t, {"weight": pos}, {"weight": quat}, {"weight": info},
                 {"weight": np.zeros(len(t), int)}, metric=True, exposure_s=EXPOSURE, readout_s=READOUT)  # fmt: skip


def _assets(folder: Path) -> None:
    meshes = folder / "meshes"
    meshes.mkdir(exist_ok=True)
    bar = mesh.cylinder(BAR, 0.12, 96)
    bar.vertices = bar.vertices[:, [2, 0, 1]] + [0, 0, HIGH]
    mesh.write_obj(meshes / "weight.obj", mesh.join(mesh.sphere(0.07), bar))
    mesh.write_obj(meshes / "strap.obj", mesh.box((0.025, 0.001, 1.0)).moved((0, 0, 0.5)))
    Assets([Asset("weight", "dynamic", [Shape("sphere", [0.07])], "weight.obj", 0.0017, [0.004] * 3),
            Asset("strap", "drawn", [], "strap.obj", 0.0, [])], meshes, metric=True).save(folder / "assets")  # fmt: skip


def _picture(
    eye: Camera, rubber: Rubber, layers: int, now: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """uint8 as the file has it, and on the working grid what every pixel shows: 1 the weight, 2 the band, 0 the wall."""
    edges, height, thick = _edges(eye, rubber, layers, now)
    wall = np.interp(now, [TOUCH / 30, 1.4], WALL)
    return _painted(edges, height, thick, wall, rng), _named(edges, height[1], thick[1], rng)


def _edges(eye: Camera, rubber: Rubber, layers: int, now: float) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """For three moments of every row's exposure (3, rows): the columns of the file in which it shows the edges, from left to
    right; how many working px it lies above the middle of the bar; and half the thickness of the bar in these."""
    row = (np.arange(FINE * SIZE[1]) + 0.5) / FINE
    t = now + (row / SIZE[1] - 0.5) * READOUT + EXPOSURE * np.array([[-1.0], [0.0], [1.0]]) / 3
    wide = rubber.width(carried(t)[0])[..., None]
    deep = 0.2 * wide  # a layer is as thick as this
    pos, quat = way(t)
    R = geom.quat_to_mat(quat)
    along = R[..., :, 0] * [1, 1, 0]
    along /= np.linalg.norm(along, axis=-1, keepdims=True)
    away = np.cross([0.0, 0.0, 1.0], along)
    middle = pos + HIGH * R[..., :, 2]

    def upright(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """A line up from the bar: x along it, y behind its middle, and nothing at the hand."""
        low = middle + x * along + y * away
        high = low + [0.0, 0.0, 0.1] - 0.1 / (rubber.long * rubber.stretch) * y * away
        a, b = eye.project(low)[0], eye.project(high)[0]
        return FINE * (a[..., 0] + (row - a[..., 1]) / (b[..., 1] - a[..., 1]) * (b[..., 0] - a[..., 0]))

    left, front = LEFT + 0 * wide, -(BAR + deep) if layers == 2 else -deep / 2
    edges = [upright(left, front), upright(left + 1e-3, front), upright(left + wide, front)]
    if layers == 2:
        edges = [upright(left + SKEW, -front), upright(left, front + deep), *edges]
    else:  # turned, one of its narrow sides shows as well
        edges = [
            np.minimum(edges[0], upright(left, -front)),
            edges[1],
            np.maximum(edges[2], upright(left + wide, -front)),
        ]
    centre, far = eye.project(middle)
    return edges, centre[..., 1] - row, BAR * eye.K[1, 1] / far


def _painted(
    edges: list[np.ndarray], height: np.ndarray, thick: np.ndarray, wall: float, rng: np.random.Generator
) -> np.ndarray:
    """The wall, the bar before it, and on both the band: the far layer, the light side of the near one and its face."""
    ground = np.where(np.abs(height) < thick, IRON, wall)
    band = [np.full(ground.shape, light) for light in (FAR, LINE, SHINE, NEAR)[-(len(edges) - 1) :]]
    light = _strips(edges, [ground, *band, ground])
    light[height[1] < -thick[1]] = wall
    light = cv2.GaussianBlur(light.astype(np.float32), (0, 0), 1.2)
    shown = np.round(255 * geom.linear_to_srgb(light) + rng.normal(0, 0.8, light.shape))
    return np.repeat(np.clip(shown, 0, 255).astype(np.uint8)[..., None], 3, -1)


def _named(edges: list[np.ndarray], height: np.ndarray, thick: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """What the pixels of the working grid show, with a band that is ragged by a pixel, as masks are."""
    rows, column = slice(FINE // 2, None, FINE), np.arange(SIZE[0]) + 0.5
    height, thick = height[rows, None], thick[rows, None]
    first, last = (e[1][rows, None] / FINE + rng.integers(-1, 2) for e in (edges[0], edges[-1]))
    names = np.where(np.abs(height) < thick, 1, 0).repeat(SIZE[0], 1)
    names[(column > first) & (column < last) & (height > -thick)] = 2
    return names


def _strips(edges: list[np.ndarray], lights: list[np.ndarray]) -> np.ndarray:
    """(rows, columns) light of upright strips, exactly averaged over every pixel and over the moments: `edges` between them
    and `lights` in them, from left to right, (moments, rows) each."""
    border = np.arange(FINE * SIZE[0] + 1)
    total = lights[0][..., None] * border
    for edge, left, right in zip(edges, lights, lights[1:]):
        total = total + (right - left)[..., None] * np.clip(border - edge[..., None], 0, None)
    return np.diff(total.mean(0), axis=1)
