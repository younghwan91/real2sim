"""A sheet and a ball that bend as they are told, filmed by a known camera: the truth for point tracks.

    film = Film(seed=3)
    film.frames                                 # (F, H, W, 3) uint8
    film.masks["sheet"]                         # (F, H, W) bool, visible pixels; also `ball`, and `card`, which never moves
    path, shown = film.follow("ball", uv, 0)    # what lies at these places of frame 0: (F, N, 2) px and (F, N) bool
    inputs = film.save(folder)                  # the same as `clip` and `masks`

Numpy only. A frame is the mean of sub-images at even times of its exposure, each with its own place in the pixel. For every pixel
of a sub-image its ray is met with the thing itself, so the print lies where `follow` says. A bar passes in front of everything,
light from one side makes a place darker as it turns away, and every frame has noise of its own. A corner of the sheet is plain:
nothing can be held there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from real2sim.contract import Camera, Clip, Masks, ObjectInfo, geom, media

SIZE, FRAMES, FPS, SHUTTER = (384, 216), 60, 30, 0.015
SUB = 5  # sub-images of a frame
REST = 0.2  # s in which everything stands still, before the bar comes
CLOSE = 2e-6  # m, a thousandth of a pixel: how well a ray has to meet the sheet

Print = np.ndarray  # (h, w, 3) linear light, as seen under the full sun


class Film:
    def __init__(
        self,
        seed: int = 0,
        size: tuple[int, int] = SIZE,
        frames: int = FRAMES,
        noise: float = 1.5,
        plain: tuple[str, ...] = (),
        prints: dict[str, Print] | None = None,
    ) -> None:
        """`noise` in grey levels; `plain` names things without a print, `prints` gives some of them one."""
        rng = np.random.default_rng(seed)
        self.t = np.arange(frames) / FPS
        focal, eye = 1.25 * size[0], np.array([0.02, -1.0, 0.22])
        K = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])
        self.camera = Camera(size, K, geom.look_at(eye, (0, 0, 0)), self.t)
        self.eye = eye.astype(np.float32)
        look = {"card": _woven(rng), "sheet": _woven(rng, corner=True), "ball": _dyed(rng)}
        look |= {name: np.full((8, 8, 3), 0.4, np.float32) for name in plain} | (prints or {})
        self.things = {  # the later one is in front
            "card": Sheet(look["card"], (0.21, 0.08, 0.135), (0.075, 0.05)),
            "sheet": Sheet(look["sheet"], (-0.17, 0.0, 0.0), (0.17, 0.13), Wave(rng)),
            "ball": Ball(look["ball"], (0.18, -0.02, -0.08), 0.075, rng),
        }
        self.bar = Bar(rng, size)
        sun = rng.normal([0.5, -1.0, 0.8], 0.15)
        self.sun = (sun / np.linalg.norm(sun)).astype(np.float32)
        wall = 0.32 + 0.03 * _rough(rng, size[::-1], size[0] / 60)[..., None] * np.array([1.0, 0.9, 0.8])
        self.frames, self.masks = self._shoot(rng, wall.astype(np.float32), noise)

    def follow(self, name: str, uv: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
        """Path (F, N, 2) in pixels of what lies at `uv` (N, 2) in a frame, NaN where that is not this thing; and in which
        frames it shows: in the picture, turned to the camera, with nothing in front of it while the shutter is open."""
        thing, uv = self.things[name], np.asarray(uv, float)
        q, on = thing.meet(self.eye, self._rays(uv), self.t[start])
        path, shown = np.empty((len(self.t), len(uv), 2)), np.empty((len(self.t), len(uv)), bool)
        in_front = list(self.things.values())[list(self.things).index(name) + 1 :]
        for f, t in enumerate(self.t):
            path[f] = self.camera.project(thing.place(q, t))[0]
            shown[f] = thing.faces(q, self.eye, t) & ((path[f] >= 0) & (path[f] <= self.camera.size)).all(-1)
            for other in in_front:
                shown[f] &= ~other.meet(self.eye, self._rays(path[f]), t)[1]
            for moment in np.linspace(-0.5, 0.5, 5) * SHUTTER:
                shown[f] &= ~self.bar.covers(path[f][:, 0], path[f][:, 1], t + moment)
        path[:, ~on], shown[:, ~on] = np.nan, False
        return path, shown

    def save(self, folder: Path) -> dict[str, Path]:
        """`clip` as a compressed video and the true `masks`."""
        folder.mkdir(parents=True, exist_ok=True)
        media.write_video(folder / "film.mp4", self.frames, FPS)
        clip = Clip(folder / "film.mp4", self.camera.size, self.t, static_camera=True, exposure_s=SHUTTER)
        roles = {"card": "static"}
        objects = [ObjectInfo(name, f"printed {name}", roles.get(name, "dynamic")) for name in self.things]
        bits = {name: Masks.pack(mask) for name, mask in self.masks.items()}
        masks = Masks(objects, self.camera.size, np.arange(len(self.t)), bits)
        return {"clip": clip.save(folder / "clip"), "masks": masks.save(folder / "masks")}

    def _rays(self, uv: np.ndarray) -> np.ndarray:
        """(..., 3) directions in the world through places in the picture."""
        K, T = self.camera.K, self.camera.T_world_cam
        flat = (uv - K[:2, 2]) / K[[0, 1], [0, 1]]
        return flat @ T[:3, :2].T + T[:3, 2]

    def _shoot(
        self, rng: np.random.Generator, wall: np.ndarray, noise: float
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        height, width = wall.shape[:2]
        jitter = (np.arange(SUB)[:, None] + 0.5) * [0.618034, 0.754878] % 1
        jitter -= jitter.mean(0)  # together they shift no edge
        grid = np.stack(np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5), -1)
        rays = [self._rays(grid + shift).astype(np.float32) for shift in jitter]
        frames = np.empty((len(self.t), *wall.shape), np.uint8)
        masks = {name: np.empty((len(self.t), height, width), bool) for name in self.things}
        for f, t in enumerate(self.t):
            if f == 0 or t + SHUTTER / 2 > REST:
                light, share = self._expose(t, wall, grid, jitter, rays)
            shown = geom.linear_to_srgb(light) * 255 + rng.normal(0, noise, light.shape)
            frames[f] = np.clip(np.round(shown), 0, 255)
            for n, name in enumerate(masks):
                masks[name][f] = share[n] > 0.5
        return frames, masks

    def _expose(self, t: float, wall: np.ndarray, grid: np.ndarray, jitter: np.ndarray, rays: list) -> tuple:
        """The mean light (H, W, 3) of a frame and the share of each pixel that each thing takes."""
        light, share = np.zeros_like(wall), np.zeros((len(self.things), *wall.shape[:2]), np.float32)
        parts, shades = [], []
        for thing in self.things.values():
            parts.append(self._window(thing, t))
            facing = thing.normal(thing.meet(self.eye, rays[0][parts[-1]], t)[0], t) @ self.sun
            shades.append(0.35 + 0.65 * np.clip(facing, 0, 1)[..., None])
        for k, moment in enumerate(t + ((np.arange(SUB) + 0.5) / SUB - 0.5) * SHUTTER):
            picture, label = wall.copy(), np.zeros(wall.shape[:2], np.int8)
            for n, thing in enumerate(self.things.values()):
                q, on = thing.meet(self.eye, rays[k][parts[n]], moment)
                picture[parts[n]][on] = thing.color(q[on]) * shades[n][on]
                label[parts[n]][on] = n + 1
            bar = self.bar.covers(grid[..., 0] + jitter[k, 0], grid[..., 1] + jitter[k, 1], moment)
            picture[bar], label[bar] = (0.05, 0.05, 0.06), 0
            light += picture / SUB
            share += (label == np.arange(1, len(share) + 1)[:, None, None]) / np.float32(SUB)
        return light, share

    def _window(self, thing: Sheet | Ball, t: float) -> tuple[slice, slice]:
        """The part of the picture that shows the thing while the shutter is open."""
        ends = [thing.place(thing.outline(), t + way * SHUTTER / 2) for way in (-1, 1)]
        uv = self.camera.project(np.concatenate(ends))[0]
        low, high = np.floor(uv.min(0)).astype(int) - 2, np.ceil(uv.max(0)).astype(int) + 2
        x0, y0, x1, y1 = np.clip([*low, *high], 0, [*self.camera.size] * 2)
        return np.s_[y0:y1, x0:x1]


def _ramp(t: float) -> float:
    """0 while everything stands still, then smoothly to 1 within half a second."""
    x = np.clip((t - REST) / 0.5, 0, 1)
    return x * x * (3 - 2 * x)


class Wave:
    """What a sheet does that hangs from its upper edge: it swings sideways, and a wave runs along it that grows downwards."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.size = rng.uniform([0.025, 0.03, 0.006], [0.045, 0.045, 0.012]).tolist()  # m: right, to the camera, up
        self.length, self.phase = float(rng.uniform(0.28, 0.38)), float(rng.uniform(0, 2 * np.pi))
        self.rate = (2 * np.pi * rng.uniform(0.6, 1.0, 2)).tolist()  # rad/s

    def __call__(self, right: np.ndarray, low: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far a place is moved along x, y and z, in m. `low` is 0 at the upper edge and 1 at the lower one."""
        run = right * (2 * np.pi / self.length) + float(self.phase - self.rate[0] * t)
        swing, low = float(np.sin(self.rate[1] * (t - REST))), low * float(_ramp(t))
        return low * (swing * self.size[0]), low * np.sin(run) * self.size[1], low * np.cos(run) * self.size[2]


class Sheet:
    """Flat at rest, upright, seen from the front. A place on it is (right, up) in metres from its middle."""

    def __init__(self, look: Print, middle: tuple, half: tuple, wave: Wave | None = None) -> None:
        self.look, self.middle, self.half, self.wave = look, middle, half, wave

    def outline(self) -> np.ndarray:
        side = np.linspace(-1, 1, 25)
        return np.stack(np.meshgrid(side, side), -1).reshape(-1, 2) * self.half

    def _shift(self, q: np.ndarray, t: float) -> tuple:
        return self.wave(q[..., 0], 0.5 - q[..., 1] / (2 * self.half[1]), t) if self.wave else (0.0, 0.0, 0.0)

    def place(self, q: np.ndarray, t: float) -> np.ndarray:
        """(..., 3) in the world."""
        x, y, z = self._shift(q, t)
        at = q[..., 0] + x + self.middle[0], y + self.middle[1], q[..., 1] + z + self.middle[2]
        return np.stack(np.broadcast_arrays(*at), -1)

    def meet(self, eye: np.ndarray, rays: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The place on the sheet that every ray meets, and whether it is within the edges."""
        q, step = np.zeros((*rays.shape[:-1], 2), rays.dtype), np.inf
        side, up = rays[..., 0] / rays[..., 1], rays[..., 2] / rays[..., 1]
        while step > CLOSE:  # the sheet bends gently, so that each round leaves less than half of the error
            x, y, z = self._shift(q, t)
            reach = y + (self.middle[1] - float(eye[1]))
            new = np.stack(
                [
                    reach * side + (float(eye[0]) - self.middle[0]) - x,
                    reach * up + (float(eye[2]) - self.middle[2]) - z,
                ],
                -1,
            )
            step, q = np.abs(new - q).max(initial=0), new
        return q, (np.abs(q[..., 0]) <= self.half[0]) & (np.abs(q[..., 1]) <= self.half[1])

    def normal(self, q: np.ndarray, t: float) -> np.ndarray:
        h = 1e-3
        right, up = (
            self.place(q + np.array(step, q.dtype), t) - self.place(q - np.array(step, q.dtype), t)
            for step in ((h, 0), (0, h))
        )
        across = np.cross(right, up)
        return across / np.linalg.norm(across, axis=-1, keepdims=True)

    def faces(self, q: np.ndarray, eye: np.ndarray, t: float) -> np.ndarray:
        return np.ones(q.shape[:-1], bool)

    def color(self, q: np.ndarray) -> np.ndarray:
        return _look_up(self.look, q[..., 0] / (2 * self.half[0]) + 0.5, 0.5 - q[..., 1] / (2 * self.half[1]))


class Ball:
    """Hops, turns and is squashed along the vertical without losing volume. A place on it is its direction at rest."""

    def __init__(self, look: Print, middle: tuple, radius: float, rng: np.random.Generator) -> None:
        self.look, self.middle, self.radius = look, np.array(middle), radius
        self.hop, self.turn = rng.uniform([0.02, 0.015], [0.04, 0.03]), rng.normal([0.2, 0.3, 0.8], 0.2)
        self.rate, self.squash = 2 * np.pi * rng.uniform([0.6, 1.0], [0.9, 1.5]), rng.uniform(0.12, 0.2)

    def outline(self) -> np.ndarray:
        n = np.random.default_rng(0).normal(size=(400, 3))
        return 1.08 * n / np.linalg.norm(n, axis=-1, keepdims=True)

    def _pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Where its middle is, and the matrix that takes a direction to a place around it."""
        since, on = t - REST, _ramp(t)
        side, up = self.hop * [np.sin(self.rate[0] * since), (1 - np.cos(self.rate[1] * since))]
        tall = np.exp(on * self.squash * np.sin(self.rate[1] * since))
        turned = geom.quat_to_mat(geom.rotvec_to_quat(self.turn * on * max(since, 0)))
        return self.middle + on * np.array([side, 0, up]), self.radius * np.array([tall**-0.5, tall**-0.5, tall])[
            :, None
        ] * turned

    def place(self, q: np.ndarray, t: float) -> np.ndarray:
        middle, stretch = self._pose(t)
        return middle + q @ stretch.T

    def meet(self, eye: np.ndarray, rays: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        middle, stretch = self._pose(t)
        back = np.linalg.inv(stretch)  # to where the ball is round and its radius is 1
        start, along = (back @ (eye - middle)).astype(rays.dtype), rays @ back.T.astype(rays.dtype)
        a, b, c = (along**2).sum(-1), along @ start, start @ start - 1
        under = b * b - a * c
        reach = (-b - np.sqrt(np.maximum(under, 0))) / a
        return start + reach[..., None] * along, under > 0

    def normal(self, q: np.ndarray, t: float) -> np.ndarray:
        out = q @ np.linalg.inv(self._pose(t)[1]).astype(q.dtype)
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    def faces(self, q: np.ndarray, eye: np.ndarray, t: float) -> np.ndarray:
        """Not at the very rim, where a pixel covers more and more of the ball."""
        view = eye - self.place(q, t)
        return (self.normal(q, t) * view).sum(-1) > 0.15 * np.linalg.norm(view, axis=-1)

    def color(self, q: np.ndarray) -> np.ndarray:
        around, down = np.arctan2(q[..., 1], q[..., 0]) / (2 * np.pi), np.arccos(np.clip(q[..., 2], -1, 1)) / np.pi
        return _look_up(self.look, around % 1, down)


class Bar:
    """Upright, a little slanted, close to the camera; it crosses the picture once."""

    def __init__(self, rng: np.random.Generator, size: tuple[int, int]) -> None:
        self.half, self.slant = 0.024 * size[0], rng.uniform(-0.3, 0.3)
        self.middle, self.way = np.array(size) / 2, rng.choice([-1, 1]) * (0.5 + 0.15) * size[0]

    def covers(self, x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        at = self.middle[0] + self.way * (2 * (t - REST) / 1.7 - 1)
        return np.abs(x - at - self.slant * (y - self.middle[1])) < self.half


# --- prints ----------------------------------------------------------------------------------------


def _rough(rng: np.random.Generator, shape: tuple[int, int], blur: float) -> np.ndarray:
    """Soft random patches with mean 0 and deviation 1 that go on at the opposite border."""
    rows, cols = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
    wave = np.fft.rfft2(rng.normal(size=shape)) * np.exp(-2 * (np.pi * blur) ** 2 * (rows**2 + cols**2))
    wave[0, 0] = 0
    made = np.fft.irfft2(wave, shape)
    return (made / made.std()).astype(np.float32)


def _patches(parts: list[np.ndarray], colors: list[tuple[float, float, float]], sharp: float = 4.0) -> Print:
    """Patches of colour over the first one, each where its part is high, with soft borders."""
    made = np.broadcast_to(np.array(colors[0]), (*parts[0].shape, 3)).copy()
    for part, color in zip(parts, colors[1:]):
        share = 1 / (1 + np.exp(-sharp * (part - 0.6)))[..., None]
        made += share * (np.array(color) - made)
    return made.astype(np.float32)


def _woven(rng: np.random.Generator, corner: bool = False) -> Print:
    """Printed cloth with a weave; `corner` leaves its lower right part plain."""
    shape = (480, 640)
    parts = [_rough(rng, shape, blur) for blur in (14, 14, 9)]
    if corner:
        y, x = np.mgrid[0:1:480j, 0:1:640j]
        bare = 1 / (1 + np.exp(-40 * np.minimum(x - 0.62, y - 0.55)))
        parts = [part - 9 * bare for part in parts]
    made = _patches(parts, [(0.62, 0.56, 0.44), (0.5, 0.07, 0.05), (0.05, 0.12, 0.3), (0.03, 0.03, 0.03)])
    thread = np.sin(np.arange(480) * 2 * np.pi / 15)[:, None] * np.sin(np.arange(640) * 2 * np.pi / 15)
    return (made * (1 + 0.03 * thread[..., None])).astype(np.float32)


def _dyed(rng: np.random.Generator) -> Print:
    """A map of the ball, around x down, with patches as large at its ends as at its middle."""
    down, around = np.meshgrid(
        (np.arange(256) + 0.5) / 256 * np.pi, (np.arange(512) + 0.5) / 512 * 2 * np.pi, indexing="ij"
    )
    out = np.stack([np.sin(down) * np.cos(around), np.sin(down) * np.sin(around), np.cos(down)], -1)
    parts = []
    for _ in range(3):
        waves = rng.normal(0, 6.0, (30, 3))
        parts.append(np.cos(out @ waves.T + rng.uniform(0, 2 * np.pi, 30)).sum(-1) / np.sqrt(15))
    return _patches(parts, [(0.6, 0.5, 0.1), (0.04, 0.2, 0.1), (0.55, 0.08, 0.04), (0.65, 0.65, 0.62)])


def _look_up(look: Print, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Colours at (0..1, 0..1) of a print, linear between its points."""
    height, width = look.shape[:2]
    x, y = x * width - 0.5, y * height - 0.5
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = (x - left)[..., None], (y - top)[..., None]
    rows, cols = np.clip([top, top + 1], 0, height - 1), np.array([left, left + 1]) % width
    upper = look[rows[0], cols[0]] * (1 - a) + look[rows[0], cols[1]] * a
    lower = look[rows[1], cols[0]] * (1 - a) + look[rows[1], cols[1]] * a
    return upper * (1 - b) + lower * b
