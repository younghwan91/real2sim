"""A made-up film of a car that drives into a wall under banks of lamps, with every part of its pictures known.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from functools import cached_property

import cv2
import numpy as np

from real2sim.contract import Camera, CameraProfile, Impact, Obstacle, Part, Quantity, Structure, geom
from real2sim.crash.hall import cover, facing, paint, response, room, shade

SIZE, FOCAL = (960, 704), 1250.0
SPEED, TOUCH, STRENGTH = 15.66, 0.0204, 20.0
CAMERA = CameraProfile(limit=[0.47, 0.93, 0.87], colors=[[1.1, -0.05, -0.05], [0, 1, 0], [-0.3, 0, 1.3]], psf_px=0.9,
                       shutter_s=0.001, curve=response.curve(0.0145))  # fmt: skip
RED, DARK, GLASS = np.array([0.16, 0.012, 0.012]), 0.02, 0.01
FLOOR, WALL = 1, 2


def _plate(corner, along, up, n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    k = np.arange(u.size).reshape(u.shape)
    nodes = np.array(corner) + u[..., None] * along + v[..., None] * up
    return nodes.reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


def car() -> Structure:
    """4.2 m long. The camera sees its right side: a door, a shoulder and a window that lean, and a roof."""
    lean = lambda high, degrees: [0, high * np.tan(np.radians(degrees)), high]
    made = [
        ("door", "paint", _plate([-4.2, -0.8, 0.3], [4.2, 0, 0], [0, 0, 0.42], 60, 6)),
        ("shoulder", "paint", _plate([-4.2, -0.8, 0.72], [4.2, 0, 0], lean(0.2, 28), 60, 3)),
        ("window", "glass", _plate([-3.4, -0.694, 0.92], [2.2, 0, 0], lean(0.42, 26), 30, 6)),
        ("roof", "bare", _plate([-3.4, -0.489, 1.34], [2.2, 0, 0], [0, 0.98, 0], 20, 8)),
        ("bonnet", "bare", _plate([-1.2, -0.694, 0.92], [1.2, 0, -0.1], [0, 1.4, 0], 10, 8)),
        ("trunk", "bare", _plate([-4.2, -0.694, 0.92], [0.8, 0, 0], [0, 1.4, 0], 8, 8)),
        ("left", "bare", _plate([-4.2, 0.8, 0.3], [4.2, 0, 0], [0, 0, 0.6], 40, 6)),
        ("below", "bare", _plate([-4.2, -0.8, 0.3], [4.2, 0, 0], [0, 1.6, 0], 40, 8)),
    ]
    starts = np.cumsum([0, *(len(nodes) for _, _, (nodes, _) in made)])
    nodes = np.concatenate([nodes for _, _, (nodes, _) in made])
    return Structure(
        nodes=nodes.astype(np.float32),
        node_ids=np.arange(len(nodes)) + 1,
        shells=np.concatenate([s + start for (_, _, (_, s)), start in zip(made, starts)]).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(s) for _, _, (_, s) in made]).astype(np.int32),
        solids=np.empty((0, 8), np.int32),
        solid_part=np.empty(0, np.int32),
        parts=[Part(i + 1, name, look, True, 0.001, 7890.0, 2e8, 20.0) for i, (name, look, _) in enumerate(made)],
    )


def told() -> Impact:
    at, face = np.eye(4), np.eye(4)
    at[:3, 3] = face[:3, 3] = 1.557, 6.17, 0.0
    return Impact(Quantity(SPEED, "m/s", 0.05, 0, 40, "measured", "a test"), at, Obstacle("wall", face.tolist(), [0.5, 2.143, 1.378], 0.6),
                  end_s=0.1, touch_s=Quantity(TOUCH, "s", 0.0002, 0, 1, "measured", "a test"))  # fmt: skip


def way() -> np.ndarray:
    """m that the car has gone in each picture, 0 at the first touch: it comes to rest within 0.2 m."""
    t = np.arange(60) / 1000 - TOUCH
    stop = 0.4 / SPEED
    return np.where(t < 0, SPEED * t, np.where(t < stop, SPEED * t - SPEED * t**2 / (2 * stop), 0.2))


class Film:
    def __init__(self) -> None:
        self.car, self.impact, self.way = car(), told(), way()
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0, 0, 1.5]
        K = np.array([[FOCAL, 0, 480], [0, FOCAL, 280], [0, 0, 1]])
        dist = np.array([-0.08, 0, 0, 0, 0])
        self.camera = Camera(size=SIZE, K=K, T_world_cam=pose, t=np.arange(len(self.way)) / 1000, dist=dist)
        self.table = copy.deepcopy(room.read("mga"))
        for bank in self.table["banks"]:  # the lamps hang elsewhere than the table says
            side = np.sign(bank["start"][1])
            if bank["name"].endswith(("low", "high")):
                bank["start"] = [bank["start"][0] + 0.03, bank["start"][1] + 0.12 * side, bank["start"][2] - 0.08]
                bank["up"] += 3.0
        self.table["floor"] |= {"glass": [-0.70, 0.69], "steel": [-1.16, 1.12]}  # and so do the strips
        self.frame = room.frame(self.impact.obstacle.T_world)
        self.panes = room.banks(self.table, self.frame, STRENGTH)
        self.hull = cover.Hull.of(self.car)
        self.chance = np.random.default_rng(5)
        self.flicker = 1 + 0.008 * np.sin(np.arange(len(self.way)) * 1.3)
        self.flicker /= self.flicker[:8].mean()

    @cached_property
    def places(self) -> tuple[np.ndarray, np.ndarray]:
        """(H, W, 3) the place in the hall that each pixel shows, in the world, and (H, W) on what: FLOOR, WALL, or 0."""
        wall, half = self.table["wall"], self.table["wall"]["width"] / 2
        planes = [(2, 0.0, {1: tuple(self.table["floor"]["curtains"])}), (0, 0.0, {1: (-half, half), 2: (wall["bottom"], wall["top"])})]  # fmt: skip
        shown = facing.places(self.camera, self.frame, planes)
        return geom.transform(self.frame, shown[..., :3]), shown[..., 3].astype(int)

    @cached_property
    def bare(self) -> np.ndarray:
        """(H, W, 3) scene light of the hall without the car."""
        surface = self.places[1]
        stains = cv2.GaussianBlur(self.chance.normal(0, 1, SIZE[::-1]).astype(np.float32), (0, 0), 14)
        stains = np.clip(0.55 + 0.32 * stains / stains.std(), 0.12, 1.1)
        light = np.full((*surface.shape, 3), DARK, np.float32)
        light[:, 640:] = 0.15  # a curtain that some light falls on
        stains[surface == FLOOR] *= self._strips[surface == FLOOR]
        for kind, up, albedo in ((FLOOR, [0, 0, 1.0], 0.55), (WALL, self.frame[:3, 0], 0.75)):
            at = surface == kind
            falls = self._on_grid(lambda some, up=up: shade.falling(self.panes, some, np.tile(up, (len(some), 1))), at)
            light[at] = (albedo * stains * falls / np.pi)[at][:, None]
        ways = facing.ways(self.camera)
        lamps = room.seen(
            self.panes, np.tile(self.camera.T()[:3, 3], (ways.size // 3, 1)), ways.reshape(-1, 3)
        ).reshape(ways.shape)
        behind = surface == 0
        light[behind] = np.maximum(light, lamps)[behind]
        return light

    @cached_property
    def _strips(self) -> np.ndarray:
        """(H, W) how much darker glass and steel are than concrete."""
        y = geom.transform(geom.invert(self.frame), self.places[0])[..., 1]
        glass, steel = (
            (y > low) & (y < high) for low, high in (self.table["floor"][name] for name in ("glass", "steel"))
        )
        return np.where(glass, 0.8, np.where(steel, 0.45, 1.0)).astype(np.float32)

    def _on_grid(self, value, at: np.ndarray, step: int = 8) -> np.ndarray:
        """(H, W) something that changes slowly, asked for at every so many pixels of `at`."""
        spots = np.s_[step // 2 :: step, step // 2 :: step]
        some, out = at[spots], np.ones(at[spots].shape, np.float32)
        out[some] = value(self.places[0][spots][some])
        near = cv2.dilate(np.where(some, out, 0), np.ones((3, 3)))
        return cv2.resize(np.where(some, out, near), SIZE, interpolation=cv2.INTER_LINEAR)

    def shaded(self, gone: float) -> np.ndarray:
        """(H, W) the share of the lamps' light that the car leaves floor and wall."""
        nodes, share = np.minimum(self._nodes(gone), [1.557, np.inf, np.inf]), np.ones(SIZE[::-1], np.float32)
        for kind, up in ((FLOOR, [0, 0, 1.0]), (WALL, self.frame[:3, 0])):
            at = self.places[1] == kind
            left = lambda some, up=up: np.divide(
                *shade.arriving(self.panes, some, np.tile(up, (len(some), 1)), nodes, self.hull.faces)
            )
            share[at] = self._on_grid(left, at, 16)[at]
        return share

    def _nodes(self, gone: float) -> np.ndarray:
        before = self.impact.before(self.car, min(gone, 0) / SPEED)[self.hull.nodes]
        return before + [max(gone, 0), 0, 0]

    def picture(self, f: int, share: np.ndarray) -> np.ndarray:
        """(H, W, 3) scene light. A car that has gone on after the touch is that at the touch, seen by a camera so far behind."""
        gone = float(self.way[f])
        after = np.array([max(gone, 0), 0, 0])
        pose = self.camera.T().copy()
        pose[:3, 3] -= after
        eye = replace(self.camera, T_world_cam=pose)
        light = self.bare * share[..., None]
        on = cover.view(self.camera, self._nodes(gone), self.hull.faces).face >= 0
        body = np.where(on[..., None], 0.03, np.zeros(3)).astype(np.float32)
        mirror = paint.mirror(eye, self.car, self.impact, self.hull, TOUCH + min(gone, 0) / SPEED)
        x, _, z = (mirror.place - [1.557 + min(gone, 0), 6.17, 0]).T
        marks = (np.floor(x / 0.09) + np.floor(z / 0.07)).astype(int) % 2 == 0
        marks &= (mirror.part == 0) & (x < -2.4)
        color = np.where((mirror.part == 2)[:, None], GLASS, np.where(marks[:, None], 0.5, RED))
        body[mirror.at] = color + mirror.share[:, None] * room.seen(self.panes, mirror.place + after, mirror.way)
        ends = max(f - 1, 0), min(f + 1, len(self.way) - 1)
        run = (self.way[ends[1]] - self.way[ends[0]]) / (ends[1] - ends[0]) * FOCAL / (6.17 - 0.8)  # px a picture
        smear = lambda image: _smeared(image, abs(run) * CAMERA.shutter_s * 1000)
        return light * (1 - smear(on.astype(np.float32))[..., None]) + smear(body)

    def film(self) -> np.ndarray:
        some = np.linspace(self.way.min(), self.way.max(), 7)
        shades, pictures = [self.shaded(gone) for gone in some], []
        for f, gain in enumerate(self.flicker):
            at = np.interp(self.way[f], some, np.arange(7))
            one, rest = min(int(at), 5), at - min(int(at), 5)
            share = shades[one] * (1 - rest) + shades[one + 1] * rest
            light = np.minimum(self.picture(f, share) * gain, CAMERA.limit).astype(np.float32)
            levels = 255 * CAMERA.to_display(cv2.GaussianBlur(light, (0, 0), CAMERA.psf_px))
            pictures.append(np.clip(levels + self.chance.normal(0, 0.7, levels.shape), 0, 255).round().astype(np.uint8))
        return np.array(pictures)


def _smeared(image: np.ndarray, width: float) -> np.ndarray:
    """The mean over a way of `width` px along x."""
    reach = int(np.ceil(width / 2 + 0.5))
    kernel = np.clip(width / 2 + 0.5 - np.abs(np.arange(-reach, reach + 1)), 0, 1).astype(np.float32)
    return cv2.filter2D(image, -1, (kernel / kernel.sum())[None])
