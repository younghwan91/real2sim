"""A pillow under a weight that a hand lets down, in formulas: every true artifact, a drawn film, and an "engine" that answers as an
engine does. Its pillow moves as in the first soft clip: the front hardly moves at first, then it rises and is drawn towards the weight.

It is no physics. It is a world whose truth is known, to test measures on.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from real2sim.contract import (
    Asset,
    Assets,
    Camera,
    Clip,
    Masks,
    Params,
    Poses,
    Rollout,
    Scene,
    Shape,
    Tracks,
    geom,
    media,
    mesh,
)
from real2sim.contract.artifacts import ObjectInfo, Quantity, Soft
from real2sim.evaluate import drawn
from real2sim.scene.build import scene as build

FRAMES, FPS, SIZE = 240, 30.0, (1280, 720)
HALF, TOP = np.array([0.33, 0.22, 0.10]), 0.20  # m
MIDDLE, AXIS = np.array([-0.28, 1.10, 0.10]), np.array([-0.15, 1.10])  # of the pillow, and where the weight comes down
RADIUS, MASS, G = 0.074, 13.6, 9.81
LANDS = TOP + RADIUS + 0.012  # m, the height of the weight when it touches
ROPE_FRAMES = [60, 84]
SPEED, TOUCH, DEPTH = 0.0905, 89.0 / FPS, 0.122  # m/s, s, m: the film's sinking at the end
SHARE = 0.68  # of the weight, what the hand of the film still carries at the end


def camera(turned: float = 0.0) -> Camera:
    """The main view, or one that has walked around the pillow by so many deg."""
    pitch, away = np.radians(11.0), 1.02
    yaw = np.radians(turned)
    ahead = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(ahead, right), ahead], 1)
    T[:3, 3] = np.array([0.0, 1.10, 0.10]) - ahead * away
    K = np.array([[1070.0, 0, 640], [0, 1070, 360], [0, 0, 1]])
    return Camera(SIZE, K, T, np.arange(FRAMES) / FPS, metric=True, scale_anchor="known_size", scale_sigma=0.02)


def body(cells: tuple[int, int, int] = (9, 7, 5)) -> tuple[np.ndarray, np.ndarray]:
    """Nodes in the world and tetrahedra of a cushion: a grid pressed into |x|^3 + |y|^3 + |z|^2.2 = 1."""
    grid = np.stack(np.meshgrid(*(np.linspace(-1, 1, n) for n in cells), indexing="ij"), -1).reshape(-1, 3)
    number = np.arange(len(grid)).reshape(cells)
    tets = []
    for corner in itertools.product(*(range(n - 1) for n in cells)):
        for order in itertools.permutations(range(3)):
            at, way = np.zeros(3, int), []
            for step in (None, *order):
                if step is not None:
                    at[step] = 1
                way.append(number[tuple(corner[k] + (1 - at[k] if corner[k] % 2 else at[k]) for k in range(3))])
            tets.append(way)
    nodes, tets = _cushion(grid), np.array(tets)
    turned = mesh.sizes(nodes, tets) < 0
    tets[turned] = tets[turned][:, [0, 2, 1, 3]]
    return nodes, tets


def _cushion(x: np.ndarray) -> np.ndarray:
    size = np.abs(x).max(1)
    way = x / np.maximum(size, 1e-9)[:, None]
    low, high = np.zeros(len(x)), np.ones(len(x))
    for _ in range(40):
        middle = (low + high) / 2
        a = np.abs(middle[:, None] * way)
        outside = a[:, 0] ** 3 + a[:, 1] ** 3 + a[:, 2] ** 2.2 > 1
        low, high = np.where(outside, low, middle), np.where(outside, middle, high)
    return way * (low * size)[:, None] * HALF + MIDDLE


def skin(rows: int = 28, around: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The drawn mesh: vertices, triangles, and which triangles are the cord around its middle."""
    up = np.sort(np.r_[np.sin(np.linspace(-1, 1, rows) * np.pi / 2), -0.022, 0.022])
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    z, a = np.meshgrid(up, turn, indexing="ij")
    flat = np.sqrt(np.maximum(1 - z**2, 0))
    ring = np.stack([flat * np.cos(a), flat * np.sin(a), z], -1).reshape(-1, 3)
    size = np.abs(ring).max(1, keepdims=True)
    vertices = _cushion(ring / size)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(len(up) - 1), np.arange(around), indexing="ij"))
    k = (j + 1) % around
    a, b, c, d = i * around + j, i * around + k, (i + 1) * around + k, (i + 1) * around + j
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return vertices, faces, np.tile(np.abs((up[i] + up[i + 1]) / 2) < 0.02, 2)


def _obj(path: Path, vertices: np.ndarray, parts: dict[str, np.ndarray]) -> None:
    lines = [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in vertices] + ["vt 0 0", "vt 1 0", "vt 0 1"]
    for name, faces in parts.items():
        lines += [f"usemtl {name}", *(f"f {a}/1 {b}/2 {c}/3" for a, b, c in faces + 1)]
    path.write_text("\n".join(lines) + "\n")


@dataclass(frozen=True)
class Law:
    """What the cushion does under the weight. The first values are the truth of the film."""

    young: float = 1.0
    cover: float = 1.0
    power: float = 3.2  # of the depth, with which the force grows
    late: float = 5.0  # power with which the front follows the depth: half of its way lies in the last 14 %
    wide: float = 0.2  # m, of the dent
    pull: float = 0.12  # of the rise, how far the front is drawn towards the weight, 30 cm from it
    aside: float = 0.0  # m, the dent lies so far to the right
    sag: float = 0.0  # m, that the pillow goes down before anything touches it
    swing: float = 0.0  # m, that the weight bounces when it has arrived

    def carries(self, depth: float) -> float:
        """N"""
        return (self.young * (0.7 + 0.3 * self.cover)) * MASS * G * (1 - SHARE) * (depth / DEPTH) ** self.power

    def moved(self, x: np.ndarray, depth: float) -> np.ndarray:
        away = x[:, :2] - AXIS - [self.aside, 0]
        near = np.exp(-(away**2).sum(1) / self.wide**2)
        rise = DEPTH * (np.clip(depth, 0, None) / DEPTH) ** self.late if self.cover > 0 else 0.0
        out = np.zeros_like(x)
        out[:, 2] = (-depth * near + (0.5 * rise - 0.12 * depth * (self.cover == 0)) * (1 - near)) * x[:, 2] / TOP
        out[:, 2] -= (
            0.0025 * (1 - np.exp(-np.clip(depth, 0, None) / 0.004)) * x[:, 2] / TOP
        )  # all of it gives way at first
        out[:, :2] = -self.pull * rise * away / 0.3 * (1 - near)[:, None]
        return out


@dataclass
class World:
    folder: Path
    law: Law = field(default_factory=Law)
    loose: bool = False  # the cover is a cloth of its own: it lies on the filling, and what is seen hangs on it

    @cached_property
    def camera(self) -> Camera:
        return camera()

    @cached_property
    def assets(self) -> Assets:
        meshes = self.folder / "meshes"
        meshes.mkdir(parents=True, exist_ok=True)
        nodes, cells = body()
        middle = mesh.middle(nodes, cells)
        used, cloth = np.unique(mesh.surface(cells), return_inverse=True)
        carrier = nodes[used] if self.loose else nodes
        vertices, faces, cord = skin()
        on, weights = mesh.hang(vertices - middle, carrier - middle)
        vertices = mesh.carry(carrier - middle, on, weights)
        _obj(meshes / "pillow.obj", vertices, {"cloth": faces[~cord], "piping": faces[cord]})
        ball = mesh.sphere(RADIUS, 400)
        _obj(meshes / "kettlebell.obj", ball.vertices, {"coat": ball.faces})
        strip = np.array([[-0.012, 0, 0], [0.012, 0, 0], [0.012, 0, 1], [-0.012, 0, 1]]) * [1, 1, 0.8]
        _obj(meshes / "strap.obj", strip, {"strap": np.array([[0, 1, 2], [0, 2, 3]])})
        volume = 4 / 3 * np.pi * RADIUS**3
        items = [
            Asset("pillow", "dynamic", [], "pillow.obj", float(mesh.sizes(nodes, cells).sum()), [0.02] * 3, surface="cotton",
                  soft=Soft("solid", 0.0005, "pillow", cover="loose" if self.loose else "tied")),
            Asset("kettlebell", "dynamic", [Shape("sphere", [RADIUS])], "kettlebell.obj", volume, [0.0022] * 3, surface="iron"),
            Asset("strap", "drawn", [], "strap.obj", 0.0, [0.0] * 3),
        ]  # fmt: skip
        made = Assets(items, meshes, True, nodes={"pillow": nodes - middle}, cells={"pillow": cells},
                      follow_nodes={"pillow": on}, follow_weights={"pillow": weights},
                      cover_nodes={"pillow": carrier - middle} if self.loose else {},
                      cover_faces={"pillow": cloth.reshape(-1, 3)} if self.loose else {})  # fmt: skip
        self._middle = middle
        return made

    @cached_property
    def scene(self) -> Scene:
        """Built from the poses before the contact, by the module that does it for real clips."""
        return build(self.camera, self.assets, self.poses, self.folder, 0.0, 240.0, 60.0, None, ROPE_FRAMES, 0.8, 1.0)[
            0
        ]

    @cached_property
    def params(self) -> Params:
        volume = self.assets.get("kettlebell").volume
        given = {
            "/objects/kettlebell:density": (MASS / volume, "kg/m^3"),
            "/materials/pillow:young": (1.0, "Pa"),
            "/materials/pillow:poisson": (0.1, "1"),
            "/materials/pillow:cover": (1.0, "N/m"),
            "/ropes/strap:let_go": (SHARE, "1"),
        }
        return Params({k: Quantity(v, unit, 0.0, 0.0, 1e6, "truth", "mock") for k, (v, unit) in given.items()})

    def run(
        self, law: Law | None = None, let_go: float = SHARE, late: int = 0, speed: float = 1.0, steady: bool = True,
        scene: Scene | None = None,
    ) -> Rollout:  # fmt: skip
        """The hand, the weight, which is as heavy to stop as it is, and a cushion without inertia. The hand of a simulation keeps the rule of the contract; a
        person's hand is not `steady`: for the last 14 % it takes 3.7 s. After the contact it is `speed` times as fast."""
        law, scene = law or self.law, scene or self.scene
        rope, first = replace(scene.ropes[0], let_go=let_go), scene.pos0["kettlebell"]
        step = 1 / scene.record_hz
        t = scene.t0 + np.arange(round(scene.duration * scene.record_hz) + 1) * step
        up = np.array([0, 0, SPEED * late / FPS])  # what starts higher comes later
        above, top = scene.held(rope) - first, rope.upper(scene.t0)
        long = top - above - first
        tops, places, shares = np.empty((len(t), 3)), np.empty((len(t), 3)), np.empty(len(t))
        touch = None
        for k, now in enumerate(t):
            tops[k], places[k] = top + up, top - long - above + up
            depth = LANDS - places[k, 2]
            touch = float(now) if touch is None and depth >= 0 else touch
            faster = (places[k] - 2 * places[k - 1] + places[k - 2])[2] / step**2 if k > 1 and steady else 0.0
            shares[k] = max(1 + faster / G - law.carries(max(depth, 0.0)) / (MASS * G), 0.0)
            after = rope.next(top, float(now), step, float(shares[max(k - 23, 0) : k + 1].mean()), touch is None)
            if touch is not None and not steady:
                pace = SPEED * np.clip((shares[k] - SHARE) / 0.02, 0, 1) * (1.0 if depth < 0.86 * DEPTH else 0.052)
                after = top - [0, 0, pace * step]
            top = top + (after - top) * (speed if touch is not None else 1.0)
        depth = np.maximum(LANDS - places[:, 2], 0)
        if law.swing:
            there = int(np.argmax(depth > 0.95 * depth[-1]))
            since = t[there:] - t[there]
            swing = law.swing * np.exp(-since / 0.3) * np.sin(12 * since)
            depth[there:] -= swing
            places[there:, 2] += swing
        places[:, 0] += law.aside
        x0, every = scene.soft0["pillow"], slice(None, None, 4)

        def bent(start: np.ndarray) -> np.ndarray:
            out = np.stack([start + law.moved(start, d) for d in depth[every]])
            out[..., 2] -= law.sag * np.clip(t[every] / 0.5, 0, 1)[:, None] * start[:, 2] / TOP
            return out.astype(np.float32)

        quat = np.tile(scene.quat0["kettlebell"], (len(t), 1))
        met = [] if touch is None else [{"t": touch, "a": "kettlebell", "b": "pillow"}]
        return Rollout(
            t, {"kettlebell": places}, {"kettlebell": quat}, np.zeros(len(t)), met, "analytic@1",
            soft_t=t[every], soft={"pillow": bent(x0)}, cover={i: bent(x) for i, x in scene.cover0.items()},
            unloaded={"pillow": x0}, squeeze=np.full(len(t), 0.3),
            rope_top={"strap": tops}, rope_low={"strap": places + above}, rope_pull={"strap": shares * MASS * G},
        )  # fmt: skip

    # --- the film ----------------------------------------------------------------------------------

    @cached_property
    def truth(self) -> Rollout:
        return self.run(steady=False)

    def picture(self, rollout: Rollout, t: float, eye: Camera | None = None) -> tuple[np.ndarray, np.ndarray]:
        """What the camera sees, and which thing (1 cloth, 2 cord, 3 weight, 4 strap) in every pixel."""
        eye, things, light = eye or self.camera, [], []
        for number, i in ((1, "pillow"), (3, "kettlebell"), (4, "strap")):
            shape = mesh.read_obj(self.assets.visual_path(i))
            if i == "pillow":
                placed = rollout.surface(self.assets, i, t)
                number = np.where(drawn.groups(self.assets.visual_path(i)) == "piping", 2, 1)
            else:
                pos, quat = rollout.at(i, t)
                placed, number = shape.vertices @ geom.quat_to_mat(quat).T + pos, np.full(len(shape.faces), number)
            corners = placed[shape.faces]
            normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            shade = 0.55 + 0.45 * np.clip(normal @ [-0.5, -0.6, 0.62], 0, 1)
            level = np.select([number == 1, number == 2, number == 3], [190.0, 22.0, 14.0], 18.0) * shade
            things.append((placed, shape.faces, number))
            light.append((placed, shape.faces, np.clip(level, 1, 250).astype(int)))
        shows, levels = drawn.show(things, eye, 2), drawn.show(light, eye, 2)
        levels = np.where(shows == 0, 145, levels).astype(np.float32)
        levels = cv2.GaussianBlur(cv2.resize(levels, SIZE, interpolation=cv2.INTER_AREA), (0, 0), 0.6)
        return np.repeat(np.round(levels)[..., None], 3, 2).astype(np.uint8), shows[::2, ::2]

    @cached_property
    def drawn_frames(self) -> set[int]:
        """The frames that a measure looks at: around the contact, at a quarter, half and three quarters of the depth, the last that a
        fit may see, and the end. Drawing takes a third of a second; every other frame repeats the one before it."""
        z = self.truth.at("kettlebell", self.camera.t)[0][:, 2]
        sunk = z[89] - z
        shares = [int(np.argmax(sunk >= share * sunk[-6:].mean())) for share in (0.25, 0.5, 0.75)]
        near = [n + k for n in shares for k in (-1, 0, 1)]
        return {0, *range(87, 95), *near, 130, *range(FRAMES - 6, FRAMES)}

    def film(self, folder: Path, turned: float | None = None) -> tuple[Clip, Masks]:
        """The true run, filmed, and which pixels show what."""
        eye = self.camera if turned is None else camera(turned)
        grain = np.random.default_rng(0)
        draw = self.drawn_frames if turned is None else {0, *range(FRAMES - 6, FRAMES)}
        pictures, bits = [], {"pillow": [], "kettlebell": [], "strap": []}
        for n in range(FRAMES):
            if n in draw:
                picture, seen = self.picture(self.truth, n / FPS, eye)
                picture = np.clip(picture + grain.normal(0, 1.0, picture.shape[:2])[..., None], 0, 255).astype(np.uint8)
                shown = {"pillow": np.isin(seen, (1, 2)), "kettlebell": seen == 3, "strap": seen == 4}
                shown = {i: Masks.pack(mask) for i, mask in shown.items()}
            pictures.append(picture)
            for i, mask in shown.items():
                bits[i].append(mask)
        folder.mkdir(parents=True, exist_ok=True)
        media.write_video(folder / "film.mp4", pictures, FPS, 12)
        roles = {"pillow": "dynamic", "kettlebell": "dynamic", "strap": "drawn"}
        info = [ObjectInfo(i, i, role) for i, role in roles.items()]
        masks = Masks(info, SIZE, np.arange(FRAMES), {i: np.stack(b) for i, b in bits.items()})
        return Clip(folder / "film.mp4", SIZE, self.camera.t), masks

    @cached_property
    def poses(self) -> Poses:
        """The weight in every frame, and the pillow as long as nothing touches it."""
        self.assets  # noqa: B018  # knows where the pillow's middle is
        t, frames = self.camera.t, np.arange(FRAMES)
        pos = {"kettlebell": np.column_stack([np.tile(AXIS, (FRAMES, 1)), np.interp(t, *self.lowered)]),
               "pillow": np.where(frames[:, None] <= 88, self._middle, np.nan)}  # fmt: skip
        seen = {i: np.isfinite(x[:, 0]) for i, x in pos.items()}
        quat = {i: np.where(seen[i][:, None], [1.0, 0, 0, 0], np.nan) for i in pos}
        info = {i: seen[i][:, None, None] * np.diag([1e8] * 3 + [1e6] * 3) for i in pos}
        return Poses(frames, t, pos, quat, info, {i: np.where(seen[i], 0, 3) for i in pos}, True)

    @cached_property
    def lowered(self) -> tuple[np.ndarray, np.ndarray]:
        """The way of the film's weight: t and height. A person's hand, which no rule knows."""
        t, z = np.arange(FRAMES * 40) / (FPS * 40), np.empty(FRAMES * 40)
        z[0] = LANDS + SPEED * TOUCH
        for k in range(1, len(t)):
            depth = LANDS - z[k - 1]
            share = 1 - self.law.carries(max(depth, 0.0)) / (MASS * G)
            pace = 1.0 if depth < 0.86 * DEPTH else 0.052
            z[k] = z[k - 1] - SPEED * pace * np.clip((share - SHARE) / 0.02, 0, 1) * (t[1] - t[0])
        return t, z

    def tracks(self, noise: float = 0.15) -> Tracks:
        """Points on the front that stay in view, followed with an error that grows on the way, px."""
        vertices, faces, _ = skin()
        corners = vertices[faces]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        middle = corners.mean(1)
        eye = self.camera.T()[:3, 3]
        size = np.linalg.norm(normal, axis=1) * np.linalg.norm(eye - middle, axis=1)
        facing = ((eye - middle) * normal).sum(1) / np.maximum(size, 1e-12)
        far = np.linalg.norm(middle[:, :2] - AXIS, axis=1)
        middle = middle[(facing > 0.35) & (far > 0.12) & (middle[:, 1] < MIDDLE[1])]
        on, weights = self.assets.tie("pillow", middle - self._middle)
        moving = mesh.carry(self.truth.outside("pillow", self.camera.t), on, weights)
        uv = self.camera.project(moving)[0]
        inside = ((uv > 2) & (uv < np.array(SIZE) - 2)).all((0, 2))
        uv, on, weights = uv[:, inside], on[inside], weights[inside]
        way = (
            np.cumsum(np.random.default_rng(1).normal(0, noise / 12, uv.shape), 0)
            * (np.arange(FRAMES) >= 48)[:, None, None]
        )
        rows, n = uv.shape[:2]
        return Tracks(SIZE, ["pillow"], np.arange(rows), self.camera.t, uv + way, np.ones((rows, n), bool), np.full((rows, n), noise + 0.05),
                      np.zeros(n, int), np.zeros(n, int), np.ones(n, bool), on, weights,
                      {"pillow": mesh.digest(self.assets.outside("pillow")[1])})  # fmt: skip


@dataclass
class Engine:
    """Stands in for `real2sim.engines.<name>`: answers with the formulas above."""

    world: World
    scene: Scene
    values: dict[str, float]
    law: Law
    engine: str = "analytic@1"

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        out = []
        for candidate in candidates:
            v = self.values | candidate
            law = replace(self.law, young=v["/materials/pillow:young"], cover=v["/materials/pillow:cover"])
            out.append(self.world.run(law, v["/ropes/strap:let_go"], scene=self.scene))
        return out
