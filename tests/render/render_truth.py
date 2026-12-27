"""What a picture must show, computed without a renderer: the coverage of convex things from their projected edges, every row
at its own time; and small scenes with one box to compare it with."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from real2sim.contract import Appearance, Asset, Assets, Camera, CameraProfile, Light, Material, Soft, geom
from real2sim.contract.mesh import Mesh, box, hang, read_obj, write_obj

Move = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # times (N,) -> positions (N, 3), quaternions (N, 4)
Bend = Callable[[np.ndarray, float], np.ndarray]  # places on a soft thing at rest (P, 3), time -> where they are, world


@dataclass
class Moves:
    """A motion from functions of time, one per object."""

    moves: dict[str, Move]
    bends: dict[str, Callable[[float], np.ndarray]] = field(default_factory=dict)  # time -> nodes (N, 3)

    def at(self, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.moves[object_id](np.asarray(t, float))

    def surface(self, assets: Assets, object_id: str, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        nodes = np.stack([self.bends[object_id](float(x)) for x in t.ravel()]).reshape(*t.shape, -1, 3)
        return assets.drawn(object_id, nodes)


def rests(pos: tuple[float, float, float], quat: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0)) -> Move:
    return lambda t: (np.broadcast_to(np.array(pos, float), (*t.shape, 3)), np.broadcast_to(quat, (*t.shape, 4)))


def slides(pos: tuple[float, float, float], speed: tuple[float, float, float]) -> Move:
    still = rests(pos)
    return lambda t: (still(t)[0] + t[..., None] * np.array(speed), still(t)[1])


def turns(pos: tuple[float, float, float], rate: tuple[float, float, float]) -> Move:
    still = rests(pos)
    return lambda t: (still(t)[0], geom.rotvec_to_quat(t[..., None] * np.array(rate)))


@dataclass
class Table:
    """A matte grey table under a white sky, seen from 0.5 m away, 30 degrees down. `things` {id: (mesh, move)}; `sheets` {id:
    (drawn mesh, body, bend)}, soft things whose nodes are the vertices of `body` and go where `bend` says."""

    folder: Path
    things: dict[str, tuple[Mesh, Move]]
    size: tuple[int, int] = (320, 180)
    profile: CameraProfile = field(default_factory=CameraProfile)
    materials: dict[str, Material] = field(default_factory=dict)
    lights: list[Light] = field(default_factory=lambda: [Light("world", [1.0, 1.0, 1.0])])
    background: dict[str, Mesh] = field(default_factory=dict)
    plate: float = 0.5
    sheets: dict[str, tuple[Mesh, Mesh, Bend]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        width, height = self.size
        focal = 1.2 * width
        K = np.array([[focal, 0, width * 0.52], [0, focal, height * 0.47], [0, 0, 1.0]])
        T = geom.look_at(np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.45, 0.02]))
        self.camera = Camera(self.size, K, T, np.arange(8) / 30.0)
        items = []
        meshes = {i: (mesh, "dynamic") for i, (mesh, _) in self.things.items()}
        for i, (mesh, role) in (meshes | {i: (mesh, "background") for i, mesh in self.background.items()}).items():
            write_obj(self.folder / f"{i}.obj", mesh)
            items.append(Asset(i, role, [], f"{i}.obj", 1e-6, [1e-6] * 3))
        bodies = {i: body for i, (_, body, _) in self.sheets.items()}
        ties = {i: hang(drawn.vertices, body.vertices) for i, (drawn, body, _) in self.sheets.items()}
        for i, (drawn, _, _) in self.sheets.items():
            write_obj(self.folder / f"{i}.obj", drawn)
            items.append(Asset(i, "dynamic", [], f"{i}.obj", 1e-6, [1e-6] * 3, soft=Soft("sheet", thickness=1e-3)))
        self.assets = Assets(items, self.folder, nodes={i: b.vertices for i, b in bodies.items()},
                             cells={i: b.faces for i, b in bodies.items()}, follow_nodes={i: t[0] for i, t in ties.items()},
                             follow_weights={i: t[1] for i, t in ties.items()})  # fmt: skip
        matte = Material([0.5, 0.5, 0.5], roughness=1.0, ior=1.0)
        materials = dict.fromkeys(("support", *self.things, *self.sheets), matte) | self.materials
        plate = np.full((height, width, 3), self.plate, np.float32)
        self.look = Appearance(materials, self.lights, self.profile, plate, np.ones((height, width), int))
        bends = {i: (lambda t, x=body.vertices, bend=bend: bend(x, t)) for i, (_, body, bend) in self.sheets.items()}
        self.motion = Moves({i: move for i, (_, move) in self.things.items()}, bends)

    def given(self) -> tuple:
        return self.assets, self.camera, self.look, self.motion


def block(size: tuple[float, float, float] = (0.03, 0.03, 0.12)) -> Mesh:
    return box(size)


def upright(width: float, height: float, columns: int, rows: int) -> Mesh:
    """A flat sheet over the x axis, from z = 0 upwards, that faces the camera (-y); its texture fills it once."""
    u, v = np.meshgrid(np.linspace(0, 1, columns + 1), np.linspace(0, 1, rows + 1), indexing="ij")
    place = np.stack([u.ravel(), v.ravel()], -1)
    i = np.arange(place.shape[0]).reshape(columns + 1, rows + 1)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)])
    vertices = np.column_stack([(place[:, 0] - 0.5) * width, np.zeros(len(place)), place[:, 1] * height])
    return Mesh(vertices, faces, place[faces])


def rays(camera: Camera, fine: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(3,) the eye and (H fine, W fine, 3) the ways through `fine` x `fine` places of every pixel, world."""
    width, height = camera.size
    y, x = (np.indices((height * fine, width * fine)) + 0.5) / fine
    ways = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(camera.K).T @ camera.T()[:3, :3].T
    return camera.T()[:3, 3], ways


def sun_from(direction: tuple[float, float, float], light: float, wide: float = 0.02) -> Light:
    """A sun in that direction that sheds `light`, over pi, on a surface that faces it."""
    z = np.array(direction) / np.linalg.norm(direction)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    turn = geom.mat_to_quat(np.stack([x, np.cross(z, x), z], -1))
    return Light("sun", [light / np.sin(wide / 2) ** 2] * 3, quat=turn.tolist(), size=[wide])


def coverage(
    camera: Camera,
    meshes: dict[str, Mesh],
    motion: object,
    t: float,
    profile: CameraProfile,
    times: int = 1,
    fine: int = 8,
) -> np.ndarray:
    """(H, W) share of each pixel's area and of its row's exposure that the convex `meshes` fill together."""
    width, height = camera.size
    y = (np.arange(height * fine) + 0.5) / fine
    x = (np.arange(width * fine) + 0.5) / fine
    middle = geom.row_time(t, np.floor(y) + 0.5, height, profile.readout_s)  # a row of pixels has one time
    filled = np.zeros((height, width), np.float64)
    for k in range(times):
        when = middle + ((k + 0.5) / times - 0.5) * profile.shutter_s
        inside = np.zeros((len(y), len(x)), bool)
        for i, mesh in meshes.items():
            pos, quat = motion.at(i, when)
            places = np.einsum("rij,vj->rvi", geom.quat_to_mat(quat), mesh.vertices) + pos[:, None]
            pixels = camera.project(places)[0]
            edges = np.unique(np.sort(mesh.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), -1), axis=0)
            a, b = pixels[:, edges[:, 0]], pixels[:, edges[:, 1]]
            crossed = (a[..., 1] <= y[:, None]) != (b[..., 1] <= y[:, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                at = a[..., 0] + (y[:, None] - a[..., 1]) * (b[..., 0] - a[..., 0]) / (b[..., 1] - a[..., 1])
            left = np.where(crossed, at, np.inf).min(1)
            right = np.where(crossed, at, -np.inf).max(1)
            inside |= (x > left[:, None]) & (x < right[:, None])
        filled += inside.reshape(height, fine, width, fine).mean((1, 3))
    return filled / times


def shift(alpha: np.ndarray, true: np.ndarray, window: int = 7) -> np.ndarray:
    """(H, W) by how many pixels the outline near each place lies too far out; NaN where the outline is not near."""
    dy, dx = np.gradient(true)
    edge = cv2.blur(np.hypot(dx, dy), (window, window))
    moved = cv2.blur(np.asarray(alpha, float) - true, (window, window))
    return np.where(edge > 0.6 * edge.max(), moved / np.maximum(edge, 1e-9), np.nan)


def load_meshes(assets: Assets, roles: tuple[str, ...]) -> dict[str, Mesh]:
    return {a.id: read_obj(assets.visual_path(a.id)) for a in assets.items if a.role in roles}
