"""A film of a stick that two strips of tape hold on a turning disc, drawn flat, with everything known; and the inputs of
`shapes.dress` as an earlier step would leave them: axis, speed and shape a little wrong, no tape."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from real2sim.contract import Asset, Assets, Camera, Clip, Masks, ObjectInfo, Poses, Shape, geom, media
from real2sim.contract.mesh import box, cylinder, principal, solid, write_obj
from real2sim.shapes import draw, tape
from real2sim.shapes.patch import Patch, Surface
from real2sim.shapes.turn import Turn
from real2sim.shapes.wood import Rod, cap

MM = 1e-3
SIZE, FINER = (640, 360), 2  # working grid, and how much finer the file is
FRAMES, FPS = 30, 30.0
TURN = Turn(0.110, 0.060, 0.044, 0.35, -1.9)
RADIUS = 0.074
DISC, WOOD, PLASTIC, BLOCK = (62.0, 60.0, 64.0), (205.0, 170.0, 125.0), 0.55, (95.0, 45.0, 120.0)
MOVE = np.array([0.8, -0.6, np.radians(1.0)])  # mm, mm, rad between the outlines in the recipe and the real ones
OFF_AXIS, SLOW, AHEAD = np.array([2.5, -1.5]) * MM, 0.99, np.radians(0.4)  # what the given poses have wrong
STRIPS = [
    {
        "name": "inner",
        "along": [4, 28],
        "knots": [
            {"y": -26, "z": 0.1}, {"beside": -5, "z": 0.1}, {"beside": -2.2, "over": 0.2},
            {"beside": 2.2, "over": 0.2}, {"beside": 5, "z": 0.1}, {"y": 24, "z": 0.1},
        ],
        "outline": [[7, -14], [16, -20], [25, -17], [23, -4], [24, 9], [14, 19], [8, 15], [9, 2]],
    },
    {
        "name": "outer",
        "along": [20, 48],
        "knots": [
            {"y": -26, "z": 0.1}, {"beside": -5, "z": 0.1}, {"beside": -2.2, "over": 0.2},
            {"beside": 2.2, "over": 0.2}, {"beside": 5, "z": 0.1}, {"y": 24, "z": 0.1},
        ],
        "outline": [[27, -20], [33, -22], [43, -15], [42, 12], [35, 17], [28, 15], [30, 0]],
    },
]  # fmt: skip


def wood() -> Rod:
    """Lies on the disc where it comes out of the tape, rises by half a millimetre to its end, and gets thinner there."""
    x = np.array([6.0, 44, 60, 80, 100]) * MM
    under = np.array([0.05, 0.05, 0.15, 0.3, 0.5]) * MM
    width, height = np.array([4.2, 4.2, 4.2, 4.0, 3.2]) * MM, np.array([3.4, 3.4, 3.4, 3.2, 2.6]) * MM
    return Rod(x, np.array([0, 0, 0, 0.4, 1.2]) * MM, under + height / 2, width, height, rounding=0.6 * MM)


def surface(rod: Rod, taped: bool) -> Surface:
    """The stick and its tape as they are in the film."""
    stick = rod.patch(rod.x[0], rod.x[-1], "stick", step=2e-3, around=3)
    patches = [stick, cap(stick, 0, "start"), cap(stick, -1, "end")]
    laid: list[Patch] = [stick]
    for strip in STRIPS if taped else ():
        laid.append(tape.draped(tape.sheet(strip, rod, np.zeros(3)), laid))
    return Surface([*patches, *laid[1:]]).pack(4 / MM)


def light(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """What the sheen makes of the disc's brightness at a place in the world, counted from its axis."""
    return 1 + 0.25 * x / RADIUS + 0.1 * (y / RADIUS) ** 2


@dataclass
class Film:
    inputs: dict[str, Path]
    params: dict
    camera: Camera
    rod: Rod
    surface: Surface


def film(folder: Path, taped: bool = True) -> Film:
    """Without tape nothing but the poses tells the turn, so they are right then."""
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(FRAMES) / FPS
    focal = 1.28 * SIZE[0]
    K = np.array([[focal, 0, SIZE[0] * 0.5], [0, focal, SIZE[1] * 0.5], [0, 0, 1.0]])
    middle = np.array([TURN.x, TURN.y, TURN.z])
    camera = Camera(SIZE, K, geom.look_at(middle + [-0.02, -0.40, 0.19], middle), t, residual_px=0.2)
    rod = wood()
    shape = surface(rod, taped)
    _write_pictures(folder, camera, shape)
    _write_shapes(folder, wrong=taped)
    camera.save(folder / "camera")
    strips = [{**s, "outline": tape.shifted(s["outline"], MOVE).round(2).tolist()} for s in STRIPS]
    params = {"tape": strips if taped else [], "step": 3, "creases_mm": 0.0, "per_mm": 4, "rounding_mm": 0.6}
    names = ("clip", "masks", "camera", "assets", "poses")
    return Film({n: folder / n for n in names}, params, camera, rod, shape)


def _write_pictures(folder: Path, camera: Camera, shape: Surface) -> None:
    size = (SIZE[0] * FINER, SIZE[1] * FINER)
    corners, _, groups = shape.triangles()
    middle, is_tape = corners.mean(1), np.array(groups) == "tape"
    block = box((0.015, 0.025, 0.075)).moved((TURN.x - 0.085, TURN.y - 0.055, 0.0375))
    empty, hides = _empty(camera, size), _polygon(camera, block.vertices, SIZE, 1)
    in_front = _polygon(camera, block.vertices, size, FINER)
    pictures, seen = [], []
    for t in camera.t:

        def see(points: np.ndarray, fine: int = FINER, t: float = t) -> tuple[np.ndarray, np.ndarray]:
            pixel, depth = camera.project(TURN.world(points, t))
            return pixel * fine, depth - 2 * MM * is_tape[:, None]  # it lies on the wood: draw it later

        world = TURN.world(middle, t)
        shade = light(world[:, 0] - TURN.x, world[:, 1] - TURN.y)[:, None]
        colours = np.where(is_tape[:, None], PLASTIC * shade * DISC, np.array(WOOD) * _grain(middle)[:, None])
        picture = draw.picture(corners, colours, see, empty)
        picture[in_front] = BLOCK
        pictures.append(np.round(cv2.GaussianBlur(picture, (0, 0), 0.8)).clip(0, 255).astype(np.uint8))
        seen.append((draw.outline(corners, lambda p, see=see: see(p, 1), SIZE[::-1]) > 0.5) & ~hides)
    (folder / "clip").mkdir(exist_ok=True)
    media.write_video(folder / "clip" / "clip.mp4", np.stack(pictures), FPS)
    Clip(folder / "clip" / "clip.mp4", SIZE, camera.t, static_camera=True).save(folder / "clip")
    objects = [ObjectInfo("stick", "stick", "driver"), ObjectInfo("block", "block", "dynamic")]
    bits = {"stick": Masks.pack(np.stack(seen)), "block": Masks.pack(np.broadcast_to(hides, (FRAMES, *hides.shape)))}
    Masks(objects, SIZE, np.arange(FRAMES), bits).save(folder / "masks")


def _grain(points: np.ndarray) -> np.ndarray:
    return 1 + 0.06 * np.sin(points[:, 0] / 9e-3)


def _polygon(camera: Camera, points: np.ndarray, size: tuple[int, int], fine: int) -> np.ndarray:
    """(H, W) bool: the outline of a convex body."""
    outline = cv2.convexHull((camera.project(points)[0] * fine).astype(np.float32))
    canvas = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(canvas, np.round(outline * 16 - 8).astype(np.int32), 1, shift=4)
    return canvas > 0


def _empty(camera: Camera, size: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) table, wall and disc without the stick."""
    grid = np.stack(np.meshgrid(*(np.arange(n) + 0.5 for n in size)), -1) / FINER
    T = camera.T()
    ray = np.concatenate([grid, np.ones((*grid.shape[:2], 1))], -1) @ np.linalg.inv(camera.K).T @ T[:3, :3].T

    def meets(height: float) -> np.ndarray:
        return T[:3, 3] + ray * ((height - T[2, 3]) / np.minimum(ray[..., 2:], -1e-6))

    table = meets(0.0)
    picture = np.array([150.0, 112.0, 80.0]) * (1 + 0.05 * np.sin(table[..., :1] * 180))
    picture = np.where(table[..., 1:2] > TURN.y + 0.25, np.array([168.0, 166.0, 172.0]), picture)
    ring = np.linspace(0, 2 * np.pi, 90)
    rim = np.stack([TURN.x + RADIUS * np.cos(ring), TURN.y + RADIUS * np.sin(ring)], -1)
    body = np.concatenate([np.c_[rim, np.full(90, z)] for z in (0.0, TURN.z)])
    picture[_polygon(camera, body, size, FINER)] = 28.0
    x, y = np.moveaxis(meets(TURN.z)[..., :2] - [TURN.x, TURN.y], -1, 0)
    top = np.hypot(x, y) < RADIUS
    picture[top] = light(x, y)[top][:, None] * DISC
    return picture.astype(np.float32)


def _write_shapes(folder: Path, wrong: bool) -> None:
    """A plain box for the stick, and poses, if `wrong` about a wrong axis at a wrong speed."""
    meshes = folder / "assets" / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    length, middle = 0.098, 0.050
    disc = cylinder(RADIUS, TURN.z).moved((TURN.x, TURN.y, TURN.z / 2))
    items = []
    for name, role, size in (
        ("stick", "driver", [length, 0.0042, 0.0034]),
        ("block", "dynamic", [0.015, 0.025, 0.075]),
        ("disc", "background", None),
    ):
        body = box(size) if size else disc
        write_obj(meshes / f"{name}.obj", body)
        volume, _, inertia = solid(body)
        moments, axes = principal(inertia)
        solids = [Shape("box", size)] if size else []
        items.append(Asset(name, role, solids, f"{name}.obj", volume, list(moments), list(axes), method="drawn"))
    Assets(items, meshes, size_sigma=0.01).save(folder / "assets")
    t = np.arange(FRAMES) / FPS
    angle = TURN.angle + wrong * AHEAD + (SLOW if wrong else 1) * TURN.rate * t
    axis = np.array([TURN.x, TURN.y]) + wrong * OFF_AXIS
    pos = np.c_[axis + middle * np.stack([np.cos(angle), np.sin(angle)], -1), np.full(FRAMES, TURN.z + 1.7 * MM)]
    quat = geom.rotvec_to_quat(np.c_[np.zeros((FRAMES, 2)), angle])
    Poses(np.arange(FRAMES), t, {"stick": pos}, {"stick": quat}, {"stick": np.tile(1e8 * np.eye(6), (FRAMES, 1, 1))},
          {"stick": np.zeros(FRAMES, int)}).save(folder / "poses")  # fmt: skip
