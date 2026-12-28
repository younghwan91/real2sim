"""Pictures of round-edged boxes and of a turntable whose places are known to the last digit, drawn without a renderer."""

from __future__ import annotations

import cv2
import numpy as np

from real2sim.contract import geom, mesh
from real2sim.register import calibrate, disc

SIZE, RADIUS = np.array([0.015, 0.025, 0.075]), 0.0012
WOOD, BLACK = geom.srgb_to_linear(np.array([176, 137, 92]) / 255), np.full(3, 0.02)
COLORS = geom.srgb_to_linear(np.array([[112, 60, 150], [20, 95, 170], [30, 130, 60], [205, 40, 30]]) / 255)
LIGHT, FROM_THE_FRONT = np.array([-0.45, -0.55, 0.7]), np.array([0.2, -0.95, 0.2])


def state(lid: disc.Disc | None = None) -> calibrate.State:
    """Four upright blocks in a slanting row, seen from above, and a turntable beside them."""
    camera = np.array([np.log(1050.0), 322.0, 178.0, np.radians(25), np.radians(0.3), np.log(0.24)])
    place = np.array(
        [[-0.10, 0.44, 0.3, 0, 0], [-0.065, 0.47, 0.5, 0, 0], [-0.03, 0.45, 0.1, 0, 0], [0.01, 0.48, 0.4, 0, 0]]
    )
    turn, own = np.tile([1.0, 0, 0, 0], (4, 1)), np.zeros((4, 3))
    return calibrate.State((640, 360), camera, SIZE.copy(), own, RADIUS, turn, place,
                           disc=None if lid is None else np.array([*vars(lid).values()], float))  # fmt: skip


def photo(
    scene: calibrate.State, fine: int = 6, on_top: tuple[mesh.Mesh, np.ndarray] | None = None, light: np.ndarray = LIGHT
) -> np.ndarray:
    """(H, W, 3) linear light. Shaded by the way a face looks, the farthest body painted first, and `on_top`, a convex body in the
    world with its colour, last."""
    camera = scene.view()
    eye = camera.T()[:3, 3]
    bodies = []
    for b, (pos, quat) in scene.poses(0).items():
        made = mesh.box(scene.edges + scene.own[b], scene.radius, segments=6)
        bodies.append((pos, made.vertices @ geom.quat_to_mat(quat).T + pos, made.faces, COLORS[b]))
    if scene.disc is not None:
        made = disc.solid(disc.Disc(*scene.disc))
        bodies.append((made.vertices.mean(0), made.vertices, made.faces, BLACK))
    bodies.sort(key=lambda body: -np.linalg.norm(body[0] - eye))
    if on_top is not None:
        bodies.append((None, on_top[0].vertices, on_top[0].faces, on_top[1]))
    out = np.full((camera.size[1] * fine, camera.size[0] * fine, 3), WOOD, np.float32)
    for _, world, faces, color in bodies:
        pixel = np.round((camera.project(world)[0] * fine - 0.5) * 16).astype(np.int32)
        a, b, c = (world[faces[:, k]] for k in range(3))
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        for face, n in zip(faces, normal):
            if n @ (eye - world[face[0]]) > 0:
                shade = 0.4 + 0.6 * max(0.0, float(n @ light))
                cv2.fillConvexPoly(out, pixel[face], (color * shade).tolist(), lineType=cv2.LINE_8, shift=4)
    return cv2.resize(out, camera.size, interpolation=cv2.INTER_AREA)
