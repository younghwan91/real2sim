"""What a camera model would say about a drawn scene: a perfect one, `exact`, and one with the usual faults, `answers`.
Both come from the scene's own truth; no model had a part in them."""

from __future__ import annotations

import numpy as np

from real2sim.contract import Camera, geom, mesh
from real2sim.geometry.start import MIDDLE, Points
from real2sim.synth.truth import Truth

UP, WALL = (0, 0, 1.0), (0, 1.0, 0)


def rays(camera: Camera, pixel: np.ndarray) -> np.ndarray:
    """(..., 3) in the camera's axes, of length 1 along its axis."""
    xy = (pixel - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]]
    return np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], -1)


def exact(
    camera: Camera, planes: list[tuple], raster: tuple[int, int] = (256, 144), lid: tuple | None = None
) -> Points:
    """Of the planes [(normal, d)] with normal . x = d the nearest one that each pixel looks at; and a round `lid` ((x,
    y), radius, height) that lies level, if there is one."""
    points = Points(np.zeros((*raster[::-1], 3)), np.ones(raster[::-1]))
    ray = rays(camera, points.pixels(camera.size))
    world, eye = ray @ camera.T()[:3, :3].T, camera.T()[:3, 3]
    depth = np.full(raster[::-1], np.inf)
    with np.errstate(divide="ignore"):
        for normal, distance in planes:
            z = (distance - eye @ normal) / (world @ np.asarray(normal, float))
            depth = np.where((z > 0) & (z < depth), z, depth)
        if lid:
            (x, y), radius, height = lid
            z = (height - eye[2]) / world[..., 2]
            on = np.hypot(world[..., 0] * z + eye[0] - x, world[..., 1] * z + eye[1] - y) < radius
            depth = np.where(on & (z > 0) & (z < depth), z, depth)
    points.xyz, points.confidence = ray * depth[..., None], np.where(np.isfinite(depth), 0.9, 0.0)
    return points


def depth(truth: Truth, pixel: np.ndarray) -> np.ndarray:
    """(...,) m along the camera's axis to what frame 0 shows at `pixel` (..., 2): the table or the nearest thing on
    it."""
    camera, assets, poses = truth.load("camera"), truth.load("assets"), truth.load("poses")
    T = camera.T()
    eye, way = T[:3, 3], rays(camera, pixel) @ T[:3, :3].T
    nearest = np.where(way[..., 2] < 0, -eye[2] / np.minimum(way[..., 2], -1e-9), np.inf)
    for asset in assets.items:
        at = (
            np.eye(4)
            if asset.id not in poses.pos
            else geom.pose_to_mat(poses.pos[asset.id][0], poses.quat[asset.id][0])
        )
        body = mesh.hull(
            geom.transform(at, mesh.read_obj(assets.meshes / asset.visual).vertices)
        )  # all of them are convex
        corner = body.vertices[body.faces]
        normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        gap, speed = ((corner[:, 0] - eye) * normal).sum(1), way @ normal.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = gap / speed  # where each line of sight passes the plane of each face
        enter, leave = np.where(speed < 0, t, -np.inf).max(-1), np.where(speed > 0, t, np.inf).min(-1)
        nearest = np.where((enter < leave) & (enter > 0), np.minimum(nearest, enter), nearest)
    return nearest


def answers(
    truth: Truth, lens: float = 0.92, lengths: float = 2.5, noise: float = 0.003, seed: int = 0
) -> list[Points]:
    """What a model says about the four `start.looks` at frame 0: the true point map on a coarse raster, spoilt the way
    models spoil it. The lens is taken for `lens` times as long as it is, a little differently in each look; every
    length is `lengths` times too long; the depths have a relative noise."""
    camera = truth.load("camera")
    size, rng, out = np.array(camera.size), np.random.default_rng(seed), []
    for k, unlike in enumerate((1.0, 1.01, 0.98, 0.97)):
        h, w = (36, 64) if k == 0 else (18, 32)
        x, y = np.meshgrid((np.arange(w) + 0.5) / w - 0.5, (np.arange(h) + 0.5) / h - 0.5)
        from_middle = np.stack([x, y], -1) * size * (1 if k < 2 else MIDDLE)
        way = np.concatenate([from_middle / (lens * unlike * camera.K[0, 0]), np.ones((h, w, 1))], -1)
        far = depth(truth, from_middle + size / 2) * lengths * (1 + noise * rng.normal(size=(h, w)))
        xyz = way * far[..., None]
        out.append(Points(xyz[:, ::-1] * [-1, 1, 1] if k % 2 else xyz, np.full((h, w), 0.9)))
    return out
