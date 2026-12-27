"""Outlines from the artifacts alone, by a small rasteriser that shares no code with the one that made the clips."""

from __future__ import annotations

import numpy as np

from real2sim.contract import Assets, Camera, Rollout, geom
from real2sim.contract.mesh import read_obj


def draw(camera: Camera, assets: Assets, rollout: Rollout, t: float, readout: float = 0.0, cuts: int = 0) -> np.ndarray:
    """(H, W) which asset, by its place in the list, the centre of each pixel shows; -1: none. Every row is drawn by
    itself, with the things where they are at the time of that row. `cuts` halves the edges of all triangles that
    often: a lens with distortion bends them."""
    width, height = camera.size
    y = np.arange(height) + 0.5
    ids, nearest = np.full(height * width, -1), np.full(height * width, np.inf)
    for index, asset in enumerate(assets.items):
        mesh = read_obj(assets.visual_path(asset.id))
        vertices, faces = mesh.vertices, mesh.faces
        for _ in range(cuts):
            a, b, c = np.moveaxis(vertices[faces], 1, 0)
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            vertices = np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
            vertices, faces = vertices.reshape(-1, 3), np.arange(3 * len(vertices)).reshape(-1, 3)
        points = np.broadcast_to(vertices, (height, *vertices.shape))
        if asset.soft:
            points = rollout.surface(assets, asset.id, geom.row_time(t, y, height, readout))
        elif asset.role != "background":
            pos, quat = rollout.at(asset.id, geom.row_time(t, y, height, readout))
            points = np.einsum("rij,vj->rvi", geom.quat_to_mat(quat), vertices) + pos[:, None]
        pixels, depth = camera.project(points)  # (rows, vertices, 2), (rows, vertices)
        pixel, z = _cover(pixels[:, faces], 1 / depth[:, faces], y, width)
        order = np.lexsort((z, pixel))
        pixel, first = np.unique(pixel[order], return_index=True)
        z = z[order][first]
        hit = z < nearest[pixel]
        ids[pixel[hit]], nearest[pixel[hit]] = index, z[hit]
    return ids.reshape(height, width)


def _cover(corners: np.ndarray, near: np.ndarray, y: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel numbers and depths of all triangles, (rows, faces, 3, 2) with 1/depth `near`. In each row a triangle covers
    the pixel centres between the two points where the middle of the row cuts its edges."""
    ends, near_ends = np.roll(corners, -1, 2), np.roll(near, -1, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (y[:, None, None] - corners[..., 1]) / (ends[..., 1] - corners[..., 1])
        cut = (u >= 0) & (u <= 1)
        rows, faces = np.nonzero(cut.sum(2) >= 2)
        u, cut, a, b = u[rows, faces], cut[rows, faces], corners[rows, faces, :, 0], ends[rows, faces, :, 0]
        x, w = a + u * (b - a), near[rows, faces] + u * (near_ends[rows, faces] - near[rows, faces])
    each = np.arange(len(rows))
    left, right = np.where(cut, x, np.inf).argmin(1), np.where(cut, x, -np.inf).argmax(1)
    x0, x1, w0, w1 = x[each, left], x[each, right], w[each, left], w[each, right]
    first, last = np.maximum(np.ceil(x0 - 0.5), 0).astype(int), np.minimum(np.floor(x1 - 0.5), width - 1).astype(int)
    count = np.maximum(last - first + 1, 0)
    span = np.repeat(each, count)
    column = first[span] + np.arange(len(span)) - np.repeat(np.cumsum(count) - count, count)
    share = (column + 0.5 - x0[span]) / np.maximum(x1 - x0, 1e-9)[span]
    depth = 1 / (w0[span] + share * (w1 - w0)[span])
    return rows[span] * width + column, depth
