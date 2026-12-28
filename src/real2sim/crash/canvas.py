"""A plain picture of a crash in a third of a second, without a graphics card: flat colours, one light from above, no mirror images.

What a camera sees is worked out here, bent lens included; OpenGL only fills triangles that are already projected, nearest on top. It is
there for drawn films and for a quick look, and no picture for people is made with it.
"""

from __future__ import annotations

import itertools
import os

import numpy as np

os.environ.setdefault("EGL_LOG_LEVEL", "fatal")  # Mesa warns about graphics cards it does not need
from mujoco.egl import GLContext
from OpenGL import GL

from ..contract import Camera, Course, Impact, Structure, geom

NEAR, FAR = 0.3, 60.0  # m
FINE = 2  # places in a pixel, across and down
COLOURS = {  # sRGB, 0 to 1
    "paint": (0.62, 0.07, 0.11), "glass": (0.10, 0.13, 0.15), "lamp": (0.85, 0.87, 0.88), "rubber": (0.07, 0.07, 0.07),
    "wheel": (0.22, 0.22, 0.23), "plastic": (0.16, 0.16, 0.17), "bare": (0.52, 0.53, 0.55), "engine": (0.35, 0.36, 0.38),
    "seat": (0.42, 0.38, 0.33), "trim": (0.33, 0.31, 0.29), "vinyl": (0.45, 0.30, 0.22), "cloth": (0.25, 0.30, 0.45),
    "bag": (0.90, 0.90, 0.87), "belt": (0.13, 0.13, 0.14),
}  # fmt: skip
FLOOR, WALL, HALL = (0.58, 0.57, 0.54), (0.80, 0.80, 0.77), (0.05, 0.05, 0.06)


class Canvas:
    def __init__(self, camera: Camera) -> None:
        self.camera = camera
        self.width, self.height = (FINE * n for n in camera.size)
        self.context = GLContext(self.width, self.height)
        self.context.make_current()
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, GL.glGenFramebuffers(1))
        for kind, where in ((GL.GL_RGBA8, GL.GL_COLOR_ATTACHMENT0), (GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_ATTACHMENT)):
            buffer = GL.glGenRenderbuffers(1)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, buffer)
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, kind, self.width, self.height)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, where, GL.GL_RENDERBUFFER, buffer)
        GL.glViewport(0, 0, self.width, self.height)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)

    def clear(self) -> None:
        GL.glClearColor(*HALL, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

    def fill(self, corners: np.ndarray, colours: np.ndarray) -> None:
        """Quadrilaterals (F, 4, 3) m in the world, each in one colour (F, 3), 0 to 1. One that reaches behind the camera is left out."""
        pixels, depth = self.camera.project(corners)
        whole = np.isfinite(pixels).all((1, 2)) & (depth > NEAR).all(1)
        pixels, depth, colours = pixels[whole], depth[whole], colours[whole]
        place = np.empty((len(pixels), 4, 3), np.float32)
        place[..., 0] = 2 * pixels[..., 0] / self.camera.size[0] - 1
        place[..., 1] = 1 - 2 * pixels[..., 1] / self.camera.size[1]
        place[..., 2] = (FAR + NEAR - 2 * FAR * NEAR / depth) / (FAR - NEAR)
        shown = np.repeat(np.rint(255 * np.clip(colours, 0, 1)).astype(np.uint8), 4, 0)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, place)
        GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, shown)
        GL.glDrawArrays(GL.GL_QUADS, 0, 4 * len(place))

    def picture(self) -> np.ndarray:
        """(H, W, 3) uint8."""
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        raw = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        fine = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1]
        width, height = self.camera.size
        return np.rint(fine.reshape(height, FINE, width, FINE, 3).mean((1, 3))).astype(np.uint8)

    def close(self) -> None:
        self.context.free()


def lit(corners: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """(F, 3) the colours under a light from above and a little from the side of the camera, alike on both sides of a sheet."""
    across = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
    return colours * (0.35 + 0.65 * np.abs(across @ np.array([0.15, -0.45, 0.88])))[:, None]


class Scenery:
    """The hall: a floor, the obstacle, darkness behind."""

    def __init__(self, impact: Impact) -> None:
        x, y = np.meshgrid(np.arange(-8, 8, 0.25), np.arange(-0.5, 12, 0.25), indexing="ij")  # small, for a bent lens
        square = np.array([[0, 0, 0], [0.25, 0, 0], [0.25, 0.25, 0], [0, 0.25, 0]])
        floor = np.stack([x, y, 0 * x], -1).reshape(-1, 1, 3) + square
        grey = 1 - 0.08 * ((np.floor(x) + np.floor(y)) % 2).reshape(-1, 1)
        front = _block(impact)
        self.corners = np.concatenate([floor, front])
        colours = np.concatenate([np.array(FLOOR) * grey, np.tile(WALL, (len(front), 1))])
        self.colours = np.concatenate([colours[: len(floor)], lit(front, colours[len(floor) :])])


def _block(impact: Impact, cell: float = 0.1) -> np.ndarray:
    """(F, 4, 3) the sides of the obstacle in small squares, a pole with eight sides."""
    size = impact.obstacle.size_m
    if impact.obstacle.kind == "pole":
        turn = np.linspace(0, 2 * np.pi, 9)
        rim, height = size[0] / 2 * np.stack([1 - np.cos(turn), np.sin(turn)], 1), size[1]
    else:
        deep, half, height = size[0], size[1] / 2, size[2]
        rim = np.array([[0, half], [0, -half], [deep, -half], [deep, half], [0, half]], float)
    out = []
    for a, b in itertools.pairwise(rim):
        n, m = (max(1, round(length / cell)) for length in (np.linalg.norm(b - a), height))
        u, v = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
        ends = [(u + i, v + j) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
        out.append(
            np.stack(
                [np.stack([*(a[:, None, None] + (b - a)[:, None, None] * s / n), height * r / m], -1) for s, r in ends],
                2,
            ).reshape(-1, 4, 3)
        )
    return geom.transform(np.asarray(impact.obstacle.T_world), np.concatenate(out))


class Drawing:
    """A structure on its way, in front of the hall."""

    def __init__(self, structure: Structure, course: Course, impact: Impact, camera: Camera) -> None:
        self.canvas, self.scenery, self.course = Canvas(camera), Scenery(impact), course
        shown = [row for row, part in enumerate(structure.parts) if part.outside]
        self.faces, part = structure.faces(shown)
        self.sheets = np.isin(structure.shell_part, shown)
        self.colours = np.array([COLOURS[its.look] for its in structure.parts])[part]

    def empty(self) -> np.ndarray:
        self.canvas.clear()
        self.canvas.fill(self.scenery.corners, self.scenery.colours)
        return self.canvas.picture()

    def at(self, t: float) -> np.ndarray:
        """(H, W, 3) uint8 at a time of the course."""
        self.canvas.clear()
        self.canvas.fill(self.scenery.corners, self.scenery.colours)
        there = np.ones(len(self.faces), bool)
        there[: self.sheets.sum()] = self.course.gone[self.sheets] > t
        corners = self.course.nodes(t)[self.faces[there]].astype(np.float64)
        shadow = corners * [1, 1, 0] + [0, 0, 0.002]
        self.canvas.fill(shadow, np.tile(0.35 * np.array(FLOOR), (len(shadow), 1)))
        self.canvas.fill(corners, lit(corners, self.colours[there]))
        return self.canvas.picture()
