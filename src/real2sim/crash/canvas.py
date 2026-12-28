"""Fills quadrilaterals into a picture, the nearest on top, without a graphics card.

What a camera sees is worked out here, bent lens included; OpenGL only gets places in the picture and colours.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

os.environ.setdefault("EGL_LOG_LEVEL", "fatal")  # Mesa warns about graphics cards it does not need
from mujoco.egl import GLContext
from OpenGL import GL

from ..contract import Camera

NEAR, FAR = 0.3, 60.0  # m
GAP, DEEP, OPEN = 0.8, 0.004, 0.05  # px, m, m, see `Canvas.gloom`
DARK = (0.05, 0.05, 0.06)  # where nothing is


class Canvas:
    def __init__(self, camera: Camera, fine: int = 2) -> None:
        """`fine`: places in a pixel, across and down. With 2 the edges of a slow thing stand up to 0.4 px off, with 5 it is 0.05."""
        self.camera, self.fine = camera, fine
        self.width, self.height = (fine * n for n in camera.size)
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
        GL.glClearColor(*DARK, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

    def fill(self, corners: np.ndarray, colours: np.ndarray) -> None:
        """Quadrilaterals (F, 4, 3) m in the world, each in one colour (F, 3), or with one at every corner (F, 4, 3), 0 to 1. One that
        reaches behind the camera is left out."""
        pixels, depth = self.camera.project(corners)
        whole = np.isfinite(pixels).all((1, 2)) & (depth > NEAR).all(1)
        pixels, depth, colours = pixels[whole], depth[whole], colours[whole]
        place = np.empty((len(pixels), 4, 3), np.float32)
        place[..., 0] = 2 * pixels[..., 0] / self.camera.size[0] - 1
        place[..., 1] = 1 - 2 * pixels[..., 1] / self.camera.size[1]
        place[..., 2] = (FAR + NEAR - 2 * FAR * NEAR / depth) / (FAR - NEAR)
        shown = np.rint(255 * np.clip(colours, 0, 1)).astype(np.uint8)
        shown = shown if shown.ndim == 3 else np.repeat(shown, 4, 0)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, place)
        GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, shown)
        GL.glDrawArrays(GL.GL_QUADS, 0, 4 * len(place))

    def picture(self, light: np.ndarray | float = 1.0) -> np.ndarray:
        """(H, W, 3) uint8. `light`: how much of it reaches each place, as `gloom` has it."""
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        raw = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
        fine = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1] * np.asarray(light)[..., None]
        width, height = self.camera.size
        return np.rint(fine.reshape(height, self.fine, width, self.fine, 3).mean((1, 3))).astype(np.uint8)

    def gloom(self) -> np.ndarray:
        """(h, w) how much light reaches each place of what is drawn so far. Little gets in between two sheets, and the edge of a sheet is folded
        round: where one lies behind the other it is dark for `GAP` px on both sides, the more the deeper the step, `DEEP` for a third. What lies
        `OPEN` behind is another thing."""
        raw = GL.glReadPixels(0, 0, self.width, self.height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
        depth = 2 * np.frombuffer(raw, np.float32).reshape(self.height, self.width)[::-1] - 1
        depth = (2 * FAR * NEAR / (FAR + NEAR - depth * (FAR - NEAR))).astype(np.float32)
        beside = np.ones((round(2 * GAP * self.fine) | 1,) * 2, np.uint8)
        step = np.abs(cv2.dilate(depth, beside) + cv2.erode(depth, beside) - 2 * depth)  # 0 on a slope
        return np.where(step < OPEN, 0.15 + 0.85 * np.exp(-step / DEEP), 1.0)

    def close(self) -> None:
        self.context.free()
