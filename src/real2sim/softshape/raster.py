"""Which triangle every pixel sees, where on it, and how far away: OpenGL on the CPU, exact at the pixel centres of `geom.py`.

seen = look(vertices, faces, camera)
seen.face          # (H, W) int, -1 where nothing is
seen.shares        # (H, W, 3) the weights of its three corners
seen.depth         # (H, W) m along the camera's axis, inf where nothing is
"""

from __future__ import annotations

import ctypes
import functools
import os
from dataclasses import dataclass

import numpy as np

from ..contract import Camera, geom

os.environ.setdefault("EGL_LOG_LEVEL", "fatal")
NEAR, FAR = 0.02, 20.0  # m

_VERTEX = """#version 330
layout(location=0) in vec3 place; layout(location=1) in vec3 mark;
uniform vec4 lens; uniform vec4 range; out vec3 at; flat out float number;
void main() {
  vec2 pixel = lens.xy * place.xy + lens.zw * place.z;           // still times the depth
  gl_Position = vec4(pixel * range.xy * vec2(2, -2) + vec2(-1, 1) * place.z,
                     (range.w * place.z - range.z) , place.z);
  at = vec3(mark.xy, place.z); number = mark.z;
}"""
_FRAGMENT = """#version 330
in vec3 at; flat in float number; out vec4 color;
void main() { color = vec4(number, at); }"""


@dataclass
class Seen:
    face: np.ndarray
    shares: np.ndarray
    depth: np.ndarray

    def places(self, values: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """(H, W, ...) of a value per vertex, 0 where nothing is seen."""
        out = np.zeros((*self.face.shape, *values.shape[1:]))
        on = self.face >= 0
        out[on] = np.einsum("nk,nk...->n...", self.shares[on], values[faces[self.face[on]]])
        return out


def look(vertices: np.ndarray, faces: np.ndarray, camera: Camera, scale: float = 1.0, frame: int = 0) -> Seen:
    """`scale` draws a finer or coarser picture of the same view. Faces are seen from both sides."""
    if np.any(camera.dist):
        raise ValueError("a lens with distortion cannot be drawn in one go")
    size = tuple(round(s * scale) for s in camera.size)
    inside = geom.transform(geom.invert(camera.T(frame)), vertices)
    K = camera.K * np.array([[scale], [scale], [1.0]])
    return _draw(inside[faces].astype(np.float32), K, size)


def _draw(corners: np.ndarray, K: np.ndarray, size: tuple[int, int]) -> Seen:
    from OpenGL import GL

    program = _ready(size)
    width, height = size
    mark = np.empty((len(corners), 3, 3), np.float32)
    mark[:, 0, :2], mark[:, 1, :2], mark[:, 2, :2] = (1, 0), (0, 1), (0, 0)
    mark[..., 2] = np.arange(len(corners))[:, None] + 1  # exact up to 16 million
    data = np.ascontiguousarray(np.concatenate([corners, mark], -1).reshape(-1, 6), np.float32)
    GL.glViewport(0, 0, width, height)
    GL.glClearColor(0, 0, 0, 0)
    GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
    GL.glUseProgram(program)
    GL.glUniform4f(GL.glGetUniformLocation(program, "lens"), K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    # clip z = a z - b with a = (far + near) / (far - near), b = 2 far near / (far - near)
    a, b = (FAR + NEAR) / (FAR - NEAR), 2 * FAR * NEAR / (FAR - NEAR)
    GL.glUniform4f(GL.glGetUniformLocation(program, "range"), 1 / width, 1 / height, b, a)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
    for index, start in ((0, 0), (1, 12)):
        GL.glEnableVertexAttribArray(index)
        GL.glVertexAttribPointer(index, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(start))
    GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(data))
    out = np.empty((height, width, 4), np.float32)
    GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_FLOAT, out)
    out = out[::-1]
    face = np.round(out[..., 0]).astype(int) - 1
    shares = np.stack([out[..., 1], out[..., 2], 1 - out[..., 1] - out[..., 2]], -1)
    return Seen(face, shares, np.where(face >= 0, out[..., 3], np.inf))


@functools.cache
def _context() -> object:
    from mujoco.egl import GLContext

    return GLContext(16, 16)


def _ready(size: tuple[int, int]) -> int:
    """The program that draws, with the picture of this size bound to draw into."""
    from OpenGL import GL

    _context().make_current()
    program, table, corners, picture = _tools(size)
    GL.glBindVertexArray(table)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, corners)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, picture)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glDisable(GL.GL_CULL_FACE)
    GL.glDisable(GL.GL_BLEND)
    return program


@functools.cache
def _tools(size: tuple[int, int]) -> tuple[int, int, int, int]:
    from OpenGL import GL
    from OpenGL.GL import shaders

    table, corners, picture = GL.glGenVertexArrays(1), GL.glGenBuffers(1), GL.glGenFramebuffers(1)
    GL.glBindVertexArray(table)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, picture)
    for kind, place in ((GL.GL_RGBA32F, GL.GL_COLOR_ATTACHMENT0), (GL.GL_DEPTH_COMPONENT32F, GL.GL_DEPTH_ATTACHMENT)):
        buffer = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, buffer)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, kind, *size)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, place, GL.GL_RENDERBUFFER, buffer)
    if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("no floating point picture to draw into")
    program = shaders.compileProgram(
        shaders.compileShader(_VERTEX, GL.GL_VERTEX_SHADER), shaders.compileShader(_FRAGMENT, GL.GL_FRAGMENT_SHADER)
    )
    return program, table, corners, picture
