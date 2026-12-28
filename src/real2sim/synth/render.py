"""Linear-light pictures and object masks from MuJoCo's OpenGL renderer, with the exact camera of `geom.py`.

The light model is simple and exact, so that it can be reproduced: matte surfaces, direct light from the `sun` with its
soft shadow, plus the `world` light, which reaches every point equally (no occlusion, no light bounced between
surfaces). A pixel is the mean over its area, over the sun's disc and over the exposure of its row. Sub-images at even
times do all three at once: each has its own place in the pixel and on the sun, and counts for the rows whose shutter
is open.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import mujoco
import numpy as np

os.environ.setdefault("EGL_LOG_LEVEL", "fatal")  # Mesa warns about graphics cards it does not need
from mujoco.egl import GLContext
from OpenGL import GL

from ..contract import Camera, geom, media
from ..contract.mesh import Mesh, box, write_obj
from .scenes import solid_angle
from .stage import Stage

NEAR, FAR = 0.05, 10.0  # m
TABLE = (1.4, 0.7, 0.03)  # m; its back edge is 0.25 m behind the scene's centre
# The picture's alpha channel tells the scene's bodies (1) from the background. MuJoCo treats 0.995 and more as opaque.
BACKGROUND_ALPHA = 0.996

Window = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels


class Placed(NamedTuple):
    """All bodies at some times, as the renderer wants them."""

    pos: np.ndarray  # (..., B, 3)
    mat: np.ndarray  # (..., B, 3, 3)
    bent: Mapping[int, np.ndarray]  # number of a soft body -> (..., V, 3) m, its vertices in the world


@dataclass
class Eye:
    """A camera as it is drawn: without distortion, on a grid that covers the real picture. `fine` divides the pixels of
    that grid, for a lens with distortion."""

    camera: Camera
    fine: int = 1
    drawn: Camera = field(init=False)
    row: np.ndarray = field(init=False)  # (H, W) real row of each drawn pixel: -0.5 at the top, 0.5 at the bottom
    where: np.ndarray | None = field(init=False, default=None)  # drawn pixel of every real one, for cv2.remap

    def __post_init__(self) -> None:
        width, height = self.camera.size
        self.drawn = self.camera
        if np.any(self.camera.dist):
            K = self.camera.K
            centers = np.stack(np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5), -1)
            real = (centers - K[:2, 2]) / K[[0, 1], [0, 1]]
            ideal = real
            for _ in range(40):  # a lens moves points by little, so this settles quickly
                ideal = ideal + real - geom.distort(ideal, self.camera.dist)
            ideal = ideal * K[[0, 1], [0, 1]] + K[:2, 2]
            low, high = np.floor(ideal.min((0, 1))) - 1, np.ceil(ideal.max((0, 1))) + 1
            self.where = ((ideal - low) * self.fine - 0.5).astype(np.float32)  # cv2 has the first pixel's centre at 0
            wide = K.copy()
            wide[:2, 2] -= low
            wide[:2] *= self.fine
            size = tuple(int(x) * self.fine for x in high - low)
            self.drawn = Camera(size, wide, self.camera.T_world_cam, self.camera.t)
        x, y = np.meshgrid(np.arange(self.drawn.size[0]) + 0.5, np.arange(self.drawn.size[1]) + 0.5)
        if self.where is not None:
            K = self.drawn.K
            y = geom.distort(np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]], -1), self.camera.dist)[..., 1]
            y = y * self.camera.K[1, 1] + self.camera.K[1, 2]
        self.row = (y / height - 0.5).astype(np.float32)

    def on_grid(self, image: np.ndarray, how: int = cv2.INTER_LINEAR) -> np.ndarray:
        return image if self.where is None else cv2.remap(image, self.where, None, how)


def sub_times(shutter: float, readout: float, count: int) -> np.ndarray:
    """Times of a frame's sub-images, seconds from the time of the frame: `count` per exposure, and as many more as the
    first and the last row need."""
    early = int(np.ceil(readout / 2 / shutter * count - 1e-9)) if readout else 0
    return ((np.arange(-early, count + early) + 0.5) / count - 0.5) * shutter


def band_times(readout: float, bands: int) -> np.ndarray:
    """The rows of a mask are drawn in `bands`, each in the middle of its exposure: seconds from the time of the frame."""
    return ((np.arange(bands) + 0.5) / bands - 0.5) * readout


class Renderer:
    """Draws a stage. Bodies are numbered in the order of `stage.bodies`."""

    def __init__(self, stage: Stage, size: tuple[int, int], samples: int = 8) -> None:
        self.samples = samples  # places in the pixel and on the sun
        with tempfile.TemporaryDirectory() as folder:
            self.model = model = mujoco.MjModel.from_xml_path(str(_film_xml(stage, size, Path(folder))))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.gl = GLContext(*size)
        self.gl.make_current()
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100.value)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value, self.context)
        # MuJoCo draws into 8 bits; light only adds up in floating point.
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.context.offColor)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA32F, *size)
        self.scene = mujoco.MjvScene(model, 100)
        everything, any_camera = mujoco.mjtCatBit.mjCAT_ALL.value, mujoco.MjvCamera()
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, any_camera, everything, self.scene)
        for flag in ("REFLECTION", "SKYBOX", "HAZE", "FOG"):
            self.scene.flags[getattr(mujoco.mjtRndFlag, f"mjRND_{flag}")] = 0

        drawn = {self.scene.geoms[i].objid: self.scene.geoms[i] for i in range(self.scene.ngeom)}
        geoms = [model.geom(b.id).id for b in stage.bodies]
        self.bodies = [drawn[g] for g in geoms]
        # MuJoCo moves a mesh to its centre and principal axes; these undo it.
        self.local = model.geom_pos[geoms], geom.quat_to_mat(model.geom_quat[geoms])
        corner = np.indices((2, 2, 2)).reshape(3, -1).T
        self.boxes = np.empty((len(geoms), 8, 3))
        for n, g in enumerate(geoms):
            first, count = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
            vertices = model.mesh_vert[first : first + count]
            self.boxes[n] = np.where(corner, vertices.max(0), vertices.min(0))

        self.soft: dict[int, tuple[int, np.ndarray]] = {}  # number of a soft body -> its mesh, the faces
        for n, b in enumerate(stage.bodies):
            if b.soft:
                self.soft[n] = int(model.geom_dataid[geoms[n]]), b.mesh.faces
                assert (
                    model.mesh_vertnum[self.soft[n][0]] == model.mesh_normalnum[self.soft[n][0]] == len(b.mesh.vertices)
                )
        light = next(x for x in stage.lights if x.kind == "sun")
        place = np.arange(samples) + 0.5
        radius, angle = np.tan(light.size[0] / 2) * np.sqrt(place / samples), 2.399963 * place  # golden angle
        disc = np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)
        # Three sequences without a common pattern: in x, in y, and in time (which place comes when). Their means are
        # exactly in the middle of the pixel and of the sun, so that a few samples shift no edge.
        jitter = np.stack([place / samples, (0.618034 * place) % 1], -1)
        self.jitter, disc = jitter - jitter.mean(0), disc - disc.mean(0)
        self.order = np.argsort((0.754878 * place) % 1)
        self.sun = np.column_stack([disc, -np.ones(samples)]) @ geom.quat_to_mat(light.quat).T
        self.sun /= np.linalg.norm(self.sun, axis=-1, keepdims=True)  # (samples, 3) directions the light travels in

    def close(self) -> None:
        self.context.free()
        self.gl.free()

    def place(self, pos: np.ndarray, quat: np.ndarray, bent: Mapping[int, np.ndarray] | None = None) -> Placed:
        """From poses of all bodies, (..., B, 3) and (..., B, 4), and the vertices (..., V, 3) of the soft ones in the world;
        the pose of a soft one is that of the world."""
        R = geom.quat_to_mat(quat)
        return Placed(pos + np.einsum("...ij,...j->...i", R, self.local[0]), R @ self.local[1], bent or {})

    def corners(self, placed: Placed) -> np.ndarray:
        """(..., B, 8, 3) corners of a box around each body."""
        corners = np.einsum("...ij,...cj->...ci", placed.mat, self.boxes) + placed.pos[..., None, :]
        for n, x in placed.bent.items():
            low, high = x.min(-2)[..., None, :], x.max(-2)[..., None, :]
            corners[..., n, :, :] = np.where(np.indices((2, 2, 2)).reshape(3, -1).T, high, low)
        return corners

    def reach(self, eye: Eye, placed: Placed) -> np.ndarray:
        """(B, 4) the window that shows each body, or can receive its shadow, at any of the N times of `placed`."""
        corners = self.corners(placed).swapaxes(0, 1).reshape(len(self.bodies), -1, 3)
        # A shadow lies between its body and the table, so inside the hull of both ends.
        ends = corners[:, :, None] - self.sun * (corners[:, :, None, 2:] / self.sun[:, 2:])
        points = np.concatenate([corners, ends.reshape(len(self.bodies), -1, 3)], 1)
        pixels = eye.drawn.project(points)[0]
        low = np.clip(np.floor(np.nanmin(pixels, 1)) - 2, 0, eye.drawn.size)
        high = np.clip(np.ceil(np.nanmax(pixels, 1)) + 2, 0, eye.drawn.size)
        return np.concatenate([low, high], -1).astype(int)

    def bare(self, eye: Eye) -> np.ndarray:
        """(H, W, 3) light of the scene without the bodies."""
        self._show(False)
        count = self.samples, len(self.bodies)
        nowhere = Placed(np.zeros((*count, 3)), np.zeros((*count, 3, 3)), {})
        picture = self.layers(eye, (0, 0, *eye.drawn.size), nowhere, 0.0, 0.0, self.samples)[2]
        self._show(True)
        return picture

    def layers(
        self, eye: Eye, window: Window, placed: Placed, shutter: float, readout: float, count: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Inside `window`: the bodies' light times their coverage (H, W, 3), their coverage (H, W), and the light of
        the background times what they leave uncovered (H, W, 3). `placed` belongs to `sub_times`; `count` is a
        multiple of `samples`, so that every row sees every place in the pixel and on the sun equally often."""
        self._mode(segment=False)
        x0, y0, x1, y1 = window
        shape = (y1 - y0, x1 - x0)
        color, alpha, behind = (np.zeros((*shape, *more), np.float32) for more in ((3,), (), (3,)))
        early = (len(placed[0]) - count) // 2
        opens = eye.row[y0:y1, x0:x1] * np.float32(readout / shutter * count if readout else 0)  # in sub-images
        for n in range(-early, count + early):
            share = np.clip(np.minimum(n + 1, opens + count) - np.maximum(n, opens), 0, 1)
            rows = np.flatnonzero(share.any(1))
            if not len(rows):
                continue
            band = slice(rows[0], rows[-1] + 1)
            k = self.order[n % self.samples]
            self._put(placed, n + early)
            sun = self.scene.lights[1]
            sun.dir[:], sun.pos[:] = self.sun[k], self.model.stat.center - 2 * self.model.stat.extent * self.sun[k]
            picture = self._draw(eye.drawn, (x0, y0 + band.start, x1, y0 + band.stop), self.jitter[k])
            # Each light adds the alpha of the surface once, so it is a multiple of 1 or of BACKGROUND_ALPHA.
            body = np.where(np.abs(picture[..., 3] - np.round(picture[..., 3])) < 0.002, share[band], 0)
            color[band] += picture[..., :3] * body[..., None]
            behind[band] += picture[..., :3] * (share[band] - body)[..., None]
            alpha[band] += body
        return color / count, alpha / count, behind / count

    def segment(self, eye: Eye, window: Window, placed: Placed) -> np.ndarray:
        """(H, W) int8 inside `window`: which body the centre of each pixel shows in the middle of its row's exposure,
        or -1. `placed` belongs to `band_times`."""
        self._mode(segment=True)
        x0, y0, x1, y1 = window
        bands = len(placed[0])
        band_of = np.clip((eye.row[y0:y1, x0:x1] + 0.5) * bands, 0, bands - 1).astype(int)
        numbers = np.full(self.scene.ngeom + 1, -1, np.int8)  # the last entry serves pixels that show nothing
        numbers[[b.segid for b in self.bodies]] = np.arange(len(self.bodies))
        out = np.full(band_of.shape, -1, np.int8)
        for n in range(band_of.min(), band_of.max() + 1):
            mine = band_of == n
            rows = np.flatnonzero(mine.any(1))
            if not len(rows):
                continue
            band = slice(rows[0], rows[-1] + 1)
            self._put(placed, n)
            code = np.round(self._draw(eye.drawn, (x0, y0 + band.start, x1, y0 + band.stop))[..., :3] * 255).astype(int)
            out[band][mine[band]] = numbers[code @ [1, 256, 65536] - 1][mine[band]]
        return out

    def depth(self, camera: Camera, placed: Placed) -> np.ndarray:
        """(H, W) m along the camera's axis to what the centre of each pixel shows, at the first time of `placed`."""
        self._mode(segment=True)
        self._put(placed, 0)
        width, height = camera.size
        seen = np.empty((height, width), np.float32)
        self.context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR.value  # 1 at NEAR
        self._look(camera, (0, 0, width, height))
        mujoco.mjr_readPixels(None, seen, mujoco.MjrRect(0, 0, width, height), self.context)
        mujoco.mjr_restoreBuffer(self.context)
        return NEAR * FAR / (seen[::-1].astype(float) * (FAR - NEAR) + NEAR)

    def _mode(self, segment: bool) -> None:
        for flag, value in (("SEGMENT", segment), ("IDCOLOR", segment), ("SHADOW", not segment)):
            self.scene.flags[getattr(mujoco.mjtRndFlag, f"mjRND_{flag}")] = value

    def _show(self, visible: bool) -> None:
        kind = mujoco.mjtGeom.mjGEOM_MESH if visible else mujoco.mjtGeom.mjGEOM_NONE
        for drawn in self.bodies:
            drawn.type = kind.value

    def _put(self, placed: Placed, n: int) -> None:
        for drawn, p, m in zip(self.bodies, placed.pos[n], placed.mat[n]):
            drawn.pos[:], drawn.mat[:] = p, m
        for body, x in placed.bent.items():
            mesh, faces = self.soft[body]
            first, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            self.model.mesh_vert[first : first + count] = (x[n] - placed.pos[n][body]) @ placed.mat[n][body]
            first, count = self.model.mesh_normaladr[mesh], self.model.mesh_normalnum[mesh]
            self.model.mesh_normal[first : first + count] = smooth(x[n], faces) @ placed.mat[n][body]
            mujoco.mjr_uploadMesh(self.model, self.context, mesh)

    def _draw(self, camera: Camera, window: Window, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """(H, W, 4) of the window. `shift` moves the sampled point away from the pixel centre, in pixels."""
        width, height = self._look(camera, window, shift)
        pixels = np.empty((height, width, 4), np.float32)
        GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_FLOAT, pixels)
        mujoco.mjr_restoreBuffer(self.context)
        return pixels[::-1]  # OpenGL counts rows from the bottom

    def _look(self, camera: Camera, window: Window, shift: tuple[float, float] = (0.0, 0.0)) -> tuple[int, int]:
        """Draw the window into the buffer, from its corner on. Its width and height."""
        x0, y0, x1, y1 = window
        fx, fy, cx, cy = camera.K[0, 0], camera.K[1, 1], camera.K[0, 2] - shift[0], camera.K[1, 2] - shift[1]
        left, right = (x0 - cx) / fx * NEAR, (x1 - cx) / fx * NEAR
        T = camera.T_world_cam
        for eye in self.scene.camera:  # left and right eye; MuJoCo draws their mean
            eye.pos[:], eye.forward[:], eye.up[:] = T[:3, 3], T[:3, 2], -T[:3, 1]
            eye.frustum_center, eye.frustum_width = (left + right) / 2, (right - left) / 2
            eye.frustum_top, eye.frustum_bottom = (cy - y0) / fy * NEAR, (cy - y1) / fy * NEAR
            eye.frustum_near, eye.frustum_far = NEAR, FAR
        width, height = int(x1 - x0), int(y1 - y0)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)
        return width, height


def smooth(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V, 3) one normal per vertex, the mean of its faces by their area."""
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    big = np.cross(b - a, c - a)
    total = np.stack([np.bincount(faces.ravel(), np.repeat(x, 3), len(vertices)) for x in big.T], -1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-300)


def _write_soft(path: Path, mesh: Mesh) -> None:
    """With one normal for every vertex, in the same order, so that both can be replaced in the compiled model."""
    lines = [f"v {_n(x)}" for x in mesh.vertices] + [f"vn {_n(x)}" for x in smooth(mesh.vertices, mesh.faces)]
    lines += [f"vt {_n(x)}" for x in mesh.uv.reshape(-1, 2)]
    for f, (a, b, c) in enumerate(mesh.faces + 1):
        lines.append(f"f {a}/{3 * f + 1}/{a} {b}/{3 * f + 2}/{b} {c}/{3 * f + 3}/{c}")
    path.write_text("\n".join(lines) + "\n")


def _film_xml(stage: Stage, size: tuple[int, int], folder: Path) -> Path:
    """A model that only holds what is seen."""
    world, sun = (next(x for x in stage.lights if x.kind == kind) for kind in ("world", "sun"))
    top = box(TABLE).moved((0, 0.25 - TABLE[1] / 2, -TABLE[2] / 2))
    top.uv = (top.vertices[top.faces][..., :2] - top.vertices[:, :2].min(0)) / TABLE[:2]  # seen from above only
    things = [("table", top.moved(*geom.mat_to_pose(stage.T_world_table)), (1, 1, 1), stage.table)]
    things += [(i, mesh, color, None) for i, (mesh, color) in stage.background.items()]
    fixed = [name for name, *_ in things]
    things += [(b.id, b.mesh, b.color, b.texture) for b in stage.bodies]
    assets, geoms = [], []
    bending = [b.id for b in stage.bodies if b.soft]
    # There is nothing behind table and wall; a strap is so far from the wall that a few places on the sun give stripes.
    no_shadow = ["table", "wall", *(b.id for b in stage.bodies if b.role == "drawn")]
    for name, mesh, color, image in things:
        if name in bending:
            _write_soft(folder / f"{name}.obj", mesh)
        else:
            write_obj(folder / f"{name}.obj", mesh)
        assets.append(f'<mesh name="{name}" file="{name}.obj"/>')
        if image is not None:
            media.write_image(folder / f"{name}.png", image)
            assets.append(f'<texture name="{name}" type="2d" file="{name}.png" colorspace="sRGB"/>')
        look = f'rgba="{_n(color)} {BACKGROUND_ALPHA if name in fixed else 1}"'
        look += "" if image is None else f' texture="{name}"'
        assets.append(f'<material name="{name}" {look} specular="0" shininess="0"/>')
        shadow = 'castshadow="false"' if name in no_shadow else ""
        geoms.append(f'<geom name="{name}" type="mesh" mesh="{name}" material="{name}" {shadow}/>')
    # Irradiance / pi is what OpenGL calls the diffuse colour of a light.
    diffuse = np.array(sun.radiance) * solid_angle(sun.size[0]) / np.pi
    path = folder / "film.xml"
    path.write_text(f"""<mujoco>
      <visual>
        <global offwidth="{size[0]}" offheight="{size[1]}"/>
        <headlight ambient="{_n(world.radiance)}" diffuse="0 0 0" specular="0 0 0"/>
        <quality shadowsize="512" offsamples="0"/>
        <map shadowclip="1"/>
      </visual>
      <statistic center="{_n(stage.T_world_table[:3, 3])}" extent="{stage.reach}"/>
      <asset>{"".join(assets)}</asset>
      <worldbody>
        <light type="directional" diffuse="{_n(diffuse)}" specular="0 0 0"/>
        {"".join(geoms)}
      </worldbody>
    </mujoco>""")
    return path


def _n(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.10g}" for v in values)
