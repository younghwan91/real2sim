"""The lens behind edges at known depths."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from real2sim.contract import Asset, Assets, Camera, geom, mesh
from real2sim.plate.focus import DISC, creases, fit, focus

FOCAL = 1600.0


FINE = 3  # the scene is drawn and blurred on a grid so much finer than the pixels


def through_the_lens(light: np.ndarray, diameter: float, psf: float) -> np.ndarray:
    """What the camera makes of one depth: every point becomes a disc (px), then a gaussian, then the pixels."""
    y, x = np.mgrid[-24:25, -24:25]
    disc = np.clip(diameter / 2 * FINE - np.hypot(x, y) + 0.5, 0, 1).astype(np.float32)
    disc[24, 24] = max(disc[24, 24], 1e-3)
    soft = cv2.GaussianBlur(cv2.filter2D(light, -1, disc / disc.sum()), (0, 0), psf * FINE)
    return cv2.resize(soft, None, fx=1 / FINE, fy=1 / FINE, interpolation=cv2.INTER_AREA)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """A black disc on a table, seen from above its rim: (assets, camera, sharp picture in linear light)."""
    folder = tmp_path_factory.mktemp("disc") / "meshes"
    folder.mkdir()
    solid = mesh.cylinder(0.065, 0.04).moved((0, 0, 0.02))
    mesh.write_obj(folder / "disc.obj", solid)
    size = (640, 480)
    K = np.array([[FOCAL, 0, 320], [0, FOCAL, 240], [0, 0, 1.0]])
    camera = Camera(size, K, geom.look_at(np.array([0, -0.48, 0.3]), np.array([0.0, 0, 0.03])), np.array([0.0]))
    light = np.full((size[1] * FINE, size[0] * FINE, 3), [0.35, 0.2, 0.1], np.float32)
    side, top = solid.vertices, solid.vertices[solid.vertices[:, 2] > 0.039]
    for corners, colour in ((side, (0.01, 0.01, 0.01)), (top, (0.06, 0.06, 0.07))):
        ring = cv2.convexHull(camera.project(corners)[0].astype(np.float32))
        cv2.fillConvexPoly(light, np.round((ring * FINE - 0.5) * 256).astype(np.int32), colour, shift=8)
    return Assets([Asset("disc", "background", [], "disc.obj", 0.0, [0.0] * 3)], folder, metric=True), camera, light


def test_reads_the_lens_off_the_rim_of_a_disc(scene):
    assets, camera, light = scene
    rim = creases("disc", assets, camera, None).reshape(-1, 3)
    y, x = np.mgrid[: camera.size[1], : camera.size[0]] + 0.5
    depth = rim[np.argmin((x[..., None] - rim[:, 0]) ** 2 + (y[..., None] - rim[:, 1]) ** 2, -1), 2]
    focus_m, aperture_m, psf = 0.47, 0.006, 0.4
    width = aperture_m * FOCAL * np.abs(1 / focus_m - 1 / depth)
    steps = np.linspace(0, width.max(), 24)
    soft = np.stack([through_the_lens(light, w, psf) for w in steps])
    at = np.clip(np.searchsorted(steps, width) - 1, 0, 22)
    share = ((width - steps[at]) / (steps[1] - steps[0]))[..., None]
    soft = np.take_along_axis(soft, at[None, ..., None], 0)[0] * (1 - share) + (
        np.take_along_axis(soft, at[None, ..., None] + 1, 0)[0] * share
    )
    picture = np.round(np.clip(geom.linear_to_srgb(soft), 0, 1) * 255).astype(np.float32)
    found, rows = focus(picture, [], camera, assets, None)
    assert len(rows) > 30
    assert found.focus_m == pytest.approx(focus_m, abs=0.01)
    assert found.aperture_m == pytest.approx(aperture_m, rel=0.1)
    assert found.scatter < 0.1


def test_one_width_everywhere_is_no_focus():
    depth, rng = np.linspace(0.4, 0.7, 30), np.random.default_rng(0)
    assert fit(depth, 0.8 * rng.normal(1, 0.1, 30), FOCAL) is None
    width = np.hypot(0.4, 0.006 * DISC * FOCAL * (1 / 0.5 - 1 / depth))
    found = fit(depth, width * rng.normal(1, 0.05, 30), FOCAL)
    assert (found.focus_m, found.aperture_m) == pytest.approx((0.5, 0.006), rel=0.05)
