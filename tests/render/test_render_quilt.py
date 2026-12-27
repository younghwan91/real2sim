"""Table that nobody saw: its grain, and the paint of surfaces behind other things and beside the picture."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from render_truth import Table

from real2sim.render.paint import BEYOND, RIM, Paint
from real2sim.render.quilt import laid


def _wood(camera) -> np.ndarray:
    """(H, W, 3) boards seen by the camera: lines along y, 2 to 8 mm wide, that change slowly on their way."""
    x, y = np.meshgrid(np.arange(camera.size[0]) + 0.5, np.arange(camera.size[1]) + 0.5)
    rays = np.stack([x, y, np.ones_like(x)], -1) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    place = camera.T()[:3, 3] + rays * (-camera.T()[2, 3] / rays[..., 2:])
    waves = np.random.default_rng(0).uniform([0.002, 0, -0.3], [0.008, 2 * np.pi, 0.3], (12, 3))
    tone = sum(
        np.sin(2 * np.pi * place[..., 0] / width + phase + turn * place[..., 1] / 0.05) for width, phase, turn in waves
    )
    return np.repeat(0.5 + 0.025 * tone[..., None], 3, -1).astype(np.float32)


def _grain(picture: np.ndarray, where: np.ndarray) -> tuple[float, float]:
    """How strong the fine detail is, and its direction in degrees."""
    fine = picture[..., 1] - cv2.GaussianBlur(picture[..., 1], (0, 0), 3)
    dy, dx = np.gradient(cv2.GaussianBlur(fine, (0, 0), 0.7))
    a, b, c = ((u * v)[where].mean() for u, v in ((dx, dx), (dx, dy), (dy, dy)))
    return float(fine[where].std()), float(np.degrees(np.arctan2(2 * b, a - c) / 2))


def test_grain_goes_on_with_its_direction_and_strength(tmp_path) -> None:
    camera = Table(tmp_path, {}, size=(640, 360)).camera
    wood = _wood(camera)
    known = np.ones(wood.shape[:2], bool)
    known[150:230, 380:520] = False
    made = laid(np.where(known[..., None], wood, 0), known, np.ones_like(known), camera)
    assert (made[known] == wood[known]).all()
    hole = cv2.erode((~known).astype(np.uint8), np.ones((9, 9))) > 0
    (strong, slant), (truly, straight) = _grain(made, hole), _grain(wood, hole)
    print(f"grain {strong:.4f} for {truly:.4f}, direction {slant:.1f} for {straight:.1f} degrees")
    assert strong == pytest.approx(truly, rel=0.25) and abs(slant - straight) < 5


def test_what_stood_in_front_leaves_no_image(tmp_path) -> None:
    """A black thing on the table and a grey wall: for another camera each surface has only its own colour, everywhere."""
    camera = Table(tmp_path, {}, size=(640, 360)).camera
    color, shows = _wood(camera), np.ones((360, 640), np.uint8)
    color[:60], shows[:60] = 0.8, 2
    color[40:200, 300:420], shows[40:200, 300:420] = 0.01, 3
    even = np.ones((360, 640), np.float32)
    paint = Paint(camera, color, even, np.zeros_like(color), shows, ["support", "wall", "thing"], 0.0)
    wide, parts = paint.whole
    aside, above = (round(share * n) for share, n in zip(BEYOND, camera.size))
    assert wide.size == (640 + 2 * aside, 360 + 2 * above)
    assert np.allclose(
        wide.project(np.array([[0.0, 0.4, 0.0]]))[0] - camera.project(np.array([[0.0, 0.4, 0.0]]))[0], (aside, above)
    )
    table, wall, thing = (parts[name]["color"] for name in ("support", "wall", "thing"))
    seen = (
        np.pad(cv2.erode((shows == 1).astype(np.uint8), np.ones((2 * RIM + 3,) * 2)), ((above, above), (aside, aside)))
        > 0
    )
    assert np.abs(table - np.pad(color, ((above, above), (aside, aside), (0, 0))))[seen].max() < 1e-6
    assert 0.15 < table.min() and table.max() < 0.85  # the thing has 0.01
    assert table[above + 60 : above + 200, aside + 300 : aside + 420].mean() == pytest.approx(0.5, abs=0.03)
    assert np.ptp(wall) < 1e-4 and np.ptp(thing) < 1e-4
    own, same = paint.seen_from(camera)
    assert own is camera and all(looks["color"] is color for looks in same.values())
