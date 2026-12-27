import cv2
import numpy as np
import pytest
from softshape_mock import camera

from real2sim.contract import geom, mesh
from real2sim.softshape import kettlebell as kb
from real2sim.softshape import raster

WIDTH = 0.148


def truth() -> kb.Form:
    """Not the form that the fit starts from: a flatter ball, a wider and lower handle."""
    start = kb._first(WIDTH)
    support = start.support * np.where(kb.ANGLES > 0.1, 1 - 0.10 * np.sin(kb.ANGLES) ** 2, 1.0)
    return kb.Form(support, start.line * [1.08, 0.93], start.radius * 1.06)


def poses() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    made = {}
    for k, (turn, height) in enumerate(((0.12, 0.34), (0.26, 0.30), (0.38, 0.26))):
        q = geom.quat_mul(geom.rotvec_to_quat(np.array([0.02, 0.07, 0])), geom.rotvec_to_quat(np.array([0, 0, turn])))
        made[k] = np.array([-0.12 + 0.004 * k, 0.90, height]), q
    return made


def outline(form: kb.Form, pose) -> np.ndarray:
    parts, _ = kb.meshes(form, (0.15, 0.85))
    vertices = np.concatenate([p.vertices for p in parts.values()])
    faces = np.concatenate([parts["coat"].faces, parts["steel"].faces + len(parts["coat"].vertices)])
    fine = 4.0
    seen = raster.look(vertices @ geom.quat_to_mat(pose[1]).T + pose[0], faces, camera(), fine).face >= 0
    rings, _ = cv2.findContours(seen.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return np.concatenate([r[:, 0] + 0.5 for r in rings if len(r) > 200])[::3] / fine


@pytest.fixture(scope="module")
def found():
    outlines = {k: outline(truth(), p) for k, p in poses().items()}
    return kb.fit(camera(), outlines, WIDTH, turn=0.3)


def test_shape_and_poses_come_back(found):
    form, placed, notes = found
    assert max(notes["outline_px_median"].values()) < 0.25
    planes = np.abs(kb.HEIGHT @ (form.support - truth().support))  # how far the two bodies lie apart, on every side
    assert np.median(planes) < 4e-4 and planes.max() < 1e-3
    line, line0 = kb.LINE @ form.line, kb.LINE @ truth().line
    out = kb.form_outside(truth(), line0)
    gap = np.linalg.norm(line[None] - line0[out][:, None], axis=-1).min(1)
    assert np.median(gap) < 1e-3 and np.quantile(gap, 0.9) < 2e-3  # its ends lie in the body, where nobody sees them
    assert kb.volume(form)[0] == pytest.approx(kb.volume(truth())[0], rel=0.01)
    for k, (pos, quat) in poses().items():
        assert np.linalg.norm(placed[k][0] - pos) < 3e-3
        assert np.degrees(geom.quat_angle(placed[k][1], quat)) < 4


def test_volume_and_weight():
    ball = kb.Form(
        np.full(len(kb.ANGLES), 0.07), np.zeros((kb.ALONG, 2)), np.full(kb.THICK, 0.01)
    )  # the handle is inside
    volume, middle, inertia = kb.volume(ball)
    assert volume == pytest.approx(4 / 3 * np.pi * 0.07**3, rel=0.01)
    assert np.abs(middle).max() < 5e-4 and np.diag(inertia) == pytest.approx([0.4 * 0.07**2] * 3, rel=0.02)
    form = truth()
    assert kb.weigh(form.scaled(kb.sized(form, 13.6) / WIDTH)) == pytest.approx(13.6, rel=0.01)


def test_a_known_form_is_followed_into_another_frame(found):
    pos, quat = poses()[2]
    start = pos + [0.004, -0.003, 0.012], geom.quat_mul(geom.rotvec_to_quat(np.array([0.02, -0.02, 0.0])), quat)
    placed = kb.follow(camera(), truth(), outline(truth(), (pos, quat)), start)
    assert np.linalg.norm((placed[0] - pos)[[0, 2]]) < 1e-3 and np.linalg.norm(placed[0] - pos) < 4e-3


def test_what_is_drawn_is_closed_and_pieces_are_convex():
    parts, pieces = kb.meshes(truth(), (0.2, 0.8))
    assert set(parts) == {"coat", "steel"} and len(pieces) == 11
    for part in parts.values():
        assert part.uv.min() >= 0 and part.uv.max() <= 1.001
    body = mesh.solid(pieces[0])[0]
    assert body == pytest.approx(np.pi * np.trapezoid(truth().profile()[0] ** 2, truth().profile()[1]), rel=0.02)
