"""A pattern painted on a block is read off a picture of it that was made with rays alone."""

import numpy as np
import pytest

from real2sim.contract import Appearance, Asset, Assets, Camera, CameraProfile, Material, Shape, geom, mesh
from real2sim.light import fit, paint, rays

SIZE = (0.015, 0.025, 0.075)
WIDTH, HEIGHT = 640, 360


def pattern(point: np.ndarray) -> np.ndarray:
    """A paint with bands and a light rim along the edges, by the place on the block (..., 3) m."""
    bands = 0.5 + 0.2 * np.sin(point @ [300.0, 200.0, 250.0])
    close = np.sort(np.abs(np.abs(point) - np.array(SIZE) / 2), axis=-1)[..., 1] < 0.0015  # to a second side
    return np.stack([bands, 0.6 * bands, 0.3 * bands], -1) * np.where(close, 1.3, 1.0)[..., None]


@pytest.fixture(scope="module")
def baked():
    eye, target = np.array([-0.06, 0.0, 0.14]), np.array([0.0, 0.2, 0.0375])
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(ahead, [0, 0, 1.0]) / np.linalg.norm(np.cross(ahead, [0, 0, 1.0]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([right, np.cross(ahead, right), ahead], -1), eye
    K = np.array([[1100.0, 0, WIDTH / 2], [0, 1100.0, HEIGHT / 2], [0, 0, 1]])
    camera = Camera(size=(WIDTH, HEIGHT), K=K, T_world_cam=T, t=np.zeros(1))
    shape = mesh.box(SIZE, 0.001)
    pos, quat = np.array([0.0, 0.2, SIZE[2] / 2]), geom.rotvec_to_quat(np.array([0, 0, 0.2]))
    things = {"block": [rays.convex(shape.vertices).moved(pos, quat)]}
    seen = rays.look(camera, (WIDTH, HEIGHT), things, ["block"])
    on = seen.owner == 0
    light = np.where(on[..., None], 0.4 + 0.3 * np.abs(seen.normal[..., :1]) * np.ones(3), np.nan)
    sheen = np.full((HEIGHT, WIDTH, 3), 0.02)
    colour = pattern((seen.point - pos) @ geom.quat_to_mat(quat))
    real = np.where(on[..., None], colour * np.nan_to_num(light) + sheen, 0.9)
    photo = paint.Photo(real, light, sheen, things, {"block": (pos, quat)}, {"block": on})
    skin = paint.skin(shape, 256)
    return (
        skin,
        photo,
        camera,
        paint.bake(skin, "block", [photo], camera, CameraProfile(), np.array([0.5, 0.3, 0.15]), False),
    )


def test_what_the_picture_shows_is_in_the_paint_edges_included(baked):
    skin, photo, camera, found = baked
    pixel, facing = paint.seen(skin, "block", photo, camera)
    shown = (facing > 0.2) & (paint._depth(pixel, facing, photo.masks["block"], camera.size) > paint.NEAR)
    assert shown.sum() > 5000 and (shown & ~skin.flat).sum() > 200
    error = np.abs(found - pattern(skin.point))[shown].max(-1)
    assert np.median(error) < 0.01 and np.percentile(error, 90) < 0.06


def test_a_side_that_no_picture_shows_has_the_paint_of_the_side_across(baked):
    skin, photo, camera, found = baked
    _, facing = paint.seen(skin, "block", photo, camera)
    hidden = [side for side in range(6) if not (facing[skin.side == side] > 0).any()]
    across = [side for side in hidden if side ^ 1 not in hidden]
    assert across
    for side in across:
        axis = side // 2
        here = (skin.side == side) & skin.flat
        mirrored = skin.point[here] * np.where(np.arange(3) == axis, -1, 1)
        error = np.abs(found[here] - pattern(mirrored)).max(-1)
        assert np.median(error) < 0.03


def test_a_channel_that_the_camera_cut_off_comes_from_the_paint_that_fits_all_sides(baked):
    """Yellow under a sheen: the file has no blue at all, so the picture alone would make the paint as blue as can be."""
    skin, photo, camera, _ = baked
    profile = CameraProfile(colors=geom.P3_TO_SRGB)
    yellow = np.array([0.8, 0.5, 0.01])
    light = np.where(np.isfinite(photo.light), 0.9, np.nan)
    real = profile.to_linear(profile.to_display(np.nan_to_num(light) * yellow + photo.sheen))
    assert (profile.to_display(real)[np.isfinite(light[..., 0]), 2] == 0).all()
    shown = paint.Photo(real, light, photo.sheen, photo.things, photo.poses, photo.masks)
    found = paint.bake(skin, "block", [shown], camera, profile, yellow, False)
    np.testing.assert_allclose(np.median(found[skin.side >= 0], axis=0), yellow, atol=0.01)


def test_a_pose_that_is_a_pixel_off_brings_no_background_into_the_paint(baked):
    """The mask says where the thing really is."""
    skin, photo, camera, _ = baked
    even = np.where(np.isfinite(photo.light), 0.55, np.nan)  # so that only the background can go wrong
    real = np.where(photo.masks["block"][..., None], (photo.real - photo.sheen) / photo.light * 0.55 + photo.sheen, 0.9)
    moved = [np.roll(x, 2, axis=1) for x in (real, photo.masks["block"])]
    shown = paint.Photo(moved[0], even, photo.sheen, photo.things, photo.poses, {"block": moved[1]})
    found = paint.bake(skin, "block", [shown], camera, CameraProfile(), np.array([0.5, 0.3, 0.15]), False)
    blue = found[skin.side >= 0][:, 2]  # of the paint it is 0.27 at most, of the background 1.6
    assert np.percentile(blue, 99.9) < 0.3


def test_a_shadow_that_was_drawn_in_the_wrong_place_is_not_painted_on(baked):
    """A block of one paint with scratches: the picture has a neighbour's shadow, the drawing has it 4 mm lower."""
    skin, photo, camera, _ = baked
    plain, scratch = np.array([0.6, 0.2, 0.1]), lambda p: np.where(np.abs(p[..., 2:] - 0.01) < 0.0006, 0.7, 1.0)
    pos, quat = photo.poses["block"]
    seen = rays.look(camera, camera.size, photo.things, ["block"])
    place = (seen.point - pos) @ geom.quat_to_mat(quat)
    shadow = [0.35 + 0.65 / (1 + np.exp(-(place[..., 2:] - at) / 0.0008)) for at in (0.0, -0.004)]
    real, drawn = (photo.light * x for x in shadow)
    real = np.where(photo.masks["block"][..., None], real * plain * scratch(place) + photo.sheen, 0.9)
    shown = paint.Photo(real, drawn, photo.sheen, photo.things, photo.poses, photo.masks)
    raw, found = (paint.bake(skin, "block", [shown], camera, CameraProfile(), plain, one) for one in (False, True))
    _, facing = paint.seen(skin, "block", photo, camera)
    front = (facing > 0.5) & skin.flat & (np.abs(skin.point[..., 2]) < 0.03)
    off = [np.abs(x / (plain * scratch(skin.point)) - 1).max(-1)[front] for x in (raw, found)]
    assert np.percentile(off[0], 95) > 0.4  # without it the band between the two shadows is in the paint
    assert np.percentile(off[1], 95) < 0.13
    line = front & (np.abs(skin.point[..., 2] - 0.01) < 0.0002)
    assert np.median(found[line] / plain) == pytest.approx(0.7, abs=0.1)


def test_a_look_names_the_meshes_it_was_painted_on(tmp_path, monkeypatch):
    """And forgets what an older look was painted on: a renderer refuses paint on another mesh."""
    mesh.write_obj(tmp_path / "block.obj", mesh.box(SIZE, 0.001))
    assets = Assets([Asset("block", "dynamic", [Shape("box", list(SIZE))], "block.obj", 1e-6, [1e-6] * 3)], tmp_path)
    bench = fit.Bench(None, None, None, assets, None, [], [], 1.0, np.zeros(3))
    monkeypatch.setattr(fit, "_photos", lambda b, look: [])
    monkeypatch.setattr(paint, "bake", lambda skin, *_: np.full((*skin.side.shape, 3), 0.5))
    older = Appearance({"block": Material([0.5] * 3)}, painted_on={"block": "0" * 64, "gone": "1" * 64})
    look, _ = fit.repaint(bench, older, tmp_path / "textures")
    assert look.painted_on == {"block": assets.mesh_sha256("block")} and not look.check()
