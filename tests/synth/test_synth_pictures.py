"""The conventions of the bench: pictures, masks, poses, camera and light have to tell the same story."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from synth_raster import draw

from real2sim.contract import CameraProfile, geom, media
from real2sim.contract.mesh import read_obj
from real2sim.synth import scenes
from real2sim.synth.render import Eye, Renderer, sub_times
from real2sim.synth.truth import Truth

BLOCKS = list(scenes.BLOCKS)


def agreement(truth: Truth, view: str, frame: int, cuts: int = 0) -> dict[str, tuple[float, float]]:
    """{id: (IoU, distance of the centroids in px)} of the true masks and the outlines drawn from the other artifacts."""
    there = truth.view(view)
    camera, masks, clip, assets = there.load("camera"), there.load("masks"), there.load("clip"), truth.load("assets")
    drawn = draw(camera, assets, truth.load("rollout"), clip.t[frame], clip.readout_s, cuts)
    out = {}
    for index, asset in enumerate(assets.items):
        if asset.role == "background" or (drawn == index).sum() < 150:  # below that a single pixel is almost 0.01
            continue
        mine, true = drawn == index, masks.mask(asset.id)[frame]
        shift = [np.mean(a) - np.mean(b) for a, b in zip(np.nonzero(mine), np.nonzero(true))]
        out[asset.id] = (mine & true).sum() / (mine | true).sum(), float(np.hypot(*shift))
    return out


@pytest.mark.parametrize("view", ["main", "left", "right"])
def test_masks_are_where_mesh_pose_camera_and_shutter_say(truth_domino, view):
    for frame in (0, 24, 31, 33, 45, 59):
        found = agreement(truth_domino, view, frame)
        assert len(found) >= 5
        for name, (iou, shift) in found.items():
            if name == "stick" and frame == 0:
                continue  # its first rows are exposed before the rollout starts
            assert iou > 0.96 and shift < 0.3, (view, frame, name, iou, shift)
            if frame == 0:  # standing still, to the pixel: half a pixel of error would leave 0.94
                assert iou > 0.995 and shift < 0.02, (view, name, iou, shift)


@pytest.mark.parametrize("name", ["truth_slide_bounce", "truth_stack_push"])
def test_masks_of_ball_can_and_convex_pieces(name, request):
    truth = request.getfixturevalue(name)
    for view in ("main", "right"):
        for frame in (1, 8, 16, 41):
            found = agreement(truth, view, frame)
            assert set(found) == set(truth.load("scene").roles)
            for thing, (iou, shift) in found.items():  # on the long rod ten pixels already move the centroid by 0.3 px
                assert iou > 0.99 or (iou > 0.96 and shift < 0.3), (view, frame, thing, iou, shift)


def test_a_low_sun_throws_shadows_that_the_camera_sees(synth):
    """Beside the row, where `seed` alone leaves the table lit: its shadows hide behind the blocks and between them."""
    shaded = {}
    for sun in (None, (298, 18)):
        truth = synth("domino", size=(384, 216), frames=2, views=(), sun=sun)
        look, row = truth.load("appearance"), truth.load("masks").mask("yellow")[0]
        empty, seen = look.camera.to_display(look.plate).mean(-1), truth.load("frames").read(0, 1)[0].mean(-1) / 255
        beside = np.arange(row.shape[1]) < np.flatnonzero(row.any(0))[0] - 2
        shaded[sun] = int((seen < 0.95 * empty)[:, beside].sum())
    assert shaded[None] < 50 and shaded[298, 18] > 500, shaded


def test_masks_follow_the_distortion_of_the_lens(synth):
    truth = synth("domino", size=(384, 216), frames=2, views=(), dist=(-0.3, 0.1, 0.001, -0.001, 0.0))
    camera, corner = truth.load("camera"), truth.load("poses").pos["yellow"][0]
    moved = camera.project(corner)[0] - geom.project(corner, camera.K, camera.T_world_cam)[0]
    assert np.linalg.norm(moved) > 1.0, "the test needs a lens that moves things"
    found = agreement(truth, "main", 0, cuts=2)
    for name in BLOCKS:  # outlines are within 1/8 px; picking the nearest whole pixel instead left 0.96 and 0.45 px
        assert found[name][0] > 0.985 and found[name][1] < 0.1, (name, found[name])


def test_textures_lie_on_the_mesh_as_its_coordinates_say(truth_stack_push):
    """Colour in the picture against the texture read at the OBJ's coordinates, (0, 0) at the bottom left."""
    assets, camera, look = (truth_stack_push.load(name) for name in ("assets", "camera", "appearance"))
    pos, quat = (truth_stack_push.load("poses").__dict__[name]["bracket"][0] for name in ("pos", "quat"))
    mesh = read_obj(assets.visual_path("bracket"))
    image = geom.srgb_to_linear(media.read_image(assets.meshes / assets.get("bracket").texture) / 255.0)
    picture = look.camera.to_linear(truth_stack_push.load("frames").read(0, 1)[0] / 255.0)
    ids = draw(camera, assets, truth_stack_push.load("rollout"), 0.0)
    corners, charts = geom.transform(geom.pose_to_mat(pos, quat), mesh.vertices)[mesh.faces], mesh.uv
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    eye = camera.T_world_cam[:3, 3]
    seen, painted = [], []
    for weights in np.random.default_rng(0).dirichlet([2, 2, 2], 60):
        points, uv = np.einsum("k,fkj->fj", weights, corners), np.einsum("k,fkj->fj", weights, charts)
        x, y = np.floor(camera.project(points)[0]).astype(int).T
        around = np.all([ids[y + dy, x + dx] == 0 for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
        front = ((eye - points) * normal).sum(-1) > 0
        hidden = _behind_itself(points, corners, eye)
        for i in np.flatnonzero(around & front & ~hidden):
            row, column = (1 - uv[i, 1]) * image.shape[0], uv[i, 0] * image.shape[1]
            seen.append(picture[y[i], x[i]]), painted.append(image[int(row), int(column)])
    seen, painted = np.array(seen), np.array(painted)
    assert len(seen) > 150
    hue, hue_painted = (c / c.sum(-1, keepdims=True) for c in (seen, painted))  # the light changes the sum
    assert np.corrcoef(hue.ravel(), hue_painted.ravel())[0, 1] > 0.9


def _behind_itself(points: np.ndarray, corners: np.ndarray, eye: np.ndarray) -> np.ndarray:
    """Whether another triangle of the same mesh is between each point and the eye."""
    a, u, v = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    out = np.zeros(len(points), bool)
    for i, point in enumerate(points):
        ray = eye - point
        p = np.cross(ray, v)
        det = (u * p).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((point - a) * p).sum(-1) / det
            q = np.cross(point - a, u)
            r, t = (q @ ray) / det, (q * v).sum(-1) / det
        out[i] = np.any((s >= 0) & (r >= 0) & (s + r <= 1) & (t > 1e-3) & (t < 1))
    return out


def test_smear_and_bend_of_the_picture_equal_the_mean_over_the_exposure_of_each_row(truth_domino):
    """Coverage as the renderer adds it up, against outlines at 24 times within the exposure."""
    camera, clip = truth_domino.load("camera"), truth_domino.load("clip")
    assets, rollout = truth_domino.load("assets"), truth_domino.load("rollout")
    stage = scenes.build("domino")
    renderer = Renderer(stage, camera.size)
    try:
        t = clip.t[33] + sub_times(clip.exposure_s, clip.readout_s, 16)
        poses = [rollout.at(b.id, t) for b in stage.bodies]
        placed = renderer.place(*(np.stack(x, 1) for x in zip(*poses)))
        whole = (0, 0, *camera.size)
        cover = renderer.layers(Eye(camera), whole, placed, clip.exposure_s, clip.readout_s, 16)[1]
    finally:
        renderer.close()
    ids = [i for i, a in enumerate(assets.items) if a.role != "background"]
    open_at = clip.exposure_s * ((np.arange(24) + 0.5) / 24 - 0.5)
    mean = np.mean([np.isin(draw(camera, assets, rollout, clip.t[33] + s, clip.readout_s), ids) for s in open_at], 0)
    smeared = (mean > 0.05) & (mean < 0.95)
    assert smeared.sum() > 1000, "the test needs a frame with fast blocks"
    assert np.abs(cover - mean)[smeared].mean() < 0.05
    assert (cover - mean)[smeared].mean() == pytest.approx(0, abs=0.01)
    column = np.arange(camera.size[0]) + 0.5
    assert (cover @ column).sum() / cover.sum() == pytest.approx((mean @ column).sum() / mean.sum(), abs=0.05)


def test_the_picture_has_the_colours_that_material_and_light_give(truth_domino_simple):
    """The front of a matte block: base colour x (light from everywhere + sun x cosine)."""
    look, camera = truth_domino_simple.load("appearance"), truth_domino_simple.load("camera")
    poses, assets = truth_domino_simple.load("poses"), truth_domino_simple.load("assets")
    picture = look.camera.to_linear(truth_domino_simple.load("frames").read(0, 1)[0] / 255.0)
    world, sun = (next(x for x in look.lights if x.kind == kind) for kind in ("world", "sun"))
    irradiance = np.array(sun.radiance) * scenes.solid_angle(sun.size[0])
    for name in BLOCKS:
        T = geom.pose_to_mat(poses.pos[name][0], poses.quat[name][0])
        half = np.array(assets.get(name).collision[0].size) / 2
        corners = np.array([[-0.6, -1, -0.6], [0.6, -1, -0.6], [0.6, -1, 0.6], [-0.6, -1, 0.6]]) * half
        face = np.zeros(camera.size[::-1], np.uint8)
        cv2.fillConvexPoly(face, np.round(camera.project(geom.transform(T, corners))[0] - 0.5).astype(np.int32), 1)
        cosine = max(0.0, -T[:3, 1] @ geom.quat_to_mat(np.array(sun.quat))[:, 2])
        want = np.array(look.materials[name].base_color) * (np.array(world.radiance) + irradiance / np.pi * cosine)
        assert picture[face > 0].mean(0) == pytest.approx(want, rel=0.03, abs=0.002), name


def test_the_video_shows_the_frames(truth_domino):
    """Same place and brightness after sRGB, H.264 and noise."""
    clip, frames, look = (truth_domino.load(name) for name in ("clip", "frames", "appearance"))
    for frame in (0, 33):
        seen, true = clip.read(frame, frame + 1)[0].astype(float), frames.read(frame, frame + 1)[0].astype(float)
        assert np.abs(seen.mean((0, 1)) - true.mean((0, 1))).max() < 0.6
        assert 1.0 < np.abs(seen - true).mean() < 6.0  # noise, but nothing else
        shift, _ = cv2.phaseCorrelate(seen.mean(-1), true.mean(-1))
        assert np.hypot(*shift) < 0.05
    assert look.camera.shutter_s == clip.exposure_s and look.camera.readout_s == clip.readout_s


def test_the_plate_is_the_scene_without_the_things_and_their_shadows(truth_domino_simple):
    look, masks = truth_domino_simple.load("appearance"), truth_domino_simple.load("masks")
    things = np.any([masks.mask(i) for i in masks.ids()], 0)
    assert np.array_equal(look.plate_count, (~things).sum(0))
    plate = np.round(look.camera.to_display(look.plate) * 255)
    near = cv2.dilate(things[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # an edge covers a part of its pixels
    difference = (truth_domino_simple.load("frames").read(0, 1)[0] - plate)[~near]
    assert difference.max() <= 1 and difference.min() < -20  # things only take light away: that is their shadow
    assert np.mean(np.abs(difference).max(-1) <= 1) > 0.7


def test_no_rolling_shutter_and_no_smear_in_the_simple_clip(truth_domino_simple):
    clip = truth_domino_simple.load("clip")
    assert (
        clip.readout_s == 0
        and clip.exposure_s == 0
        and truth_domino_simple.load("appearance").camera == CameraProfile()
    )
    for name, (iou, shift) in agreement(truth_domino_simple, "main", 33).items():
        assert iou > 0.99 and shift < 0.05, (name, iou, shift)
