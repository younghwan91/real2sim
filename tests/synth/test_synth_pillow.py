"""The pillow under a weight: what `synth.pillow` says is true about it holds in its pictures and among its artifacts."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree
from synth_raster import draw

from real2sim.contract import Refused, Scene, call, geom, mesh
from real2sim.scene.modules import build
from real2sim.synth import bending
from real2sim.synth.generate import make

ALL = ("clip", "camera", "masks", "assets", "poses", "tracks", "params", "scene", "rollout", "appearance", "frames")


def test_everything_loads_and_shares_one_clock_and_one_grid(truth_pillow) -> None:
    got = {name: truth_pillow.load(name) for name in ALL}  # `load` checks each against the contract
    clip, camera, rollout = got["clip"], got["camera"], got["rollout"]
    assert clip.read().shape == (len(clip), *clip.size[::-1], 3)
    for name in ("camera", "poses", "tracks", "frames"):
        np.testing.assert_array_equal(got[name].t, clip.t)
    assert rollout.t[0] == 0 and rollout.t[-1] >= clip.t[-1]
    assert camera.T_world_cam[:2, 3] == pytest.approx([0, 0]) and camera.T_world_cam[0, 2] == pytest.approx(0, abs=1e-9)
    assert {o.id: o.role for o in got["masks"].objects} == {
        "pillow": "dynamic",
        "kettlebell": "dynamic",
        "strap": "drawn",
    }
    assert {q.provenance for q in got["params"].values.values()} == {"truth"}


def test_the_weight_comes_down_and_the_pillow_gives_way(truth_pillow) -> None:
    rollout, scene = truth_pillow.load("rollout"), truth_pillow.load("scene")
    touch = min(c["t"] for c in rollout.contacts if "kettlebell" in (c["a"], c["b"]))
    nodes = rollout.soft["pillow"]
    before = nodes[rollout.soft_t < touch]
    assert np.linalg.norm(before - scene.soft0["pillow"], axis=-1).max() < 5e-4, "nothing moves before it is touched"
    top = nodes[:, scene.soft0["pillow"][:, 2].argmax(), 2]
    assert top[0] - top[-1] > 0.08
    assert rollout.squeeze.min() > 0.1 and rollout.rope_pull["strap"].min() >= 0
    weight = (
        truth_pillow.load("params").get("/objects/kettlebell:density")
        * truth_pillow.load("assets").get("kettlebell").volume
    )
    assert weight == pytest.approx(13.6) and rollout.rope_pull["strap"][:10].mean() == pytest.approx(
        13.6 * 9.81, rel=0.03
    )


def test_the_pictures_show_the_artifacts(truth_pillow) -> None:
    """Outlines from the drawn meshes, the nodes and the camera alone, by a rasteriser that shares no code with the renderer."""
    camera, assets, rollout, masks = (truth_pillow.load(k) for k in ("camera", "assets", "rollout", "masks"))
    for f in (0, 40, 74):
        seen = draw(camera, assets, rollout, float(camera.t[f]))
        for i in masks.ids():
            mine, its = masks.mask(i)[f], seen == [a.id for a in assets.items].index(i)
            both, either = (mine & its).sum(), (mine | its).sum()
            assert either == 0 or both / either > (0.95 if i == "strap" else 0.99), (i, f, both, either)


def test_tracks_sit_on_the_nodes(truth_pillow) -> None:
    camera, scene, rollout, tracks, masks = (
        truth_pillow.load(k) for k in ("camera", "scene", "rollout", "tracks", "masks")
    )
    columns, which, weights = tracks.ties("pillow", scene.cells["pillow"])
    assert len(columns) == bending.PLACES["pillow"]
    at = mesh.carry(rollout.nodes("pillow", tracks.t), which, weights)
    off = np.linalg.norm(camera.project(at)[0] - tracks.uv[:, columns], axis=-1)
    assert off.max() < 0.05
    f, n = np.nonzero(tracks.visible)
    x, y = np.floor(tracks.uv[f, n]).astype(int).T
    shown = np.stack([masks.mask(i) for i in tracks.objects])
    assert shown[tracks.object[n], f, y, x].all()
    assert 0.5 < tracks.visible[-1, columns].mean() < 0.95, "the weight hides some of them in the end"


def test_the_cloth_in_the_pictures_moves_with_the_tracks(truth_pillow) -> None:
    """A tracker that knows nothing of the scene finds the same movement between two pictures. It takes a place to stay as bright as it
    is, and the shade of the cloth changes as it turns, so it gets the pattern without the light: every pixel over the mean around it."""
    film, tracks = truth_pillow.load("frames").read(), truth_pillow.load("tracks")
    grey = [cv2.cvtColor(np.asarray(film[f]), cv2.COLOR_RGB2GRAY).astype(np.float32) for f in (70, 74)]
    grey = [np.clip(128 * g / cv2.GaussianBlur(g, (0, 0), 6), 0, 255).astype(np.uint8) for g in grey]
    use = (tracks.object == 0) & tracks.visible[70] & tracks.visible[74]
    start, end = (tracks.uv[f, use].astype(np.float32) - 0.5 for f in (70, 74))  # OpenCV has pixel centres at 0
    found, ok, _ = cv2.calcOpticalFlowPyrLK(*grey, start[:, None], None, winSize=(15, 15), maxLevel=2)
    off = (found[:, 0] - end)[ok[:, 0] > 0]
    assert len(off) > 25 and np.linalg.norm(end - start, axis=1).max() > 1
    assert np.median(np.linalg.norm(off, axis=1)) < 0.2
    assert np.abs(np.median(off, axis=0)).max() < 0.05, "no shift that all of them share"


def test_the_camera_has_the_shape_of_its_first_picture(truth_pillow) -> None:
    """Every place that it knows lies on what the picture shows there: the table, the wall or a thing."""
    camera, assets, rollout, masks = (truth_pillow.load(k) for k in ("camera", "assets", "rollout", "masks"))
    with np.load(camera.points) as kept:
        xyz, sure = kept["xyz"], kept["confidence"]
    height, width = sure.shape
    x, y = np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height)
    places = geom.transform(camera.T(), xyz.reshape(-1, 3).astype(float))
    np.testing.assert_allclose(camera.project(places)[0], np.stack([x, y], -1).reshape(-1, 2) * camera.size, atol=0.02)
    inner = lambda m: cv2.erode(cv2.resize(m.astype(np.uint8), (width, height)), np.ones((5, 5), np.uint8)).ravel() > 0
    seen = [masks.mask(i)[0] for i in masks.ids()]
    behind, wall = inner(~np.any(seen, 0)), mesh.read_obj(assets.visual_path("wall")).vertices[:, 1].min()
    off = np.minimum(np.abs(places[behind, 2]), np.abs(places[behind, 1] - wall))
    assert np.quantile(off, 0.99) < 1e-3 and sure.min() == 1
    cloth = cKDTree(rollout.surface(assets, "pillow", 0.0))
    assert cloth.query(places[inner(masks.mask("pillow")[0])])[0].max() < 0.015  # its vertices are up to 2 cm apart


def test_scene_build_finds_the_scene_from_the_poses(truth_pillow, tmp_path) -> None:
    inputs = {name: truth_pillow.dir(name) for name in ("camera", "assets", "poses")}
    call(build, inputs, tmp_path, {"rope_frames": [18, 30], "rope_m": 0.7, "rope_stretch": 1.3})
    made, true = Scene.load(tmp_path / "scene"), truth_pillow.load("scene")
    np.testing.assert_allclose(made.soft0["pillow"], true.soft0["pillow"], atol=1e-4)
    assert np.linalg.norm(made.pos0["kettlebell"] - true.pos0["kettlebell"]) < 2e-3
    assert geom.quat_angle(made.quat0["kettlebell"], true.quat0["kettlebell"]) < 1e-2
    (mine,), (its,) = made.ropes, true.ropes
    assert mine.speed == pytest.approx(its.speed, rel=0.03)
    np.testing.assert_allclose(mine.point, its.point, atol=2e-3)
    np.testing.assert_allclose(mine.upper(0.5), its.upper(0.5), atol=5e-3)


def test_the_file_that_can_be_fetched_is_the_one_the_code_wants() -> None:
    listed = json.loads((bending.RUN.parent / "source.json").read_text())["files"]
    assert [(f["path"], f["sha256"]) for f in listed] == [(bending.RUN.name, bending.RUN_SHA256)]


def test_without_its_run_or_with_another_one_it_does_not_go_on(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bending, "RUN", tmp_path / "mock-pillow" / "run-1.npz")
    with pytest.raises(FileNotFoundError, match="fetch_clip.py mock-pillow"):  # it can be fetched, so nothing is kept
        bending.run()
    bending.RUN.parent.mkdir()
    bending.RUN.write_bytes(b"another run")
    with pytest.raises(Refused, match="another run"):
        bending.run()


def test_there_is_one_take(tmp_path) -> None:
    with pytest.raises(ValueError, match="one take"):
        make("pillow", tmp_path / "x", take=1)
