"""`scene.build` against the synthetic domino, whose true scene is known."""

import re
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Asset, Camera, Refused, Rollout, Scene, call, geom, load_engine, mesh
from real2sim.scene.modules import build
from real2sim.synth import oracle
from real2sim.synth.truth import Truth

BEFORE = [0, 8]  # frames; the stick arrives at frame 9


def built(truth: Truth, out: Path, **params) -> Scene:
    call(build, {k: truth.dir(k) for k in ("camera", "assets", "poses")}, out, {"driver_frames": BEFORE} | params)
    return Scene.load(out / "scene")


def apart(scene: Scene, true: Scene) -> dict[str, float]:
    """The largest errors of the start and of the driver over the whole clip."""
    t = np.linspace(true.t0, true.t0 + true.duration, 300)
    mine, its = (Rollout(s.driver_t["stick"], s.driver_pos, s.driver_quat) for s in (scene, true))
    stick, wanted = mine.at("stick", t), its.at("stick", t)
    return {
        "start_mm": 1e3 * max(np.linalg.norm(scene.pos0[i] - p) for i, p in true.pos0.items()),
        "start_deg": np.degrees(max(geom.quat_angle(scene.quat0[i], q) for i, q in true.quat0.items())),
        "stick_mm": 1e3 * np.linalg.norm(stick[0] - wanted[0], axis=-1).max(),
        "stick_deg": np.degrees(geom.quat_angle(stick[1], wanted[1]).max()),
    }


def test_true_poses_give_the_true_scene(truth_domino: Truth, tmp_path: Path) -> None:
    scene, true = built(truth_domino, tmp_path), truth_domino.load("scene")
    assert max(apart(scene, true).values()) < 0.02
    assert scene.roles == true.roles and scene.surfaces == true.surfaces and scene.metric
    assert not any(v.any() for v in (*scene.linvel0.values(), *scene.angvel0.values()))
    assert min(np.diff(scene.driver_t["stick"])) <= 1 / 240 + 1e-9


def test_noisy_poses(truth_domino: Truth, tmp_path: Path) -> None:
    noise = {"truth": str(truth_domino.root), "sigma_mm": 0.3, "sigma_deg": 0.3, "lost": 0.1}
    call(oracle.poses, {}, tmp_path / "noisy", noise)
    inputs = {"poses": tmp_path / "noisy" / "poses"} | {k: truth_domino.dir(k) for k in ("camera", "assets")}
    call(build, inputs, tmp_path / "out", {"driver_frames": BEFORE})
    off = apart(Scene.load(tmp_path / "out" / "scene"), truth_domino.load("scene"))
    assert off["start_mm"] < 3 and off["start_deg"] < 0.5, off  # 3 mm of noise along the ray, 9 frames


def corners(camera: Camera, asset: Asset, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """(8, 2) pixels at a width of 1280."""
    points = mesh.box(asset.collision[0].size).vertices @ geom.quat_to_mat(quat).T + pos
    return camera.project(points)[0] * 1280 / camera.size[0]


def information(camera: Camera, asset: Asset, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """What the eight corners, each seen to half a pixel, say about a pose."""
    moved = [(pos + d[:3], geom.quat_mul(geom.rotvec_to_quat(d[3:]), quat)) for d in 1e-6 * np.eye(6)]
    slope = np.stack([corners(camera, asset, *m) - corners(camera, asset, pos, quat) for m in moved], -1) / 1e-6
    return np.einsum("npi,npj->ij", slope, slope) / 0.5**2


def test_a_block_put_on_the_table_stays_in_the_picture(truth_domino: Truth, tmp_path: Path) -> None:
    """Height and distance go together along the viewing ray: a block measured 2 mm too high there comes down along it."""
    camera, assets, poses = (truth_domino.load(k) for k in ("camera", "assets", "poses"))
    for asset in (a for a in assets.items if a.role == "dynamic"):
        pos, quat = poses.pos[asset.id], poses.quat[asset.id]
        ray = camera.T_world_cam[:3, 3] - pos[0]
        pos += 0.002 * ray / ray[2]
        poses.info[asset.id][np.isfinite(pos).all(1)] = information(camera, asset, pos[0], quat[0])
    poses.save(tmp_path / "poses")
    inputs = {"poses": tmp_path / "poses"} | {k: truth_domino.dir(k) for k in ("camera", "assets")}
    call(build, inputs, tmp_path / "out", {"driver_frames": BEFORE})
    scene = Scene.load(tmp_path / "out" / "scene")
    for i, pos in scene.pos0.items():
        now = corners(camera, assets.get(i), pos, scene.quat0[i])
        before = corners(camera, assets.get(i), poses.pos[i][0], poses.quat[i][0])
        # The ends move by 1.7 px: 5 mm further away it is 1 % smaller.
        assert np.linalg.norm((now - before).mean(0)) < 0.5, i
    assert apart(scene, truth_domino.load("scene"))["start_mm"] < 0.1


def test_the_scene_file_holds_geometry_only(truth_domino: Truth, tmp_path: Path) -> None:
    text = built(truth_domino, tmp_path).xml.read_text()
    assert not re.search(r"friction|solref|solimp|margin|<option|<pair|<weld|<equality", text)
    rounding = truth_domino.load("assets").get("purple").collision[0].rounding
    assert text.count(f'user="{rounding:.9g}"') == 6 and '<geom name="support" type="plane"' in text


def test_a_static_body_has_a_place_and_no_state(truth_domino: Truth, tmp_path: Path) -> None:
    assets = truth_domino.load("assets")
    assets.get("red").role = "static"
    assets.save(tmp_path / "assets")
    inputs = {"assets": tmp_path / "assets"} | {k: truth_domino.dir(k) for k in ("camera", "poses")}
    call(build, inputs, tmp_path / "out", {"driver_frames": BEFORE})
    scene = Scene.load(tmp_path / "out" / "scene")
    assert scene.roles["red"] == "static" and "red" not in scene.pos0
    made = load_engine("mujoco", scene, truth_domino.load("params")).run([{}])[0]
    true = truth_domino.load("scene").pos0["red"]
    np.testing.assert_allclose(made.pos["red"], np.tile(true, (len(made.t), 1)), atol=2e-5)
    assert ("pink", "red") in {(c["a"], c["b"]) for c in made.contacts}


def test_a_noisy_driver_is_steady_and_a_shaking_one_is_not(truth_domino: Truth, tmp_path: Path) -> None:
    noise = {"truth": str(truth_domino.root), "sigma_mm": 1.0, "sigma_deg": 1.0}
    for seed in range(5):
        call(oracle.poses, {}, tmp_path / "noisy", noise, seed)
        inputs = {"poses": tmp_path / "noisy" / "poses"} | {k: truth_domino.dir(k) for k in ("camera", "assets")}
        call(build, inputs, tmp_path / "out", {"driver_frames": BEFORE})
    poses = truth_domino.load("poses")
    poses.pos["stick"] += np.random.default_rng(0).normal(0, 0.005, poses.pos["stick"].shape)  # said to be exact
    poses.save(tmp_path / "poses")
    with pytest.raises(Refused, match="driver_not_steady"):
        call(build, inputs | {"poses": tmp_path / "poses"}, tmp_path / "out", {"driver_frames": BEFORE})


def test_what_it_refuses(truth_domino: Truth, tmp_path: Path) -> None:
    for frames, code in (([0, 2], "driver_not_seen"), (None, "no_driver_frames")):
        with pytest.raises(Refused, match=code):
            built(truth_domino, tmp_path, driver_frames=frames)
    inputs = {k: truth_domino.dir(k) for k in ("camera", "assets", "poses")}
    unknown, guess = truth_domino.load("poses"), truth_domino.load("poses")
    for table in (unknown.pos, unknown.quat, unknown.info, unknown.state):
        del table["blue"]
    guess.metric = False
    for poses, code in ((unknown, "no_pose.*blue"), (guess, "mixed_scale")):
        poses.save(tmp_path / code[:5])
        with pytest.raises(Refused, match=code):
            call(build, inputs | {"poses": tmp_path / code[:5]}, tmp_path / "out", {"driver_frames": BEFORE})
