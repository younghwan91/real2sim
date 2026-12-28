import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import (
    TYPES,
    Appearance,
    ArtifactError,
    Asset,
    Assets,
    Camera,
    Clip,
    Frames,
    Light,
    Masks,
    Material,
    ObjectInfo,
    Params,
    Poses,
    Pull,
    Quantity,
    Report,
    Robot,
    Rollout,
    Scene,
    Shape,
    Tracks,
    geom,
    media,
    rescale,
)

SIZE = (64, 48)
F = 5


def moving_square() -> np.ndarray:
    frames = np.full((F, SIZE[1], SIZE[0], 3), 90, np.uint8)
    for i in range(F):
        frames[i, 10:30, 8 + 6 * i : 28 + 6 * i] = (200, 40, 30)
    return frames


@pytest.fixture
def values(tmp_path: Path) -> dict:
    """One valid value of every type."""
    media.write_video(tmp_path / "in.mp4", moving_square(), 30)
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "cube.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\n")
    (tmp_path / "meshes" / "flat.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (tmp_path / "mjcf").mkdir()
    (tmp_path / "mjcf" / "scene.xml").write_text('<mujoco><worldbody><body name="cube"/></worldbody></mujoco>')
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "robot.xml").write_text("<mujoco/>")
    (tmp_path / "images").mkdir()
    for i, frame in enumerate(moving_square()):
        media.write_image(tmp_path / "images" / f"{i:06d}.png", frame)
    t = np.arange(F) / 30
    fine = np.linspace(0, t[-1], 4 * (F - 1) + 1)
    unit = np.tile([1.0, 0, 0, 0], (len(fine), 1))
    ident = np.tile([1.0, 0, 0, 0], (F, 1))
    mask = np.zeros((F, SIZE[1], SIZE[0]), bool)
    mask[:, 10:30, 8:28] = True
    cube = Asset("cube", "dynamic", [Shape("box", [0.1, 0.1, 0.1])], "cube.obj", 1e-3, [0.0017] * 3)
    return {
        "clip": Clip(tmp_path / "in.mp4", SIZE, t, exposure_s=0.01),
        "camera": Camera(
            SIZE,
            np.array([[60.0, 0, 32], [0, 60, 24], [0, 0, 1]]),
            geom.look_at([0, -1, 1], [0, 0, 0]),
            t,
            metric=True,
            scale_sigma=0.02,
            scale_anchor="gravity",
            residual_px=0.4,
        ),
        "masks": Masks([ObjectInfo("cube", "a red cube", "dynamic")], SIZE, np.arange(F), {"cube": Masks.pack(mask)}),
        "assets": Assets([cube], tmp_path / "meshes"),
        "poses": Poses(
            np.arange(F),
            t,
            {"cube": np.zeros((F, 3))},
            {"cube": ident},
            {"cube": np.tile(np.diag([1e6, 1e4, 1e6, 1e4, 1e4, 0.0]), (F, 1, 1))},
            {"cube": np.zeros(F, int)},
        ),
        "tracks": Tracks(
            SIZE,
            ["cube"],
            np.arange(F),
            t,
            np.full((F, 2, 2), 9.0),
            np.ones((F, 2), bool),
            np.ones((F, 2)),
            np.zeros(2, int),
            np.zeros(2, int),
            np.ones(2, bool),
        ),
        "robot": Robot(tmp_path / "model", np.eye(4), ["j1"], t, np.zeros((F, 1)), residual_px=1.5),
        "params": Params(
            {
                "/pairs/block__support:friction": Quantity(
                    0.4, "1", 0.05, 0.05, 1.5, "identified", "test", identifiable=True, engine="mujoco"
                )
            }
        ),
        "scene": Scene(
            tmp_path / "mjcf",
            {"cube": "dynamic"},
            {"cube": "block"},
            True,
            0.0,
            0.1,
            240.0,
            {"cube": np.zeros(3)},
            {"cube": np.array([1.0, 0, 0, 0])},
            {"cube": np.zeros(3)},
            {"cube": np.zeros(3)},
        ),
        "rollout": Rollout(
            fine, {"cube": np.stack([fine, 0 * fine, 0 * fine], 1)}, {"cube": unit}, 0 * fine, engine="test@1"
        ),
        "appearance": Appearance(
            {"cube": Material([0.8, 0.1, 0.1])},
            [Light("world", [1, 1, 1])],
            plate=np.ones((SIZE[1], SIZE[0], 3), np.float32),
            plate_count=np.ones((SIZE[1], SIZE[0]), int),
        ),
        "pull": Pull("strap", "cube", (0, 1), (1.3, 0.1), (0.6, 0.1), np.array([[2, 4]]), *np.full((3, 1), 0.1)),
        "frames": Frames(tmp_path / "images", SIZE, t, "plate", 0.8, 0.2, renderer="test@1", seconds_per_frame=0.1),
        "report": Report(
            {"psnr_db": 30.0, "lpips": None},
            [{"name": "x", "value": 1, "limit": 2, "op": "<=", "passed": True}],
            tmp_path / "in.mp4",
        ),
    }


def test_every_type_survives_a_round_trip(values: dict, tmp_path: Path) -> None:
    assert set(values) == {
        name for name, kind in TYPES.items() if kind.__module__ == Clip.__module__
    }  # others: test_crash.py
    for name, value in values.items():
        back = TYPES[name].load(value.save(tmp_path / "out" / name))
        again = TYPES[name].load(back.save(tmp_path / "again" / name))
        first, second = (tmp_path / d / name / f"{name}.json" for d in ("out", "again"))
        assert json.loads(first.read_text()) == json.loads(second.read_text())
        assert type(again) is type(value)


def test_a_look_names_the_mesh_its_textures_belong_to(values: dict) -> None:
    look, mesh = values["appearance"], values["assets"].visual_path("cube")
    look.painted_on = {"cube": values["assets"].mesh_sha256("cube")}
    assert look.painted_on["cube"] == hashlib.sha256(mesh.read_bytes()).hexdigest() and not look.check()
    look.painted_on = {"cube": mesh.name}
    assert look.check() == ["painted_on['cube'] is no sha256"]


def test_clip_reads_the_working_grid(values: dict, tmp_path: Path) -> None:
    clip = Clip.load(values["clip"].save(tmp_path / "c"))
    frames = clip.read(1, 4)
    assert frames.shape == (3, SIZE[1], SIZE[0], 3)
    for i, frame in enumerate(frames, start=1):  # inside the square and in the far corner, away from chroma edges
        np.testing.assert_allclose(frame[14:26, 12 + 6 * i : 24 + 6 * i], [[[200, 40, 30]] * 12] * 12, atol=6)
        np.testing.assert_allclose(frame[36:, :], [[[90, 90, 90]] * SIZE[0]] * 12, atol=6)
    assert clip.fps == pytest.approx(30)


def test_mask_packing(values: dict) -> None:
    masks = values["masks"]
    assert masks.mask("cube").sum() == F * 400
    assert masks.ids("dynamic") == ["cube"] and masks.ids("driver") == []


def test_rollout_interpolates_between_samples(values: dict) -> None:
    pos, quat = values["rollout"].at("cube", np.array([0.01, 99.0]))
    np.testing.assert_allclose(pos[:, 0], [0.01, values["rollout"].t[-1]])
    np.testing.assert_allclose(quat, [[1, 0, 0, 0]] * 2)


def test_a_rollout_moves_on_backwards_for_the_first_shutter() -> None:
    t, start, step = np.arange(5) / 100, np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 0, 0.1])
    quat = geom.quat_mul(geom.rotvec_to_quat(np.arange(5)[:, None] * step), start)
    pos = np.array([[0.02 * i, 0, 0.3] for i in range(5)])
    made = Rollout(t, {"stick": pos}, {"stick": quat}, 0 * t, engine="toy@1")
    p, q = made.at("stick", np.array([-0.02, -0.05, -9.0, 0.0]))
    np.testing.assert_allclose(p[:, 0], [-0.04, -0.1, -0.1, 0.0], atol=1e-12)
    back = geom.quat_mul(geom.rotvec_to_quat(np.array([-2, -5, -5, 0])[:, None] * step), start)
    np.testing.assert_allclose(np.abs((q * back).sum(-1)), 1, atol=1e-12)
    np.testing.assert_allclose(made.at("stick", -0.02)[0], [-0.04, 0, 0.3], atol=1e-12)  # one time gives one pose


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("clip", {"t": np.array([0.0, 0.2, 0.1])}, "increase"),
        ("clip", {"video": Path("nowhere.mp4")}, "missing"),
        ("camera", {"T_world_cam": np.diag([1.0, 1, -1, 1])}, "rigid"),
        ("camera", {"K": np.zeros((3, 3))}, "focal"),
        ("camera", {"scale_anchor": "none"}, "metric exactly when"),
        ("camera", {"residual_px": float("inf")}, "a guess has None"),
        ("masks", {"bits": {}}, "no masks"),
        ("masks", {"frames": np.arange(F)[::-1]}, "increasing clip frame"),
        ("assets", {"items": [Asset("cube", "dynamic", [], "cube.obj", 1.0, [1, 1, 1])]}, "no collision"),
        ("assets", {"items": [Asset("cube", "static", [Shape("box", [0.1])], "cube.obj", 1.0, [])]}, "box with size"),
        ("assets", {"items": [Asset("a__b", "background", [], "cube.obj", 1.0, [])]}, "bad object id"),
        ("assets", {"items": [Asset("cube", "background", [], "flat.obj", 1.0, [])]}, "no texture coordinates"),
        ("poses", {"quat": {}}, "covers"),
        ("poses", {"quat": {"cube": np.full((F, 4), np.nan)}}, "both position and orientation"),
        ("poses", {"quat": {"cube": np.zeros((F, 4))}}, "unit"),
        ("poses", {"info": {"cube": np.full((F, 6, 6), np.nan)}}, "zero means not observed"),
        ("poses", {"state": {"cube": np.ones(F, int)}}, "measured rows are 0"),
        ("robot", {"q": np.zeros((F, 2))}, "q has shape"),
        ("params", {"values": {"/pairs/z__a:friction": Quantity(1, "1", 0, 0, 2, "default", "")}}, "sorted"),
        (
            "params",
            {"values": {"/objects/a:density": Quantity(2, "1", 0, 0, 2, "identified", "", identifiable=True)}},
            "at a bound",
        ),
        ("params", {"values": {"/objects/a:density": Quantity(9, "1", 0, 1, 10, "guess", "")}}, "provenance"),
        ("params", {"values": {"/pairs/a__b:bounce": Quantity(1, "1", 0, 0, 2, "default", "")}}, "bad parameter"),
        ("scene", {"linvel0": {}}, "linvel0"),
        ("scene", {"pos0": {"cube": np.full(3, np.nan)}}, "not finite"),
        ("scene", {"roles": {"cube": "dynamic", "rod": "driver"}}, "no body rod"),
        ("scene", {"surfaces": {}}, "every object has a surface"),
        ("rollout", {"engine": "mujoco"}, "name@version"),
        ("rollout", {"t": np.linspace(1, 0, 17)}, "increase"),
        ("rollout", {"quat": {"cube": np.zeros((17, 4))}}, "unit"),
        ("appearance", {"materials": {"cube/tape/more": Material()}}, "bad material name"),
        ("frames", {"size": (128, 96)}, "are not"),
        ("frames", {"relit_share": 0.9}, "relit pixels are plate pixels"),
        ("frames", {"mode": "full"}, "no plate"),
        ("frames", {"mode": "fancy"}, "expected one of"),
        ("report", {"gates": [{"name": "x", "value": None, "limit": 2, "op": "<=", "passed": True}]}, "passed is True"),
    ],
)
def test_invalid_values_are_refused(values: dict, tmp_path: Path, name: str, change: dict, message: str) -> None:
    value = values[name]
    for key, new in change.items():
        setattr(value, key, new)
    with pytest.raises(ArtifactError, match=message):
        value.save(tmp_path / "bad")


def test_saving_again_leaves_nothing_of_the_first_save(values: dict, tmp_path: Path) -> None:
    look = values["appearance"]
    look.save(tmp_path / "a")
    look.plate = look.plate_count = None
    assert Appearance.load(look.save(tmp_path / "a")).plate is None

    frames = Frames.load(values["frames"].save(tmp_path / "f"))
    shorter = tmp_path / "short" / "images"
    shorter.mkdir(parents=True)
    media.write_image(shorter / "000000.png", frames.read()[1])
    Frames(shorter, SIZE, frames.t[1:2]).save(tmp_path / "f")
    assert len(list((tmp_path / "f" / "images").iterdir())) == 1  # a single picture is enough


def test_damaged_directories_are_refused(values: dict, tmp_path: Path) -> None:
    header = values["clip"].save(tmp_path / "c") / "clip.json"
    header.write_text(header.read_text().replace("static_camera", "statc_camera"))
    with pytest.raises(ArtifactError, match="unknown fields"):
        Clip.load(tmp_path / "c")
    (values["appearance"].save(tmp_path / "a") / "arrays.npz").unlink()
    with pytest.raises((ArtifactError, FileNotFoundError)):
        Appearance.load(tmp_path / "a")


def test_clip_slices_the_segment_not_the_file(values: dict, tmp_path: Path) -> None:
    segment = Clip(values["clip"].video, SIZE, np.arange(3) / 30, first_frame=1)
    left_edge = [int(np.argmax(f[20, :, 0] > 150)) for f in segment.read(-2)]
    assert left_edge == [8 + 6 * 2, 8 + 6 * 3]
    assert len(segment.read(0, -1)) == 2
    with pytest.raises(ArtifactError, match="ends before"):
        Clip(values["clip"].video, SIZE, np.arange(9) / 30).read()


def test_asset_lookup_names_the_missing_id(values: dict) -> None:
    with pytest.raises(KeyError, match="typo"):
        values["assets"].get("typo")


def test_float32_and_rounded_clocks_are_uniform() -> None:
    for t in (np.arange(961, dtype=np.float32) / np.float32(120), np.round(np.arange(961) / 120, 6)):
        assert Rollout(t, {}, {}, 0 * t, engine="a@1").check() == []


def test_poses_between_frames_need_both_neighbours(values: dict) -> None:
    poses = values["poses"]
    poses.pos["cube"] = np.arange(F)[:, None] * [1.0, 0, 0]
    poses.pos["cube"][2] = np.nan
    middle = (poses.t[:-1] + poses.t[1:]) / 2
    np.testing.assert_allclose(poses.at("cube", middle)[0][:3, 0], [0.5, np.nan, np.nan])


def test_a_measured_pose_holds_at_its_own_time(values: dict) -> None:
    poses = values["poses"]
    poses.pos["cube"] = np.arange(F)[:, None] * [1.0, 0, 0]
    poses.pos["cube"][2] = np.nan
    np.testing.assert_allclose(poses.at("cube", poses.t)[0][:4, 0], [0, 1, np.nan, 3])


def test_a_driver_must_be_known_for_the_whole_rollout(truth_domino) -> None:
    scene = truth_domino.load("scene")
    assert scene.check() == []
    (stick,) = scene.driver_t
    half = len(scene.driver_t[stick]) // 2
    for table in (scene.driver_t, scene.driver_pos, scene.driver_quat):
        table[stick] = table[stick][:half]
    assert scene.check() == [f"driver_t/{stick} must cover the rollout from t0 to t0 + duration"]


def test_poses_follow_a_fall_between_frames() -> None:
    fall = lambda t: np.stack([0 * t, 0.2 * t, -4.9 * t * t], -1)
    turn = lambda t: geom.rotvec_to_quat(np.stack([30.0 * t * t, 0 * t, 0 * t], -1))
    t = np.arange(8) / 30
    n = len(t)
    poses = Poses(np.arange(n), t, {"a": fall(t)}, {"a": turn(t)}, {"a": np.zeros((n, 6, 6))}, {"a": np.zeros(n, int)})
    between = np.linspace(t[1], t[-2], 50)
    pos, quat = poses.at("a", between)
    np.testing.assert_allclose(pos, fall(between), atol=1e-12)
    assert geom.quat_angle(quat, turn(between)).max() < 1e-6
    np.testing.assert_allclose(poses.at("a", t)[0], fall(t), atol=1e-12)
    assert np.isfinite(poses.at("a", np.array([-1.0, 0.001, 9.0]))[0]).all(), "the ends fall back to the straight line"


def test_pose_sigma_reads_the_information(values: dict) -> None:
    sigma = values["poses"].sigma("cube")[0]
    np.testing.assert_allclose(sigma[:5], [1e-3, 1e-2, 1e-3, 1e-2, 1e-2], rtol=1e-3)
    assert sigma[5] > 50, "a spin nobody can see has no useful sigma"


def test_rescale_keeps_the_picture_and_the_sigmas(values: dict, tmp_path: Path) -> None:
    camera, assets, poses = values["camera"], values["assets"], values["poses"]
    poses.pos["cube"] = np.tile([0.1, 0.05, 0.02], (F, 1))
    big = rescale(camera, assets, poses, 2.0, 0.04, "known_size", tmp_path / "big" / "meshes")
    before, _ = camera.project(poses.pos["cube"])
    after, _ = big[0].project(big[2].pos["cube"])
    np.testing.assert_allclose(after, before, atol=1e-9)
    assert big[1].items[0].collision[0].size == [0.2, 0.2, 0.2]
    assert big[1].items[0].volume == pytest.approx(8e-3)
    assert "v 2 0 0" in (tmp_path / "big" / "meshes" / "cube.obj").read_text()
    np.testing.assert_allclose(big[2].sigma("cube")[0, :3], 2 * poses.sigma("cube")[0, :3], rtol=1e-3)
    assert big[0].scale_anchor == "known_size" and not [p for value in big for p in value.check()]


def test_a_choice_inside_a_list_is_checked_too(values: dict, tmp_path: Path) -> None:
    values["masks"].objects[0].role = "dinamic"
    with pytest.raises(ArtifactError, match=r"objects\[cube\].role is 'dinamic'"):
        values["masks"].save(tmp_path / "bad")


def test_undefined_numbers_name_their_field(values: dict, tmp_path: Path) -> None:
    values["params"].fit = {"loss": float("nan")}
    with pytest.raises(ArtifactError, match="fit holds"):
        values["params"].save(tmp_path / "bad")
