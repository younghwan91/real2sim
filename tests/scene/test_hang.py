"""`scene.build` on a pillow and a weight that a hand lets down on a strap: a scene whose truth is a formula."""

from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Asset, Assets, Camera, Poses, Refused, Scene, Shape, Soft, call, geom, mesh, placed
from real2sim.scene.modules import build
from real2sim.synth import pillow

PILLOW = np.array([0.1, 1.2, 0.0])  # m, its middle, on the table
SPEED, BEGINS, SPIN = 0.095, 1.2, np.radians(12)  # of the hand: m/s, s; rad/s
DRIFT = np.array([0.004, -0.029])  # m/s, of the hand to the side
LAST, TOUCH = 60, 66  # the last frame that may be looked at, the first one in which the weight touches
ROPE = [44, LAST]
LEAN = geom.rotvec_to_quat(np.radians([1.5, 5.0, 0.0]))


def way(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The weight: it hangs still until the hand lets it down, and turns slowly."""
    pos = [0.05, 1.18, 0.45] + np.clip(t - BEGINS, 0, None)[:, None] * [*DRIFT, -SPEED]
    turn = np.zeros((len(t), 3))
    turn[:, 2] = SPIN * np.clip(t - BEGINS, 0, None)
    return pos, geom.quat_mul(geom.rotvec_to_quat(turn), LEAN)


@pytest.fixture(scope="module")
def truth(tmp_path_factory) -> Path:
    """Folders `camera`, `assets` and `poses`."""
    out = tmp_path_factory.mktemp("hanging")
    t = np.arange(120) / 30
    K = np.array([[1100.0, 0, 640], [0, 1100, 360], [0, 0, 1]])
    eye = geom.look_at([0, 0, 0.45], [0, 1.2, 0.15])
    Camera((1280, 720), K, eye, t, metric=True, scale_anchor="known_size").save(out / "camera")
    folder = out / "work" / "meshes"
    folder.mkdir(parents=True)
    nodes, cells = pillow.body((7, 6, 5))
    skin, (solid, bar) = pillow.skin(12, 48), pillow.weight()
    volume, middle, inertia = mesh.solid(solid)
    moments, axes = mesh.principal(inertia)
    shapes = {"pillow": skin, "weight": mesh.join(solid, bar).moved(-middle), "weight_body": solid.moved(-middle)}
    for name, shape in (shapes | {"strap": mesh.box((0.04, 0.002, 1.0)).moved((0, 0, 0.5))}).items():
        mesh.write_obj(folder / f"{name}.obj", shape)
    follow, shares = mesh.hang(skin.vertices, nodes)
    stuff = Soft("solid", material="fibre")
    items = [
        Asset("pillow", "dynamic", [], "pillow.obj", float(stuff.volumes(nodes, cells).sum()), [], surface="cotton",
              soft=stuff),
        Asset("weight", "dynamic", [Shape("convex", mesh="weight_body.obj")], "weight.obj", volume, list(moments),
              list(axes), surface="iron"),
        Asset("strap", "drawn", [], "strap.obj", 0.0, []),
    ]  # fmt: skip
    Assets(items, folder, metric=True, nodes={"pillow": nodes}, cells={"pillow": cells}, follow_nodes={"pillow": follow},
           follow_weights={"pillow": shares}).save(out / "assets")  # fmt: skip
    free = t < TOUCH / 30
    pos, quat = way(t)
    low = -nodes[:, 2].min()
    tables = {
        "pos": {"weight": pos, "pillow": np.where(free[:, None], PILLOW + [0, 0, low], np.nan)},
        "quat": {"weight": quat, "pillow": np.where(free[:, None], [1.0, 0, 0, 0], np.nan)},
        "info": {"weight": np.tile(1e8 * np.eye(6), (len(t), 1, 1)), "pillow": 1e8 * np.eye(6) * free[:, None, None]},
        "state": {"weight": np.zeros(len(t), int), "pillow": np.where(free, 0, 3)},
    }
    Poses(np.arange(len(t)), t, **tables, metric=True).save(out / "poses")
    return out


def built(truth: Path, out: Path, poses: Poses | None = None, **params) -> Scene:
    inputs = {name: truth / name for name in ("camera", "assets", "poses")}
    if poses:
        inputs["poses"] = poses.save(out / "changed")
    call(build, inputs, out, {"t0": 1.0, "rope_frames": ROPE} | params)
    return Scene.load(out / "scene")


def test_a_weight_on_a_strap_starts_as_it_hangs_and_comes_down_as_it_did(truth: Path, tmp_path: Path) -> None:
    scene = built(truth, tmp_path)
    (rope,) = scene.ropes
    assert (rope.id, rope.body) == ("strap", "weight") and set(scene.roles) == {"pillow", "weight"}
    np.testing.assert_allclose(scene.pos0["weight"], [0.05, 1.18, 0.45], atol=1e-6)
    np.testing.assert_allclose([rope.speed, rope.start], [SPEED, BEGINS], rtol=1e-3)
    np.testing.assert_allclose(scene.angvel0["weight"], [0, 0, SPIN], rtol=0.3, atol=1e-6)  # it begins a little early
    assert not scene.linvel0["weight"].any()
    t = np.linspace(BEGINS, TOUCH / 30, 9)
    pos, quat = way(t)
    turned = geom.quat_mul(geom.rotvec_to_quat((t[:, None] - 1.0) * scene.angvel0["weight"]), scene.quat0["weight"])
    assert geom.quat_angle(scene.quat0["weight"], LEAN) < 1e-3
    went = np.array([rope.upper(x) - rope.upper(1.0) for x in t])
    np.testing.assert_allclose(scene.pos0["weight"] + went, pos, atol=1e-4)
    off = np.degrees(geom.quat_angle(turned, quat))
    assert off.max() < np.degrees(SPIN) * (BEGINS - 1.0) and off[-1] < 0.5, "right again when it arrives"


def test_the_strap_holds_straight_above_the_centre_of_mass(truth: Path, tmp_path: Path) -> None:
    """At the underside of the handle: so a thing that hangs still at t0 does not begin to swing."""
    scene = built(truth, tmp_path, rope_m=0.8)
    (rope,) = scene.ropes
    held = scene.held(rope)
    np.testing.assert_allclose(held[:2], scene.pos0["weight"][:2], atol=1e-9)
    np.testing.assert_allclose(rope.upper(scene.t0) - held, [0, 0, 0.8], atol=1e-9)
    solid, bar = pillow.weight()
    ring = (bar.vertices.reshape(33, -1, 3)[:, :-1] - mesh.solid(solid)[1]).mean(1)  # the bar's middle line
    beside = np.array(rope.point) - ring
    nearest = np.linalg.norm(beside, axis=1).argmin()
    assert np.linalg.norm(beside[nearest]) == pytest.approx(pillow.HANDLE[2], rel=0.05), "on the surface of the bar"
    assert beside[nearest] @ geom.quat_to_mat(scene.quat0["weight"])[2] < 0, "below it"


def test_a_scene_may_begin_on_the_way_down(truth: Path, tmp_path: Path) -> None:
    scene = built(truth, tmp_path, t0=2.0)
    (rope,) = scene.ropes
    np.testing.assert_allclose(scene.pos0["weight"], way(np.array([2.0]))[0][0], atol=1e-4)
    np.testing.assert_allclose(scene.linvel0["weight"], [*DRIFT, -SPEED], atol=1e-6)
    np.testing.assert_allclose(rope.drift, DRIFT, atol=1e-6)
    assert np.linalg.norm(rope.upper(2.0) - scene.held(rope)) == pytest.approx(1.0)
    assert rope.start == pytest.approx(BEGINS, abs=1e-3) and rope.top[2] > rope.upper(2.0)[2]


def test_nothing_after_the_last_frame_reaches_the_scene(truth: Path, tmp_path: Path) -> None:
    poses = Poses.load(truth / "poses")
    late = poses.frames > LAST
    for i in poses.pos:
        poses.pos[i][late] += 0.1 * np.arange(late.sum())[:, None]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, other = built(truth, tmp_path / "a"), built(truth, tmp_path / "b", poses)
    assert one.ropes == other.ropes
    for table in ("pos0", "quat0", "linvel0", "angvel0", "soft0"):
        for i, x in getattr(one, table).items():
            np.testing.assert_array_equal(x, getattr(other, table)[i])


def test_noise_of_a_tracker_moves_the_start_by_less_than_itself(truth: Path, tmp_path: Path) -> None:
    poses, rng = Poses.load(truth / "poses"), np.random.default_rng(0)
    pos, quat = poses.pos["weight"], poses.quat["weight"]
    pos += rng.normal(0, 0.001, pos.shape)
    poses.quat["weight"] = geom.quat_mul(geom.rotvec_to_quat(rng.normal(0, np.radians(0.3), pos.shape)), quat)
    poses.info["weight"][:] = np.diag([1e6] * 3 + [np.degrees(1 / 0.3) ** 2] * 3)
    scene, true = built(truth, tmp_path, poses), way(np.array([1.0]))[0][0]
    assert np.linalg.norm(scene.pos0["weight"] - true) < 0.001
    assert scene.ropes[0].speed == pytest.approx(SPEED, rel=0.02) and abs(scene.ropes[0].start - BEGINS) < 1 / 30


def test_a_pillow_lies_where_it_was_seen_and_on_the_table(truth: Path, tmp_path: Path) -> None:
    assets, poses = Assets.load(truth / "assets"), Poses.load(truth / "poses")
    turn = geom.rotvec_to_quat([0, 0, 0.3])
    for table, value in ((poses.pos, poses.pos["pillow"] + [0, 0, 0.003]), (poses.quat, np.tile(turn, (120, 1)))):
        table["pillow"] = np.where(np.isfinite(poses.pos["pillow"]).all(1)[:, None], value, np.nan)
    poses.info["pillow"] *= 1e-4  # a height known to 10 mm only
    scene = built(truth, tmp_path, poses)
    want = assets.nodes["pillow"] @ geom.quat_to_mat(turn).T + PILLOW
    want[:, 2] -= want[:, 2].min()
    np.testing.assert_allclose(scene.soft0["pillow"], want, atol=1e-6)
    np.testing.assert_array_equal(scene.cells["pillow"], assets.cells["pillow"])
    assert scene.soft["pillow"].material == "fibre" and "pillow" not in scene.pos0
    assert 'name="pillow"' not in scene.xml.read_text() and 'name="weight"' in scene.xml.read_text()


def test_only_what_is_over_the_table_top_lies_on_it(truth: Path, tmp_path: Path) -> None:
    """The pillow leans over the left edge of the table, and there it hangs lower than the table."""
    assets, poses = Assets.load(truth / "assets"), Poses.load(truth / "poses")
    assets.support = [[0.0, 0.8], [0.9, 0.8], [0.9, 1.6], [0.0, 1.6]]
    known = np.isfinite(poses.quat["pillow"]).all(1)
    poses.quat["pillow"][known] = geom.rotvec_to_quat([0, -0.2, 0])
    poses.info["pillow"] *= 1e-4
    inputs = {"camera": truth / "camera", "poses": poses.save(tmp_path / "p"), "assets": assets.save(tmp_path / "a")}
    call(build, inputs, tmp_path, {"t0": 1.0, "rope_frames": ROPE})
    scene = Scene.load(tmp_path / "scene")
    x = scene.soft0["pillow"]
    assert x[x[:, 0] > 0, 2].min() == pytest.approx(0, abs=1e-9) and x[:, 2].min() < -0.003
    assert scene.support == assets.support


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda p, a: p.pos["weight"].__iadd__(0.02 * np.sin(np.arange(120)[:, None])), "not_let_down_evenly"),
        (lambda p, a: p.pos["weight"].__setitem__(np.s_[:, 2], 0.4), "which_rope"),
        (lambda p, a: a.items.pop(), "which_rope"),
        (lambda p, a: p.pos["pillow"].__iadd__(np.linspace(0, 0.3, 120)[:, None]), "soft_thing_moves"),
    ],
)
def test_what_cannot_be_told_is_refused(truth: Path, tmp_path: Path, change, code: str) -> None:
    poses, assets = Poses.load(truth / "poses"), Assets.load(truth / "assets")
    change(poses, assets)
    inputs = {"camera": truth / "camera", "poses": poses.save(tmp_path / "p"), "assets": assets.save(tmp_path / "a")}
    with pytest.raises(Refused, match=code):
        call(build, inputs, tmp_path / "out", {"t0": 1.0, "rope_frames": ROPE})


def test_a_start_long_before_the_hand_moves_is_refused(truth: Path, tmp_path: Path) -> None:
    with pytest.raises(Refused, match="starts_too_early"):
        built(truth, tmp_path, t0=0.0)


def test_another_place_of_the_same_take(truth: Path, tmp_path: Path) -> None:
    """Start offsets move weight and strap together: it still hangs straight."""
    scene = placed(built(truth, tmp_path), {"/objects/weight:dx": 0.02, "/objects/weight:dyaw": 0.4})
    (rope,) = scene.ropes
    np.testing.assert_allclose((rope.upper(scene.t0) - scene.held(rope))[:2], 0, atol=1e-9)
