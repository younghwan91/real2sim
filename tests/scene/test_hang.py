"""`scene.build` on a pillow and a weight that a hand lets down on a strap: a scene whose truth is a formula."""

from dataclasses import replace
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from real2sim.contract import (
    Asset,
    Assets,
    Camera,
    Poses,
    Pull,
    Refused,
    Rope,
    Scene,
    Shape,
    Soft,
    call,
    geom,
    mesh,
    placed,
)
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


def built(truth: Path, out: Path, poses: Poses | None = None, pull: Path | None = None, **params) -> Scene:
    inputs = {name: truth / name for name in ("camera", "assets", "poses")} | ({"pull": pull} if pull else {})
    if poses:
        inputs["poses"] = poses.save(out / "changed")
    call(build, inputs, out, {"t0": 1.0, "rope_frames": ROPE} | params)
    return Scene.load(out / "scene")


def carries(folder: Path) -> Path:
    """What `track.band` says of a band that is 0.66 m long under the weight, 1.34 times its own length."""
    pull = Pull("strap", "weight", (58, 64), (1.34, 0.08), (0.66, 0.06), np.array([[66, 71]]), *np.full((3, 1), 0.1))
    return pull.save(folder)


def let_down(scene: Scene, until: float, dt: float = 1 / 960) -> tuple[np.ndarray, np.ndarray]:
    """Times and places of a weight without size on its strap, as any engine would move it: gravity, and never farther from
    the upper end than the strap is long."""
    (rope,) = scene.ropes
    x, v, t = scene.pos0["weight"].copy(), scene.linvel0["weight"].copy(), scene.t0
    top, above = rope.upper(t), np.linalg.norm(rope.point)
    long, times, places = np.linalg.norm(top - x), [t], [x]
    while t < until:
        way = (top - x) / np.linalg.norm(top - x)
        share = rope.pull(top, x + above * way) if rope.stretch > 1 else 0.0
        top, t = rope.next(top, t, dt, share=1.0, free=True), t + dt
        v = v + geom.GRAVITY * dt * (share * way - [0, 0, 1])
        new = x + v * dt
        if rope.stretch == 1:
            new = top + (new - top) * min(1.0, long / np.linalg.norm(new - top))
        x, v = new, (new - x) / dt
        times.append(t)
        places.append(x)
    return np.array(times), np.array(places)


def test_a_weight_on_a_strap_comes_down_on_the_way_that_was_seen(truth: Path, tmp_path: Path) -> None:
    """Also sideways: a hand that only repeated the way of the weight would leave it swinging 9 mm behind."""
    scene = built(truth, tmp_path)
    (rope,) = scene.ropes
    assert (rope.id, rope.body) == ("strap", "weight") and set(scene.roles) == {"pillow", "weight"}
    np.testing.assert_allclose(scene.pos0["weight"], [0.05, 1.18, 0.45], atol=2e-3)
    np.testing.assert_allclose([rope.speed, *rope.drift], [SPEED, *DRIFT], rtol=1e-3)
    assert rope.start == pytest.approx(LAST / 30) and rope.path[-1][0] == rope.start
    t, x = let_down(scene, TOUCH / 30)
    off = np.linalg.norm(x - way(t)[0], axis=1)
    assert off.max() < 0.004 and off[-1] < 0.002, "the hand began within one frame, the smoothed one takes a few"


def test_on_a_rubber_band_it_comes_down_the_same_way(truth: Path, tmp_path: Path) -> None:
    """The hand is found behind the band: it carries the whole weight at the start and bounces with what the hand does."""
    scene = built(truth, tmp_path, pull=carries(tmp_path / "pull"))
    (band,) = scene.ropes
    assert (band.length, band.stretch) == (0.66, 1.34)
    assert band.pull(band.upper(scene.t0), scene.held(band)) == pytest.approx(1, abs=0.02)
    t, x = let_down(scene, TOUCH / 30)
    off = np.linalg.norm(x - way(t)[0], axis=1)
    assert off.max() < 0.004 and off[-1] < 0.002


BAND = Rope(
    "strap", "weight", [0, 0, 0.2], [0.05, 1.18, 1.31], SPEED, 1.4, drift=list(DRIFT), stretch=1.34, length=0.66
)
HALF_A_BOUNCE = [50, LAST]


def bouncing(poses: Poses) -> Poses:
    """A hand that begins at once sets the weight on its band bouncing, and the frames that may be looked at hold half a bounce."""
    x, v, t, seen = np.array([0.05, 1.18, 0.45]), np.zeros(3), 1.4, {}
    for f in range(42, LAST + 1):
        while t < f / 30 - 1e-9:  # as in `let_down`, but the band's own damping counts too
            to_hand = BAND.upper(t) - x
            along = to_hand / np.linalg.norm(to_hand)
            share = BAND.pull(to_hand, 0.2 * along, (np.array([*DRIFT, -SPEED]) - v) @ along)
            v, t = v + geom.GRAVITY / 960 * (share * along - [0, 0, 1]), t + 1 / 960
            x = x + v / 960
        seen[f] = x
    for f in range(120):
        poses.pos["weight"][f] = seen.get(f, [0.05, 1.18, 0.45] if f < 42 else x)
    return poses


def hand_off(rope: Rope, t: float) -> np.ndarray:
    """m, how far the hand is from the true one; the two hold the weight at other heights, which counts for nothing."""
    return rope.upper(t) - BAND.upper(t) - [0, 0, np.linalg.norm(rope.point) - 0.2]


def test_the_hand_is_found_behind_a_weight_that_bounces(truth: Path, tmp_path: Path) -> None:
    poses = bouncing(Poses.load(truth / "poses"))
    rows = slice(HALF_A_BOUNCE[0], LAST + 1)
    mean = np.polyfit(poses.t[rows], poses.pos["weight"][rows], 1)[0]
    assert -mean[2] > 1.3 * SPEED, "the weight comes down half as fast again as the hand"
    (rope,) = built(truth, tmp_path, poses, rope_frames=HALF_A_BOUNCE, rope_m=0.66, rope_stretch=1.34).ropes
    np.testing.assert_allclose([rope.speed, *rope.drift], [SPEED, *DRIFT], atol=0.03 * SPEED)
    off = [np.linalg.norm(hand_off(rope, t)) for t in np.linspace(1.5, LAST / 30, 12)]
    assert max(off) < 2e-3, "also on the way there"


def test_a_depth_that_is_poorly_known_does_not_send_the_hand_aside(truth: Path, tmp_path: Path) -> None:
    """Along the view a tracker is off by a few millimetres and by some tenths that last over several frames. Taken for the swing of
    the weight, those would put the hand centimetres away and let the weight land beside its place."""
    for phase in range(4):
        poses = bouncing(Poses.load(truth / "poses"))
        poses.pos["weight"][:, 1] += 5e-4 * np.sin(2 * np.pi * (poses.frames / 14 + phase / 4))
        poses.info["weight"][:] = np.diag([4e6, 1e5, 1.6e7, 1e4, 1e4, 1e4])  # 0.5, 3 and 0.25 mm
        folder = tmp_path / str(phase)
        folder.mkdir()
        (rope,) = built(truth, folder, poses, rope_frames=HALF_A_BOUNCE, rope_m=0.66, rope_stretch=1.34).ropes
        assert abs(rope.drift[1] - DRIFT[1]) < 0.012 and abs(hand_off(rope, TOUCH / 30)[1]) < 0.008


def test_it_turns_evenly_and_arrives_as_it_was_seen(truth: Path, tmp_path: Path) -> None:
    """At the start it is off by what it turns in 0.2 s: it hung still then, and in the scene it turns from the start on."""
    scene = built(truth, tmp_path)
    t = np.linspace(1.0, LAST / 30, 9)
    turned = geom.quat_mul(geom.rotvec_to_quat((t[:, None] - 1.0) * scene.angvel0["weight"]), scene.quat0["weight"])
    off = np.degrees(geom.quat_angle(turned, way(t)[1]))
    assert off.max() < 2.5 and off[t > BEGINS].max() < 0.1
    assert scene.angvel0["weight"][:2].tolist() == [0, 0] and scene.angvel0["weight"][2] == pytest.approx(SPIN, rel=0.3)


def test_the_strap_holds_straight_above_the_centre_of_mass(truth: Path, tmp_path: Path) -> None:
    """At the underside of the handle: so a thing that hangs still at t0 does not begin to swing."""
    scene = built(truth, tmp_path, rope_m=0.8)
    (rope,) = scene.ropes
    held = scene.held(rope)
    np.testing.assert_allclose(held[:2], scene.pos0["weight"][:2], atol=1e-9)
    np.testing.assert_allclose(rope.upper(scene.t0) - held, [0, 0, 0.8], atol=1e-3)
    solid, bar = pillow.weight()
    ring = (bar.vertices.reshape(33, -1, 3)[:, :-1] - mesh.solid(solid)[1]).mean(1)  # the bar's middle line
    beside = np.array(rope.point) - ring
    nearest = np.linalg.norm(beside, axis=1).argmin()
    assert np.linalg.norm(beside[nearest]) == pytest.approx(pillow.HANDLE[2], rel=0.05), "on the surface of the bar"
    assert beside[nearest] @ geom.quat_to_mat(scene.quat0["weight"])[2] < 0, "below it"


def test_a_scene_may_begin_on_the_way_down(truth: Path, tmp_path: Path) -> None:
    scene = built(truth, tmp_path, t0=1.5)
    (rope,) = scene.ropes
    np.testing.assert_allclose(scene.pos0["weight"], way(np.array([1.5]))[0][0], atol=1e-3)
    np.testing.assert_allclose(scene.linvel0["weight"], [*DRIFT, -SPEED], atol=2e-3)
    assert np.linalg.norm(rope.upper(1.5) - scene.held(rope)) == pytest.approx(1.0, abs=1e-3)
    t, x = let_down(scene, TOUCH / 30)
    assert np.linalg.norm(x - way(t)[0], axis=1).max() < 0.002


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


@pytest.mark.parametrize(("noise", "speed", "off"), [(2e-4, 0.01, 0.003), (1e-3, 0.05, 0.012)])
def test_noise_of_a_tracker_moves_the_start_by_less_than_itself(truth: Path, tmp_path: Path, noise, speed, off) -> None:
    """Sideways a millimetre of noise makes several at the contact: there the hand is far above, and a small tilt of the strap
    is hardly seen."""
    poses, rng = Poses.load(truth / "poses"), np.random.default_rng(0)
    pos, quat = poses.pos["weight"], poses.quat["weight"]
    pos += rng.normal(0, noise, pos.shape)
    poses.quat["weight"] = geom.quat_mul(geom.rotvec_to_quat(rng.normal(0, np.radians(0.3), pos.shape)), quat)
    poses.info["weight"][:] = np.diag([noise**-2] * 3 + [np.degrees(1 / 0.3) ** 2] * 3)
    scene, true = built(truth, tmp_path, poses), way(np.array([1.0]))[0][0]
    assert np.linalg.norm(scene.pos0["weight"] - true) < 2 * noise
    assert scene.ropes[0].speed == pytest.approx(SPEED, rel=speed)
    t, x = let_down(scene, TOUCH / 30)
    assert np.linalg.norm(x - way(t)[0], axis=1).max() < off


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


def test_of_a_pillow_with_a_loose_cover_the_cloth_lies_on_the_table(truth: Path, tmp_path: Path) -> None:
    """The filling ends 2 mm inside of it, on the underside too."""
    assets = Assets.load(truth / "assets")
    skin = pillow.skin(12, 48)
    half = len(skin.vertices) // 2
    own = np.arange(2 * half)
    own[-48:] = own[half - 48 : half]  # the halves are sewn together: the last ring of both is one
    assets.items = [
        replace(a, soft=replace(a.soft, thickness=5e-4, cover="loose")) if a.soft else a for a in assets.items
    ]
    nodes = assets.nodes["pillow"]
    assets.cover_nodes["pillow"] = 1.02 * skin.vertices[:-48] * [1, 1, 0] + skin.vertices[:-48] * [0, 0, 1.0]
    assets.cover_nodes["pillow"][:, 2] *= (0.002 - nodes[:, 2].min()) / skin.vertices[:, 2].max()
    assets.cover_faces["pillow"] = own[skin.faces]
    which, shares = mesh.hang(skin.vertices, assets.cover_nodes["pillow"])
    assets.follow_nodes["pillow"], assets.follow_weights["pillow"] = which, shares
    seen = mesh.carry(assets.cover_nodes["pillow"], which, shares)
    assets.meshes = tmp_path / "meshes"
    copytree(truth / "assets" / "meshes", assets.meshes)
    mesh.write_obj(assets.meshes / "pillow.obj", replace(skin, vertices=seen))
    inputs = {name: truth / name for name in ("camera", "poses")} | {"assets": assets.save(tmp_path / "assets")}
    call(build, inputs, tmp_path, {"t0": 1.0, "rope_frames": ROPE})
    scene = Scene.load(tmp_path / "scene")
    assert scene.cover0["pillow"][:, 2].min() == pytest.approx(0, abs=1e-9)
    assert scene.soft0["pillow"][:, 2].min() == pytest.approx(0.002, abs=1e-6)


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


def test_a_start_long_before_a_thing_turns_is_refused(truth: Path, tmp_path: Path) -> None:
    """In the scene it turns evenly from t0 on; here it hangs still for a second and then turns by 40 degrees."""
    poses = Poses.load(truth / "poses")
    turn = np.clip(poses.t - BEGINS, 0, None)[:, None] * [0, 0, 5 * SPIN]
    poses.quat["weight"] = geom.quat_mul(geom.rotvec_to_quat(turn), LEAN)
    with pytest.raises(Refused, match="starts_too_early"):
        built(truth, tmp_path, poses, t0=0.0)
    built(truth, tmp_path, poses, t0=1.15)


@pytest.mark.parametrize("told", [0.05, "seen"])
def test_a_band_turns_the_weight_back(truth: Path, tmp_path: Path, told: float | str) -> None:
    """A loop resists turning. The weight gets a push while the band is flat, turns, and slows down; how wide a flat band would
    have to be for that is given or read from the turning itself."""
    asset, poses = Assets.load(truth / "assets").get("weight"), Poses.load(truth / "poses")
    up = geom.quat_to_mat(LEAN)[2] @ geom.quat_to_mat(np.array(asset.inertia_quat))
    slow = np.sqrt(geom.GRAVITY * 0.05**2 / (12 * 0.66 * (up**2 @ asset.inertia)))  # rad/s
    angle = lambda t: np.radians(30) / slow * np.sin(slow * np.clip(t - BEGINS, 0, None))
    poses.quat["weight"] = geom.quat_mul(geom.rotvec_to_quat(angle(poses.t)[:, None] * [0, 0, 1.0]), LEAN)
    scene = built(truth, tmp_path, poses, t0=1.1, rope_m=0.66, rope_stretch=1.34, rope_width=told)
    (rope,) = scene.ropes
    assert rope.width == pytest.approx(0.05, abs=0.0015)
    turned, spin, t = 0.0, scene.angvel0["weight"][2], 1.1
    while t < TOUCH / 30:  # the contract's own law, as an engine applies it
        spin += rope.twist(geom.GRAVITY, 0.66, turned) / (up**2 @ asset.inertia) / 960
        turned, t = turned + spin / 960, t + 1 / 960
    first = rope.turned(LEAN, scene.quat0["weight"])
    assert first + turned == pytest.approx(angle(t), abs=np.radians(0.2)), "at the contact, four frames later"
    assert spin == pytest.approx(np.radians(30) * np.cos(slow * (t - BEGINS)), rel=0.03)
    assert first + rope.turn == pytest.approx(0, abs=np.radians(3)), "there the band is flat"


def test_a_loop_is_as_wide_as_the_bar_it_runs_around(truth: Path, tmp_path: Path) -> None:
    """Two strands, d apart, resist with T d^2 / (4 l), a flat band w wide with T w^2 / (12 l)."""
    (rope,) = built(truth, tmp_path, rope_width="bar").ropes
    assert rope.width == pytest.approx(np.sqrt(3) * 2 * pillow.HANDLE[2], rel=0.03)


def test_without_a_band_that_resists_none_is_found(truth: Path, tmp_path: Path) -> None:
    (rope,) = built(truth, tmp_path, t0=1.15, rope_width="seen").ropes
    assert (rope.width, rope.turn) == (0, 0)


def test_another_place_of_the_same_take(truth: Path, tmp_path: Path) -> None:
    """Start offsets move weight and strap together: it still hangs straight."""
    scene = placed(built(truth, tmp_path), {"/objects/weight:dx": 0.02, "/objects/weight:dyaw": 0.4})
    (rope,) = scene.ropes
    np.testing.assert_allclose((rope.upper(scene.t0) - scene.held(rope))[:2], 0, atol=1e-3)
