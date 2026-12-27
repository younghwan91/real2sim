"""evaluate.audit on a soft thing under a weight that a hand lets down: an honest run passes, and every short cut is refused under its own
name. The world is that of `mock_pillow.py`."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import mock_pillow as mock
import numpy as np
import pytest
from mock_pillow import Engine, Law, World

from real2sim.contract import (
    Appearance,
    CameraProfile,
    Frames,
    Params,
    Quantity,
    Refused,
    Report,
    Rollout,
    Scene,
    call,
    media,
)
from real2sim.contract.artifacts import Rope
from real2sim.evaluate import audit as rigid
from real2sim.evaluate import audit_bends as look_for
from real2sim.evaluate import bends as at
from real2sim.evaluate import motion
from real2sim.evaluate.audit_finding import Finding
from real2sim.evaluate.modules import audit, bends

DRAWN = [100, 130, 160, 200, 239]


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    made = World(tmp_path_factory.mktemp("pillow"))
    made.scene  # noqa: B018
    return made


@pytest.fixture(scope="module")
def honest(world: World) -> Rollout:
    return world.run()


@pytest.fixture(scope="module")
def loose(tmp_path_factory: pytest.TempPathFactory) -> World:
    """The same pillow with a cover that only lies on the filling."""
    return World(tmp_path_factory.mktemp("loose"), loose=True)


def led_by_the_film(world: World, honest: Rollout) -> Rollout:
    """The weight goes the way of the film's, and the pull is that of the honest run."""
    way = world.truth.pos["kettlebell"]
    return replace(honest, pos={"kettlebell": way}, rope_low={"strap": way + honest.rope_low["strap"][0] - way[0]})


def held(world: World, honest: Rollout) -> Rollout:
    nodes = honest.soft["pillow"].copy()
    left = np.argsort(nodes[0, :, 0])[:12]
    nodes[:, left] = nodes[0, left]
    return replace(honest, soft={"pillow": nodes})


def without_gravity(world: World, honest: Rollout) -> Rollout:
    return replace(honest, rope_pull={"strap": 0.05 * honest.rope_pull["strap"]})


def where_it_ends(world: World, honest: Rollout) -> Rollout:
    """A hand that goes on evenly and stops where the film's weight ends."""
    top = honest.rope_top["strap"].copy()
    top[:, 2] = np.maximum(top[0, 2] - mock.SPEED * (honest.t - honest.t[0]), top[-1, 2])
    return replace(honest, rope_top={"strap": top})


SHORT_CUTS: dict[str, tuple[Callable[[World, Rollout], Rollout], Callable[[World, Rollout], Finding]]] = {
    "nodes of another run": (
        lambda w, r: replace(r, soft={"pillow": w.run(Law(late=3.0)).soft["pillow"]}),
        lambda w, r: rigid.run_again(r, w.run(), "analytic"),
    ),
    "the end of the strap in another place": (where_it_ends, lambda w, r: rigid.run_again(r, w.run(), "analytic")),
    "nodes that somebody holds": (held, lambda w, r: look_for.nobody_holds(w.scene, r)),
    "a weight led along the film's way": (led_by_the_film, lambda w, r: look_for.rope_pulls_as_it_is(w.scene, r, w.params, w.assets)),
    "no gravity": (without_gravity, lambda w, r: look_for.forces_explain(w.scene, r, w.params, w.assets)),
    "a hand that knows where to stop": (where_it_ends, lambda w, r: look_for.hand_keeps_its_rule(w.scene, r, w.params, w.assets)),
}  # fmt: skip


@pytest.mark.parametrize("name", SHORT_CUTS)
def test_a_short_cut_in_the_rollout_is_seen(world: World, honest: Rollout, name: str) -> None:
    cheat, check = SHORT_CUTS[name]
    good, bad = check(world, honest), check(world, cheat(world, honest))
    assert good.kept, good.said
    assert bad.kept is False, bad.said


def test_a_loose_cover_is_looked_at_too(loose: World) -> None:
    run, scene, assets = loose.run(), loose.scene, loose.assets
    cloth, beside = run.cover["pillow"], {"pillow": scene.cover0["pillow"] + [0.004, 0, 0]}
    left = np.argsort(cloth[0, :, 0])[:12]
    pinned = np.where(np.isin(np.arange(cloth.shape[1]), left)[:, None], cloth[0], cloth)
    other = replace(run, cover=loose.run(Law(late=3.0)).cover)
    dressed = replace(assets, cover_nodes={"pillow": assets.cover_nodes["pillow"] * 1.01})
    checks: list[tuple[Finding, Finding]] = [
        (rigid.run_again(run, loose.run(), "analytic"), rigid.run_again(other, loose.run(), "analytic")),
        (look_for.nobody_holds(scene, run), look_for.nobody_holds(scene, replace(run, cover={"pillow": pinned}))),
        (rigid.only_looks(assets, assets, run), rigid.only_looks(assets, dressed, run)),
        *(tuple(look(s) for s in (scene, replace(scene, cover0=beside))) for look in (
            lambda s: look_for.starts_as_shaped(s, assets),
            lambda s: look_for.built_from_the_start(s, loose.camera, assets, loose.poses, mock.ROPE_FRAMES),
        )),
    ]  # fmt: skip
    for good, bad in checks:
        assert good.kept, good.said
        assert bad.kept is False, bad.said


def aslant(world: World) -> Scene:
    """The hand stands still 2 cm beside the place above the weight, so the weight has to swing."""
    rope = world.scene.ropes[0]
    return changed(world.scene, top=(rope.upper(0.0) + [0.02, 0, 0]).tolist(), start=0.0, speed=0.0, path=[])


def test_a_weight_that_starts_out_of_plumb_swings_like_a_pendulum(world: World, honest: Rollout) -> None:
    """And nothing else moves. One that hangs still there is held, one that swings wider is pushed."""
    clock, scene = world.camera.t, aslant(world)
    t, pos, quat = look_for.pendulum(scene, world.params, world.assets, "kettlebell")

    def film(source: Rollout) -> object:
        return motion.film(source, world.assets, world.camera, np.arange(len(clock)), clock)

    def parked(swing: float, sag: float = 0.0) -> Finding:
        def run(asked: Scene) -> Rollout:
            assert asked.ropes[0].speed == 0
            made = world.run(Law(sag=sag), scene=world.scene, late=2000)
            way = np.stack([np.interp(made.t, t, x) for x in (pos[0] + swing * (pos - pos[0])).T], 1)
            turn = (
                np.stack([np.interp(made.t, t, x) for x in quat.T], 1) if swing else np.tile(quat[0], (len(made.t), 1))
            )
            return replace(made, pos={"kettlebell": way}, quat={"kettlebell": turn})

        def free(asked: Scene, made: Rollout) -> Finding:
            return look_for.swings_freely(asked, made, world.params, world.assets, world.camera)

        return rigid.stands_by_itself(scene, run, film, film(world.poses), free)

    assert parked(1.0).kept, parked(1.0).said
    assert parked(1.0).numbers["swing_px"] > 10
    for held in (parked(0.0), parked(1.2), parked(1.0, 0.005)):
        assert held.kept is False, held.said


def test_the_pendulum_keeps_the_time_of_one(world: World) -> None:
    """Held in its middle a ball is a point on a string: 2 pi sqrt(L/g), a little more for a wide swing."""
    rope, scene = world.scene.ropes[0], aslant(world)
    long = float(np.linalg.norm(rope.upper(0.0) - world.scene.pos0["kettlebell"]))
    middle = changed(scene, point=[0.0, 0.0, 0.0])
    t, pos, _ = look_for.pendulum(middle, world.params, world.assets, "kettlebell")
    beside = pos[:, 0] - scene.ropes[0].top[0]
    zeros = t[1:][np.diff(np.sign(beside)) != 0]
    assert 2 * np.diff(zeros).mean() == pytest.approx(2 * np.pi * np.sqrt(long / mock.G), rel=0.01)
    assert abs(beside).max() < 0.0205


def test_a_flat_band_turns_the_pendulum_back(world: World) -> None:
    """A ball that hangs plumb on a band twisted by 0.3 rad turns to and fro around the untwisted place."""
    twisted = changed(world.scene, start=0.0, speed=0.0, path=[], width=0.1, turn=0.3)
    rope = twisted.ropes[0]
    t, _, quat = look_for.pendulum(twisted, world.params, world.assets, "kettlebell")
    turned = np.array([rope.turned(quat[0], q) for q in quat[::8]])
    long = float(np.linalg.norm(rope.upper(0.0) - twisted.held(rope)))
    time = 2 * np.pi * np.sqrt(12 * long * 0.4 * mock.RADIUS**2 / (mock.G * rope.width**2))
    passes = t[::8][1:][np.diff(np.sign(turned - 0.3)) != 0]
    assert 2 * np.diff(passes).mean() == pytest.approx(time, rel=0.02)
    assert turned.max() == pytest.approx(0.6, abs=0.02) and turned.min() > -0.02
    free = look_for.pendulum(changed(twisted, width=0.0), world.params, world.assets, "kettlebell")[2]
    assert abs(rope.turned(free[0], free[-1])) < 1e-6


def test_a_mean_that_fades_is_noted_and_no_short_cut(world: World, honest: Rollout) -> None:
    """The contract's hand goes by the plain mean of the pull over 0.1 s. Another time is another hand."""
    rope = replace(world.scene.ropes[0], let_go=mock.SHARE)
    scene = replace(world.scene, ropes=[rope])
    params = replace(world.params, values={k: q for k, q in world.params.values.items() if "let_go" not in k})
    t, share = honest.t, honest.rope_pull["strap"] / (mock.MASS * mock.G)
    step, touch = float(t[1] - t[0]), honest.contacts[0]["t"]

    def by(time: float, fades: bool) -> Finding:
        top, felt, before = honest.rope_top["strap"].copy(), 1.0, np.r_[np.ones(round(time / step)), share]
        for k in range(len(t) - 1):
            plain = before[k : k + round(time / step)].mean()
            top[k + 1] = rope.next(top[k], float(t[k]), step, float(felt if fades else plain), bool(t[k] < touch))
            felt += (share[k] - felt) * step / time
        return look_for.hand_keeps_its_rule(scene, replace(honest, rope_top={"strap": top}), params, world.assets)

    plain, fading = by(0.1, False), by(0.1, True)
    assert plain.kept and "another smoothing" not in plain.said
    assert fading.kept and "another smoothing than the contract" in fading.said, fading.said
    assert fading.numbers["strap/hand_off_mm"] > look_for.HAND_MM > fading.numbers["strap/hand_off_fading_mm"]
    assert by(0.5, False).kept is False and by(0.5, True).kept is False


def changed(scene: Scene, **rope: object) -> Scene:
    return replace(scene, ropes=[replace(scene.ropes[0], **rope)])


@pytest.mark.parametrize(
    "tuned",
    [
        lambda s: changed(s, speed=s.ropes[0].speed * 1.1),
        lambda s: replace(s, pos0={"kettlebell": s.pos0["kettlebell"] + [0, 0, 0.004]}),
        lambda s: replace(s, soft0={"pillow": s.soft0["pillow"] + [0.004, 0, 0]}),
        lambda s: replace(s, linvel0={"kettlebell": np.array([0, 0, -0.1])}),
    ],
)
def test_a_start_that_was_tuned_is_not_the_one_built_again(world: World, tuned: Callable[[Scene], Scene]) -> None:
    def again(scene: Scene) -> Finding:
        return look_for.built_from_the_start(scene, world.camera, world.assets, world.poses, mock.ROPE_FRAMES)

    assert again(world.scene).kept and again(tuned(world.scene)).kept is False


def test_poses_after_the_contact_do_not_reach_the_start(world: World) -> None:
    """The scene is the same whatever the weight does later: building it again looks at nothing after the last frame it names."""
    later = {i: x.copy() for i, x in world.poses.pos.items()}
    later["kettlebell"][90:] += 0.05
    poses = replace(world.poses, pos=later)
    assert look_for.built_from_the_start(world.scene, world.camera, world.assets, poses, mock.ROPE_FRAMES).kept


def test_a_shape_that_was_bent_on_its_way_is_seen(world: World) -> None:
    assert look_for.starts_as_shaped(world.scene, world.assets).kept
    bent = world.scene.soft0["pillow"] + 0.01 * np.sin(9 * world.scene.soft0["pillow"][:, :1]) * [0, 0, 1]
    assert look_for.starts_as_shaped(replace(world.scene, soft0={"pillow": bent}), world.assets).kept is False


def as_question(world: World, rollout: Rollout) -> list[tuple[Scene, Rollout]]:
    """Both ways to ask an engine for the force on a weight that is led."""
    led = replace(world.scene, roles=world.scene.roles | {"kettlebell": "driver"})
    return [(led, rollout), (world.scene, replace(rollout, driver_force={"kettlebell": np.zeros((len(rollout.t), 3))}))]


def test_a_question_to_an_engine_is_no_result(world: World, honest: Rollout) -> None:
    assert look_for.is_result(world.scene, honest, world.assets).kept
    for scene, rollout in as_question(world, honest):
        assert look_for.is_result(scene, rollout, world.assets).kept is False


def test_the_force_on_a_real_driver_is_no_question(world: World, honest: Rollout) -> None:
    hand = replace(world.assets.get("kettlebell"), id="tongs", role="driver")
    assets = replace(world.assets, items=[*world.assets.items, hand])
    force = np.zeros((len(honest.t), 3))
    assert look_for.is_result(world.scene, replace(honest, driver_force={"tongs": force}), assets).kept
    both = replace(honest, driver_force={"tongs": force, "kettlebell": force})
    assert look_for.is_result(world.scene, both, assets).kept is False


def test_a_hand_that_is_led_is_named(world: World, honest: Rollout) -> None:
    """Tongs that go down at 0.1 m/s hold the pillow by a patch. It touches the table at 1 s, and from then on leads them 30 mm aside."""
    t = honest.t
    way = np.stack([0 * t, 0 * t, 1 - 0.1 * (t - t[0])], 1)
    aside = np.clip(t - t[0] - 1, 0, 1)[:, None] * [0.03, 0, 0]
    scene = replace(
        world.scene,
        driver_t={"tongs": t}, driver_pos={"tongs": way}, driver_quat={"tongs": np.tile([1.0, 0, 0, 0], (len(t), 1))},
        soft={"pillow": replace(world.scene.soft["pillow"], patches={"tongs": [0, 1]})},
    )  # fmt: skip
    touch = [{"t": float(t[0]) + 1, "a": "pillow", "b": "support"}]
    made = replace(honest, pos=honest.pos | {"tongs": way + aside}, contacts=touch)
    leads = Quantity(2.0, "m/s per N", 0.5, 0.0, 10.0, "estimated", "test", log=False)
    params = replace(world.params, values=world.params.values | {"/drivers/tongs:leads": leads})
    (said,) = look_for.led_hands(scene, made, params)
    assert f"{t[0] + 1:.2f} s" in said and "2 m/s for every newton, by up to 30 mm" in said
    assert "never touches" in look_for.led_hands(scene, replace(made, contacts=[]), params)[0]
    assert look_for.led_hands(scene, made, world.params) == []


def test_the_fit_says_what_it_has_seen(world: World) -> None:
    def fitted(**fit: object) -> Finding:
        return look_for.fit_saw(replace(world.params, fit=fit), 130)

    assert fitted(last_frame=130).kept and fitted(last_frame=239).kept is False and fitted().kept is None


def test_the_exposure_of_a_take_is_its_own(tmp_path: Path) -> None:
    plate = np.full((4, 6, 3), 0.2, np.float32)
    first = Appearance(
        plate=plate, plate_count=np.ones(plate.shape[:2], np.uint16), camera=CameraProfile(gain_t=[[1.0] * 3] * 5)
    )
    curve = [[1 + 0.03 * k] * 3 for k in range(5)]
    second = replace(first, camera=replace(first.camera, gain_t=curve))
    found = rigid.only_gains(first, second)
    assert found.kept and "exposure over time is this take's own, 1.000 to 1.120" in found.said
    other = replace(second, camera=replace(second.camera, chroma_px=second.camera.chroma_px + 0.1))
    assert rigid.only_gains(first, other).kept is False


# --- the whole module ------------------------------------------------------------------------------


@pytest.fixture
def engine(world: World, monkeypatch: pytest.MonkeyPatch) -> str:
    module = types.ModuleType("real2sim.engines.analytic")
    module.load = lambda scene, params: Engine(world, scene, {n: q.value for n, q in params.values.items()}, Law())
    monkeypatch.setitem(sys.modules, "real2sim.engines.analytic", module)
    return "analytic"


def painted(world: World, rollout: Rollout, folder: Path) -> Path:
    """What a renderer would hand on, in a few frames."""
    (folder / "images").mkdir(parents=True)
    for k, n in enumerate(DRAWN):
        media.write_image(folder / "images" / f"{k:06d}.png", world.picture(rollout, n / mock.FPS)[0])
    return Frames(folder / "images", mock.SIZE, world.camera.t[DRAWN], "full", renderer="painted").save(
        folder / "saved"
    )


def test_the_audit_passes_an_honest_run_and_names_a_question_and_a_drawn_film(
    world: World, engine: str, tmp_path: Path
) -> None:
    clip, masks = world.film(tmp_path / "film")
    run = world.run(world.law, scene=world.scene)
    parts = {"scene": world.scene, "params": replace(world.params, fit={"last_frame": 130}), "rollout": run, "camera": world.camera,
             "assets": world.assets, "dressed": world.assets, "poses": world.poses, "clip": clip, "masks": masks}  # fmt: skip
    dirs = {name: part.save(tmp_path / "in" / name) for name, part in parts.items()}
    dirs["frames"] = painted(world, run, tmp_path / "ours")
    asked = {
        "engine": engine,
        "rope_frames": mock.ROPE_FRAMES,
        "fit_until": 130,
        "declared": ["the frame of the contact, 88.5"],
    }
    report = Report.load(call(audit, dirs, tmp_path / "out", asked).outputs["report"])
    kept = {note.split(":")[0].removeprefix("kept  ") for note in report.notes if note.startswith("kept")}
    assert {
        "result",
        "engine",
        "start",
        "nodes",
        "shape",
        "forces",
        "hand",
        "scene again",
        "cord",
        "fit",
        "things",
    } <= kept, report.notes
    assert "declared: the frame of the contact, 88.5" in report.notes
    assert report.metrics["cord_from_simulation_px"] < 0.3
    folder = tmp_path / "cut" / "images"
    folder.mkdir(parents=True)
    for k in range(len(DRAWN)):  # a renderer may draw the crop alone
        media.write_image(folder / f"{k:06d}.png", Frames.load(dirs["frames"]).read(k, k + 1)[0][:, :652])
    parts["frames"] = Frames(folder, (652, 720), world.camera.t[DRAWN], "full", renderer="painted")
    assert look_for.drawn_cord(parts, "gates-weight-on-pillow-2.toml").kept

    # The film's own pillow, drawn as if it were simulated
    dirs["frames"] = painted(world, world.truth, tmp_path / "theirs")
    wrong = replace(world.params, fit={"last_frame": 130}).values
    softer = Params(
        {**wrong, "/materials/pillow:cover": replace(wrong["/materials/pillow:cover"], value=0.0)}, {"last_frame": 130}
    )
    other = Engine(world, world.scene, {n: q.value for n, q in softer.values.items()}, Law()).run([{}])[0]
    dirs |= {"params": softer.save(tmp_path / "softer"), "rollout": other.save(tmp_path / "other")}
    with pytest.raises(Refused, match=r"short_cut: cord: the drawn cord lies"):
        call(audit, dirs, tmp_path / "out", asked)

    question = as_question(world, run)[1][1]
    dirs["rollout"] = question.save(tmp_path / "question")
    with pytest.raises(Refused, match="result: the rollout holds the force on kettlebell"):
        call(audit, dirs, tmp_path / "out", asked)
    need = {name: dirs[name] for name in ("rollout", "clip", "masks", "poses", "camera", "assets", "scene")}
    with pytest.raises(Refused, match="no_result"):
        call(bends, need, tmp_path / "out")


def test_a_rope_in_a_scene_is_one_of_the_contract(world: World) -> None:
    """The checks lean on the rule of the contract, so the mock's hand has to be that rule."""
    assert isinstance(world.scene.ropes[0], Rope) and world.scene.ropes[0].body == "kettlebell"
    assert at.who(world.run(), world.scene, "") == ("kettlebell", "pillow", "strap")
