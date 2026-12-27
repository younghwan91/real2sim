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
