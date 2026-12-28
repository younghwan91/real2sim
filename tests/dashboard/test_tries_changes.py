"""A change is a new scene and new numbers: what is asked for is there, what is not asked for stays, nonsense is refused in words."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import mujoco
import numpy as np
import pytest

from real2sim.contract import geom, load_engine
from real2sim.dashboard import Trouble, export
from real2sim.dashboard.tries.asked import plain
from real2sim.dashboard.tries.changes import Case, changed, places, settled, standing_apart, with_room
from real2sim.synth.truth import Truth

ON_TABLE = "/pairs/block__support:friction"
NAMES = {i: {"en": f"{i} block", "ko": f"{i} 블록"} for i in ("purple", "blue", "green", "pink", "red", "yellow")}


@pytest.fixture(scope="module")
def case(truth_domino: Truth) -> Case:
    names = NAMES | {"stick": {"en": "stick", "ko": "막대"}}
    parts = {name: truth_domino.dir(name) for name in ("assets", "appearance", "camera", "masks", "clip")}
    around = export.room(parts, truth_domino.load("camera"))
    room = {its["id"]: np.array(its["solid"]) for its in around if its["solid"]}
    return standing_apart(Case(*(truth_domino.load(name) for name in ("scene", "params", "assets")), names, room))


def roll(case: Case):
    [made] = load_engine("mujoco", case.scene, case.params, threads=1).run([{}])
    assert made is not None
    return made


def make(case: Case, changes: dict, folder: Path) -> Case:
    made = changed(case, plain(changes, case), folder)
    assert made.scene.problems() + made.params.problems() + made.assets.problems() == []
    return made


def model(case: Case) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(case.scene.xml))


# --- one form for the same change ------------------------------------------------------------------


def test_what_changes_nothing_is_left_out(case: Case) -> None:
    purple = case.scene.pos0["purple"].tolist()
    same = {
        "numbers": {ON_TABLE: case.params.get(ON_TABLE)},
        "things": {"purple": {"pos": purple, "scale": 1, "gone": False}, "stick": {"speed": 1.0}},
        "added": [],
        "gravity": 9.81,
        "seconds": case.scene.duration,
    }
    assert plain(same, case) == plain({}, case) == {}


def test_the_same_change_looks_the_same(case: Case) -> None:
    one = {"things": {"red": {"mass_kg": 0.05}, "blue": {"gone": True}}, "numbers": {ON_TABLE: 0.3}}
    two = {
        "numbers": {ON_TABLE: 0.3000000001},
        "things": {"blue": {"gone": True}, "red": {"mass_kg": 0.05, "scale": 1}},
    }
    assert plain(one, case) == plain(two, case)


# --- what is asked for is there --------------------------------------------------------------------


def test_nothing_changed_moves_as_before(case: Case, tmp_path: Path) -> None:
    before, after = roll(case), roll(make(case, {}, tmp_path))
    assert all(np.array_equal(before.pos[i], after.pos[i]) for i in before.pos)


def test_a_number_goes_into_the_params(case: Case, tmp_path: Path) -> None:
    made = make(case, {"numbers": {ON_TABLE: 0.6}}, tmp_path)
    assert made.params.get(ON_TABLE) == 0.6 and case.params.get(ON_TABLE) != 0.6
    assert made.params.values[ON_TABLE].provenance == "default"


def test_a_number_that_was_absent_can_be_given(case: Case, tmp_path: Path) -> None:
    bounce = "/pairs/block__support:restitution"
    assert bounce not in case.params.values
    assert make(case, {"numbers": {bounce: 0.4}}, tmp_path).params.get(bounce) == 0.4


def test_a_start_that_was_fitted_is_kept_when_another_thing_moves(case: Case, tmp_path: Path) -> None:
    """The offsets of the fit belong to where things start; a moved neighbour must not take them away."""
    shift = dataclasses.replace(case.params.values[ON_TABLE], value=0.002, lo=-0.01, hi=0.01, log=False, unit="m")
    fitted = dataclasses.replace(case, params=dataclasses.replace(case.params))
    fitted.params.values = case.params.values | {"/objects/red:dx": shift}
    away = [0.0, 0.7, float(case.scene.pos0["blue"][2])]
    made = make(fitted, {"things": {"blue": {"pos": away}}}, tmp_path)
    np.testing.assert_allclose(roll(made).pos["red"][0], case.scene.pos0["red"] + [0.002, 0, 0], atol=1e-6)
    np.testing.assert_allclose(roll(made).pos["blue"][0], away, atol=1e-6)


def test_a_heavier_thing_weighs_that_much(case: Case, tmp_path: Path) -> None:
    made = make(case, {"things": {"green": {"mass_kg": 0.1}}}, tmp_path)
    assert made.params.get("/objects/green:density") * made.assets.get("green").volume == pytest.approx(0.1)


def test_a_larger_thing_stands_on_the_table_and_is_heavier(case: Case, tmp_path: Path) -> None:
    made = make(case, {"things": {"green": {"scale": 1.5}}}, tmp_path)
    was, now = case.assets.get("green"), made.assets.get("green")
    assert now.volume == pytest.approx(was.volume * 1.5**3)
    assert made.scene.pos0["green"][2] == pytest.approx(case.scene.pos0["green"][2] * 1.5, rel=1e-3)
    assert model(made).geom("green_0").size == pytest.approx(model(case).geom("green_0").size * 1.5)
    density = "/objects/green:density"
    assert made.params.get(density) == case.params.get(density)


def test_what_is_gone_is_gone_everywhere(case: Case, tmp_path: Path) -> None:
    made = make(case, {"things": {"green": {"gone": True}}}, tmp_path)
    assert "green" not in made.scene.roles and "green" not in made.scene.pos0
    assert "green" not in {a.id for a in made.assets.items} and "/objects/green:density" not in made.params.values
    assert "green" not in roll(made).pos


def test_without_its_driver_nothing_falls(case: Case, tmp_path: Path) -> None:
    made = roll(make(case, {"things": {"stick": {"gone": True}}}, tmp_path))
    assert max(np.linalg.norm(made.pos[i][-1] - made.pos[i][0]) for i in made.pos) < 1e-3


def test_a_faster_driver_arrives_earlier(case: Case, tmp_path: Path) -> None:
    def touch(run) -> float:
        return next(c["t"] for c in run.contacts if "stick" in (c["a"], c["b"]))

    faster = roll(make(case, {"things": {"stick": {"speed": 2.0}}}, tmp_path))
    assert touch(faster) == pytest.approx(touch(roll(case)) / 2, abs=0.02)


def test_a_moved_driver_takes_its_whole_way_along(case: Case, tmp_path: Path) -> None:
    scene, row = case.scene, int(np.argmin(np.abs(case.scene.driver_t["stick"] - case.scene.t0)))
    away = scene.driver_pos["stick"][row] + [0.1, 0.0, 0.05]
    made = make(case, {"things": {"stick": {"pos": away.tolist()}}}, tmp_path).scene
    np.testing.assert_allclose(made.driver_pos["stick"], scene.driver_pos["stick"] + [0.1, 0.0, 0.05], atol=1e-6)


def test_what_is_turned_lies_on_the_table(case: Case, tmp_path: Path) -> None:
    """Only turned, not placed: its lowest point stays where it was, or it would start inside the table."""
    lying = [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]
    made = make(case, {"things": {"yellow": {"quat": lying}, "red": {"gone": True}}}, tmp_path)
    half = min(model(case).geom("yellow_0").size)
    assert made.scene.pos0["yellow"][2] == pytest.approx(half, abs=2e-4)


def test_an_added_ball_is_there_and_touches_like_the_blocks(case: Case, tmp_path: Path) -> None:
    ball = {"id": "ball_1", "kind": "ball", "size_m": [0.02], "pos": [0.0, 0.5, 0.2], "mass_kg": 0.03}
    made = make(case, {"added": [ball]}, tmp_path)
    assert made.scene.roles["ball_1"] == "dynamic"
    assert made.scene.surfaces["ball_1"] == "ball_1"
    numbers = {name: q.value for name, q in made.params.values.items()}
    for own, like in (("ball_1__support", "block__support"), ("ball_1__ball_1", "block__block")):
        assert numbers[f"/pairs/{own}:friction"] == numbers[f"/pairs/{like}:friction"]
    assert made.params.get("/objects/ball_1:density") * made.assets.get("ball_1").volume == pytest.approx(0.03)
    run = roll(made)
    assert run.pos["ball_1"][-1][2] == pytest.approx(0.02, abs=2e-3)


def test_an_added_ball_comes_to_rest_and_the_blocks_stay_as_they_are(case: Case, tmp_path: Path) -> None:
    fast = {"kind": "ball", "size_m": [0.02], "linvel": [0.0, 0.5, 0.0]}
    added = [{**fast, "id": "a", "pos": [0.0, 0.5, 0.02]}, {**fast, "id": "b", "pos": [-0.1, 0.5, 0.02]}]
    box = {"id": "c", "kind": "box", "size_m": [0.02, 0.02, 0.02], "pos": [-0.2, 0.5, 0.2]}
    made = make(case, {"added": [*added, box], "seconds": 8}, tmp_path)
    rolling = {name: q.value for name, q in made.params.values.items() if name.endswith(":rolling")}
    assert set(rolling.values()) == {0.0005} and not [name for name in rolling if name.startswith("/pairs/block__")]
    assert "/pairs/a__b:rolling" in rolling and made.scene.surfaces["c"] == "block"
    way = roll(made).pos["a"]
    assert np.linalg.norm(way[-1] - way[-20]) < 1e-4 and way[-1][1] > 0.6


def test_in_which_order_a_scene_names_its_meshes_says_nothing(truth_stack_push: Truth, tmp_path: Path) -> None:
    """A cup has dozens of pieces, and who writes a scene may sort them as they like."""
    scene, params, assets = (truth_stack_push.load(name) for name in ("scene", "params", "assets"))
    shutil.copytree(scene.mjcf, tmp_path / "mjcf")
    lines = (file := tmp_path / "mjcf" / "scene.xml").read_text().splitlines(keepends=True)
    rows = [k for k, line in enumerate(lines) if "<mesh " in line]
    for k, line in zip(rows, [lines[k] for k in reversed(rows)], strict=True):
        lines[k] = line
    file.write_text("".join(lines))
    case = Case(dataclasses.replace(scene, mjcf=tmp_path / "mjcf"), params, assets, {})
    made = make(case, {"things": {"can": {"pos": [0.0, 0.3, 0.3]}}}, tmp_path / "made")
    assert len(rows) > 2 and made.scene.pos0["can"][2] == 0.3


def test_on_the_moon_things_fall_slower(case: Case, tmp_path: Path) -> None:
    ball = {"id": "ball_1", "kind": "ball", "size_m": [0.02], "pos": [0.0, 0.7, 0.22]}
    run = roll(make(case, {"added": [ball], "gravity": 1.62}, tmp_path))
    lands = next(c["t"] for c in run.contacts if {c["a"], c["b"]} == {"ball_1", "support"})
    assert lands == pytest.approx(np.sqrt(2 * 0.2 / 1.62), abs=0.01)


def test_a_longer_run_goes_on_after_the_film(case: Case, tmp_path: Path) -> None:
    run = roll(make(case, {"seconds": 4.0}, tmp_path))
    assert run.t[-1] == pytest.approx(case.scene.t0 + 4.0, abs=0.01)
    last = run.t > case.scene.driver_t["stick"][-1] + 0.01  # it stops where the film leaves it
    assert np.ptp(run.pos["stick"][last], axis=0).max() < 1e-9


def test_what_it_came_from_is_untouched(case: Case, tmp_path: Path) -> None:
    before = case.scene.xml.read_bytes(), {i: x.copy() for i, x in case.scene.pos0.items()}
    make(case, {"things": {"green": {"scale": 1.2}, "red": {"gone": True}}, "gravity": 3.0}, tmp_path)
    assert case.scene.xml.read_bytes() == before[0]
    assert all(np.array_equal(case.scene.pos0[i], x) for i, x in before[1].items())


# --- nonsense is refused in words ------------------------------------------------------------------


def test_two_things_inside_of_each_other(case: Case, tmp_path: Path) -> None:
    where = (case.scene.pos0["purple"] + [0.005, 0, 0]).tolist()
    with pytest.raises(Trouble) as refused:
        make(case, {"things": {"blue": {"pos": where}}}, tmp_path)
    assert refused.value.status == 422 and refused.value.code == "inside_each_other"
    assert "blue block" in refused.value.say["en"] and "purple block" in refused.value.say["en"]
    assert "mm" in refused.value.say["ko"]


def test_a_thing_inside_the_table(case: Case, tmp_path: Path) -> None:
    where = (case.scene.pos0["blue"] - [0, 0, 0.01]).tolist()
    with pytest.raises(Trouble) as refused:
        make(case, {"things": {"blue": {"pos": where}}}, tmp_path)
    assert refused.value.code == "inside_the_table" and "10 mm" in refused.value.say["en"]


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"numbers": {ON_TABLE: -0.1}}, "out_of_range"),
        ({"numbers": {"/pairs/block__support:restitution": 1.4}}, "out_of_range"),
        ({"numbers": {ON_TABLE: float("nan")}}, "not_a_number"),
        ({"numbers": {ON_TABLE: "slippery"}}, "not_a_number"),
        ({"numbers": {"/pairs/block__moon:friction": 0.3}}, "no_such_number"),
        ({"numbers": {"friction": 0.3}}, "no_such_number"),
        ({"things": {"kettle": {"gone": True}}}, "no_such_thing"),
        ({"things": {"blue": {"mass_kg": 0}}}, "out_of_range"),
        ({"things": {"blue": {"scale": 40}}}, "out_of_range"),
        ({"things": {"blue": {"speed": 2}}}, "not_driven"),
        ({"things": {"stick": {"mass_kg": 2}}}, "driven"),
        ({"things": {"blue": {"pos": [0, 1]}}}, "not_understood"),
        ({"things": {"blue": {"colour": "red"}}}, "not_understood"),
        ({"things": {i: {"gone": True} for i in NAMES}}, "nothing_left"),
        ({"gravity": 1000}, "out_of_range"),
        ({"seconds": 3600}, "out_of_range"),
        ({"added": [{"id": "blue", "kind": "ball", "size_m": [0.02], "pos": [0, 0.8, 0.1]}]}, "name_taken"),
        ({"added": [{"id": "x", "kind": "teapot", "size_m": [0.02], "pos": [0, 0.8, 0.1]}]}, "not_understood"),
        ({"friction": 0.3}, "not_understood"),
    ],
)
def test_what_makes_no_sense(case: Case, tmp_path: Path, changes: dict, code: str) -> None:
    with pytest.raises(Trouble) as refused:
        make(case, changes, tmp_path)
    assert (refused.value.status, refused.value.code) == (422, code)
    assert all(refused.value.say[language].strip() for language in ("en", "ko"))


def test_turning_goes_with_unit_quaternions(case: Case, tmp_path: Path) -> None:
    made = make(case, {"things": {"yellow": {"quat": [2.0, 0, 0, 0]}}}, tmp_path)
    assert np.linalg.norm(made.scene.quat0["yellow"]) == pytest.approx(1)
    assert geom.quat_angle(made.scene.quat0["yellow"], np.array([1.0, 0, 0, 0])) < 1e-6


# --- a start in the middle of the film -------------------------------------------------------------


def as_it_is(run, at: float) -> dict[str, dict]:
    """Where everything that can move is at a moment, and how fast, as a live simulation knows it."""
    k, step = int(np.searchsorted(run.t, at - 1e-9)), run.t[1] - run.t[0]
    turn = lambda i: geom.quat_to_rotvec(geom.quat_mul(run.quat[i][k + 1], geom.quat_conj(run.quat[i][k]))) / step
    speed = lambda i: (run.pos[i][k + 1] - run.pos[i][k]) / step
    free = [i for i in run.pos if i != "stick"]
    return {
        i: {
            "pos": run.pos[i][k].tolist(),
            "quat": run.quat[i][k].tolist(),
            "linvel": speed(i).tolist(),
            "angvel": turn(i).tolist(),
        }
        for i in free
    }


def test_a_run_goes_on_from_the_middle_of_the_film(case: Case, tmp_path: Path) -> None:
    """Handed the state of a run in full swing, the engine carries on as if nobody had touched it."""
    whole, at = roll(case), 1.0
    made = make(case, {"at": at, "things": as_it_is(whole, at)}, tmp_path)
    rest = roll(made)
    assert rest.t[0] == at and rest.t[-1] == pytest.approx(whole.t[-1], abs=0.005)
    later = int(np.searchsorted(whole.t, at + 0.2))
    beside = int(np.searchsorted(rest.t, at + 0.2))
    for i in ("purple", "red", "yellow"):
        assert np.linalg.norm(rest.pos[i][beside] - whole.pos[i][later]) < 2e-3
    k = int(np.searchsorted(whole.t, at))
    np.testing.assert_allclose(
        rest.pos["stick"][0], whole.pos["stick"][k], atol=1e-6
    )  # the driver is where the film has it


def test_what_is_thrown_flies(case: Case, tmp_path: Path) -> None:
    up = (case.scene.pos0["yellow"] + [0, 0.2, 0.1]).tolist()
    made = make(case, {"things": {"yellow": {"pos": up, "linvel": [0, 0, 1.5], "angvel": [0, 0, 3.0]}}}, tmp_path)
    run = roll(made)
    highest = run.pos["yellow"][:, 2].max() - up[2]
    assert highest == pytest.approx(1.5**2 / (2 * 9.81), rel=0.02)
    assert make(case, {"things": {"yellow": {"linvel": [0, 0, 0]}}}, tmp_path / "b").scene.linvel0[
        "yellow"
    ].tolist() == [0, 0, 0]


def test_from_the_middle_everything_has_to_be_somewhere(case: Case, tmp_path: Path) -> None:
    """Where a thing is in the middle of a film only a run knows: a place that is left out is not guessed."""
    known = as_it_is(roll(case), 1.0)
    del known["red"]
    for changes, code in (
        ({"at": 1.0, "things": known}, "no_place"),
        ({"at": 50.0, "things": known}, "out_of_range"),
        ({"things": {"blue": {"linvel": [0, 0, 1e9]}}}, "out_of_range"),
        ({"things": {"stick": {"linvel": [0, 0, 1]}}}, "driven"),
    ):
        with pytest.raises(Trouble) as refused:
            make(case, changes, tmp_path)
        assert refused.value.code == code


# --- what stands around ----------------------------------------------------------------------------


def on_the_disc(case: Case) -> list[float]:
    """Where a block stands on the turntable, beside the stick that lies over its middle."""
    corners = np.asarray(case.room["disc"])
    (left, near, _), (right, _, top) = corners.min(0), corners.max(0)
    return [float(left + right) / 2, float(near) + 0.03, float(top + case.scene.pos0["yellow"][2] + 5e-4)]


def test_what_stands_around_holds_things(case: Case, tmp_path: Path) -> None:
    """A block that is put on the turntable stays on it; the engine's own scene knows nothing of a turntable."""
    where = on_the_disc(case)
    made = make(case, {"things": {"yellow": {"pos": where}, "stick": {"gone": True}}}, tmp_path / "try")
    held, falls = roll(with_room(made, tmp_path / "held")), roll(made)
    assert abs(held.pos["yellow"][-1][2] - where[2]) < 2e-3 and falls.pos["yellow"][-1][2] < where[2] - 0.03


def test_the_room_changes_nothing_before_something_touches_it(case: Case, tmp_path: Path) -> None:
    before, after = roll(case), roll(with_room(case, tmp_path))
    touch = min((c["t"] for c in after.contacts if case.room.keys() & {c["a"], c["b"]}), default=np.inf)
    rows = before.t < touch
    assert rows.sum() > 100
    assert all(np.abs(before.pos[i] - after.pos[i])[rows].max() < 1e-6 for i in before.pos)


def test_nothing_is_put_into_what_stands_around(case: Case, tmp_path: Path) -> None:
    where = np.subtract(on_the_disc(case), [0, 0, 0.02]).tolist()
    with pytest.raises(Trouble) as refused:
        make(case, {"things": {"yellow": {"pos": where}, "stick": {"gone": True}}}, tmp_path / "try")
    assert refused.value.code == "inside_each_other" and "20 mm" in refused.value.say["en"]


def test_a_hull_that_is_larger_than_its_thing_holds_nothing(case: Case) -> None:
    """The hull of a hollow thing may reach over a block that stands beside it: then it is left out."""
    over = np.asarray(case.room["disc"]) + [case.scene.pos0["blue"][0] - case.room["disc"][:, 0].mean(), 0, 0]
    assert set(standing_apart(dataclasses.replace(case, room={"wall": case.room["wall"], "lid": over})).room) == {
        "wall"
    }


# --- a thing on a strap over a soft one ------------------------------------------------------------


@pytest.fixture(scope="module")
def hanging(truth_pillow: Truth) -> Case:
    return Case(*(truth_pillow.load(name) for name in ("scene", "params", "assets")), {})


def test_what_hangs_takes_its_strap_along(hanging: Case, tmp_path: Path) -> None:
    aside = [0.1, 0.05, 0.0]
    where = (hanging.scene.pos0["kettlebell"] + aside).tolist()
    made = make(hanging, {"things": {"kettlebell": {"pos": where}}}, tmp_path).scene
    [was], [now] = hanging.scene.ropes, made.ropes
    np.testing.assert_allclose(np.subtract(now.top, was.top), aside, atol=1e-6)
    np.testing.assert_allclose(made.held(now) - hanging.scene.held(was), aside, atol=1e-6)


def test_what_hangs_grows_down_from_the_hand(hanging: Case, tmp_path: Path) -> None:
    made = make(hanging, {"things": {"kettlebell": {"scale": 1.1}}}, tmp_path)
    [was], [now] = hanging.scene.ropes, made.scene.ropes
    np.testing.assert_allclose(made.scene.held(now), hanging.scene.held(was), atol=1e-6)
    assert made.scene.pos0["kettlebell"][2] < hanging.scene.pos0["kettlebell"][2]


def test_a_quicker_hand(hanging: Case, tmp_path: Path) -> None:
    made = make(hanging, {"things": {"strap": {"speed": 2}}}, tmp_path)
    assert made.scene.ropes[0].speed == pytest.approx(2 * hanging.scene.ropes[0].speed)


def test_a_soft_thing_moves_along_the_table(hanging: Case, tmp_path: Path) -> None:
    pos = places(settled(hanging))["pillow"][0]
    made = make(hanging, {"things": {"pillow": {"pos": (pos + [0.05, 0, 0]).tolist()}}}, tmp_path)
    np.testing.assert_allclose(
        made.scene.soft0["pillow"] - hanging.scene.soft0["pillow"],
        [[0.05, 0, 0]] * len(made.scene.soft0["pillow"]),
        atol=1e-6,
    )


def test_without_the_pillow_the_weight_still_hangs(hanging: Case, tmp_path: Path) -> None:
    made = make(hanging, {"things": {"pillow": {"gone": True}}}, tmp_path)
    assert not made.scene.soft and [r.id for r in made.scene.ropes] == ["strap"]
    assert not [name for name in made.params.values if "pillow" in name or "cotton" in name]


def test_without_the_weight_there_is_no_strap(hanging: Case, tmp_path: Path) -> None:
    made = make(hanging, {"things": {"kettlebell": {"gone": True}}}, tmp_path)
    assert not made.scene.ropes and "strap" not in {a.id for a in made.assets.items}


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"pillow": {"scale": 2}}, "soft"),
        ({"pillow": {"quat": [0, 1, 0, 0]}}, "soft"),
        ({"pillow": {"pos": [0, 1.2, 0.5]}}, "soft"),
        ({"kettlebell": {"quat": [0.7, 0.7, 0, 0]}}, "hangs"),
        ({"strap": {"mass_kg": 1}}, "driven"),
    ],
)
def test_what_a_soft_scene_cannot_do(hanging: Case, tmp_path: Path, changes: dict, code: str) -> None:
    with pytest.raises(Trouble) as refused:
        make(hanging, {"things": changes}, tmp_path)
    assert refused.value.code == code


def test_a_weight_that_starts_inside_the_pillow(hanging: Case, tmp_path: Path) -> None:
    where = (hanging.scene.pos0["kettlebell"] - [0, 0, 0.12]).tolist()
    with pytest.raises(Trouble) as refused:
        make(hanging, {"things": {"kettlebell": {"pos": where}}}, tmp_path)
    assert refused.value.code == "inside_each_other"
