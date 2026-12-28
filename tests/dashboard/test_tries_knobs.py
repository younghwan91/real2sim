"""What can be varied in a scene, over which range, and which of the values is nearest to the film."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from real2sim.dashboard import Trouble
from real2sim.dashboard.tries.asked import plain
from real2sim.dashboard.tries.changes import Case, changed, places, settled
from real2sim.dashboard.tries.knobs import KINDS, knobs, met_in
from real2sim.dashboard.tries.measures import farthest, nearest
from real2sim.dashboard.tries.turned import spread, told, value_of, varied
from real2sim.synth.truth import Truth

ON_TABLE = "/pairs/block__support:friction"
COLOURS = ("purple", "blue", "green", "pink", "red", "yellow")


@pytest.fixture(scope="module")
def case(truth_domino: Truth) -> Case:
    names = {"stick": {"en": "stick", "ko": "막대"}, "blue": {"en": "blue", "ko": "파란색"}}
    return Case(*(truth_domino.load(name) for name in ("scene", "params", "assets")), names)


@pytest.fixture(scope="module")
def hanging(truth_pillow: Truth) -> Case:
    return Case(*(truth_pillow.load(name) for name in ("scene", "params", "assets")), {})


def by_name(case: Case) -> dict:
    return {knob["name"]: knob for knob in knobs(case)}


NAMES = {
    "ball": {"en": "rubber ball", "ko": "고무 공"},
    "box": {"en": "wooden box", "ko": "나무 상자"},
    "can": {"en": "can", "ko": "캔"},
    "bracket": {"en": "bracket", "ko": "받침"},
    "pusher": {"en": "pusher", "ko": "밀대"},
}


def with_run(truth: Truth) -> Case:
    """A drawn scene, and which things touch in it."""
    scene, params, assets, run = (truth.load(name) for name in ("scene", "params", "assets", "rollout"))
    return Case(scene, params, assets, NAMES, met=met_in(run, scene))


@pytest.fixture(scope="module")
def bounce(truth_slide_bounce: Truth) -> Case:
    return with_run(truth_slide_bounce)


@pytest.fixture(scope="module")
def push(truth_stack_push: Truth) -> Case:
    return with_run(truth_stack_push)


# --- what can be varied ----------------------------------------------------------------------------


def test_a_row_of_blocks_and_a_stick(case: Case) -> None:
    found = by_name(case)
    assert {ON_TABLE, "/pairs/block__block:friction", "/pairs/block__stick:friction"} <= set(found)
    assert {"/surfaces/block:mass_kg", "/things/blue:mass_kg", "/surfaces/block:gap", "/things/stick:speed"} <= set(
        found
    )
    assert {"/pairs/block__support:restitution", "/gravity"} <= set(found)
    assert not [name for name in found if "young" in name or "let_go" in name]


def test_a_weight_over_a_pillow(hanging: Case) -> None:
    found = by_name(hanging)
    assert {
        "/materials/pillow:young",
        "/things/kettlebell:mass_kg",
        "/ropes/strap:let_go",
        "/things/strap:speed",
    } <= set(found)
    assert not [
        name for name in found if "restitution" in name or "gap" in name
    ]  # this engine has no rebound of contacts here


def test_every_knob_says_what_it_is(case: Case, hanging: Case) -> None:
    for knob in [*knobs(case), *knobs(hanging)]:
        assert knob["least"] <= knob["low"] < knob["value"] < knob["high"] <= knob["most"] or knob["kind"] == "bounce"
        for text in (knob["say"], knob["of"], *knob["ends"]):
            assert text is None or set(text) == {"en", "ko"} and all(text.values())
    on_table = by_name(case)[ON_TABLE]
    assert on_table["of"] == {"en": "block on the table", "ko": "블록과 탁자 사이"}


def test_the_high_end_is_the_one_that_the_name_promises(case: Case, bounce: Case) -> None:
    """More of it is to the right. A name that is the word for the left end sends everybody the wrong way."""
    promised = {
        "friction": ("Grip", "grippy"), "weight": ("Weight", "heavy"), "gap": ("Gap", "far apart"), "speed": ("Speed", "fast"),
        "height": ("Height", "high"), "bounce": ("Bounce", "bouncy"), "rolling": ("Drag when rolling", "soon stops"),
        "gravity": ("Gravity", "strong"),
    }  # fmt: skip
    found = {knob["kind"]: (knob["say"]["en"], knob["ends"][1]["en"]) for knob in [*knobs(case), *knobs(bounce)]}
    assert found == promised
    for name, *ends in KINDS.values():
        for language in ("en", "ko"):
            assert name[language] != ends[0][language], "the name is that of the low end"


def test_the_band_is_what_the_fit_is_sure_of(case: Case) -> None:
    fitted = dataclasses.replace(
        case.params.values[ON_TABLE], value=0.18, sigma=0.1, lo=0.02, hi=2.0, provenance="identified", identifiable=True
    )
    unsure = dataclasses.replace(fitted, sigma=0.6, provenance="estimated", identifiable=False)
    values = case.params.values | {ON_TABLE: fitted, "/pairs/block__stick:friction": unsure}
    found = by_name(dataclasses.replace(case, params=dataclasses.replace(case.params, values=values)))
    assert found[ON_TABLE]["band"] == pytest.approx([0.18 * np.exp(-0.2), 0.18 * np.exp(0.2)])
    assert found[ON_TABLE]["tells"] is True and found["/pairs/block__stick:friction"]["tells"] is False
    assert (
        found["/pairs/block__stick:friction"]["high"] / 0.18 > found[ON_TABLE]["high"] / 0.18 >= 2.9
    )  # the less is known, the wider
    assert by_name(case)[ON_TABLE]["band"] is None  # the truth of a drawn scene has no spread


# --- things that slide, fall and stand on each other -----------------------------------------------


def test_what_comes_in_can_come_in_faster(bounce: Case, tmp_path: Path) -> None:
    knob = by_name(bounce)["/things/box:speed"]
    assert (knob["value"], knob["unit"], knob["of"]["en"]) == (1.0, "times", "wooden box")
    assert "/things/ball:speed" not in by_name(bounce)  # it is let go
    twice = changed(bounce, plain(varied({}, knob["name"], 2.0, bounce), bounce), tmp_path)
    np.testing.assert_allclose(twice.scene.linvel0["box"], 2 * bounce.scene.linvel0["box"])
    assert not twice.scene.linvel0["ball"].any()


def test_what_falls_can_fall_from_higher_up(bounce: Case, tmp_path: Path) -> None:
    knob = by_name(bounce)["/things/ball:height"]
    radius = bounce.assets.get("ball").collision[0].size[0]
    assert knob["value"] == pytest.approx(bounce.scene.pos0["ball"][2] - radius, abs=1e-4) and knob["unit"] == "m"
    assert "/things/box:height" not in by_name(bounce)  # it stands on the table
    assert 0 < knob["least"] <= knob["low"] < knob["value"] < knob["high"]
    higher = varied({}, knob["name"], 0.4, bounce)
    assert changed(bounce, plain(higher, bounce), tmp_path).scene.pos0["ball"][2] == pytest.approx(
        0.4 + radius, abs=1e-4
    )
    assert value_of(higher, knob, bounce) == pytest.approx(0.4) and value_of({}, knob, bounce) == knob["value"]


def test_only_what_is_round_rolls(bounce: Case) -> None:
    [name] = [name for name in by_name(bounce) if name.endswith(":rolling")]
    assert name == "/pairs/ball__support:rolling" and by_name(bounce)[name]["under"][0]["id"] == "ball"


def test_one_looks_for_a_number_under_the_thing_that_has_it(bounce: Case) -> None:
    """First which kind of thing, then where or which one: so nobody needs a list of all pairs."""
    slippery = [knob for knob in knobs(bounce) if knob["kind"] == "friction"]
    under = {(its["id"], its["one"]["en"]) for knob in slippery for its in knob["under"]}
    assert under == {
        ("box", "on the table"),
        ("ball", "on the table"),
        ("box", "against the rubber ball"),
        ("ball", "against the wooden box"),
    }
    assert {its["say"]["ko"] for knob in slippery for its in knob["under"]} == {"나무 상자", "고무 공"}
    heavy = by_name(bounce)["/things/ball:mass_kg"]["under"]
    assert heavy == [{"id": "ball", "say": NAMES["ball"], "one": None}]  # there is one of it


def test_what_never_touches_comes_last(bounce: Case, push: Case) -> None:
    met = {knob["name"]: knob["met"] for knob in knobs(bounce) if knob["kind"] == "friction"}
    assert met["/pairs/ball__support:friction"] and met["/pairs/box__support:friction"]
    assert not met["/pairs/ball__box:friction"] and list(met)[-1] == "/pairs/ball__box:friction"
    met = {knob["name"]: knob["met"] for knob in knobs(push)}
    assert met["/pairs/bracket__can:friction"] and not met["/pairs/can__support:friction"] and met["/gravity"]


def test_the_table_comes_first(push: Case) -> None:
    under = [
        knob["under"][0]["one"]["en"]
        for knob in knobs(push)
        if knob["under"] and knob["under"][0]["id"] == "bracket" and knob["kind"] == "friction"
    ]
    assert under[0] == "on the table" and under[-1] == "everywhere"


def test_what_rolls_in_is_no_part_of_a_row(case: Case) -> None:
    speed = case.scene.linvel0 | {i: np.array([0.0, 1.0, 0.0]) for i in ("purple", "blue", "green", "pink")}
    rolling = dataclasses.replace(case, scene=dataclasses.replace(case.scene, linvel0=speed))
    assert "/surfaces/block:gap" in by_name(case) and "/surfaces/block:gap" not in by_name(rolling)


def test_one_kind_can_be_more_slippery_everywhere(push: Case) -> None:
    """The bracket touches the table, the can and the pusher; the can only the bracket."""
    found = by_name(push)
    assert "/surfaces/bracket:friction" in found and "/surfaces/can:friction" not in found
    knob = found["/surfaces/bracket:friction"]
    assert knob["value"] == found["/pairs/bracket__support:friction"]["value"]
    assert [its["one"]["ko"] for its in knob["under"]] == ["어디서나"]
    numbers = varied({}, knob["name"], 2 * knob["value"], push)["numbers"]
    assert set(numbers) == {
        name for name in found if "bracket" in name and name.startswith("/pairs") and name.endswith("friction")
    }
    assert all(numbers[name] == pytest.approx(2 * found[name]["value"]) for name in numbers)
    assert value_of({"numbers": numbers}, knob, push) == pytest.approx(2 * knob["value"])


def test_all_of_a_kind_or_one_of_them(case: Case) -> None:
    under = {knob["name"]: knob["under"] for knob in knobs(case) if knob["kind"] == "weight"}
    assert [its["one"]["ko"] for its in under["/surfaces/block:mass_kg"]] == ["모두"]
    assert [(its["id"], its["one"]["ko"]) for its in under["/things/blue:mass_kg"]] == [("block", "파란색")]


# --- a value of it, as a change --------------------------------------------------------------------


def test_every_knob_can_be_turned(case: Case, hanging: Case, bounce: Case, push: Case) -> None:
    for scene in (case, hanging, bounce, push):
        for knob in knobs(scene):
            change = plain(varied({}, knob["name"], knob["high"], scene), scene)
            assert change, knob["name"]
            back = plain(varied({}, knob["name"], knob["value"], scene), scene)
            assert back == {}, knob["name"]  # its own value is the scene as it was


def test_the_weight_of_all_blocks_alike(case: Case) -> None:
    mean = by_name(case)["/surfaces/block:mass_kg"]["value"]
    things = varied({}, "/surfaces/block:mass_kg", 2 * mean, case)["things"]
    assert set(things) == set(COLOURS)
    assert np.mean([its["mass_kg"] for its in things.values()]) == pytest.approx(2 * mean)


def test_the_gap_moves_all_but_the_one_that_is_hit_first(case: Case) -> None:
    gap, now = by_name(case)["/surfaces/block:gap"], places(settled(case))
    things = varied({}, "/surfaces/block:gap", 1.5 * gap["value"], case)["things"]
    np.testing.assert_allclose(things["purple"]["pos"], now["purple"][0], atol=1e-9)
    step = np.subtract(things["yellow"]["pos"], things["purple"]["pos"])
    np.testing.assert_allclose(step[:2], 1.5 * (now["yellow"][0] - now["purple"][0])[:2], atol=1e-9)


def test_a_knob_turns_on_top_of_other_changes(case: Case) -> None:
    before = {"numbers": {"/pairs/block__block:friction": 0.5}, "things": {"blue": {"gone": True}}}
    after = varied(before, ON_TABLE, 0.3, case)
    assert (
        after["numbers"] == {"/pairs/block__block:friction": 0.5, ON_TABLE: 0.3} and after["things"] == before["things"]
    )
    assert ON_TABLE not in before["numbers"]
    lighter = varied(before, "/surfaces/block:mass_kg", 0.01, case)["things"]
    assert lighter["blue"] == {"gone": True} and "mass_kg" in lighter["red"]


def test_a_knob_that_is_not_there(case: Case) -> None:
    with pytest.raises(Trouble) as refused:
        varied({}, "/materials/pillow:young", 3000, case)
    assert refused.value.code == "no_such_number"


# --- the values ------------------------------------------------------------------------------------


def test_values_go_from_end_to_end_evenly_or_by_factors() -> None:
    assert spread(0.0, 0.8, 5, False) == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert spread(0.05, 0.4, 4, True) == [0.05, 0.1, 0.2, 0.4]
    ratios = np.diff(np.log(spread(0.06, 0.54, 8, True)))
    assert ratios == pytest.approx([ratios.mean()] * 7, abs=0.06)


def test_the_scenes_own_value_takes_the_place_of_one_beside_it() -> None:
    """Two runs that are nearly the same say no more than one, and the scene's own is there already."""
    assert spread(0.0, 0.8, 8, False, own=0.45) == [0.0, 0.11, 0.23, 0.34, 0.45, 0.57, 0.69, 0.8]
    assert spread(0.06, 0.54, 8, True, own=0.179) == spread(0.06, 0.54, 8, True)  # it lies between two
    assert spread(0.06, 0.54, 8, True, own=0.061) == spread(0.06, 0.54, 8, True)  # the ends are what was asked for
    assert spread(0.06, 0.54, 8, True, own=3.0) == spread(0.06, 0.54, 8, True)


def test_values_are_as_short_as_they_can_be_and_all_different() -> None:
    assert spread(0.06, 0.54, 8, True) == [0.06, 0.082, 0.11, 0.15, 0.21, 0.29, 0.39, 0.54]
    assert spread(0.5, 2.0, 8, True) == [0.5, 0.61, 0.74, 0.91, 1.1, 1.3, 1.6, 2.0]
    close = spread(9.70, 9.90, 11, False)
    assert len(set(close)) == 11 and close[1] == 9.72


# --- the nearest -----------------------------------------------------------------------------------


def test_one_value_is_nearest() -> None:
    said = nearest([(0.1, 9.0), (0.2, 2.0), (0.3, 5.0)], luck=0.5)
    assert (said["kind"], said["values"], said["far"], said["edge"]) == ("nearest", [0.2], 2.0, None)


def test_several_values_are_as_near() -> None:
    said = nearest([(0.1, 9.0), (0.2, 2.0), (0.3, 2.3), (0.4, 5.0)], luck=0.5)
    assert (said["kind"], said["values"], said["edge"]) == ("alike", [0.2, 0.3], None)


def test_values_that_are_as_near_need_not_stand_together() -> None:
    said = nearest([(0.1, 2.0), (0.2, 9.0), (0.3, 2.3), (0.4, 5.0)], luck=0.5)
    assert (said["kind"], said["values"], said["in_a_row"]) == ("alike", [0.1, 0.3], False)  # not "0.1 to 0.3"
    assert nearest([(0.1, 2.0), (0.2, 2.1), (0.3, 9.0)], luck=0.5)["in_a_row"]


def test_as_long_as_nobody_knows_the_luck_no_hair_decides() -> None:
    hairs = [(0.1, 1.2e-4), (0.2, 6.6e-5), (0.3, 6.5e-5)]
    assert nearest(hairs, luck=None)["kind"] == "flat"
    assert nearest([(0.1, 9e-3), (0.2, 2e-3), (0.3, 5e-3)], luck=None)["values"] == [0.2]


def test_a_film_that_cannot_tell() -> None:
    assert nearest([(0.1, 2.9), (0.2, 2.8), (0.3, 3.1)], luck=0.5)["kind"] == "flat"


def test_the_best_at_the_end_may_lie_beyond() -> None:
    assert nearest([(0.1, 2.0), (0.2, 4.0), (0.3, 9.0)], luck=0.5)["edge"] == "low"
    assert nearest([(0.1, 9.0), (0.2, 2.2), (0.3, 2.0)], luck=0.5)["edge"] == "high"
    assert nearest([(0.0, 2.0), (0.2, 4.0)], luck=0.5, least=0.0)["edge"] is None  # there is nothing beyond


def test_without_a_film_to_follow_the_question_is_what_changes_at_all() -> None:
    """Nearest to the scene as it was is always its own value; that says nothing."""
    said = farthest([(0.0, 0.023), (0.4, 0.0), (0.8, 0.011), (0.9, None)])
    assert (said["kind"], said["values"], said["far"], said["edge"]) == ("differs", [0.0], 0.023, None)
    assert (
        farthest([(0.0, 2.3e-5), (0.4, 0.0), (0.8, 1e-5)])["kind"] == "flat"
    )  # nobody sees a hundredth of a millimetre
    assert farthest([(0.1, None), (0.2, 0.0)]) is None


def test_runs_that_broke_do_not_count() -> None:
    said = nearest([(0.1, None), (0.2, 2.0), (0.3, 5.0)], luck=0.5)
    assert said["values"] == [0.2] and said["edge"] == "low"  # nobody knows what lies below it
    assert nearest([(0.1, None), (0.2, 2.0)], luck=0.5) is None  # one run says nothing about others
    assert nearest([], luck=None) is None


# --- in words --------------------------------------------------------------------------------------


def test_a_change_in_words(case: Case) -> None:
    where = places(settled(case))["blue"][0]
    raw = {
        "numbers": {ON_TABLE: 0.5},
        "things": {
            "blue": {"pos": (where + [0.0, 0.2, 0.0]).tolist(), "mass_kg": 0.05},
            "red": {"gone": True},
            "stick": {"speed": 2.0},
        },
        "added": [{"id": "ball_1", "kind": "ball", "size_m": [0.02], "pos": [0, 0.8, 0.1]}],
        "gravity": 1.62,
    }
    lines = told(plain(raw, case), case)
    assert [line["en"] for line in lines] == [
        "Grip, block on the table: 0.251 → 0.5",
        "The blue moved by 200 mm",
        "Weight of the blue: 21.1 g → 50 g",
        "Without the red",
        "The stick 2 times as fast",
        "With a ball more",
        "Gravity: 9.81 m/s² → 1.62 m/s²",
    ]
    assert "파란색을 200 mm 옮김" in [line["ko"] for line in lines] and "공을 하나 더함" in [
        line["ko"] for line in lines
    ]


def test_a_run_from_the_middle_says_since_when(case: Case) -> None:
    here = {"pos": [0.0, 0.8, 0.1], "quat": [1, 0, 0, 0]}
    middle = {"at": 1.0, "things": {i: here for i in COLOURS}, "gravity": 5.0}
    lines = [line["en"] for line in told(plain(middle, case), case)]
    assert lines == ["From 1 s of the video on", "Gravity: 9.81 m/s² → 5 m/s²"]  # where all of them are then is no news
