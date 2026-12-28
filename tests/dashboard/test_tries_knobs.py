"""What can be varied in a scene, over which range, and which of the values is nearest to the film."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from real2sim.dashboard import Trouble
from real2sim.dashboard.tries.asked import plain
from real2sim.dashboard.tries.changes import Case, places, settled
from real2sim.dashboard.tries.knobs import knobs, spread, told, varied
from real2sim.dashboard.tries.measures import nearest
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


# --- a value of it, as a change --------------------------------------------------------------------


def test_every_knob_can_be_turned(case: Case, hanging: Case) -> None:
    for scene in (case, hanging):
        for knob in knobs(scene):
            change = plain(varied({}, knob["name"], knob["high"], scene), scene)
            assert change, knob["name"]
            back = plain(varied({}, knob["name"], knob["value"], scene), scene)
            assert back == {} or knob["kind"] == "bounce", knob["name"]  # its own value is the scene as it was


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


def test_values_are_as_short_as_they_can_be_and_all_different() -> None:
    assert spread(0.06, 0.54, 8, True) == [0.06, 0.082, 0.11, 0.15, 0.21, 0.29, 0.39, 0.54]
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


def test_a_film_that_cannot_tell() -> None:
    assert nearest([(0.1, 2.9), (0.2, 2.8), (0.3, 3.1)], luck=0.5)["kind"] == "flat"


def test_the_best_at_the_end_may_lie_beyond() -> None:
    assert nearest([(0.1, 2.0), (0.2, 4.0), (0.3, 9.0)], luck=0.5)["edge"] == "low"
    assert nearest([(0.1, 9.0), (0.2, 2.2), (0.3, 2.0)], luck=0.5)["edge"] == "high"
    assert nearest([(0.0, 2.0), (0.2, 4.0)], luck=0.5, least=0.0)["edge"] is None  # there is nothing beyond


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
        "Slipperiness, block on the table: 0.251 → 0.5",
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
