"""First numbers for a pillow, a weight and the strap that lets it down: every one within its range, none made up."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import Asset, Assets, Masks, Params, Quantity, Refused, Shape, Soft
from real2sim.contract.artifacts import ObjectInfo
from real2sim.sysid.modules import priors
from real2sim.sysid.priors import better, table

LABELS = {
    "pillow": "left white pillow with dark piping",
    "pillow_right": "right white pillow with dark piping",
    "kettlebell": "black kettlebell, 30 LB",
    "strap": "black strap around the handle",
}
WEIGHED = [{"id": "pillow", "label": LABELS["pillow"]}, {"id": "kettlebell", "mass_kg": 13.6}]
FILLING = {f"/materials/pillow:{what}" for what in ("young", "poisson", "exponent", "loss")}
COVER = {f"/materials/pillow:{what}" for what in ("cover", "bending")}


def things(
    thickness: float = 0.0004, kind: str = "solid", right: str = "dynamic", cover: str = "tied", flat=()
) -> Assets:
    """Two pillows of one material, a weight of two litres and its strap."""
    body, solid = [0.03, 0.03, 0.06], [Shape("box", [0.126] * 3)]
    bends, hull = Soft(kind, thickness, "pillow", cover=cover), [Shape("box", [0.6, 0.6, 0.2])]
    return Assets(
        [
            Asset("pillow", "dynamic", [], "p.obj", 0.035, body, surface="cotton", soft=bends),
            Asset("pillow_right", right, hull if right == "static" else [], "p.obj", 0.035, body, surface="cotton",
                  soft=None if right == "static" else bends),
            Asset("kettlebell", "dynamic", solid, "k.obj", 0.002, [0.0026] * 3, surface="iron"),
            Asset("strap", "drawn", [], "s.obj", 1e-4, [1.0] * 3),
        ],
        cover_flat=dict(flat),
    )  # fmt: skip


def numbers(labels: dict[str, str] = LABELS, objects=WEIGHED, fluffed=(), **shape) -> dict[str, Quantity]:
    said = Masks([ObjectInfo(i, label, "dynamic", "owner") for i, label in labels.items()])
    return table(said, things(**shape), {"support": "wood"}, objects, fluffed).values


def test_every_number_an_engine_asks_for() -> None:
    values = numbers()
    pairs = {f"/pairs/{p}:friction" for p in ("cotton__cotton", "cotton__iron", "cotton__support", "iron__support")}
    pairs.add("/pairs/iron__support:restitution")  # none for cloth
    masses = {f"/objects/{i}:density" for i in ("pillow", "pillow_right", "kettlebell")}
    assert set(values) == FILLING | COVER | pairs | masses | {"/ropes/strap:let_go"}
    assert all(q.sigma > 0 and q.source and not q.check() for q in values.values())
    assert [name for name, q in values.items() if q.provenance != "estimated"] == ["/objects/kettlebell:density"]


def test_the_recipe_hands_its_list_of_things_over() -> None:
    assert priors.params["objects"] == []  # only a module that has this parameter gets the list


def test_a_mass_that_is_written_on_a_thing_is_a_measurement() -> None:
    q = numbers()["/objects/kettlebell:density"]
    assert q.value * 0.002 == pytest.approx(13.6) and q.provenance == "measured" and q.sigma < 0.05


def test_without_a_cover_there_is_no_number_for_one() -> None:
    assert not COVER & set(numbers(thickness=0.0))


def test_a_pillow_that_only_stands_there_needs_friction_and_no_mass() -> None:
    values = numbers(right="static")
    assert "/objects/pillow_right:density" not in values and "/pairs/cotton__cotton:friction" in values


def test_the_measured_pillows_lie_within_what_is_expected() -> None:
    young, poisson = (numbers()[f"/materials/pillow:{what}"] for what in ("young", "poisson"))
    column = [(2583, 0.0), (2739, 0.093), (1467, 0.003), (2162, 0.0), (856, 0.026), (727, 0.032)]
    whole = [(1560, 0.03), (1900, 0.11), (990, 0.11), (1290, 0.08)]
    off = [np.array([[np.log(pascal / young.value) / young.sigma, (nu - poisson.value) / poisson.sigma]
                     for pascal, nu in read]) for read in (column, whole)]  # fmt: skip
    assert np.abs(off[0]).max() < 2.1 and np.abs(off[1]).max() < 1.0
    assert np.abs(off[1]).max(0).min() > 0.4  # neither missed nor drowned


def test_a_cover_of_its_own_a_woven_one_and_a_loose_top() -> None:
    m = "/materials/pillow:"
    flat = {"pillow": np.zeros((4, 2))}
    shaken = ["pillow"]
    plain, loose, woven = numbers(), numbers(cover="loose"), numbers(cover="loose", flat=flat, fluffed=shaken)
    assert set(loose) - set(plain) == {m + "slack", m + "rub"}
    assert set(woven) - set(loose) == {m + "cover_shear", "/objects/pillow:fluffed", "/objects/pillow:fluffed_share"}
    assert woven[m + "cover"].value > 2 * loose[m + "cover"].value  # along a yarn
    assert woven["/objects/pillow:fluffed"].unit == "m"
    shear = woven[m + "cover_shear"]  # four plain weaves of cotton were measured, gf/(cm deg) -> N/m
    cotton = np.array([0.45, 0.52, 1.75, 2.65]) * 9.80665 * np.degrees(1) / 100 * 10
    assert shear.log and shear.value == pytest.approx(np.exp(np.log(cotton).mean()), rel=0.02)
    assert shear.sigma == pytest.approx(np.log(cotton).std(ddof=1), rel=0.12), "no narrower than the four are apart"
    assert not [p for q in woven.values() for p in q.check()] and not Params(woven).check()
    with pytest.raises(Refused, match="no_such_thing: `fluffed` names kettlebell"):
        numbers(fluffed=["kettlebell"])


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"labels": LABELS | {"kettlebell": "round black thing"}, "objects": []}, "unknown_material: kettlebell"),
        ({"labels": LABELS | {"pillow": "thing", "pillow_right": "thing"}}, "unknown_material: pillow"),
        ({"labels": LABELS | {"pillow": "rubber duck", "pillow_right": "rubber duck"}}, "no numbers for a soft solid"),
        ({"kind": "sheet"}, "no numbers for a soft sheet"),
        ({"objects": [{"id": "kettlebel", "mass_kg": 13.6}]}, "no_such_thing: .*kettlebel"),
        ({"objects": [{"id": "kettlebell", "mass_kg": 0}]}, "bad_mass"),
    ],
)
def test_nothing_gets_a_number_that_nobody_knows(change: dict, code: str) -> None:
    with pytest.raises(Refused, match=code):
        numbers(**change)


def test_a_known_mass_is_enough_for_a_thing_without_a_name() -> None:
    values = numbers(LABELS | {"kettlebell": "round black thing"})
    assert values["/objects/kettlebell:density"].provenance == "measured"
    assert "no number found" in values["/pairs/cotton__iron:friction"].source


def test_a_number_that_was_measured_in_this_take_wins() -> None:
    before = Params(numbers())
    after = better(
        before, measured={"/ropes/strap:let_go": [0.68, 0.07], "/materials/pillow:young": [1200, 0.2]}
    ).values
    pull, young = after["/ropes/strap:let_go"], after["/materials/pillow:young"]
    assert (pull.value, pull.sigma, pull.provenance) == (0.68, 0.07, "measured") and not pull.check()
    assert young.lo == pytest.approx(1200 * np.exp(-0.6)) and young.hi == pytest.approx(1200 * np.exp(0.6))
    assert before.values["/ropes/strap:let_go"].provenance == "estimated"  # the first guess itself is untouched


@pytest.mark.parametrize(
    ("measured", "code"),
    [({"/ropes/strap:letgo": [0.5, 0.1]}, "no_such_number"), ({"/ropes/strap:let_go": [1.2, 0.1]}, "out_of_range")],
)
def test_a_measured_number_has_to_be_one_of_the_scene(measured: dict, code: str) -> None:
    with pytest.raises(Refused, match=code):
        better(Params(numbers()), measured=measured)


def test_another_clip_hands_over_its_material_and_not_its_hand() -> None:
    fitted = Params({k: Quantity(q.value * 0.9, q.unit, q.sigma / 4, q.lo * 0.8, q.hi, "identified", "a fit", q.log, True)
                     for k, q in numbers().items()})  # fmt: skip
    here = things()
    here.items = [a for a in here.items if a.id == "pillow"]  # no weight and no strap in this clip
    said = Masks([ObjectInfo("pillow", LABELS["pillow"], "dynamic", "owner")])
    guess = table(said, here, {"support": "wood"})
    values = better(guess, known=fitted).values
    assert values["/materials/pillow:young"].source == "a fit" and set(values) == set(guess.values)
    with_strap = better(Params(numbers()), known=fitted).values
    assert with_strap["/ropes/strap:let_go"].provenance == "estimated"
