"""First numbers for a pillow, a weight and the strap that lets it down: every one within its range, none made up."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import Asset, Assets, Masks, Quantity, Refused, Shape, Soft
from real2sim.contract.artifacts import ObjectInfo
from real2sim.sysid.modules import priors
from real2sim.sysid.priors import table

LABELS = {
    "pillow": "left white pillow with dark piping",
    "pillow_right": "right white pillow with dark piping",
    "kettlebell": "black kettlebell, 30 LB",
    "strap": "black strap around the handle",
}
WEIGHED = [{"id": "pillow", "label": LABELS["pillow"]}, {"id": "kettlebell", "mass_kg": 13.6}]
FILLING = {f"/materials/pillow:{what}" for what in ("young", "poisson", "exponent", "loss")}
COVER = {f"/materials/pillow:{what}" for what in ("cover", "bending")}


def things(thickness: float = 0.0004, kind: str = "solid", right: str = "dynamic") -> Assets:
    """Two pillows of one material, a weight of two litres and its strap."""
    body, solid = [0.03, 0.03, 0.06], [Shape("box", [0.126] * 3)]
    bends, hull = Soft(kind, thickness, "pillow"), [Shape("box", [0.6, 0.6, 0.2])]
    return Assets(
        [
            Asset("pillow", "dynamic", [], "p.obj", 0.035, body, surface="cotton", soft=bends),
            Asset("pillow_right", right, hull if right == "static" else [], "p.obj", 0.035, body, surface="cotton",
                  soft=None if right == "static" else bends),
            Asset("kettlebell", "dynamic", solid, "k.obj", 0.002, [0.0026] * 3, surface="iron"),
            Asset("strap", "drawn", [], "s.obj", 1e-4, [1.0] * 3),
        ]
    )  # fmt: skip


def numbers(labels: dict[str, str] = LABELS, objects=WEIGHED, **shape) -> dict[str, Quantity]:
    said = Masks([ObjectInfo(i, label, "dynamic", "owner") for i, label in labels.items()])
    return table(said, things(**shape), {"support": "wood"}, objects).values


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
    measured = [(2583, 0.0), (2739, 0.093), (1467, 0.003), (2162, 0.0), (856, 0.026), (727, 0.032)]
    off = np.array([[np.log(pascal / young.value) / young.sigma, (nu - poisson.value) / poisson.sigma]
                    for pascal, nu in measured])  # fmt: skip
    assert np.abs(off).max() < 2.1 and np.abs(off).max(0).min() > 0.5  # neither missed nor drowned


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
