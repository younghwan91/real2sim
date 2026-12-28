"""Which settings of an engine have to be the same for the sealed test. A course carries among them what follows from how fast and how heavy its car is, and
the car of the sealed test is slower and lighter."""

import pytest

from real2sim.contract import Refused
from real2sim.crash.exam import verdict

SCORED = {  # as `engines.courant.run` writes them, for the car that was scored on test 5677
    "gap_mm": 1561.3, "touch_after_start_ms": 100.0, "settled": True, "springs_n": {"2000493": 3020.0, "2000496": 2160.0}, "parameters": {},
    "mass_kg": 1270.62, "step_us": 1.0008, "ranks": 4, "precision": "single",
}  # fmt: skip
SEALED = SCORED | {"gap_mm": 1105.6, "mass_kg": 1212.0, "parameters": {"DUM_1": 0.0, "DUM_2": 0.0}}


def entry(test: str, settings: dict, speed: float, change: dict) -> dict:
    told = {"speed": speed, "change": change}
    return {"test": test, "course": "A", "engine": "opencourant@1", "settings": settings, "told": told}


def ask(settings: dict, change: dict | None = None) -> None:
    """For the one score on the sealed test, after a course was scored on test 5677."""
    verdict.once([entry("5677", SCORED, 15.61, {})], entry("6059", settings, 11.06, change or {}))


def test_a_slower_and_lighter_car_is_the_same_car_in_the_same_engine() -> None:
    ask(SEALED)
    ask(SEALED | {"touch_after_start_ms": 141.4})


@pytest.mark.parametrize(
    "other",
    [
        {"ranks": 64}, {"step_us": 0.5}, {"precision": "double"}, {"settled": False}, {"springs_n": {"2000493": 3020.0, "2000496": 2400.0}},
        {"parameters": {"DUM_1": 0.0, "DUM_2": 0.0, "OMEG1": 0.0}}, {"wall_force": "worked out otherwise"},
    ],
    ids=lambda other: next(iter(other)),
)  # fmt: skip
def test_any_other_setting_is_refused(other: dict) -> None:
    with pytest.raises(Refused, match="other_settings"):
        ask(SEALED | other)


def test_other_steel_is_refused() -> None:
    with pytest.raises(Refused, match="other_settings"):
        ask(SEALED, {"yield:steel": 0.9})
