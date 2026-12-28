"""The numbers of a range as a table that somebody takes along."""

from __future__ import annotations

import csv
import io
from types import SimpleNamespace

from real2sim.dashboard.tries import take


def test_its_times_are_those_of_the_clock_on_the_page() -> None:
    """That clock begins with the film: two balls come out of their pipes 2.8 s into the video, and the simulation begins there."""
    facts = [
        {"id": "rests", "unit": "s", "value": 5.5, "real": 6.1},
        {"id": "travels:ball", "unit": "m", "value": 0.27, "real": 0.26},
    ]
    broken = [{"id": "rests", "unit": "s", "value": None, "real": 6.1}]
    tries = {"a": {"facts": facts, "against": None}, "b": {"facts": broken, "against": None}}
    first, own = ({"id": name, "value": value, "state": "done"} for name, value in (("a", 1.0), ("b", 2.0)))
    its = SimpleNamespace(begins=2.8, terms=(), credit=None)
    said = take.table({"vary": {"name": "/gravity", "of": None}}, {"tries": [first], "own": own}, tries, its)
    head, *rows = csv.reader(io.StringIO(said))
    table = {row[0]: dict(zip(head, row, strict=False)) for row in rows[:3]}
    assert table["1"]["rests_s"] == "2.7" and table["video"]["rests_s"] == "3.3" and table["2"]["rests_s"] == ""
    assert table["1"]["travels:ball_m"] == "0.27" and table["video"]["travels:ball_m"] == "0.26"
