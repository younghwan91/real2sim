"""What the modules say before they call the engine."""

import time

import numpy as np
import pytest
from courant_toys import tube

from real2sim.car.modules import read
from real2sim.contract import Archive, Impact, Obstacle, Quantity, Refused, call
from real2sim.engines.courant import modules
from real2sim.engines.courant.state import State


def test_the_engine_stops_in_time_for_what_comes_after_it(monkeypatch):
    """After its `hours`, or before the runner ends the step: a cap on the money can make that earlier than the recipe says."""
    monkeypatch.delenv("R2S_ENDS_AT", raising=False)
    assert modules.seconds_for_the_engine(hours=0.25, set_up=60.0) == 840.0
    monkeypatch.setenv("R2S_ENDS_AT", str(time.time() + 1000.0))
    assert modules.seconds_for_the_engine(0.25, 60.0) == pytest.approx(1000.0 - modules.HAND_OUT, abs=1.0)
    assert modules.seconds_for_the_engine(0.1, 60.0) == 300.0


def test_a_course_says_what_is_in_doubt_wherever_it_is_shown():
    assert modules.origin(0.13, State(4, [[2.5, 4], [1.0, 4]], 0), made=0.004).endswith(
        "0.13 s after the touch in 2.5 h on 4 cores and 1.0 h on 4 cores"
    )
    assert modules.origin(0.13, State(4, [[2.5, 4]], 0), made=0.0142).endswith(
        "in 2.5 h on 4 cores; 1.4 % of its energy came from nowhere"
    )
    assert modules.origin(0.13, State(4, [[2.5, 4]], 2), made=0.0).endswith(
        "in 2.5 h on 4 cores; the contact let 2 nodes go"
    )


def test_a_car_of_which_nobody_says_how_it_stands_has_nothing_to_settle_to(tmp_path):
    Archive(file=tube(tmp_path)).save(tmp_path / "deck")
    call(read, {"deck": tmp_path / "deck"}, tmp_path / "car")
    wall = Obstacle("wall", np.eye(4).tolist(), [0.5, 2.0, 1.0], 0.2)
    speed = Quantity(10.0, "m/s", 0.0, 0.0, 40.0, "truth", "made up")
    Impact(speed=speed, T_world_car=np.eye(4), obstacle=wall, end_s=0.01).save(tmp_path / "impact")
    given = {"deck": tmp_path / "deck", "structure": tmp_path / "car" / "structure", "impact": tmp_path / "impact"}
    with pytest.raises(Refused, match="no_stance"):
        call(modules.settle, given, tmp_path / "out")
