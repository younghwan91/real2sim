"""What the modules say before they call the engine."""

import numpy as np
import pytest
from courant_toys import tube

from real2sim.car.modules import read
from real2sim.contract import Archive, Impact, Obstacle, Quantity, Refused, call
from real2sim.engines.courant.modules import settle


def test_a_car_of_which_nobody_says_how_it_stands_has_nothing_to_settle_to(tmp_path):
    Archive(file=tube(tmp_path)).save(tmp_path / "deck")
    call(read, {"deck": tmp_path / "deck"}, tmp_path / "car")
    wall = Obstacle("wall", np.eye(4).tolist(), [0.5, 2.0, 1.0], 0.2)
    speed = Quantity(10.0, "m/s", 0.0, 0.0, 40.0, "truth", "made up")
    Impact(speed=speed, T_world_car=np.eye(4), obstacle=wall, end_s=0.01).save(tmp_path / "impact")
    given = {"deck": tmp_path / "deck", "structure": tmp_path / "car" / "structure", "impact": tmp_path / "impact"}
    with pytest.raises(Refused, match="no_stance"):
        call(settle, given, tmp_path / "out")
