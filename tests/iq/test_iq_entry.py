"""Which film is a fair entry: runs of small steps, each leaving the record that a real one leaves."""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import iq_toys

from real2sim.contract import media
from real2sim.core import runner
from real2sim.core.recipe import load
from real2sim.core.store import NOTE, Store
from real2sim.iq import entry

RECIPE = """
[inputs]
clip = {{ path = "clip.mp4", holdout = {holdout} }}
numbers = "numbers"
[steps.shown]
use = "toy_iq.cut"
inputs.clip = "clip"
params.frames = {frames}
[steps.fit]
use = "toy_iq.fit"
inputs.clip = "{fitted_on}"
params.depth = 0.12
[steps.film]
use = "toy_iq.draw"
inputs = {{ clip = "shown", params = "{params}" }}
"""
Draw = Callable[..., Path]


@pytest.fixture
def draw(tmp_path: Path) -> Draw:
    """Runs the recipe up to its film and gives the path of that."""
    media.write_video(tmp_path / "clip.mp4", np.zeros((240, 36, 64, 3), np.uint8), 30)
    iq_toys.numbers("four real pillows").save(tmp_path / "numbers")

    def run(frames: int = 90, fitted_on: str = "shown", params: str = "fit", holdout: str = "false") -> Path:
        text = RECIPE.format(frames=frames, fitted_on=fitted_on, params=params, holdout=holdout)
        (tmp_path / "toy.toml").write_text(text)
        recipe = load(tmp_path / "toy.toml", until="film")
        record = runner.run(recipe, Store(tmp_path / "store"), tmp_path / "run", say=lambda _: None)
        assert record["status"] == "done", record
        return tmp_path / "run" / "artifacts" / "film.frames"

    return run


def test_a_film_made_from_the_first_three_seconds(draw: Draw) -> None:
    found = entry.look(draw())
    assert found.against == []
    assert found.vouched == [
        "estimated, 90 frames: /objects/pillow:density",
        "typed into the recipe, depth = 0.12: fit",
    ]


def test_one_frame_too_many(draw: Draw) -> None:
    assert entry.look(draw(frames=91)).against == ["shown holds frames up to 90, and 89 is the last one shown"]


def test_a_fit_on_the_whole_clip(draw: Draw) -> None:
    assert entry.look(draw(fitted_on="clip")).against == ["clip holds frames up to 239, and 89 is the last one shown"]


def test_numbers_from_elsewhere_need_a_word(draw: Draw, tmp_path: Path) -> None:
    film = draw(params="numbers")
    (against,) = entry.look(film).against
    assert against.startswith("numbers (") and against.endswith("nobody says from which frames")
    (tmp_path / "numbers" / NOTE).write_text(json.dumps({"entry": "force curves of four pillows"}))
    found = entry.look(film)
    assert found.against == [] and any(what.endswith("force curves of four pillows") for what in found.vouched)


def test_nothing_of_a_take_that_is_held_out(draw: Draw, tmp_path: Path) -> None:
    (tmp_path / "numbers" / NOTE).write_text(json.dumps({"entry": "force curves of four pillows"}))
    found = entry.look(draw(params="numbers", holdout="true"))
    assert found.against == ["shown was made from a take that is held out"]


def test_a_film_from_nowhere(tmp_path: Path) -> None:
    folder = iq_toys.drawing(tmp_path, range(3)).save(tmp_path / "frames")
    assert "made by no step of a run" in entry.look(folder).against[0]
