"""Nobody has to measure anything: a size can be guessed, and then it is called a guess until the scene is finished."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import made_up_draft
import made_up_run
import pytest

from real2sim.dashboard import drafts, notes, scenes
from real2sim.dashboard.drafts import takes
from real2sim.synth.truth import Truth

UNMEASURED = {key: value for key, value in made_up_draft.SAID.items() if key != "size"}
JENGA = [0.015, 0.025, 0.075]


@pytest.fixture(autouse=True)
def rows_of_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID,))


def question(its: dict[str, Any], name: str) -> dict[str, Any]:
    return next(one for one in its["questions"] if one["id"] == name)


def test_a_guess_goes_on_and_is_called_a_guess(runs: Path, truth_domino: Truth, tmp_path: Path) -> None:
    folder = made_up_draft.make(runs, truth_domino, "blocks-0001", UNMEASURED)
    its = drafts.read(folder.name)
    assert its["open"] == "size.purple" and question(its, "size.purple")["answer"] is None  # it is asked first
    offered = question(its, "size.purple")["usual"]
    assert offered["size_m"] == JENGA and offered["like"]["en"] == "Jenga block"  # which looks most like it
    its = drafts.answer(folder.name, {"size": {"of": "purple", "usual": True}})
    size = question(its, "size.purple")
    assert its["state"] == "ready" and size["answered"] and size["answer"]["by"] == "usual"
    assert size["said"] == {"en": "7.5 × 2.5 × 1.5 cm, a guess", "ko": "7.5 × 2.5 × 1.5 cm, 어림"}
    [unsure] = [one for one in its["better"] if one["code"] == "measured"]
    assert unsure["ask"] == "size" and not its["obstacles"]
    [block, *_] = [
        row for row in tomllib.loads(drafts.recipe(folder.name, tmp_path).read_text())["objects"] if "size_m" in row
    ]
    assert block["size_m"] == JENGA and block["size_sigma"] == 0.1


def test_what_somebody_measures_later_counts_more(runs: Path, truth_domino: Truth) -> None:
    folder = made_up_draft.make(runs, truth_domino, "blocks-0002", UNMEASURED)
    drafts.answer(folder.name, {"size": {"of": "purple", "usual": True}})
    its = drafts.answer(folder.name, {"ruler": {"px": [[100, 180], [160, 180]], "length_m": 0.0856}})
    assert question(its, "size.purple")["answer"]["by"] == "line" and its["open"] == "size.purple"
    its = drafts.answer(folder.name, {"size": {"of": "purple", "size_m": [0.02, 0.03, 0.08]}})
    assert its["state"] == "ready" and not its["better"]


def test_a_thing_that_has_a_usual_size_gets_that_one(runs: Path, truth_domino: Truth) -> None:
    said = UNMEASURED | {
        "what": {name: {"name": "domino", "material": "plastic", "shape": "box"} for name in made_up_draft.BLOCKS}
    }
    folder = made_up_draft.make(runs, truth_domino, "tiles-0003", said)
    usual = question(drafts.read(folder.name), "size.purple")["usual"]
    assert usual == {"size_m": [0.0075, 0.024, 0.048], "like": None}


def test_one_guess_is_enough_for_many_kinds(runs: Path, truth_domino: Truth, tmp_path: Path, monkeypatch) -> None:
    several = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, several))
    each = {name: name for name in made_up_draft.BLOCKS}
    named = {name: {"name": "wooden block", "material": "wood", "shape": "box"} for name in each}
    said = {
        "like": each,
        "things": {"right": True},
        "what": named | {"red": {"name": "ball", "material": "rubber", "shape": "sphere", "hollow": False}},
    }
    folder = made_up_draft.several(runs, truth_domino, "kinds-0004", said)
    asked = drafts.read(folder.name)["open"]
    its = drafts.answer(folder.name, {"size": {"of": asked.partition(".")[2], "usual": True}})
    assert question(its, asked)["answer"]["by"] == "usual"
    others = [one for one in its["questions"] if one["id"].startswith("size.") and one["id"] != asked]
    assert len(others) > 3 and all(one["quiet"] and one["answered"] for one in others)  # the run measures them by it
    its = drafts.answer(folder.name, {"ruler": {"px": [[100, 180], [160, 180]], "length_m": 0.0856}})
    assert question(its, asked)["quiet"] and not [one for one in its["better"] if one["code"] == "measured"]


def test_the_finished_scene_says_it_too(runs: Path) -> None:
    assert scenes.described(runs, made_up_run.SCENE)["guessed"] is False
    camera = made_up_run.with_own(runs / made_up_run.SCENE, "register.camera") / "camera.json"
    notes.write(camera, notes.read(camera) | {"scale_sigma": 0.1})
    scenes._said.cache_clear()
    assert scenes.described(runs, made_up_run.SCENE)["guessed"] is True
