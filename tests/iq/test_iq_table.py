"""The published numbers, the table and the command."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import iq_toys

from real2sim.contract import Report
from real2sim.core import PROJECT, discover
from real2sim.core.recipe import load
from real2sim.iq import __main__ as command
from real2sim.iq import published
from real2sim.iq.entry import Entry
from real2sim.iq.table import Scored, markdown

SCENE = "weight-on-pillow"


@pytest.fixture(autouse=True)
def _own_places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2S_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("R2S_RUNS", str(tmp_path / "runs"))


def cells(text: str, scene: str, view: str) -> list[str]:
    (row,) = (line for line in text.splitlines() if line.startswith(f"| `{scene}` | {view} |"))
    return [cell.strip() for cell in row.split("|")[3:-1]]


def report(fair: float | None = 1.0, verified: float = 1.0, scene: str = SCENE, **views: float) -> Report:
    return Report(
        {"fair_entry": fair, "verified_files": verified} | {f"{scene}/{v}/score": x for v, x in views.items()}
    )


def test_the_copied_numbers_give_the_published_means() -> None:
    """0.762 and 0.095 are what Laplace's report leads to for this scene."""
    views = published.SCORES[SCENE].values()
    assert np.mean([[kinds[run] for run in published.RUNS] for kinds in views]) == pytest.approx(0.7621, abs=5e-5)
    assert np.mean([kinds["frozen"] for kinds in views]) == pytest.approx(0.0950, abs=5e-5)
    assert all(len(scene) == 3 for scene in published.SCORES.values())


def test_table_without_a_film_of_ours() -> None:
    text = markdown([])
    assert cells(text, SCENE, "center") == ["", "0.765", "0.090", "0.339", ""]
    assert cells(text, SCENE, "**all three**") == ["", "0.762", "0.095", "0.348", ""]


def test_table_with_films_of_ours() -> None:
    text = markdown([Scored("2026-12-29", report(center=0.5)), Scored("2026-12-30", report(0.0, center=0.61234))])
    assert (
        cells(text, SCENE, "center")[0] == "0.612"
        and cells(text, SCENE, "center")[-1] == "**no** fair entry, 2026-12-30"
    )
    assert cells(text, SCENE, "**all three**")[0] == ""  # two views are missing
    text = markdown([Scored("2026-12-29", report(left=0.3, center=0.5, right=0.7))])
    assert (
        cells(text, SCENE, "**all three**")[0] == "0.500"
        and cells(text, SCENE, "left")[-1] == "a fair entry, 2026-12-29"
    )


def test_a_score_on_other_files_stays_out_of_the_first_table() -> None:
    ours = report(0.0, 0.0, "block-domino", center=0.5), report(0.0, 0.0, "ball-ramp", left=0.4)
    ours[1].metrics |= {"ball-ramp/left/frozen": 0.1, "ball-ramp/left/looped": 0.2}
    first, second = markdown([Scored("2026-12-29", one) for one in ours]).split("The same on the first release")
    assert cells(first, "block-domino", "center")[0] == "" and cells(second, "block-domino", "center")[0] == "0.500"
    assert cells(second, "ball-ramp", "left") == ["0.400", "", "0.100", "0.200", "**no** fair entry, 2026-12-29"]
    assert "ball-ramp" not in first


class Run:
    """In place of the runner: keeps the recipe, scores nothing."""

    def __init__(self) -> None:
        self.recipes: list = []

    def __call__(self, recipe, store, folder: Path) -> dict:
        self.recipes.append(recipe)
        (folder / "score").mkdir(parents=True)
        report(float(not recipe.steps["score"].params["against"]), center=0.5).save(folder / "score")
        (folder / "run.json").write_text(json.dumps({"started": "2026-12-29T01:00:00+00:00"}))
        return {"status": "done"}


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Run:
    made = Run()
    monkeypatch.setattr(command.runner, "run", made)
    return made


def test_command_refuses_what_is_no_entry(tmp_path: Path, run: Run, monkeypatch, capsys) -> None:
    film = iq_toys.drawing(tmp_path, range(3)).save(tmp_path / "frames")
    monkeypatch.setattr(command.entry, "look", lambda _: Entry(["a fit on 131 frames"], ["the weight, 13.6 kg"]))
    assert command.main([SCENE, f"center={film}"]) == 1 and not run.recipes
    said = capsys.readouterr().out
    assert "center: a fit on 131 frames" in said and "the weight, 13.6 kg" in said
    assert command.main([SCENE, f"center={film}", "--no-entry"]) == 0
    assert run.recipes[0].steps["score"].params == {"scene": SCENE, "against": ["center: a fit on 131 frames"]}
    assert "**no** fair entry" in capsys.readouterr().out


def test_command_scores_an_entry_once(tmp_path: Path, run: Run, monkeypatch, capsys) -> None:
    film = iq_toys.drawing(tmp_path, range(3)).save(tmp_path / "frames")
    monkeypatch.setattr(command.entry, "look", lambda _: Entry())
    assert command.main([SCENE, f"center={film}", f"left={film}"]) == 0
    step = run.recipes[0].steps["score"]
    assert step.params["against"] == [] and step.inputs == {
        "center": ("film_center", "film"),
        "left": ("film_left", "film"),
    }
    assert command.main([SCENE, f"center={film}"]) == 1 and len(run.recipes) == 1
    assert "had its one entry on 2026-12-29" in capsys.readouterr().out


def test_a_score_out_of_another_recipe_stays_out(tmp_path: Path) -> None:
    folder = tmp_path / "runs" / "iq-20261229T010000Z"
    report(None, center=0.99).save(folder / "score")
    (folder / "run.json").write_text(json.dumps({"started": "2026-12-29T01:00:00+00:00"}))
    assert command.scored() == []


def test_command_wants_a_view(capsys) -> None:
    with pytest.raises(SystemExit):
        command.main([SCENE, "runs/x/artifacts/film.frames"])
    assert "left, center, right" in capsys.readouterr().err


def test_the_recipe_in_the_repository(tmp_path: Path) -> None:
    """Its wiring, with a drawing of ours as the film."""
    discover.discover()
    film = iq_toys.drawing(tmp_path, range(3)).save(tmp_path / "frames")
    recipe = load(PROJECT / "recipes" / "iq.toml", clip=film)
    assert {name: step.module.name for name, step in recipe.steps.items()} == {
        "film": "iq.film",
        "score": "iq.score",
        "published": "iq.published",
    }
