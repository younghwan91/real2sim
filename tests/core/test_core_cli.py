from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import real2sim
from real2sim import cli
from real2sim.cli import main
from real2sim.contract import REGISTRY
from real2sim.core import PROJECT, discover, stage


@pytest.fixture
def toy(tmp_path: Path, video: Path) -> list[str]:
    """The recipe that explains the format, with its videos."""
    shutil.copy(PROJECT / "recipes" / "toy.toml", tmp_path)
    (tmp_path / "take2.mp4").write_bytes(video.read_bytes() + b"\0")
    return [str(tmp_path / "toy.toml"), "--clip", str(video)]


def test_check_shows_how_the_steps_connect_and_runs_nothing(toy: list[str], tmp_path: Path, capsys) -> None:
    assert main(["check", *toy]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert f"take2 = {tmp_path / 'take2.mp4'} (held out)" in lines
    assert "twice toy.scale rollout = make.rollout local" in lines
    assert "spread toy.spread rollout = twice.rollout modal (cpu, image base)" in lines
    assert "result look = watch.report" in lines
    assert not (tmp_path / "store").exists() and not (tmp_path / "runs").exists()

    assert main(["check", *toy, "--set", "fit.use=toy.none", "--set", "make.y=1"]) == 2
    said = capsys.readouterr()
    assert not said.out and "fit: unknown module toy.none" in said.err and "make: there is no param y" in said.err


def test_run_and_show(toy: list[str], tmp_path: Path, capsys) -> None:
    assert main(["run", *toy, "--local", "--set", "make.x=1"]) == 0
    said = capsys.readouterr().out.splitlines()
    (folder,) = (tmp_path / "runs").iterdir()
    assert said[-1].startswith(f"{folder}: 7 done in ")
    assert json.loads((folder / "run.json").read_text())["steps"]["make"]["notes"]["objects"] == ["red"]
    shown = {"look", "look.json", "look.mp4", "sum", "sum.json"}
    assert {path.name for path in folder.iterdir()} == {"run.json", "logs", "artifacts"} | shown
    assert json.loads((folder / "sum.json").read_text())["metrics"]["sum"] == 114

    for run in (folder.name, str(folder)):
        assert main(["show", run]) == 0
        lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
        assert lines[0].startswith("toy, started 20") and "7 done" in lines[0]
        assert any(line.startswith("make toy.make done") and "local objects ['red']" in line for line in lines)
        # x 1 + seed 1 = 2, twice that = 4, and the sum of 0*4 ... 7*4 = 112
        assert "sum 114" in lines and "unknown not measured" in lines and "sum 114 <= 10.0 FAILED" in lines

    assert main(["run", *toy, "--local", "--set", "make.x=1", "--from-scratch", "--until", "make"]) == 0
    assert "make  done" in capsys.readouterr().out


def test_whoever_starts_a_run_can_say_which_folder_is_its_own(toy: list[str], tmp_path: Path) -> None:
    (tmp_path / "runs" / "mine").mkdir(parents=True)  # it may have put something there before
    assert main(["run", *toy, "--local", "--until", "make", "--into", "mine"]) == 0
    assert json.loads((tmp_path / "runs" / "mine" / "run.json").read_text())["status"] == "done"


def test_a_recipe_goes_by_its_name_and_a_run_ends_with_the_path_of_its_film(
    write: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(cli, "PROJECT", tmp_path)
    (tmp_path / "recipes").mkdir()
    write('[steps.pair]\nuse = "toy.show"\n[results]\ncompare = "pair"\n', "recipes/short.toml")
    assert main(["check", "short"]) == 0
    assert "pair  toy.show" in capsys.readouterr().out
    assert main(["run", "short"]) == 0
    (folder,) = (tmp_path / "runs").iterdir()
    assert capsys.readouterr().out.splitlines()[-1] == str(folder / "show.mp4")
    assert main(["run", "shirt"]) == 2
    assert "shirt is no file, and no recipe has that name; there are short" in capsys.readouterr().err


def test_the_exit_status_says_what_happened(write: Callable[..., Path], capsys) -> None:
    recipe = str(write('[steps.dark]\nuse = "toy.fail"\n'))
    assert main(["run", recipe]) == 1
    assert "too_dark: use more light" in capsys.readouterr().out
    assert main(["run", recipe + ".none"]) == 2
    assert main(["show", "none"]) == 2
    assert main(["stage", "publish", "domino", "/none"]) == 2


def test_results_go_over_the_stage_into_another_recipe(write: Callable[..., Path], tmp_path: Path, capsys) -> None:
    assert main(["run", str(write('[steps.make]\nuse = "toy.make"\n'))]) == 0
    (made,) = (tmp_path / "runs").glob("*/artifacts/make.rollout")
    capsys.readouterr()
    assert main(["stage", "publish", "domino", str(made), "--note", "px=0.5", "--note", "seen=by eye"]) == 0
    assert capsys.readouterr().out.strip() == str(stage.latest("domino", "rollout"))
    assert main(["stage", "list"]) == 0
    line = capsys.readouterr().out.splitlines()[1]
    assert line.startswith("domino/rollout/000  toy.make  20") and line.endswith("px 0.5, seen by eye")
    after = write('[steps.after]\nuse = "toy.scale"\ninputs.rollout = "stage:domino/rollout"\n')
    assert main(["run", str(after)]) == 0

    assert main(["stage", "publish", "domino", str(made), "--from", "rollout=000"]) == 0
    assert stage.published()[0][1]["from"] == {"rollout": "domino/rollout/000"}
    assert main(["stage", "publish", "domino", str(made), "--from", "rollout"]) == 2
    assert main(["stage", "later", "domino/rollout/000", "terms=name the author"]) == 0
    assert stage.terms(stage.latest("domino", "rollout")) == ["name the author"]
    assert main(["stage", "later", "domino/rollout/7", "terms=none"]) == 2


@pytest.fixture
def areas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Two more areas: one that works and one that needs a package that is not installed here."""
    good = "from real2sim.contract import Params, module\n"
    good += "@module('fine.make', inputs={}, outputs={'params': Params})\ndef make(job): pass\n"
    odd = good.replace("fine", "deep.odd") + "import a_package_that_is_not_here\n"
    package = tmp_path / "more"
    for area, code in (("fine", good), ("deep/odd", odd)):
        (package / area).mkdir(parents=True)
        (package / area / "modules.py").write_text(code)
    monkeypatch.setattr(discover, "PACKAGE", package)
    monkeypatch.setattr(discover, "UNAVAILABLE", {})
    monkeypatch.setattr(real2sim, "__path__", [*real2sim.__path__, str(package)])
    yield
    REGISTRY.pop("fine.make", None)


def test_an_area_that_does_not_import_is_listed_with_the_reason(
    areas: None, write: Callable[..., Path], capsys
) -> None:
    assert main(["modules"]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "fine.make - -> params local" in lines and not any(line.startswith("deep.odd.make") for line in lines)
    assert "toy.join left, right, [clip] -> report local" in lines
    assert lines[-1].startswith("unavailable: deep.odd") and "a_package_that_is_not_here" in lines[-1]
    assert main(["check", str(write('[steps.x]\nuse = "deep.odd.make"\n'))]) == 2
    assert "deep.odd.make is unavailable" in capsys.readouterr().err
