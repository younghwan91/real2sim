"""Every recipe of the repository is wired right: `r2s check` with a stub in the place of each clip and result that it reads, because
neither is in the repository."""

import json
import re
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import REGISTRY, Clip
from real2sim.core import PROJECT
from real2sim.core.discover import discover
from real2sim.core.recipe import RecipeError, load

RECIPES = sorted((PROJECT / "recipes").glob("*.toml"))
CHAINS = sorted((PROJECT / "recipes" / "chains").glob("*.toml"))
# Modules that recipes name and that are still to come
COMING = {
    "crash.camera.solve", "engines.courant.run", "crash.hall.build", "car.look.skin", "car.look.paint", "render.crash",
    "render.plain", "crash.exam.watch", "crash.exam.score",
}  # fmt: skip


@pytest.fixture(scope="module")
def recipes(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The recipes in a project with nothing else in it than something of the right type wherever one of them reads."""
    folder = tmp_path_factory.mktemp("project") / "recipes"
    shutil.copytree(PROJECT / "recipes", folder)
    for recipe in RECIPES:
        text = recipe.read_text()
        for file in re.findall(r'"([\w./-]+\.(?:mp4|avi|zip))"', text):
            _video((folder / file).resolve())
        for place in re.findall(r'"\.\./(runs/[^"]+)"', text):
            _result(folder.parent / place)
        fetched = re.findall(r'"\.\./(data/clips/[^"]+/([a-z]+)-\d+)"', text)  # results that come with a clip
        for place, kind in fetched:
            (folder.parent / place).mkdir(parents=True, exist_ok=True)
            (folder.parent / place / f"{'report' if kind == 'prediction' else kind}.json").write_text("{}")
        for place in re.findall(r'"stage:([^"]+)"', text):
            _result(folder.parent / "runs" / "stage" / place)
    return folder


def _video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(path))  # nobody looks inside, but two clips must not be the same
    return path


def _result(place: Path) -> None:
    """`place` ends with a type, or with a type and a number."""
    if place.name.isdigit():
        folder = place
    else:
        folder = place / "000"
        place.mkdir(parents=True, exist_ok=True)
        (place / "LATEST").write_text("000")
        (place / f"{place.name}.json").write_text("{}")  # of a result that lies outside of the stage
    kind, held_out = folder.parent.name, "take2" in folder.as_posix()
    if kind == "clip":
        Clip(_video(folder.with_suffix(".mp4")), (64, 48), np.arange(2) / 30, holdout=held_out).save(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{kind}.json").exists() or (folder / f"{kind}.json").write_text("{}")
    (folder / "note.json").write_text(json.dumps({"holdout": held_out, "from": {}}))


@pytest.mark.parametrize("name", [recipe.stem for recipe in RECIPES])
def test_a_recipe_is_wired(recipes: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2S_RUNS", str(recipes.parent / "runs"))
    discover()
    said = ""
    try:
        load(recipes / f"{name}.toml", clip=_video(recipes / "any.mp4") if name == "toy" else None)
    except RecipeError as error:
        said = str(error)
    problems = [line.strip() for line in said.splitlines()[1:]]
    coming = {found[1] for line in problems if (found := re.search(r": unknown module ([\w.]+);", line))}
    assert coming <= COMING, said
    assert not [line for line in problems if ": unknown module" not in line], said


def test_what_is_there_is_not_still_to_come() -> None:
    discover()
    assert not COMING & set(REGISTRY), "take it out of COMING: its wiring is checked from now on"


@pytest.mark.parametrize("chain", CHAINS, ids=lambda chain: chain.stem)
def test_a_chain_asks_for_what_its_steps_take_and_holds_nothing_of_a_clip(chain: Path) -> None:
    text = chain.read_text()
    raw = tomllib.loads(text)
    assert set(raw["asks"]) == set(re.findall(r'"\$([\w-]+)"', text)) >= set(raw["facts"])
    assert not {"extends", "inputs", "objects"} & set(raw)
