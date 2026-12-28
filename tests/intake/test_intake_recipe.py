"""The recipe that `r2s new` drafts, before and after somebody has looked at the pictures."""

import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest

from real2sim import cli
from real2sim.core import PROJECT, discover
from real2sim.core.recipe import load, read
from real2sim.intake import drafted, missing, new, recipe

BY_HAND = tomllib.loads((PROJECT / "recipes" / "domino.toml").read_text())
DOMINO = PROJECT / "recipes" / BY_HAND["inputs"]["clip"]
SEEN = {"exposure_s": 0.015, "readout_s": 0.031, "rest": [54, 60], "wall": True, "support": "laminate"}
BLOCK = {"surface": "block", "kind": "box", "size_m": [0.015, 0.025, 0.075]}


def told(thing: dict) -> dict:
    """What somebody says of a thing of the domino clip after a look at the sheet."""
    if thing["role"] == "driver":
        return {"label": "pointed wooden stick", "surface": "stick"}
    return {"label": f"{thing['id']} wooden block"} | BLOCK


def project(folder: Path) -> Path:
    """A folder for recipes with the chains in it."""
    shutil.copytree(PROJECT / "recipes" / "chains", folder / "recipes" / "chains")
    return folder / "recipes"


@pytest.fixture(scope="module")
def draft(truth_domino, tmp_path_factory):
    folder = tmp_path_factory.mktemp("draft")
    return new(truth_domino.dir("clip") / "clip.mp4", "clip", project(folder), folder / "runs")


def completed(path: Path) -> Path:
    """The same, written into the draft by hand."""
    text = path.read_text()
    known = tomllib.loads(text)
    for thing in known["objects"]:
        said = "".join(f"{key} = {json.dumps(value)}\n" for key, value in told(thing).items())
        text = text.replace(f'id = "{thing["id"]}"\n', f'id = "{thing["id"]}"\n{said}')
    answers = {name: value for name, value in SEEN.items() if name not in known["facts"]}
    done = path.with_name("completed.toml")
    done.write_text(text + "".join(f"{name} = {json.dumps(value)}\n" for name, value in answers.items()))
    return done


def test_a_draft_names_what_it_lacks(draft):
    asks = read(PROJECT / "recipes" / "chains" / "rigid.toml")["asks"]
    gaps = missing(draft.recipe)
    assert gaps[0].startswith("driver: label") and gaps[1].startswith("purple, blue, green, pink, red, yellow: label")
    assert "kind" in gaps[1] and "size_m" in gaps[2]
    wanted = [name for name in SEEN if name != "rest" or not draft.facts["rest"]]  # it lies still for six frames only
    assert gaps[3:] == [f"{name}: {asks[name]}" for name in wanted]
    assert missing(completed(draft.recipe)) == []


def test_a_completed_draft_is_the_chain_with_the_things_of_the_clip(draft):
    discover.discover()
    made = load(completed(draft.recipe))
    assert list(made.sources) == ["clip"] and set(made.results) == {"compare"}
    assert list(made.steps) == list(read(PROJECT / "recipes" / "chains" / "rigid.toml")["steps"])
    assert made.steps["scene"].params["driver_frames"] == [0, draft.facts["still"][1] - 1]


def test_a_draft_that_is_told_everything_needs_no_hand_on_it(draft):
    discover.discover()
    things = [thing | told(thing) for thing in draft.facts["things"]]
    things[1] |= {"label": 'the "first"\nblock', "size_sigma": 0.04, "mass_kg": 0.017}
    video, by_hand = Path(draft.facts["video"]["file"]), completed(draft.recipe)
    done = draft.recipe.with_name("told.toml")
    done.write_text(recipe.recipe_text(video, done.parent, draft.facts | {"things": things, "said": SEEN}))
    assert missing(done) == [] and "needed" not in done.read_text()
    first = read(done)["objects"][1]
    assert (first["label"], first["size_sigma"], first["mass_kg"]) == ('the "first"\nblock', 0.04, 0.017)
    assert read(done)["facts"] == read(by_hand)["facts"] | SEEN  # what somebody says counts more than what was found
    assert load(done).steps.keys() == load(by_hand).steps.keys()


def test_a_part_of_a_video_in_which_nothing_comes_to_rest(draft):
    facts = draft.facts | {"rest": None, "first_frame": 15, "frames": 30}
    raw = tomllib.loads(recipe.recipe_text(draft.recipe, draft.recipe.parent, facts))
    assert "rest" not in raw["facts"] and raw["facts"]["event"][1] <= 29
    assert raw["steps"] == {"film": {"params": {"start_s": 0.5, "duration_s": 1.0}}}


@pytest.mark.skipif(not DOMINO.exists(), reason="uv run r2s fetch physiq-block-domino")
def test_the_real_domino_gets_the_recipe_that_was_written_by_hand(tmp_path):
    draft = new(DOMINO, "domino", project(tmp_path), tmp_path / "runs")
    raw = tomllib.loads(completed(draft.recipe).read_text())
    stick, *blocks = raw["objects"]
    assert (stick["role"], stick["surface"]) == ("driver", "stick")
    keys = ("id", "label", "role", "surface", "kind", "size_m")
    assert [[block[key] for key in keys] for block in blocks] == [
        [block[key] for key in keys] for block in BY_HAND["objects"][:6]
    ]
    measured = {
        "purple": 88.3,
        "blue": 92.6,
        "green": 96.9,
        "pink": 99.9,
        "red": 101.4,
        "yellow": 103.0,
    }  # docs/build.md
    found = {thing["id"]: thing["moves_from"] for thing in draft.facts["things"][1:]}
    assert all(abs(found[name] - frame) <= 2 for name, frame in measured.items()), found

    for name in ("still", "driver", "event"):
        assert np.abs(np.subtract(raw["facts"][name], BY_HAND["facts"][name])).max() <= 5, name
    assert 128 <= raw["facts"]["rest"][0] <= 160 and raw["facts"]["rest"][1] == 240
    assert raw["inputs"].keys() == {"clip"} and "steps" not in raw  # nothing of the domino but what the pictures show


def test_a_video_is_named_so_that_the_recipe_can_travel(tmp_path):
    assert recipe._path(PROJECT / "data" / "a.mp4", PROJECT / "recipes") == "../data/a.mp4"
    assert recipe._path(Path.home() / "Videos" / "a.mp4", PROJECT / "recipes") == "~/Videos/a.mp4"
    assert recipe._path(Path("/media/a.mp4"), PROJECT / "recipes") == "/media/a.mp4"


def test_the_draft_of_a_video_is_found_whatever_its_name(draft, truth_domino, tmp_path):
    video, recipes = truth_domino.dir("clip") / "clip.mp4", draft.recipe.parent
    assert drafted(video, recipes) == draft.recipe
    other = tmp_path / "clip.mp4"
    other.write_bytes(b"another video of that name")
    assert drafted(other, recipes) is None
    assert drafted(DOMINO, PROJECT / "recipes") is None  # domino.toml was written by hand


def test_the_command(truth_domino, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "PROJECT", tmp_path)
    monkeypatch.setattr(cli, "runs", lambda: tmp_path / "runs")
    recipes, video = project(tmp_path), str(truth_domino.dir("clip") / "clip.mp4")
    assert cli.main(["new", video, "--name", "도미노 1"]) == 0
    said = capsys.readouterr().out
    assert "7 things" in said and "is not complete:" in said and "support: what the table or floor is made of" in said
    assert (recipes / "도미노-1.toml").exists()
    assert {path.name for path in (tmp_path / "runs" / "new" / "도미노-1").iterdir()} == {"facts.json", "sheet.jpg"}
    for what in ("도미노-1", video):  # its name, and the video itself
        assert cli.main(["check", what]) == 2
        assert "도미노-1.toml is not complete:" in capsys.readouterr().err
    completed(recipes / "도미노-1.toml").replace(recipes / "도미노-1.toml")
    assert cli.main(["check", video]) == 0
    assert "light.fit" in capsys.readouterr().out
    assert cli.main(["new", video, "--name", "도미노 1"]) == 2  # what somebody has completed is never written over
    assert "is there already" in capsys.readouterr().err


def test_the_command_says_what_to_film_instead(truth_slide_bounce, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "PROJECT", tmp_path)
    monkeypatch.setattr(cli, "runs", lambda: tmp_path / "runs")
    recipes, video = project(tmp_path), str(truth_slide_bounce.dir("clip") / "clip.mp4")
    for command in ("new", "run"):
        assert cli.main([command, video]) == 1
        said = capsys.readouterr().err
        assert "already_moving" in said and "Film one second in which nothing moves" in said
    assert [path.name for path in recipes.iterdir()] == ["chains"]
