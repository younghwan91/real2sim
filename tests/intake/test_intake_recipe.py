"""The recipe that `r2s new` drafts, before and after somebody has looked at the pictures."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from real2sim import cli
from real2sim.contract import REGISTRY
from real2sim.core import PROJECT, discover
from real2sim.core.recipe import RecipeError, load
from real2sim.intake import missing, new, recipe

BY_HAND = tomllib.loads((PROJECT / "recipes" / "domino.toml").read_text())
FIRST_TAKE = recipe._without(BY_HAND["steps"], {"take2"})
DOMINO = PROJECT / "recipes" / BY_HAND["inputs"]["clip"]
IN_WORK = {"track.poses", "shapes.dress", "light.fit"}  # modules that docs/build.md names and that are not merged yet


@pytest.fixture(scope="module")
def draft(truth_domino, tmp_path_factory):
    folder = tmp_path_factory.mktemp("draft")
    return new(truth_domino.dir("clip") / "clip.mp4", "clip", folder / "recipes", folder / "runs")


def completed(path):
    """What an agent writes into the draft of a domino clip after a look at the sheet."""
    text = path.read_text()
    for thing in tomllib.loads(text)["objects"]:
        stick = thing["role"] == "driver"
        label = "pointed wooden stick" if stick else f"{thing['id']} wooden block"
        said = f'label = "{label}"\nsurface = "{"stick" if stick else "block"}"\n'
        said += "" if stick else 'kind = "box"\nsize_m = [0.015, 0.025, 0.075]\n'
        text = text.replace(f'id = "{thing["id"]}"\n', f'id = "{thing["id"]}"\n{said}')
    text = text.replace("# needed: params", "params").replace('support = "..." } }', 'support = "laminate" } } #')
    path.with_name("completed.toml").write_text(text)
    return path.with_name("completed.toml")


def frames_of(value):
    return [value] if isinstance(value, int) else [frame for part in value for frame in frames_of(part)]


def same_step(drafted, by_hand, apart=5):
    """The same module, inputs and params; frame numbers may differ a little."""
    assert (drafted["use"], drafted.get("inputs")) == (by_hand["use"], by_hand.get("inputs"))
    mine, theirs = drafted.get("params", {}), by_hand.get("params", {})
    assert set(theirs) - recipe.OWN == set(mine) - {"thing"}
    for name, value in theirs.items():
        if name in recipe.FRAMES:
            assert np.abs(np.subtract(frames_of(mine[name]), frames_of(value))).max() <= apart, (name, mine[name])
        elif name not in recipe.OWN:
            assert mine[name] == value


def test_a_draft_names_what_it_lacks(draft):
    gaps = "\n".join(missing(draft.recipe))
    assert "driver: label" in gaps and "purple, blue, green, pink, red, yellow: label" in gaps
    assert all(word in gaps for word in ("kind", "size_m", "support"))
    assert missing(completed(draft.recipe)) == []
    assert all(missing(path) == [] for path in (PROJECT / "recipes").glob("*.toml"))


def test_a_completed_draft_is_a_recipe(draft):
    discover.discover()
    path = completed(draft.recipe)
    unknown = {step["use"] for step in tomllib.loads(path.read_text())["steps"].values()} - set(REGISTRY)
    assert unknown <= IN_WORK
    if unknown:
        with pytest.raises(RecipeError) as error:
            load(path)
        assert all(any(name in line for name in unknown) for line in str(error.value).splitlines()[1:]), error.value
    else:
        assert set(load(path).results) == {"compare", "report", "audit"}


@pytest.mark.skipif(not DOMINO.exists(), reason="scripts/dev/fetch_clip.py physiq-block-domino")
def test_the_real_domino_gets_the_recipe_that_was_written_by_hand(tmp_path):
    draft = new(DOMINO, "domino", tmp_path / "recipes", tmp_path / "runs")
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
    still, rest = draft.facts["still"], draft.facts["rest"]
    assert still[0] == 0 and 80 <= still[1] <= 86 and 128 <= rest[0] <= 160 and rest[1] == 240

    assert raw["inputs"].keys() == {"clip"}  # nothing of the domino's stage, nothing of its second take
    for name, step in FIRST_TAKE.items():
        if not step["use"].startswith("synth."):
            same_step(raw["steps"][name], step)
    solve = tomllib.loads((PROJECT / "recipes" / "register.toml").read_text())["steps"]["solve"]
    same_step(raw["steps"]["register"], solve | {"inputs": {"clip": "film", "masks": "masks"}})


def test_every_param_of_the_domino_recipe_has_a_rule():
    """A new param there must be sorted here: is it a frame of the clip, a thing of the clip, or does it hold for every clip?"""
    for_all = {"materials", "gates", "take", "sha256"}
    for name, step in FIRST_TAKE.items():
        assert set(step.get("params", {})) <= recipe.FRAMES | recipe.OWN | for_all, name


def test_a_video_is_named_so_that_the_recipe_can_travel(tmp_path):
    assert recipe._path(PROJECT / "data" / "a.mp4", PROJECT / "recipes") == "../data/a.mp4"
    assert recipe._path(Path.home() / "Videos" / "a.mp4", PROJECT / "recipes") == "~/Videos/a.mp4"
    assert recipe._path(Path("/media/a.mp4"), PROJECT / "recipes") == "/media/a.mp4"


def test_the_command(truth_domino, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "PROJECT", tmp_path)
    monkeypatch.setattr(cli, "runs", lambda: tmp_path / "runs")
    video = str(truth_domino.dir("clip") / "clip.mp4")
    assert cli.main(["new", video, "--name", "도미노 1"]) == 0
    said = capsys.readouterr().out
    assert "7 things" in said and "Missing:" in said
    assert (tmp_path / "recipes" / "도미노-1.toml").exists()
    assert {path.name for path in (tmp_path / "runs" / "new" / "도미노-1").iterdir()} == {"facts.json", "sheet.jpg"}
    assert cli.main(["check", str(tmp_path / "recipes" / "도미노-1.toml")]) == 2
    assert "is not complete" in capsys.readouterr().err
    assert cli.main(["new", video, "--name", "도미노 1"]) == 2  # what somebody has completed is never written over
    assert "is there already" in capsys.readouterr().err


def test_the_command_says_what_to_film_instead(truth_slide_bounce, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "PROJECT", tmp_path)
    monkeypatch.setattr(cli, "runs", lambda: tmp_path / "runs")
    assert cli.main(["new", str(truth_slide_bounce.dir("clip") / "clip.mp4")]) == 1
    said = capsys.readouterr().err
    assert "already_moving" in said and "Film one second in which nothing moves" in said
    assert not (tmp_path / "recipes").exists()
