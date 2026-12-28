"""The verdict: what passes, what does not, and that nobody can move a line without saying so."""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path

import pytest

from real2sim.contract import Refused, Report, call
from real2sim.core import PROJECT
from real2sim.evaluate import gates
from real2sim.evaluate import physics as score
from real2sim.evaluate.modules import physics, summary
from real2sim.synth.truth import Truth

FILES = sorted(file.name for file in gates.FOLDER.glob("gates*.toml"))
SCORED = [
    file for file in FILES if not file.startswith("gates-crash")
]  # by the modules of this area; the crash has its own exam


def sha256(file: str = "gates.toml") -> str:
    return hashlib.sha256((gates.FOLDER / file).read_bytes()).hexdigest()


SHA = sha256()
GOOD = {
    "before_contact_px": 0.1,
    "before_contact_deg": 0.1,
    "first_tips_frames": 0.5,
    "same_order": 1.0,
    "others_rms_frames": 1.0,
    "others_max_frames": 1.9,
    "same_arrangement": 1.0,
    "rest_rms_share": 0.04,
    "overlap_above_1mm_ms": 4.2,
}
CONTROL = {f"wrong_friction/{name}": value for name, value in GOOD.items()}


def judged(folder: Path, metrics: dict[str, float | None], **params: object) -> Report:
    made = Report(metrics, notes=["simulated by test"]).save(folder / "physics")
    params = {"gates": ["physics"], "sha256": SHA} | params
    return Report.load(call(summary, {"physics": made}, folder / "out", params).outputs["report"])


def failed(report: Report) -> list[str]:
    return [gate["name"].partition("/")[2] for gate in report.gates if not gate["passed"]]


def test_a_result_on_the_lines_passes_when_the_control_breaks_one(tmp_path: Path) -> None:
    report = judged(tmp_path, GOOD | CONTROL | {"wrong_friction/rest_rms_share": 0.28})
    assert report.passed and report.metrics["physics/wrong_friction_fails"] == 1
    assert SHA in " ".join(report.notes) and "physics: simulated by test" in report.notes


def test_a_measure_that_lets_wrong_friction_pass_fails_the_result(tmp_path: Path) -> None:
    assert failed(judged(tmp_path, GOOD | CONTROL)) == ["wrong_friction_fails"]


@pytest.mark.parametrize(
    ("name", "value"),
    [("rest_rms_share", 0.0401), ("same_order", 0.0), ("overlap_above_1mm_ms", 10.5), ("first_tips_frames", None)],
)
def test_each_line_is_broken_alone(tmp_path: Path, name: str, value: float | None) -> None:
    report = judged(tmp_path, GOOD | CONTROL | {"wrong_friction/same_arrangement": 0.0, name: value})
    assert failed(report) == [name] and not report.passed


def test_what_was_not_measured_passes_nothing(tmp_path: Path) -> None:
    assert len(failed(judged(tmp_path, {}))) == len(gates.read("gates.toml", SHA, ["physics"]))


def test_only_the_named_gates_are_applied(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="other_gates.*names none"):
        judged(tmp_path, GOOD, sha256="")
    with pytest.raises(Refused, match="other_gates.*names 0000"):
        judged(tmp_path, GOOD, sha256="0" * 64)
    with pytest.raises(Refused, match="unknown_gates"):
        judged(tmp_path, GOOD, gates=["physic"])
    with pytest.raises(Refused, match="unknown_take"):
        judged(tmp_path, GOOD, take="guessed")


def test_a_recipe_may_name_the_gates_of_another_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    own = (gates.FOLDER / "gates.toml").read_text()
    places = 'metric = "physics/rest_rms_share"\nop = "<="\nlimit = 0.04\nreal = 0.029\n'
    assert places in own
    folder = tmp_path / "gates"
    folder.mkdir()
    (folder / "gates.toml").write_text(own)
    (folder / "gates-cups.toml").write_text(
        own.replace(places, places.replace("0.04", "0.035").replace("0.029", "0.024"))
    )
    monkeypatch.setattr(gates, "FOLDER", folder)

    metrics = GOOD | CONTROL | {"wrong_friction/same_arrangement": 0.0}
    other = {"file": "gates-cups.toml", "sha256": sha256("gates-cups.toml")}
    report = judged(tmp_path, metrics, **other)
    assert failed(report) == ["rest_rms_share"]  # its limit is tighter
    said = " ".join(report.notes)
    assert "two real takes of cups 0.024" in said and other["sha256"] in said
    assert "two real takes of the domino 0.029" in " ".join(judged(tmp_path, metrics).notes)
    with pytest.raises(Refused, match="other_gates"):
        judged(tmp_path, metrics, file=other["file"])
    for name in ("../evaluate/gates.toml", "modules.py", "gates-nobody.toml"):
        with pytest.raises(Refused, match="no_such_gates"):
            judged(tmp_path, metrics, file=name)


@pytest.mark.parametrize("file", SCORED)
def test_every_line_says_where_it_comes_from_and_names_a_number_that_exists(
    file: str, truth_domino: Truth, tmp_path: Path
) -> None:
    inputs = {name: truth_domino.dir(name) for name in ("rollout", "poses", "camera", "assets")}
    exists = Report.load(call(physics, inputs, tmp_path).outputs["report"]).metrics
    sets = tomllib.loads((gates.FOLDER / file).read_text())
    sets.pop("clip", None)
    for name, lines in sets.items():
        for line in lines:
            assert line["op"] in gates.KEPT and line["source"], line
            area, _, metric = line["metric"].partition("/")
            assert area in (name.removesuffix("_one_take"), "bends"), line
            if area == "physics" and metric != "wrong_friction_fails":
                assert metric in exists, line


@pytest.mark.parametrize("file", [f for f in SCORED if "pillow" not in f])
def test_the_limits_written_in_the_code_are_those_of_the_gates(file: str) -> None:
    limits = {line["metric"]: line["limit"] for line in gates.read(file, sha256(file), ["physics"])}
    assert (limits["physics/before_contact_px"], limits["physics/before_contact_deg"]) == score.MOVED
    if file == "gates.toml":
        assert limits["physics/rest_rms_share"] == physics.params["rest_limit"]


def test_every_recipe_names_the_gates_as_they_are() -> None:
    """Their sha256, and for the runs with scattered starts the same limit of the resting places."""
    for recipe in (PROJECT / "recipes").glob("*.toml"):
        steps = tomllib.loads(recipe.read_text()).get("steps", {})
        for name, step in steps.items():
            if isinstance(step, dict) and step.get("use") == "evaluate.summary":
                file = step["params"].get("file", "gates.toml")
                assert step["params"]["sha256"] == sha256(file), f"{recipe.name}, step {name}: the gates changed"
                limits = {line["metric"]: line["limit"] for line in gates.read(file, sha256(file), ["physics"])}
                for used in (s for s in steps.values() if s.get("use") == "evaluate.physics"):
                    asked = used.get("params", {}).get("rest_limit", physics.params["rest_limit"])
                    assert asked == limits["physics/rest_rms_share"], f"{recipe.name}: rest_limit is not that of {file}"


PILLOW = "gates-weight-on-pillow.toml", "gates-weight-on-pillow-2.toml"
HAND = {
    "bends/strap_share_needed",
    "bends/strap_share_end",
    "bends/force_curve_off",
}  # what the second version may change


def test_the_second_version_differs_in_the_hand_only() -> None:
    """Every other line is the same, letter by letter, and stands in the same order."""
    first, second = ((gates.FOLDER / file).read_text() for file in PILLOW)
    assert hashlib.sha256(first.encode()).hexdigest() in second

    def tables(text: str) -> list[str]:
        """The lines of the file without comments, table by table; without those about the hand."""
        rows = "\n".join(row for row in text.splitlines() if not row.startswith("#"))
        parts = re.split(r"^(?=\[\[\w+\]\]$)", rows, flags=re.MULTILINE)[1:]
        return [part.strip() for part in parts if not any(f'metric = "{name}"' in part for name in HAND)]

    assert tables(first) == tables(second) and len(tables(first)) == 41
    before, after = (tomllib.loads(text)["clip"] for text in (first, second))
    changed = {name for name in after if after[name] != before.get(name)}
    assert changed == {"let_go", "let_go_most", "above_end_m", "force_band"} and set(before) <= set(after)
    # Comments are text of the first version too, but for the two sentences with the hand's numbers and the head.
    said = [[row for row in text.splitlines() if row.startswith("#")] for text in (first, second)]
    new = [row for row in said[1] if row not in said[0]]
    assert [row for row in said[0] if row not in said[1]] == [row for row in said[0] if "let_go" in row]
    assert all("let_go" in row for row in new if row not in said[1][: said[1].index(said[0][0])])


@pytest.mark.parametrize("file", FILES)
def test_a_frozen_file_may_only_grow_at_its_end(file: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    text = (gates.FOLDER / file).read_bytes()
    gates.untouched(file, text)  # nobody has touched what is frozen
    if file not in tomllib.loads((gates.FOLDER / "frozen.toml").read_text()):
        return
    added = b'\n[[look]]\nmetric = "look/new"\nop = "<="\nlimit = 1.0\nsource = "later"\n'
    gates.untouched(file, text + added)
    looser = re.sub(rb"(?m)^limit = .*$", b"limit = 9.5", text, count=1)
    assert looser != text
    for spoiled in (looser, text[1:], b"# before\n" + text, text[: len(text) // 2]):
        with pytest.raises(Refused, match="frozen_changed"):
            gates.untouched(file, spoiled)
    folder = tmp_path / "gates"
    folder.mkdir()
    (folder / file).write_bytes(looser)
    (folder / "frozen.toml").write_bytes((gates.FOLDER / "frozen.toml").read_bytes())
    monkeypatch.setattr(gates, "FOLDER", folder)
    with pytest.raises(Refused, match="frozen_changed"):  # also when the recipe names the sha256 of the spoiled one
        gates.read(file, sha256(file), ["look"])


def test_a_film_of_another_part_than_the_measured_one_says_so() -> None:
    file = PILLOW[1]
    whole = {"compare/frames": 240.0}
    cut = whole | dict(
        zip((f"compare/crop_{name}" for name in ("x", "y", "width", "height")), (0.0, 0.0, 652.0, 720.0))
    )
    assert gates.shown_and_measured(file, cut) == [] == gates.shown_and_measured("gates.toml", whole)
    assert "all of the picture" in gates.shown_and_measured(file, whole)[0]
    assert "[0, 0, 740, 720]" in gates.shown_and_measured(file, cut | {"compare/crop_width": 740.0})[0]
