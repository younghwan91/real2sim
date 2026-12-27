"""The verdict: what passes, what does not, and that nobody can move a line without saying so."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import pytest

from real2sim.contract import Refused, Report, call
from real2sim.core import PROJECT
from real2sim.evaluate import gates
from real2sim.evaluate import physics as score
from real2sim.evaluate.modules import physics, summary
from real2sim.synth.truth import Truth

SHA = hashlib.sha256(gates.FILE.read_bytes()).hexdigest()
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
    assert len(failed(judged(tmp_path, {}))) == len(gates.read(SHA, ["physics"]))


def test_only_the_named_gates_are_applied(tmp_path: Path) -> None:
    with pytest.raises(Refused, match="other_gates.*names none"):
        judged(tmp_path, GOOD, sha256="")
    with pytest.raises(Refused, match="other_gates.*names 0000"):
        judged(tmp_path, GOOD, sha256="0" * 64)
    with pytest.raises(Refused, match="unknown_gates"):
        judged(tmp_path, GOOD, gates=["physic"])
    with pytest.raises(Refused, match="unknown_take"):
        judged(tmp_path, GOOD, take="guessed")


def test_every_line_says_where_it_comes_from_and_names_a_number_that_exists(
    truth_domino: Truth, tmp_path: Path
) -> None:
    inputs = {name: truth_domino.dir(name) for name in ("rollout", "poses", "camera", "assets")}
    exists = Report.load(call(physics, inputs, tmp_path).outputs["report"]).metrics
    for name, lines in tomllib.loads(gates.FILE.read_text()).items():
        for line in lines:
            assert line["op"] in gates.KEPT and line["source"], line
            area, _, metric = line["metric"].partition("/")
            assert area == name.removesuffix("_one_take"), line
            if area == "physics" and metric != "wrong_friction_fails":
                assert metric in exists, line


def test_the_limits_written_in_the_code_are_those_of_the_gates() -> None:
    limits = {line["metric"]: line["limit"] for line in gates.read(SHA, ["physics"])}
    assert limits["physics/rest_rms_share"] == score.REST
    assert (limits["physics/before_contact_px"], limits["physics/before_contact_deg"]) == score.MOVED


def test_every_recipe_names_this_very_file() -> None:
    for recipe in (PROJECT / "recipes").glob("*.toml"):
        for name, step in tomllib.loads(recipe.read_text()).get("steps", {}).items():
            if isinstance(step, dict) and step.get("use") == "evaluate.summary":
                assert step["params"]["sha256"] == SHA, f"{recipe.name}, step {name}: the gates changed"
