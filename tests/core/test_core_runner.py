from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import core_toys
import pytest
from core_toys import states, was_stopped

from real2sim.contract import Report, Rollout
from real2sim.core import PROJECT, runner, stage
from real2sim.core.recipe import RecipeError
from real2sim.core.store import Store, content_key, is_holdout

CHAIN = """
seed = {seed}
[steps.make]
use = "toy.make"
params = {{ x = {x} }}
[steps.sign]
use = "toy.sign"
[steps.scale]
use = "toy.scale"
params = {{ factor = {factor} }}
inputs.rollout = "sign"
[steps.sum]
use = "toy.join"
inputs = {{ left = "make", right = "scale", clip = false }}
"""


def test_only_what_changed_runs_again(run: Callable[..., dict]) -> None:
    def ran(**values: float) -> list[str]:
        record = run(CHAIN.format(**{"seed": 0, "x": 2, "factor": 3} | values))
        assert record["status"] == "done"
        done = [name for name, state in states(record).items() if state == "done"]
        assert sorted(path.stem for path in (record["folder"] / "logs").iterdir()) == sorted(done)
        return done

    assert ran() == ["make", "sign", "scale", "sum"]
    assert ran() == []
    assert ran(factor=4) == ["scale", "sum"]
    assert ran(x=5) == ["make", "sign", "sum"]  # the sign is the same, so nothing that reads only the sign runs
    assert ran(seed=1) == ["make", "sign", "scale", "sum"]
    assert ran() == []


def test_a_step_runs_on_a_copy_of_the_code_and_finds_the_project(run: Callable[..., dict]) -> None:
    said = run('[steps.where]\nuse = "toy.where"\n')["steps"]["where"]["notes"]
    assert not Path(said["code"]).is_relative_to(PROJECT / "src")
    assert said["project"] == str(PROJECT) and (Path(said["project"]) / "data" / "clips").is_dir()


def test_what_a_run_leaves_behind(run: Callable[..., dict]) -> None:
    record = run(CHAIN.format(seed=0, x=2, factor=3))
    folder = record["folder"]
    assert json.loads((folder / "run.json").read_text())["steps"] == record["steps"]
    make = record["steps"]["make"]
    assert make["notes"]["array"] == [0, 1] and make["notes"]["peak_gb"] > 0 and make["seconds"] > 0
    assert (folder / "logs" / "make.log").read_text() == "making 2.0\n"
    assert Report.load(folder / "artifacts" / "sum.report").metrics["sum"] == 5
    kept = (folder / "artifacts" / "make.rollout").resolve()
    assert content_key(kept) == make["outputs"]["rollout"]["key"]
    step = json.loads((kept.parent / "step.json").read_text())
    assert (step["module"], step["seed"], step["where"], step["refusal"]) == ("toy.make", 0, "local", None)
    assert step["params"] == {"x": 2.0, "samples": 4, "objects": []}
    assert [line.split() for line in record["lines"][:2]] == [
        ["make", "running"],
        ["make", "done", "in", *line_end(record)],
    ]


def line_end(record: dict) -> list[str]:
    return record["lines"][1].split()[3:]


def test_a_result_that_was_changed_in_place_is_not_used(run: Callable[..., dict]) -> None:
    """The links in the run's folder lead into the store."""
    text = CHAIN.format(seed=0, x=2, factor=3)
    kept = (run(text)["folder"] / "artifacts" / "make.rollout").resolve()
    core_toys.rollout(50).save(kept)
    record = run(text, sets=["sum.limit=9"])
    assert states(record) == {"make": "cached", "sign": "cached", "scale": "cached", "sum": "failed"}
    assert f"{kept} was changed after it was made: delete {kept.parent} and" in record["steps"]["sum"]["error"]
    with pytest.raises(ValueError, match="was changed after it was made"):
        stage.publish("toy", kept)
    shutil.rmtree(kept.parent)
    record = run(text, sets=["sum.limit=9"])
    assert Report.load(record["folder"] / "artifacts" / "sum.report").metrics["sum"] == 5

    record = run('[steps.make]\nuse = "toy.make"\n[steps.rude]\nuse = "toy.rude"\n')
    assert "was changed after it was made" in record["steps"]["rude"]["error"]


def test_a_result_knows_what_it_was_made_from(run: Callable[..., dict], tmp_path: Path) -> None:
    """By the record of its run: what the recipe took from the stage, and what the steps before it have published."""

    def publish(name: str, **more: dict) -> dict:
        return json.loads((stage.publish("toy", record["folder"] / name, **more) / "note.json").read_text())["from"]

    stage.publish("toy", core_toys.rollout(1).save(tmp_path / "r"), "by hand")
    first = {"rollout": "toy/rollout/000"}
    text = '[steps.a]\nuse = "toy.scale"\ninputs.rollout = "stage:toy/rollout"\n[steps.b]\nuse = "toy.sign"\ninputs.rollout = "a"\n'
    text += '[steps.c]\nuse = "toy.join"\ninputs = { left = "b", right = "b", clip = false }\n[results]\nlook = "c"\n'
    record = run(text)
    assert publish("artifacts/c.report") == first
    assert publish("artifacts/a.rollout") == publish("artifacts/a.rollout") == first
    record = run(text.replace("toy/rollout", "toy/rollout/000"))  # everything comes from the store
    both = {"rollout": "toy/rollout/002", "stage:toy/rollout/000.rollout": "toy/rollout/000"}
    assert publish("look") == both
    assert publish("look", made_from={"rollout": "001"}) == both | {"rollout": "toy/rollout/001"}
    kept = (record["folder"] / "look").resolve()
    assert json.loads((stage.publish("toy", kept) / "note.json").read_text())["from"] == {}  # no run is known

    record = run('[steps.solve]\nuse = "toy.solve"\n')
    assert publish("artifacts/solve.assets") == {}
    assert publish("artifacts/solve.camera") == {}
    assert publish("artifacts/solve.assets") == {"camera": "toy/camera/000"}  # solved together, and the camera leads


def test_a_licence_that_reaches_results_goes_with_them(run: Callable[..., dict]) -> None:
    """To everything that was made from them, in this run and in those that take it from the stage."""
    text = """[steps.make]
use = "toy.make"
[steps.free]
use = "toy.licensed"
params = { terms = "none: anybody may use it" }
inputs.rollout = "make"
[steps.bound]
use = "toy.licensed"
inputs.rollout = "make"
[steps.scale]
use = "toy.scale"
inputs.rollout = "bound"
[steps.sum]
use = "toy.join"
inputs = { left = "free", right = "scale", clip = false }
"""
    for _ in range(2):  # the second time everything comes from the store
        record = run(text)
        bound = {name: row["terms"] for name, row in record["steps"].items() if row["terms"]}
        assert bound == {name: ["research only"] for name in ("bound", "scale", "sum")}
        assert record["lines"][-1] == "terms of bound, scale, sum: research only"
    place = stage.publish("toy", record["folder"] / "artifacts" / "scale.rollout")
    assert json.loads((place / "note.json").read_text())["terms"] == ["research only"]
    later = run('[steps.a]\nuse = "toy.scale"\ninputs.rollout = "stage:toy/rollout"\n')
    assert later["steps"]["a"]["terms"] == ["research only"]
    free = stage.publish("toy", record["folder"] / "artifacts" / "free.rollout")
    assert stage.terms(free) == []
    assert stage.binding({"terms": ["none", "none: free", "nonexclusive, name the author"]}) == [
        "nonexclusive, name the author"
    ]
    told = {"maker": "by hand", "note": {"terms": "name the author"}, "made_from": {"rollout": place.name}}
    assert stage.terms(stage.publish("toy", core_toys.rollout(1).save(place.parents[2] / "r"), **told)) == [
        "name the author",
        "research only",
    ]


def test_a_licence_that_is_noted_later_binds_what_stands_on_it(run: Callable[..., dict], tmp_path: Path) -> None:
    """Somebody made a camera by hand with a model and forgot to say so. Two others were made from it since."""
    say = lambda x, **more: stage.publish("toy", core_toys.rollout(x).save(tmp_path / str(x)), "by hand", **more)
    first, _, last = say(1), say(2, made_from={"rollout": "000"}), say(3, made_from={"rollout": "001"})
    note = (first / "note.json").read_bytes()
    assert stage.terms(last) == []
    stage.learnt("toy/rollout/000", terms="name the author")
    assert stage.terms(first) == stage.terms(last) == ["name the author"]
    assert (first / "note.json").read_bytes() == note, "what is published stays as it is"
    after = run('[steps.a]\nuse = "toy.scale"\ninputs.rollout = "stage:toy/rollout"\n')
    assert after["steps"]["a"]["terms"] == ["name the author"]


def test_the_bytes_of_the_clip_and_the_code_of_the_module_count(
    run: Callable[..., dict], video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = "from core_toys import *\n@module('fresh.make', inputs={}, outputs={'rollout': Rollout})\n"
    code += "def fresh(job):\n    job.save('rollout', rollout(1))\n"
    (tmp_path / "fresh_module.py").write_text(code)
    monkeypatch.syspath_prepend(tmp_path)
    __import__("fresh_module")
    text = f'[inputs]\nclip = "{video.name}"\n[steps.watch]\nuse = "toy.watch"\n[steps.fresh]\nuse = "fresh.make"\n'
    assert states(run(text)) == {"watch": "done", "fresh": "done"}
    with open(video, "ab") as handle:
        handle.write(b"\0")
    assert states(run(text)) == {"watch": "done", "fresh": "cached"}
    # Of another size: Python takes its old byte code for a file of the same size and the same second.
    (tmp_path / "fresh_module.py").write_text(code.replace("rollout(1)", "rollout(20)"))
    record = run(text)
    assert states(record) == {"watch": "cached", "fresh": "done"}
    assert core_toys.value(Rollout.load(record["folder"] / "artifacts" / "fresh.rollout")) == 20


@pytest.fixture
def meet(tmp_path: Path) -> Callable[..., str]:
    """A step that ends only when another of its kind runs beside it: a busy computer makes that later, not wrong."""
    (tmp_path / "meeting").mkdir()
    return lambda i, cpu=0.1: (
        f'[steps.w{i}]\nuse = "toy.meet"\nparams = {{ place = "{tmp_path / "meeting"}", id = {i} }}\nruntime.cpu = {cpu}\n'
    )


def test_steps_that_do_not_need_each_other_run_together(run: Callable[..., dict], meet: Callable[..., str]) -> None:
    assert states(run(meet(0) + meet(1))) == {"w0": "done", "w1": "done"}


def test_local_steps_share_the_cores(
    run: Callable[..., dict], meet: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner.os, "cpu_count", lambda: 2)
    alone = '[steps.large]\nuse = "toy.wait"\nparams.seconds = 0.2\nruntime.cpu = 64\n'
    record = run(meet(0, 1.5) + alone + meet(1, 0.5))
    assert states(record) == {"w0": "done", "large": "done", "w1": "done"}  # so the two small ones met
    first, large, small = (record["steps"][name]["notes"] for name in ("w0", "large", "w1"))
    assert large["began"] > max(first["ended"], small["ended"]) or large["ended"] < min(first["began"], small["began"])


def test_a_step_that_goes_wrong_stops_only_what_needs_it(run: Callable[..., dict]) -> None:
    ways = {
        "refuse": "too_dark: use more light",
        "raise": "KeyError: 'no such thing'",
        "crash": "its process was killed by SIGSEGV",
        "exit": "its process exited with status 7",
        "hang": "stopped at its time limit of 4 s",
        "forget": "FileNotFoundError",
    }
    text = '[steps.make]\nuse = "toy.make"\n[steps.fine]\nuse = "toy.scale"\n'
    for how in ways:
        text += f'[steps.{how}]\nuse = "toy.fail"\nparams.how = "{how}"\n'
    text += "[steps.hang.runtime]\ntimeout_s = 4\n"
    text += '[steps.after]\nuse = "toy.scale"\ninputs.rollout = "refuse"\n[steps.last]\nuse = "toy.sign"\ninputs.rollout = "after"\n'
    record = run(text)
    assert record["status"] == "incomplete"
    expected = {"make": "done", "fine": "done", **dict.fromkeys(ways, "failed"), "after": "skipped", "last": "skipped"}
    assert states(record) == expected | {"refuse": "refused"}
    for how, said in ways.items():
        assert any(line.startswith(how) and said in line for line in record["lines"]), how
        assert f"about to {how}" in (record["folder"] / "logs" / f"{how}.log").read_text()
    assert "no such thing" in (record["folder"] / "logs" / "raise.log").read_text()
    assert "core_toys.py" in (record["folder"] / "logs" / "crash.log").read_text()

    again = run(text, until="after")  # a refusal is a result, a failure is not
    assert states(again) == {"refuse": "refused", "after": "skipped"}
    assert not list((again["folder"] / "logs").iterdir())
    assert states(run(text, until="exit")) == {"exit": "failed"}


def test_the_time_limit_of_a_container_does_not_hold_here(run: Callable[..., dict]) -> None:
    """It caps what a container may cost. A computer without its graphics card takes an hour for the same work."""
    text = '[steps.long]\nuse = "toy.wait"\nparams.seconds = 1.5\nruntime = { where = "%s", timeout_s = 1 }\n'
    assert states(run(text % "local", local=True)) == {"long": "failed"}
    assert states(run(text % "modal", local=True)) == {"long": "done"}


def test_a_step_knows_when_it_will_be_stopped(run: Callable[..., dict]) -> None:
    """One that computes for hours ends in time by itself and hands out what it has."""
    text = '[steps.long]\nuse = "toy.wait"\nparams = { seconds = 0.0, id = %d }\nruntime = { where = "%s", timeout_s = 60 }\n'
    began = time.time()
    limited = run(text % (0, "local"))["steps"]["long"]["notes"]
    assert began + 60 <= float(limited["ends_at"]) <= time.time() + 60
    assert run(text % (1, "modal"), local=True)["steps"]["long"]["notes"]["ends_at"] is None


def test_an_interruption_stops_the_steps(run: Callable[..., dict], tmp_path: Path) -> None:
    def interrupt(line: str) -> None:
        raise KeyboardInterrupt  # while the step is only just starting

    with pytest.raises(KeyboardInterrupt):
        run('[steps.long]\nuse = "toy.wait"\nparams.seconds = 30.0\n', say=interrupt)
    folder = tmp_path / "runs" / "r1"
    assert json.loads((folder / "run.json").read_text())["steps"]["long"]["status"] == "stopped"
    assert was_stopped(folder, "long")
    ended = run('[steps.long]\nuse = "toy.wait"\nparams.seconds = 0.0\n')
    assert not was_stopped(ended["folder"], "long")
    assert not list((Store().root / ".tmp").iterdir())


def test_held_out_data_is_followed_while_the_run_goes_on(
    run: Callable[..., dict], video: Path, tmp_path: Path, monkeypatch
) -> None:
    """A module can mark the clip itself, which the recipe cannot know beforehand."""
    code = "from core_toys import *\n@module('mark.clip', inputs={'clip': Clip}, outputs={'clip': Clip})\n"
    code += "def mark(job):\n    clip = job.load('clip')\n    clip.holdout = True\n    job.save('clip', clip)\n"
    (tmp_path / "mark_module.py").write_text(code)
    monkeypatch.syspath_prepend(tmp_path)
    __import__("mark_module")
    text = f'[inputs]\nclip = "{video.name}"\n[steps.mark]\nuse = "mark.clip"\n'
    text += '[steps.watch]\nuse = "toy.watch"\ninputs.clip = "mark"\n[steps.fit]\nuse = "toy.fit"\n'
    for _ in range(2):  # also when the steps before it come out of the store
        record = run(text)
        assert record["steps"]["fit"]["status"] == "refused"
        assert record["steps"]["fit"]["refusal"]["code"] == "holdout"
    assert set(states(record).values()) == {"cached", "refused"}
    placed = stage.publish("toy", record["folder"] / "artifacts" / "watch.report", note={"holdout": 0.0})
    assert stage.is_holdout(placed)  # a note does not lift the mark

    monkeypatch.setattr("real2sim.core.recipe.EXEMPT", {"toy.fit"})  # may read it, but what it makes stays held out
    record = run(text + '[steps.again]\nuse = "toy.refit"\n')
    assert states(record) == {"mark": "cached", "watch": "cached", "fit": "done", "again": "refused"}


def test_a_cut_that_is_named_sets_its_copy_free(run: Callable[..., dict], video: Path, monkeypatch) -> None:
    """The film of an exam is cut before the event that the exam is about: a camera is measured in that copy, and in nothing else."""

    def text(seen: str) -> str:
        whole = f'[inputs]\ntake2 = {{ path = "{video.name}", holdout = true }}\n'
        cut = '[steps.cut]\nuse = "toy.cut"\ninputs.clip = "take2"\n'
        return f'{whole}{cut}[steps.watch]\nuse = "toy.watch"\ninputs.clip = "{seen}"\n[steps.fit]\nuse = "toy.fit"\n'

    with pytest.raises(RecipeError, match="fit: makes params from watch, which is held out"):
        run(text("cut"))  # what no list names cannot do that, whatever it writes into its clip
    monkeypatch.setattr("real2sim.core.recipe.CUTS", {"toy.cut"})
    record = run(text("cut"))
    assert set(states(record).values()) == {"done"}
    assert not any(
        is_holdout(record["folder"] / "artifacts" / name) for name in ("cut.clip", "watch.report", "fit.params")
    )
    with pytest.raises(RecipeError, match="fit: makes params from watch, which is held out"):
        run(text("take2"))  # the whole film is as closed as before
