"""The page as a folder, and its own small model against the one in Python."""

import json
import re
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Camera, Clip, Impact, Quantity, Refused, call, geom, media
from real2sim.core import recipe, runner
from real2sim.core.discover import discover as find_modules
from real2sim.core.store import Store
from real2sim.crash.lab import film, libraries, page
from real2sim.crash.lab.digest import turned
from real2sim.crash.lab.library import build
from real2sim.crash.lab.modules import digest, export, plan, reduce
from real2sim.crash.lab.small import Small
from real2sim.crash.lab.types import Library, Page, Plan, Setting

WEB = page.WEB
KG = 1200.0


@pytest.fixture(scope="module")
def runs(digested):
    def at_a_pole(its, place, askew):  # nobody looks what it is that the car hits
        return replace(its, setting=replace(its.setting, obstacle="pole", overlap=place, askew=askew))

    return {
        "film": digested(15.0),
        "fast": digested(22.0),
        "narrow": digested(15.0, 0.4),
        "narrow-fast": digested(22.0, 0.4),
        "pole": at_a_pole(digested(15.0, 0.4), 0.0, 0.0),
        "pole-askew": at_a_pole(digested(16.0, 0.4), 0.6, 0.12),
        "pole-soon-over": at_a_pole(digested(18.0, 0.4, end=0.125), 0.3, 0.0),
    }


@pytest.fixture(scope="module")
def library(car, runs):
    return build(car, runs)


@pytest.fixture(scope="module")
def written(car, tmp_path_factory):
    def made(library):
        whole = tmp_path_factory.mktemp("page")
        with pytest.MonkeyPatch.context() as patch:  # no network in the tests
            patch.setattr(libraries, "into", lambda _: {"three": "./lib/three.js"})
            page.write(whole, car, library, {"tests": [], "credit": ["whose car it is"]})
        return whole

    return made


@pytest.fixture(scope="module")
def folder(written, library):
    return written(library)


def answers(folder: Path, asked: list[Setting]) -> dict:
    """What the page's own small model says."""
    script, asked = Path(__file__).with_name("answers.mjs"), json.dumps([asdict(one) for one in asked])
    told = subprocess.run(["node", script, WEB, folder / "data", asked], check=True, capture_output=True, text=True)
    return json.loads(told.stdout)


def test_the_folder_is_whole(folder, library):
    said = json.loads((folder / "data" / "lab.json").read_text())
    assert said["runs"][0]["speed_mps"] == 15.0 and said["made_up"]
    assert {f.name for f in (folder / "data").iterdir()} == {"lab.json", *said["bytes"]}
    assert all((folder / "data" / name).stat().st_size == size for name, size in said["bytes"].items())
    assert "%imports%" not in (folder / "index.html").read_text()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_says_what_python_says(car, folder, library, runs):
    asked = [
        Setting(15.0, 1.0, "wall", 1.0, KG),
        Setting(18.3, 0.62, "block", 1.0, KG),
        Setting(16.0, 1.0, "wall", 1.0, 1400.0),
        Setting(25.0, 0.8, "block", 1.0, KG),
        Setting(30.0, 1.0, "wall", 1.0, KG),
        Setting(16.0, 0.4, "pole", 1.0, KG, 0.05),
        Setting(15.5, 0.1, "pole", 1.0, KG),
    ]
    said = answers(folder, asked)
    small = Small(list(runs.values()))
    for setting, its in zip(asked, said["answers"]):
        crash = small.at(setting)
        assert its["top"] == pytest.approx(crash.top, abs=1e-5) and its["stopped"] == pytest.approx(
            crash.stopped, abs=1e-5
        )
        assert its["far"] == pytest.approx(crash.far, abs=1e-4) and its["beyond"] == crash.beyond
        assert its["numbers"] == pytest.approx(crash.numbers(), rel=2e-3, abs=2e-4)
        times = (0.0, 0.01, 0.03, crash.stopped, crash.stopped + 0.02, crash.rests)
        for t, terms, decel, cabin in zip(times, its["terms"], its["decel"], its["cabin"], strict=True):
            mine = {f"{run},{row}": weight for (run, row), weight in crash.terms(t).items()}
            both = terms.keys() | mine.keys()
            assert max(abs(terms.get(key, 0) - mine.get(key, 0)) for key in both) < 3e-3
            assert decel == pytest.approx(crash.value("decel", t), rel=5e-3, abs=0.5)
            assert cabin == pytest.approx(crash.cabin(t)[:3].ravel().tolist(), abs=1e-4)
    assert [its["computed"] for its in said["answers"]] == ["film"] + [None] * 6
    assert [its["beyond"] for its in said["answers"]] == [False] * 4 + [True, False, False]
    broke = runs["film"].gone  # one element, of the hood
    assert said["gone"]["ways"] == pytest.approx(broke["way"].tolist())
    ((corners),) = said["gone"]["corners"]
    assert np.allclose(np.sort(corners, 0), np.sort(car.nodes[car.shells[broke["face"][0]]], 0), atol=1e-3)
    first = library.moves["film"][:, :2, 0].T.ravel()
    assert said["knots"] == first.tolist()
    assert said["vertices"] == int(library.count[library.piece == 0].sum())


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_car_that_slides_past_goes_on_in_the_page_too(car, digested, written):
    runs = {
        "film": digested(15.0),
        "half": digested(15.0, 0.7),
        "past": digested(15.0, 0.4, slips=0.15),
        "past-fast": digested(18.0, 0.4, slips=0.15),
    }
    asked = [Setting(speed, share, "block", 1.0, KG) for speed, share in ((15.0, 0.4), (16.0, 0.4), (15.0, 0.55))]
    said, small = answers(written(build(car, runs)), asked)["answers"], Small(list(runs.values()))
    for setting, its in zip(asked, said, strict=True):
        assert its["numbers"] == pytest.approx(small.at(setting).numbers(), rel=2e-3, abs=2e-4)
        assert its["split"] == small.at(setting).split
    assert ["speed" in its["numbers"] for its in said[:2]] == [True, True]
    assert [its["split"] for its in said] == [False, False, True]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_one_crash_is_no_answer_for_another_speed(car, runs, written):
    asked = [Setting(15.0, 1.0, "wall", 1.0, KG), Setting(11.0, 1.0, "wall", 1.0, KG)]
    said = answers(written(build(car, {"film": runs["film"]})), asked)["answers"]
    assert [its["computed"] for its in said] == ["film", None]
    assert [its["blind"] for its in said] == [False, True]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_what_all_runs_have_in_common_says_nothing_of_anything_else(folder, runs, car, written):
    """Two widths at one speed know no other speed, and walls know no pole."""
    one_speed = written(build(car, {"film": runs["film"], "narrow": runs["narrow"]}))
    asked = [Setting(15.0, 0.6, "block", 1.0, KG), Setting(11.0, 0.6, "block", 1.0, KG)]
    assert [its["blind"] for its in answers(one_speed, asked)["answers"]] == [False, True]
    asked = [
        Setting(18.0, 0.6, "block", 1.0, KG),
        Setting(18.0, 0.6, "block", 1.1, KG),
        Setting(15.5, 0.1, "pole", 1.0, KG),
    ]
    assert [its["blind"] for its in answers(folder, asked)["answers"]] == [False, True, False]
    assert [its["blind"] for its in answers(one_speed, asked[2:])["answers"]] == [True]


def test_both_languages_have_the_same_words():
    keys = {
        name: re.findall(r"^  (\w+):", (WEB / "words" / f"{name}.js").read_text(), re.MULTILINE)
        for name in ("en", "ko")
    }
    assert keys["en"] == keys["ko"] and len(set(keys["en"])) == len(keys["en"])
    code = "".join(path.read_text() for path in WEB.glob("*.js"))
    assert set(re.findall(r'\bt\("(\w+)"', code)) <= set(keys["en"])


def test_colours_and_sizes_stand_in_the_tokens_alone():
    sheet = (WEB / "lab.css").read_text()
    ramp = re.search(r"\.lab-ramp \{.*?\}", sheet, re.DOTALL)[0]
    assert not re.search(r"#[0-9a-f]{3,8}\b|rgb\(", sheet.replace(ramp, ""))
    used = set(re.findall(r"var\((--[\w-]+)", sheet))
    known = set(re.findall(r"^\s+(--[\w-]+):", libraries.TOKENS.read_text() + sheet, re.MULTILINE))
    assert used - known == {"--at", "--share", "--aspect"}  # these the page sets itself


def test_a_computed_course_becomes_a_page_that_names_its_makers(car, crash, tmp_path, monkeypatch):
    monkeypatch.setattr(libraries, "into", lambda _: {})
    impact, course = crash(15.0)
    computed = replace(course, engine="opencourant@1", terms="to be named wherever it is shown. A car of plates")
    car.save(tmp_path / "structure"), impact.save(tmp_path / "impact"), computed.save(tmp_path / "course")
    sprayed = [{"color": "white", "parts": ["floor.*"]}]
    params = {
        "reduce": {"names": {"run01": "film"}}, "export": {"credit": ["A car of plates."], "sprayed": sprayed, "left_out": ["windshield"]},
    }  # fmt: skip

    def run(module, **inputs):
        its = {name: tmp_path / (of if of else name) for name, of in inputs.items()}
        return call(module, its, tmp_path, params.get(module.name.split(".")[-1]))

    run(digest, structure="", course="", impact="")
    run(reduce, structure="", run01="digest")
    job = run(plan, structure="")
    assert job.notes["runs"] == len(Plan.load(tmp_path / "plan").runs)
    run(export, structure="", library="", plan="")
    said = json.loads((Page.load(tmp_path / "page").folder / "data" / "lab.json").read_text())
    assert not said["made_up"] and [run["name"] for run in said["runs"]] == ["film"]
    assert said["credit"] == ["A car of plates.", "Computed with opencourant@1."]
    assert [test["sealed"] for test in said["tests"]] == [False, True, True]
    assert {part["name"]: part["spray"] for part in said["parts"] if "spray" in part} == {"floorrear": "white"}
    assert [part["name"] for part in said["parts"] if "left_out" in part] == ["windshield"]


STEPS = """
inputs = { car = "car", film = "film" }
steps.plan = { use = "crash.lab.plan", inputs = { structure = "car" }, params = { usd = 3.0 } }
steps.rehearsal = { use = "crash.lab.rehearse", inputs = { structure = "car", plan = "plan", impact = "film" }, params = { rows_hz = 250.0 } }
steps.told = { use = "crash.lab.impact", inputs = { structure = "car", plan = "plan", impact = "film" }, params = { run = "learn-01" } }
steps.engine = { use = "crash.mock", inputs = { structure = "car", impact = "told" } }
steps.digest = { use = "crash.lab.digest", inputs = { structure = "car", course = "engine", impact = "told" } }
steps.library = { use = "crash.lab.reduce", inputs = { structure = "car", run01 = "digest" } }
steps.page = { use = "crash.lab.export", inputs = { structure = "car", library = "library", plan = "plan" } }
"""


def test_every_step_runs_as_part_of_a_recipe(car, crash, tmp_path, monkeypatch):
    """The runner refuses a step that loads code of an area that it does not name: an old result would outlive a change there."""
    for name in ("STORE", "RUNS", "CACHE"):
        monkeypatch.setenv(f"R2S_{name}", str(tmp_path / name.lower()))
    for file in libraries.libraries.files():  # no network in the tests
        place = libraries.libraries.folder() / file.place
        place.parent.mkdir(parents=True, exist_ok=True)
        place.touch()
    car.save(tmp_path / "car"), crash(15.0)[0].save(tmp_path / "film")
    find_modules()
    (tmp_path / "every.toml").write_text(STEPS)
    done = runner.run(recipe.load(tmp_path / "every.toml"), Store(), tmp_path / "run", say=lambda _: None)["steps"]
    assert {name: (its["status"], its.get("error")) for name, its in done.items()} == dict.fromkeys(
        done, ("done", None)
    )
    made = {name: tmp_path / "run/artifacts" / name for name in ("rehearsal.library", "plan.plan")}
    made, planned = Library.load(made["rehearsal.library"]), Plan.load(made["plan.plan"])
    assert [run["name"] for run in made.runs] == [run.name for run in planned.runs]
    assert all(run["engine"].startswith("mock@") and run["terms"] for run in made.runs)


def test_computed_and_made_up_crashes_never_share_a_page(car, runs):
    with pytest.raises(Refused, match="mixed"):
        build(car, runs | {"film": replace(runs["film"], engine="courant@1")})


def test_the_library_survives_the_disk(library, tmp_path):
    again = Library.load(library.save(tmp_path / "library"))
    assert (
        again.moves.keys() == library.moves.keys()
        and np.array_equal(again.weight, library.weight)
        and again.errors == library.errors
    )


def test_the_film_is_straightened_and_keeps_its_clock(tmp_path, crash):
    """A bright spot in the hall lies in the page's film where the page's camera has it."""
    wide, high, spot = 480, 320, np.array([1.1, 0.4, 1.3])
    hall = turned(0.3, (1.5, 0.5))
    impact: Impact = replace(
        crash(15.0)[0], T_world_car=hall, touch_s=Quantity(0.004, "s", 0.0, 0.0, 1.0, "measured", "a test")
    )
    beside = np.eye(4)
    beside[:3, :3], beside[:3, 3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [0.2, -3.0, 0.9]
    t = np.arange(12) / 1000
    camera = Camera(
        size=(wide, high),
        K=np.array([[500.0, 0, 236], [0, 500.0, 163], [0, 0, 1]]),
        dist=np.array([-0.3, 0.05, 0, 0, 0]),
        T_world_cam=beside,
        t=t[:5],  # one that stands still is told for the pictures from which it was found
        scale_anchor="a test",
        metric=True,
    )
    filmed = camera.project(spot[None])[0][0]
    y, x = np.mgrid[:high, :wide]
    picture = np.uint8(230 * np.exp(-((x - filmed[0]) ** 2 + (y - filmed[1]) ** 2) / 50))
    media.write_video(tmp_path / "video.mp4", np.repeat(picture[None, ..., None], 12, 0).repeat(3, -1), 30)
    clip = Clip(video=tmp_path / "video.mp4", size=(wide, high), t=t)
    said = film.write(tmp_path, "film", clip, camera, impact)
    assert said["t"][0] == -0.004 and len(said["t"]) == 12
    straight = Clip(tmp_path / said["file"], tuple(said["size"]), t).read()
    bright = next(iter(straight)).astype(float).mean(-1)
    y, x = np.mgrid[: bright.shape[0], : bright.shape[1]]
    seen = np.array([(bright * x).sum(), (bright * y).sum()]) / bright.sum()
    page_spot = geom.transform(geom.invert(hall), spot)
    K, there = np.array(said["K"]), geom.transform(geom.invert(np.array(said["T_page_cam"])), page_spot)
    assert np.linalg.norm(seen - (K @ (there / there[2]))[:2]) < 1.0  # px
    without = np.array(said["size"]) / (wide, high) * filmed
    assert np.linalg.norm(seen - without) > 5  # the lens bends more than that
