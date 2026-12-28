"""The sealed test: what may be opened before, and the one score."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.contract import Camera, Clip, Course, Impact, Refused, Report, call, media
from real2sim.crash.exam import sealed
from real2sim.crash.exam.modules import admit, cut, first, score, unseal
from real2sim.crash.exam.rules import admitted
from real2sim.evaluate import gates

SHA = hashlib.sha256((gates.FOLDER / "gates-crash.toml").read_bytes()).hexdigest()
RECORD = {
    "TEST": {
        "TSTNO": 1,
        "TSTDAT": "2007-06-05",
        "TSTCFND": "VEHICLE INTO BARRIER",
        "CLSSPD": 39.8,
        "TSTCOM": "crushed by 777 mm",
    },
    "VEHICLE": [
        {"MAKED": "TOYOTA", "VEHTWT": 1212.0, "CRHDST": 777.0, "DPD1": 777.0}
        | {"BX5": 3054.0, "AX5": 2277.0, "BX7": 3006.0, "AX7": 3011.0}
    ],
    "BARRIER": [{"BARRIGD": "RIGID", "BARSHPD": "LOAD CELL BARRIER"}],
    "OCCUPANT": [
        {"OCCLOC": f"0{seat}", "OCCTYPD": "HYBRID III DUMMY", "DUMSIZD": size, "HIC": 777.0, "OCCCOM": "777"}
        for seat, size in ((1, "50 PERCENTILE"), (2, "5 PERCENTILE"))
    ],
    "INSTRUMENTATION": [
        {"CURNO": 1, "SENTYPD": "ACCELEROMETER", "SENLOCD": "ENGINE", "AXISD": "X", "PREMAX": 777.0, "INSCOM": "777"}
    ],
}


def test_the_record_tells_the_set_up_and_no_result(tmp_path: Path) -> None:
    (tmp_path / "record.json").write_text(json.dumps({"results": [RECORD]}))
    said = sealed.told(tmp_path / "record.json")
    assert (
        said["VEHICLE"]["VEHTWT"] == 1212.0 and said["BARRIER"]["BARRIGD"] == "RIGID" and said["TEST"]["CLSSPD"] == 39.8
    )
    assert said["OCCUPANT 2"]["DUMSIZD"] == "5 PERCENTILE" and said["OCCUPANT 1"]["OCCLOC"] == "01"
    assert "777" not in json.dumps(said)
    (channel,) = sealed.channels(tmp_path / "record.json")
    assert channel.startswith("1 | ACCELEROMETER | ENGINE") and "777" not in channel
    assert sealed.largest_crush(tmp_path / "record.json") == 0.777
    assert sealed.door(tmp_path / "record.json") == [0.777, -0.005]


@pytest.fixture(scope="module")
def film(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """40 pictures, each of one grey of its own."""
    folder = tmp_path_factory.mktemp("sealed")
    pictures = np.stack([np.full((64, 96, 3), 20 + 5 * k, np.uint8) for k in range(40)])
    media.write_video(folder / "film.mp4", pictures, 1000, crf=0)
    Clip(video=folder / "film.mp4", size=(96, 64), t=np.arange(40) * 1e-3, holdout=True).save(folder / "clip")
    return folder / "clip"


def test_the_first_picture_is_shown_and_no_other(film: Path, tmp_path: Path) -> None:
    job = call(first, {"clip": film}, tmp_path / "wall")
    folder = job.outputs["report"]
    assert abs(media.read_image(folder / "picture-1.png").mean() - 20) < 2
    assert [p.name for p in folder.glob("*.png")] == ["picture-1.png"] and not list(folder.glob("*.mp4"))
    assert sealed.DAYS["6059"] in Report.load(folder).notes[0]
    pole = call(first, {"clip": film}, tmp_path / "pole", {"test": "7145"}).outputs["report"]
    assert "19 October 2010" in Report.load(pole).notes[0]
    sealed.main("first", str(Clip.load(film).video), str(tmp_path / "one.png"))  # the same without a step around it
    assert np.array_equal(media.read_image(tmp_path / "one.png"), media.read_image(folder / "picture-1.png"))


def test_the_copy_ends_two_pictures_before_the_trigger(film: Path, tmp_path: Path) -> None:
    said = {"day": "5 June 2007", "trigger_picture": 21}
    copy = Clip.load(call(cut, {"clip": film}, tmp_path / "copy", said).outputs["clip"])
    assert len(copy) == media.probe(copy.video)["n_frames"] == 19 and not copy.holdout
    assert abs(copy.read(18, 19).mean() - (20 + 5 * 18)) < 2
    with pytest.raises(Refused, match="other_film"):
        call(cut, {"clip": film}, tmp_path / "day", said | {"day": "16 May 2006"})
    with pytest.raises(Refused, match="no_run_up"):
        call(cut, {"clip": film}, tmp_path / "long", said | {"trigger_picture": 41})


@pytest.fixture
def drawn_speed(crash, monkeypatch: pytest.MonkeyPatch) -> None:
    """The drawn car of the first test stands for that of the sealed one, and it comes faster."""
    asked = admitted() | {"kmh": crash.impact.speed.value * 3.6}
    monkeypatch.setattr("real2sim.crash.exam.rules.admitted", lambda file: asked)


def test_a_camera_that_finds_another_speed_is_not_good_enough(crash, ready, tmp_path: Path) -> None:
    """Before an engine computes for hours, and again at the score."""
    speed, params = crash.impact.speed, {"sha256": SHA}
    for name, kmh in (("right", 39.8 * 1.016), ("slow", 39.8 * 0.982)):
        replace(crash.impact, speed=replace(speed, value=kmh / 3.6)).save(tmp_path / name)
    job = call(admit, {"impact": tmp_path / "right"}, tmp_path / "a", params)
    assert job.notes["off_share"] == pytest.approx(0.016, abs=1e-4)
    assert Impact.load(job.outputs["impact"]).plain() == Impact.load(tmp_path / "right").plain()
    with pytest.raises(Refused, match="other_speed"):
        call(admit, {"impact": tmp_path / "slow"}, tmp_path / "b", params)
    _, inputs, params = ready
    with pytest.raises(Refused, match="other_speed"):
        call(unseal, inputs, tmp_path / "c", params)


@pytest.fixture(scope="module")
def ready(crash, tmp_path_factory: pytest.TempPathFactory) -> tuple[Course, dict[str, Path], dict]:
    """A course that was scored on the first test, and what its score on the second one gets: here both are the same drawn film."""
    settings = {"step_us": 0.5, "mass_kg": 1270.6}
    folder, course = tmp_path_factory.mktemp("ready"), replace(crash.course, engine="courant@test", settings=settings)
    course.save(folder / "course")
    replace(crash.camera, t=crash.camera.t[:19]).save(folder / "camera")
    inputs = crash.inputs | {"course": folder / "course"}
    report = call(score, inputs, folder / "score", {"sha256": SHA, "gates": ["run"]}).outputs["report"]
    lighter = {
        "mass_kg": 1212.0,
        "parameters": {"DUM_1": 0, "DUM_2": 0},
    }  # other dummies sit in the car of the other test
    course = replace(course, settings=settings | lighter)
    course.save(folder / "sealed")
    inputs = {name: path for name, path in inputs.items() if name not in ("channels", "appearance")} | {
        "camera": folder / "camera",
        "before": report,
        "course": folder / "sealed",
    }
    return course, inputs, {"sha256": SHA, "course": "A", "trigger_picture": 21, "most_m": 0.5}


@pytest.mark.usefixtures("drawn_speed")
def test_the_sealed_test_is_scored_once_by_its_six_lines(ready, tmp_path: Path) -> None:
    _, inputs, params = ready
    folder = call(unseal, inputs, tmp_path / "one", params).outputs["report"]
    report = Report.load(folder)
    assert [gate["name"] for gate in report.gates] == [
        line["metric"] for line in gates.lines("gates-crash.toml", "sealed")
    ]
    assert all(gate["passed"] for gate in report.gates if gate["name"].startswith("film/"))
    with pytest.raises(Refused, match="scored_already"):
        call(unseal, inputs | {"before": folder}, tmp_path / "two", params)


@pytest.mark.usefixtures("drawn_speed")
def test_an_unsure_touch_decides_nothing_here_either(crash, ready, tmp_path: Path) -> None:
    _, inputs, params = ready
    replace(crash.impact, touch_s=replace(crash.impact.touch_s, sigma=0.001)).save(tmp_path / "impact")
    report = Report.load(
        call(unseal, inputs | {"impact": tmp_path / "impact"}, tmp_path / "out", params).outputs["report"]
    )
    values = {gate["name"]: gate["value"] for gate in report.gates}
    assert values["film/crush_off_share"] is None and values["film/rise_off_share"] is not None


@pytest.mark.usefixtures("drawn_speed")
def test_it_is_not_opened_for_anybody_else(crash, ready, tmp_path: Path) -> None:
    course, inputs, params = ready
    with pytest.raises(Refused, match="other_settings"):
        call(unseal, inputs, tmp_path / "b", params | {"course": "B"})
    softer = replace(crash.impact, change={"yield:steel": 0.9}).plain()
    others = {
        "finer": {"settings": course.settings | {"step_us": 0.25}},
        "softer": {"told": softer},
        "switched": {"settings": course.settings | {"parameters": {"DUM_1": 0, "ENG_1": 0}}},
    }
    for name, other in others.items():
        replace(course, **other).save(tmp_path / name)
        with pytest.raises(Refused, match="other_settings"):
            call(unseal, inputs | {"course": tmp_path / name}, tmp_path / "c", params)
    drawn.making(course, 0.03).save(tmp_path / "making")
    with pytest.raises(Refused, match="no_course"):
        call(unseal, inputs | {"course": tmp_path / "making"}, tmp_path / "m", params)
    with pytest.raises(Refused, match="saw_too_much"):
        call(unseal, inputs | {"camera": crash.inputs["camera"]}, tmp_path / "d", params)
    with pytest.raises(Refused, match="no_crush"):
        call(unseal, inputs, tmp_path / "e", params | {"most_m": 0.0})
    assert isinstance(Camera.load(inputs["camera"]), Camera)
