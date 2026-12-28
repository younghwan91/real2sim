"""What the page asks for when things are tried out: computed by the scene's own engine in processes of their own, and kept."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import time
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from made_up_run import SCENE
from PIL import Image
from starlette.testclient import TestClient

from real2sim.contract import Rollout, load_engine, media
from real2sim.dashboard import kept, tries
from real2sim.synth.truth import Truth

ON_TABLE = "/pairs/block__support:friction"
PATIENCE_S = 60


@pytest.fixture
def lab(page: TestClient) -> Iterator[TestClient]:
    yield page
    tries.close()


def until(page: TestClient, path: str, true: Callable[[Any], bool]) -> Any:
    end = time.monotonic() + PATIENCE_S
    while not true(answer := page.get(f"/api/{path}").json()):
        assert time.monotonic() < end, answer
        time.sleep(0.05)
    return answer


def finished(page: TestClient, name: str) -> Any:
    return until(page, f"tries/{name}", lambda one: one["state"] in ("done", "failed"))


def start(page: TestClient, changes: dict) -> str:
    answer = page.post("/api/tries", json={"scene": SCENE, "changes": changes})
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


def test_what_can_be_tried_is_said_and_how_long_it_takes_is_measured(lab: TestClient) -> None:
    said = lab.get(f"/api/tries?scene={SCENE}").json()
    assert said["price"] is None and said["engine"]["name"] == "MuJoCo" and said["at_once"] == 2
    assert ON_TABLE in {knob["name"] for knob in said["knobs"]}
    assert said["pace"] is None  # nothing has run yet, so nobody knows, and nobody says a number
    said = until(lab, f"tries?scene={SCENE}", lambda said: said["pace"])
    assert 0 < said["pace"] < 30 and said["original"]["state"] == "done"
    luck = until(lab, f"tries?scene={SCENE}", lambda said: said["luck"])["luck"]
    assert 0 < luck["way"] < 0.01 and 0 < luck["rest"] < 0.01


def test_all_views_say_the_same_of_the_scenes_own_run(lab: TestClient, runs: Path) -> None:
    """Compare asks for it, and Try out has it as a point among the others: one question, one number."""
    assert tries.own(runs, SCENE) is None
    tries.beforehand(runs, SCENE)
    end = time.monotonic() + PATIENCE_S
    while not (own := tries.own(runs, SCENE)):
        assert time.monotonic() < end
        time.sleep(0.05)
    assert not list(kept("tries", SCENE).glob("luck-*"))  # nobody waits for that yet
    vary = {"name": ON_TABLE, "low": 0.1, "high": 0.6, "count": 2}
    made = lab.post("/api/tries/sweep", json={"scene": SCENE, "vary": vary}).json()
    swept = until(lab, f"tries/sweep/{made['id']}", lambda sweep: sweep["state"] == "done")
    assert swept["own"]["far"] == {measure: own["far"][measure] for measure in ("way", "rest")}
    assert 0 <= lab.get(f"/api/tries?scene={SCENE}").json()["drift"] < 0.01  # from the run that its film was drawn from
    assert lab.get(f"/api/tries?scene={SCENE}").json()["original"]["id"] == swept["own"]["id"]
    assert lab.get(f"/api/tries/{swept['own']['id']}").json()["facts"] == own["facts"]


def test_one_try_from_the_change_to_the_facts(lab: TestClient) -> None:
    name = start(lab, {"numbers": {ON_TABLE: 0.6}})
    one = finished(lab, name)
    assert one["state"] == "done" and one["changes"] == {"numbers": {ON_TABLE: 0.6}} and one["seconds"] > 0
    assert (
        one["against"]["real"]["way"] > 1e-3 and one["against"]["original"]["rest"] > 1e-3
    )  # so grippy it ends elsewhere
    facts = {fact["id"]: fact for fact in one["facts"]}
    assert facts["touches"]["value"] and facts["first_falls"]["real"] and facts["first_falls"]["original"]
    assert all(set(line) == {"en", "ko"} for line in one["say"]) and "0.6" in one["say"][0]["en"]


def test_the_same_change_is_computed_once(lab: TestClient) -> None:
    first = finished(lab, start(lab, {"gravity": 5.0}))
    again = lab.post("/api/tries", json={"scene": SCENE, "changes": {"gravity": 5.0, "seconds": 2.0}}).json()
    assert again == {"id": first["id"], "state": "done"}


def test_what_cannot_be_is_refused_before_it_runs(lab: TestClient) -> None:
    answer = lab.post("/api/tries", json={"scene": SCENE, "changes": {"numbers": {ON_TABLE: -1}}})
    assert answer.status_code == 422 and answer.json()["code"] == "out_of_range"
    wrong = {"scene": SCENE, "changes": {}, "vary": {"name": ON_TABLE, "low": 0.5, "high": 0.1, "count": 4}}
    assert lab.post("/api/tries/sweep", json=wrong).json()["code"] == "out_of_range"
    many = {"scene": SCENE, "changes": {}, "vary": {"name": ON_TABLE, "low": 0.1, "high": 0.5, "count": 4000}}
    assert lab.post("/api/tries/sweep", json=many).json()["code"] == "out_of_range"
    assert lab.post("/api/tries", json={"scene": "nothing"}).status_code == 404
    assert lab.get("/api/tries/0123456789abcdef").status_code == 404
    assert lab.get("/api/tries/..%2F..%2Fsecret").status_code == 404


def test_a_range_of_values_and_the_nearest_of_them(lab: TestClient) -> None:
    ask = {"scene": SCENE, "changes": {}, "vary": {"name": ON_TABLE, "low": 0.08, "high": 0.8, "count": 4}}
    made = lab.post("/api/tries/sweep", json=ask)
    assert made.status_code == 201 and len(made.json()["tries"]) == 4
    path = f"tries/sweep/{made.json()['id']}"
    swept = until(lab, path, lambda sweep: sweep["state"] == "done" and sweep["luck"])
    assert [one["value"] for one in swept["tries"]] == [0.08, 0.17, 0.37, 0.8]
    assert all(one["state"] == "done" and one["far"]["way"] >= 0 for one in swept["tries"])
    own = swept["own"]
    assert own["value"] == pytest.approx(0.251, abs=1e-3)  # the truth of this drawn scene
    assert swept["nearest"]["way"]["values"] == [own["value"]] and swept["nearest"]["way"]["kind"] == "nearest"
    for measure, each in (("way", "ways"), ("rest", "things")):
        near = swept["nearest"][measure]
        best = min([*swept["tries"], own], key=lambda one: one["far"][measure])["id"]
        off = lab.get(f"/api/tries/{best}").json()["against"]["real"][each]
        most = max(off.values())
        assert near["most"] is None or near["most"]["far"] == most and set(near["most"]["of"]) == {"en", "ko"}
        assert (near["most"] is None) == (most < max(1.5 * near["far"], 1e-3))
    assert lab.post("/api/tries/sweep", json=ask).json()["id"] == made.json()["id"]

    rows = list(csv.reader(io.StringIO(lab.get(f"/api/{path}/numbers.csv").text)))
    assert rows[0][0] == "friction: block on the table" and len(rows) >= 6
    assert {row[0] for row in rows[1:6]} == {"0.08", "0.17", "0.251159", "0.37", "0.8"}


def test_a_range_says_what_happens_in_it(lab: TestClient) -> None:
    """Before it says which value is nearest to the film: somebody who takes gravity away wants to know what becomes of it. That nothing becomes of
    it, however heavy the blocks are, is an answer as well."""

    def ranged(name: str, low: float, high: float) -> dict[str, Any]:
        vary = {"name": name, "low": low, "high": high, "count": 3}
        made = lab.post("/api/tries/sweep", json={"scene": SCENE, "vary": vary}).json()
        return until(lab, f"tries/sweep/{made['id']}", lambda sweep: sweep["state"] == "done" and sweep["luck"])

    weak = ranged("/gravity", 1.0, 20.0)
    light, _, strong = weak["tries"]
    assert weak["strikes"] == light["id"] and light["off"] > 0.01
    assert [one["en"] for one in light["tells"]] == ["Not everything comes to rest by the end."]
    assert "earlier" in strong["tells"][0]["en"] and weak["own"]["tells"] == []
    assert lab.get(f"/api/tries/{light['id']}").json()["tells"] == light["tells"]
    heavy = ranged("/surfaces/block:mass_kg", 0.01, 0.05)
    assert heavy["strikes"] is None and all(one["tells"] == [] for one in heavy["tries"])


def test_the_scenes_own_value_within_a_range_counts_once(lab: TestClient) -> None:
    """Things in this scene do not bounce, so the first of these runs is the scene as it was."""
    vary = {"name": "/pairs/block__support:restitution", "low": 0.0, "high": 0.8, "count": 3}
    made = lab.post("/api/tries/sweep", json={"scene": SCENE, "vary": vary}).json()
    path = f"tries/sweep/{made['id']}"
    swept = until(lab, path, lambda sweep: sweep["state"] == "done" and sweep["luck"])
    assert swept["own"]["id"] == swept["tries"][0]["id"]
    assert all(len(set(near["values"])) == len(near["values"]) for near in swept["nearest"].values())
    rows = list(csv.reader(io.StringIO(lab.get(f"/api/{path}/numbers.csv").text)))
    assert [row[0] for row in rows[1:5]] == ["0", "0.4", "0.8", "video"]


def test_a_cache_with_what_json_does_not_know_breaks_nothing(lab: TestClient) -> None:
    until(lab, f"tries?scene={SCENE}", lambda said: said["luck"])
    [file] = kept("tries", SCENE).glob("luck-*.json")
    file.write_text('{"way": 0.001, "rest": NaN}')  # as an earlier version wrote it
    said = lab.get(f"/api/tries?scene={SCENE}")
    assert said.status_code == 200 and said.json()["luck"] == {"way": 0.001, "rest": None}


def test_the_same_try_asked_for_many_times_at_once(lab: TestClient) -> None:
    ask = {"scene": SCENE, "changes": {"gravity": 3.0}}
    for n in range(3):  # each time another one, so that nobody finds it on its shelf
        ask["changes"]["gravity"] = 3.0 + n
        with ThreadPoolExecutor(6) as people:
            answers = list(people.map(lambda _: lab.post("/api/tries", json=ask), range(6)))
        assert [answer.status_code for answer in answers] == [201] * 6, answers[-1].text
        assert len({answer.json()["id"] for answer in answers}) == 1


def test_what_waits_and_what_runs_can_be_stopped(lab: TestClient) -> None:
    ask = {"scene": SCENE, "changes": {}, "vary": {"name": ON_TABLE, "low": 0.1, "high": 0.9, "count": 32}}
    made = lab.post("/api/tries/sweep", json=ask).json()
    until(lab, f"tries/sweep/{made['id']}", lambda sweep: any(one["state"] == "done" for one in sweep["tries"]))
    assert lab.post(f"/api/tries/sweep/{made['id']}/stop").status_code == 200
    states = {one["state"] for one in lab.get(f"/api/tries/sweep/{made['id']}").json()["tries"]}
    assert "stopped" in states and not states & {"running", "waiting"}
    assert lab.get(f"/api/tries/sweep/{made['id']}").json()["state"] == "stopped"
    lab.post("/api/tries/sweep", json=ask)  # and it goes on where it was stopped
    assert lab.get(f"/api/tries/sweep/{made['id']}").json()["state"] == "running"


def test_a_name_keeps_it_and_finds_it_again(lab: TestClient) -> None:
    name = start(lab, {"gravity": 1.62})
    assert lab.get(f"/api/tries?scene={SCENE}").json()["kept"] == []
    assert lab.put(f"/api/tries/{name}", json={"name": "  On the Moon "}).status_code == 200
    [kept] = lab.get(f"/api/tries?scene={SCENE}").json()["kept"]
    assert (kept["id"], kept["kind"], kept["name"]) == (name, "try", "On the Moon")
    assert lab.get(f"/api/tries/{name}").json()["name"] == "On the Moon"
    lab.put(f"/api/tries/{name}", json={"name": None})
    assert lab.get(f"/api/tries?scene={SCENE}").json()["kept"] == []
    assert lab.put(f"/api/tries/{name}", json={"name": "x" * 500}).status_code == 422


def test_what_nobody_keeps_is_forgotten_after_a_month(lab: TestClient) -> None:
    alone, named = (start(lab, {"gravity": value}) for value in (2.0, 3.0))
    vary = {"name": ON_TABLE, "low": 0.1, "high": 0.4, "count": 2}
    ranges = [lab.post("/api/tries/sweep", json={"scene": SCENE, "vary": vary | {"count": n}}).json() for n in (2, 3)]
    lab.put(f"/api/tries/{named}", json={"name": "Mine"})
    lab.put(f"/api/tries/sweep/{ranges[0]['id']}", json={"name": "My range"})
    for name in (alone, named, *ranges[1]["tries"]):
        finished(lab, name)
    tries.close()
    shelf, old = kept("tries", SCENE), time.time() - 31 * 86400
    for path in shelf.iterdir():
        os.utime(path, (old, old))
    recent = start(lab, {"gravity": 4.0})  # a new desk opens, and clears the shelf before
    left = {path.stem for path in shelf.iterdir()}
    assert {named, recent, ranges[0]["id"], *ranges[0]["tries"]} <= left
    assert not left & ({alone, ranges[1]["id"], *ranges[1]["tries"]} - set(ranges[0]["tries"]))
    assert [one["name"] for one in lab.get(f"/api/tries?scene={SCENE}").json()["kept"]] == ["My range", "Mine"]


def test_a_try_can_be_taken_along_as_a_scene_for_mujoco(lab: TestClient, tmp_path: Path) -> None:
    import mujoco

    ball = {"id": "ball_1", "kind": "ball", "size_m": [0.02], "pos": [0.0, 0.7, 0.1]}
    name = start(lab, {"added": [ball], "things": {"yellow": {"gone": True}}, "gravity": 3.0})
    finished(lab, name)
    answer = lab.get(f"/api/tries/{name}/scene.zip")
    if answer.status_code == 501:
        pytest.skip("lane move brings the model")
    assert answer.headers["content-disposition"].startswith("attachment")
    with zipfile.ZipFile(io.BytesIO(answer.content)) as packed:
        packed.extractall(tmp_path)
    model = mujoco.MjModel.from_xml_path(str(next(tmp_path.rglob("model.xml"))))
    names = {model.body(k).name for k in range(model.nbody)}
    assert "ball_1" in names and "yellow" not in names and model.opt.gravity[2] == -3.0
    assert next(tmp_path.rglob("LICENCES.txt")).read_text()
    assert json.loads(next(tmp_path.rglob("numbers.json")).read_text())[ON_TABLE] == pytest.approx(0.251, abs=1e-3)


def _packed(pictures: list[bytes]) -> bytes:
    """As the page sends them: how many, how long each is, then all of them."""
    return np.array([len(pictures), *map(len, pictures)], "<u4").tobytes() + b"".join(pictures)


def _jpeg(shade: int, size: tuple[int, int] = (320, 208)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (shade, 40, 40)).save(out, "jpeg")
    return out.getvalue()


def test_the_pictures_of_the_page_become_a_film_with_its_licences(lab: TestClient, tmp_path: Path) -> None:
    name = start(lab, {"gravity": 4.0})
    finished(lab, name)
    body = _packed([_jpeg(10 * k) for k in range(12)])
    answer = lab.post(f"/api/tries/{name}/film", content=body)
    assert answer.status_code == 201, answer.text
    film = lab.get(answer.json()["film"])
    assert film.headers["content-disposition"].startswith("attachment") and film.headers["content-type"] == "video/mp4"
    (tmp_path / "film.mp4").write_bytes(film.content)
    info = media.probe(tmp_path / "film.mp4")
    assert (info["width"], info["height"], len(info["times"])) == (320, 208, 12)
    said = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags", str(tmp_path / "film.mp4")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "real2sim (MIT)" in said


@pytest.mark.parametrize(
    "body", [b"", b"\x01", _packed([b"no picture"]), _packed([_jpeg(1)])[:-9], _packed([_jpeg(1), _jpeg(2, (64, 64))])]
)
def test_what_is_no_film_is_refused(lab: TestClient, body: bytes) -> None:
    name = start(lab, {"gravity": 4.0})
    finished(lab, name)
    answer = lab.post(f"/api/tries/{name}/film", content=body)
    assert answer.status_code == 400 and answer.json()["code"] == "no_film"
    assert lab.get(f"/api/tries/{name}/film.mp4").status_code == 404


def test_only_a_try_with_things_of_its_own_needs_its_own_world(lab: TestClient) -> None:
    ball = {"id": "ball_1", "kind": "ball", "size_m": [0.02], "pos": [0.0, 0.7, 0.1]}
    own = {"added": [ball]}, {"things": {"red": {"gone": True}}}, {"things": {"red": {"scale": 1.2}}}
    for changes, needs in [
        *((change, True) for change in own),
        ({"gravity": 3.0}, False),
        ({"things": {"red": {"mass_kg": 0.1}}}, False),
    ]:
        assert lab.get(f"/api/tries/{start(lab, changes)}").json()["own_world"] is needs


def test_the_scene_as_it_was_is_that_of_its_film_and_tries_are_compared_in_a_room(
    lab: TestClient, truth_domino: Truth
) -> None:
    """The film was computed without the furniture, and so is a try without a change. All others stand in a room that holds things, also the
    unchanged scene that they are compared with."""
    alone = lab.get(f"/api/tries/{start(lab, {})}").json()["id"]
    finished(lab, alone)
    [run] = load_engine("mujoco", truth_domino.load("scene"), truth_domino.load("params"), threads=1).run([{}])
    folder = next(kept("tries").glob(f"*/{alone}"))
    made = Rollout.load(folder / "rollout")
    assert all(np.array_equal(made.pos[i], run.pos[i]) for i in run.pos)
    same = {
        "scene": SCENE,
        "changes": {},
        "vary": {"name": ON_TABLE, "low": 0.1, "high": truth_domino.load("params").get(ON_TABLE), "count": 2},
    }
    swept = lab.post("/api/tries/sweep", json=same).json()
    said = until(lab, f"tries/sweep/{swept['id']}", lambda sweep: sweep["state"] == "done")
    assert said["own"]["id"] == said["tries"][1]["id"] != alone
    in_room = Rollout.load(folder.parent / said["own"]["id"] / "rollout")
    assert (
        "disc" in {name for c in in_room.contacts for name in (c["a"], c["b"])} and "disc" not in in_room.pos
    )  # purple slides against it
    other = lab.get(f"/api/tries/{said['tries'][0]['id']}").json()
    assert other["against"]["original"]["way"] > 0
