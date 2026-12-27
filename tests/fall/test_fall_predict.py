"""The draws, the first state of each, and the module around the runs. The engine is not in here: a run is made by hand."""

import hashlib
import inspect
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from real2sim.contract import (
    Asset,
    Assets,
    Clip,
    Masks,
    ObjectInfo,
    Params,
    Poses,
    Quantity,
    Refused,
    Report,
    Rollout,
    Shape,
    Soft,
    call,
    media,
    mesh,
)
from real2sim.fall import modules, predict, steps


def drawn(outline):
    picture = Image.new("1", (1280, 720))
    ImageDraw.Draw(picture).polygon([(x - 0.5, y - 0.5) for x, y in outline], fill=1)
    return np.array(picture)


def number(value, sigma, log=False):
    return Quantity(value, "1", sigma, 1e-3, 1e6, "estimated", "test", log=log)


PARAMS = Params({"/pairs/cotton__felt:friction": number(0.4, 0.5, True), "/objects/ball:density": number(366.0, 0.0)})
START = {"place": [0.004, 0.015, 0.004], "spin": [0.4, 0.3, 0.2]}
TABLE = {
    "names": ["/materials/pillow:young", "/objects/pillow:fluffed"], "fixed": {"/materials/pillow:loss": 0.47},
    "sets": {
        "layer": [[1000.0 + k, 0.01 * k] for k in range(6)], "even": [[700.0 + k, 0.0] for k in range(6)],
        "layer_only": [[1100.0, 0.01 * k] for k in range(3)], "middle": [[1100.0, 0.02], [720.0, 0.0]],
    },
}  # fmt: skip


def test_the_first_draw_is_the_best_guess_and_the_seed_decides_the_rest():
    a, b = (predict.draws(PARAMS, START, ["ball"], (31.6, 1.4), 40, 7) for _ in range(2))
    assert json.dumps(a) == json.dumps(b)
    assert (a[0]["set"], a[0]["litres_more"], a[0]["values"]) == ("best", 0, {"/pairs/cotton__felt:friction": 0.4})
    assert not np.any(a[0]["start"]["ball"]["place"])
    more = np.array([d["litres_more"] for d in a[1:]])
    assert len(more) == 40
    assert abs(more.mean()) < 0.3
    assert 1.1 < more.std() < 1.6
    friction = np.log([d["values"]["/pairs/cotton__felt:friction"] / 0.4 for d in a[1:]])
    assert 0.4 < friction.std() < 0.6
    assert "/objects/ball:density" not in a[1]["values"]  # nobody doubts it


def test_numbers_drawn_elsewhere_stand_for_every_pillow():
    middle, rows = predict.material(TABLE, {"layer": 2, "even": 1, "layer_only": 3}, ["pillow", "pillow_right"])
    assert middle["/objects/pillow_right:fluffed"] == middle["/objects/pillow:fluffed"] == 0.02
    assert [r["set"] for r in rows] == ["layer", "layer", "even", "layer_only", "layer_only", "layer_only"]
    drawn = predict.draws(PARAMS, START, ["ball"], (31.6, 1.4), len(rows), 0, middle, rows)
    assert drawn[0]["values"]["/materials/pillow:young"] == 1100
    assert [d["values"]["/materials/pillow:young"] for d in drawn[1:4]] == [1000, 1001, 700]
    assert drawn[1]["litres_more"] != 0
    for d in drawn[4:]:  # only the loose top differs
        assert d["litres_more"] == 0
        assert d["values"]["/pairs/cotton__felt:friction"] == 0.4
        assert not np.any(d["start"]["ball"]["place"])
    with pytest.raises(Refused, match="too_few_draws"):
        predict.material(TABLE, {"layer": 7}, ["pillow"])


def test_a_fuller_pillow_moves_everything_together(scene):
    by_litre = {"place/ball": np.array([0, 0, 0.006]), "speed/ball": np.zeros(3), "turn/ball": np.zeros(3)}
    draw = {"litres_more": 2.0, "start": {"ball": {"place": [0.001, 0, 0]}}, "values": {}}
    begun = predict.begin(scene, draw, by_litre)
    np.testing.assert_allclose(begun.pos0["ball"], [0.001, 0, 0.412])
    np.testing.assert_allclose(scene.pos0["ball"], [0, 0, 0.4])


@pytest.fixture
def around(two_pillows, camera, tmp_path):
    """The inputs of `fall.predict` on disk."""
    camera.save(tmp_path / "camera")
    frames, things = np.arange(3), {i: np.tile(x, (3, 1)) for i, x in two_pillows.pos0.items()}
    turns = {i: np.tile([1.0, 0, 0, 0], (3, 1)) for i in things}
    known = {i: np.tile(np.eye(6), (3, 1, 1)) for i in things}
    state = {i: np.zeros(3, int) for i in things}
    Poses(frames, frames / 30, things, turns, info=known, state=state, metric=True, readout_s=0.0305).save(
        tmp_path / "poses"
    )
    np.savez(tmp_path / "poses" / "by_litre.npz", litres=[31.7, 1.4], **{"place/ball": np.array([0, 0, 0.006])})
    PARAMS.save(tmp_path / "params")
    middle, rows = predict.material(TABLE, {"layer": 3, "even": 1}, ["pillow"])
    values = {n: Quantity(x, "", 0.0, x, x, "estimated", "test") for n, x in middle.items()}
    Params(values, {"draws": rows, "sha256": "ef" * 32}).save(tmp_path / "material")
    two_pillows.save(tmp_path / "scene")
    return {k: tmp_path / k for k in ("scene", "params", "camera", "poses", "material")}


def like(real, fake):
    """`fake`, but it takes only what `real` would take."""

    def called(*args, **named):
        inspect.signature(real).bind(*args, **named)
        return fake(*args, **named)

    return called


@pytest.fixture
def without_an_engine(monkeypatch):
    """The module with a run made by hand in the place of the engine's."""

    def put(run):
        plain = lambda scene, params, settings, dt: ({n: q.value for n, q in params.values.items()}, dt, {})
        nothing = lambda scene, values, settings, settle: ({}, 0.0)
        for name, fake in (("numbers", plain), ("at_rest", nothing), ("run", run)):
            monkeypatch.setattr(steps, name, like(getattr(steps, name), fake))
        monkeypatch.setattr(modules, "_in_parallel", lambda work, tasks, at_once, within: [work(*t) for t in tasks])
        monkeypatch.setattr(modules, "_library", lambda: "ab" * 32)

    return put


WANT = {
    "flies_until": 2.95, "schedule": [[3.4, 1 / 240], [5.0, 1 / 60]], "frames": [95, 239], "start": START, "halved_until": 3.2, "alone_until": 4.0,
    "library_sha256": "ab" * 32,
}  # fmt: skip


def test_the_module_runs_every_draw_and_tells_what_they_do(around, by_hand, tmp_path, without_an_engine):
    seen = []

    def run(scene, values, settings, found, schedule, whole=False):
        seen.append((values["/materials/pillow:young"], scene.pos0["ball"][2], scene.t0, schedule))
        if values["/materials/pillow:young"] == 1001:
            raise RuntimeError("the solver diverged at 3.1 s")
        return by_hand(scene, scene.t0)

    without_an_engine(run)
    with pytest.raises(Refused, match="other_library"):
        call(modules.predict, around, tmp_path / "out", WANT | {"library_sha256": "cd" * 32})
    assert not seen  # it costs nothing
    call(modules.predict, around, tmp_path / "out", WANT)
    # the best one three times: with half the steps, and with nothing that falls on the pillows
    assert [x[0] for x in seen] == [1100, 1100, 1100, 1000, 1001, 1002, 700]
    assert seen[1][3] == [[3.2, 1 / 480], [3.2, 1 / 120]]
    assert seen[2][3] == [[3.4, 1 / 240], [4.0, 1 / 60]]
    assert all(x[2] == 2.95 for x in seen)
    assert len({x[1] for x in seen}) == 5
    report = Report.load(tmp_path / "out" / "report")
    kept = json.loads((tmp_path / "out" / "report" / "runs.json").read_text())
    assert [r["draw"]["set"] for r in kept["runs"]] == ["best", "layer", "layer", "layer", "even"]
    assert "diverged" in kept["runs"][2]["gave_up"]
    assert kept["table"]["ball:touch_frame"]["layer"]["runs"] == 2
    assert kept["runs"][0]["halved"]["ball:deepest_m"] == kept["runs"][0]["told"]["numbers"]["ball:deepest_m"]
    assert set(kept["runs"][1]["told"]["outlines"]["block"]) == {"95", "239"}
    assert report.metrics["block:lies_flat"] == 1
    assert "1 gave up" in report.notes[0]
    ways = np.load(tmp_path / "out" / "report" / "ways.npz")
    assert ways["0/pos/ball"].shape == (len(ways["0/t"]), 3)
    assert "2/t" not in ways
    assert Rollout.load(tmp_path / "out" / "rollout").check() == []


def test_a_prediction_is_one_file_that_can_be_scored_alone(around, camera, by_hand, tmp_path, without_an_engine):
    """A pillow that holds more lets the ball rest farther to the right, and the seal says that the litres did it. From the fullest ones the
    ball rolls off, and where it is then is not in the file."""

    def run(scene, values, settings, found, schedule, whole=False):
        roll, moved, note = by_hand(scene, scene.t0)
        fallen = 9.81 * 0.05**2 / 2  # since the scene began
        litres = (scene.pos0["ball"][2] + fallen - 0.4) / 0.006  # nothing else lifts the ball
        roll.pos["ball"][:, 0] += np.linspace(0, 0.02 * litres, len(roll.t))
        if litres > 1.5:
            note = note | {
                "carried_by": note["carried_by"] | {"ball": []},
                "left": {"ball": True, "block": False},
                "last_touch_s": {"ball": 3.72},
            }
        return roll, moved, note

    without_an_engine(run)
    middle, rows = predict.material(
        TABLE | {"sets": TABLE["sets"] | {"layer": TABLE["sets"]["layer"] * 6}}, {"layer": 30, "even": 6}, ["pillow"]
    )
    values = {n: Quantity(x, "", 0.0, x, x, "estimated", "test") for n, x in middle.items()}
    Params(values, {"draws": rows, "sha256": "ef" * 32}).save(around["material"])
    call(modules.predict, around, tmp_path / "out", WANT | {"start": {"spin": [0.1, 0.1, 0.1]}})
    media.write_video(tmp_path / "cut.mp4", np.full((88, 72, 128, 3), 128, np.uint8), 30.0)
    Clip(tmp_path / "cut.mp4", t=np.arange(88) / 30, source={"url": "test"}).save(tmp_path / "clip")
    inputs = around | {"report": tmp_path / "out" / "report", "clip": tmp_path / "clip"}
    said = {"title": "A test", "what": ["Said before it is seen."], "may_go_wrong": ["Everything."]}
    job = call(modules.seal, inputs, tmp_path / "seal", said | {"made_of": {"code that ran": "12" * 32}})
    raw = (tmp_path / "seal" / "report" / "prediction.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == job.notes["sha256"]
    told = json.loads(raw)
    ball = told["answers"]["ball"]
    assert ball["touch_frame"]["all"]["runs"] == 36
    assert ball["deepest_m"]["layer"]["median"] == pytest.approx(0.04, abs=0.006)
    assert set(told["outlines"]["block"]["239"]) == {str(n) for n in range(37)}
    gone = {str(n) for n, r in enumerate(told["runs"]) if r["did"]["ball:fallen_off"]}
    assert 2 <= len(gone) <= 8
    assert set(told["outlines"]["ball"]["239"]) == {str(n) for n in range(37)} - gone
    assert set(told["outlines"]["ball"]["95"]) == {str(n) for n in range(37)}
    assert (told["way"]["ball"]["110"]["runs"], told["way"]["ball"]["239"]["runs"]) == (36, 36 - len(gone))
    assert ball["fallen_off"]["all"]["share"] == pytest.approx(len(gone) / 36, abs=1e-3)
    assert ball["leaves_frame"]["all"]["median"] == pytest.approx(3.72 * 30, abs=0.5)
    low, _, middle, _, high = told["way"]["ball"]["239"]["x"]
    assert high - low > 40
    assert middle == pytest.approx(ball["rest_px_x"]["all"]["median"], abs=1)
    begins = camera.project(np.array([[-0.25, 0.7, 0.4]]))[0][0, 0]
    assert told["way"]["ball"]["88"]["x"][2] == pytest.approx(begins, abs=2)  # the frame after the last one seen
    assert told["free_fall"]["ball"]["87"][0] == pytest.approx(begins, abs=1)
    rows = [told["free_fall"]["ball"][str(f)][1] for f in range(87, 95)]
    assert np.all(np.diff(rows, 2) > 0)  # ever faster
    assert told["shares"]["ball"]["rest_px_x"]["litres"] > 0.9
    assert told["shares"]["ball"]["deepest_m"] is None  # there is no spread
    assert told["half_the_steps"]["ball:deepest_m"][0] == told["half_the_steps"]["ball:deepest_m"][1]
    assert told["pillows_alone_down_px"]["left"]["95"] > 3
    down = told["crests_down"]["left"]
    assert 3 < down["95"]["all"]["median"] < 12
    assert abs(down["239"]["all"]["median"]) < 0.5
    assert down["95"]["layer"]["runs"] == 30
    assert "crest_down_px" not in told["answers"]["left"]
    assert (told["last_frame_seen"], told["made_of"]["table of draws"]) == (87, "ef" * 32)
    assert len(told["made_of"]["scene (input)"]) == 64
    assert told["made_of"]["code that ran"] == "12" * 32
    text = (tmp_path / "seal" / "report" / "prediction.md").read_text()
    assert "Said before it is seen." in text
    assert "None" not in text
    assert "nan" not in text
    assert media.read_image(tmp_path / "seal" / "report" / "prediction.png").shape[1] == 1600

    # the film shows what run 3 has done
    frames = np.arange(85, 240)
    shown = {
        i: np.stack([drawn(told["outlines"][i]["95" if f < 130 else "239"]["3"]) for f in frames])
        for i in ("ball", "block")
    }
    objects = [ObjectInfo(i, i, "dynamic") for i in shown]
    Masks(objects, (1280, 720), frames, {i: Masks.pack(m) for i, m in shown.items()}).save(tmp_path / "masks")
    inputs = {"sealed": tmp_path / "seal" / "report", "masks": tmp_path / "masks"}
    with pytest.raises(Refused, match="not_the_sealed_file"):
        call(modules.score, inputs, tmp_path / "scored", {"sha256": "00" * 32})
    call(modules.score, inputs, tmp_path / "scored", {"sha256": job.notes["sha256"]})
    scored = Report.load(tmp_path / "scored" / "report").metrics
    assert scored["ball:overlap_239/most"] > 0.95
    assert scored["ball:rest_px_x/film"] == pytest.approx(told["runs"][3]["did"]["ball:rest_px_x"], abs=1.5)


def _work(x):
    import os
    import time

    if x == 2:
        os._exit(3)  # as a crash of the engine does
    if x == 3:
        time.sleep(60)
    return {"x": x, "threads": os.environ["OMP_NUM_THREADS"]}


def test_a_run_that_hangs_or_dies_does_not_cost_the_others():
    did = modules._in_parallel(_work, [(k,) for k in range(5)], 5, 6.0)
    assert [d.get("x") for d in did] == [0, 1, None, None, 4]
    assert did[0]["threads"] == "1"
    assert "not done" in did[2]["gave_up"]


@pytest.fixture
def cushion(tmp_path):
    """The smallest thing with a filling and a loose cover: one cell inside of four triangles, and a ball."""
    corners = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    (tmp_path / "meshes").mkdir()
    middle, whole = corners.mean(0), np.arange(4)
    skin = mesh.Mesh(corners - middle, faces, np.zeros((4, 3, 2)))
    mesh.write_obj(tmp_path / "meshes" / "pillow.obj", skin)
    mesh.write_obj(tmp_path / "meshes" / "ball.obj", mesh.sphere(0.0335, 60))
    soft = Soft("solid", 3e-4, "pillow", cover="loose")
    inner = (corners - middle) * 0.9
    volume = float(mesh.sizes(inner, whole[None]).sum())
    pillow = Asset("pillow", "dynamic", [], "pillow.obj", volume, [1.0] * 3, surface="cotton", soft=soft)
    ball = Asset("ball", "dynamic", [Shape("sphere", [0.0335])], "ball.obj", 1.6e-4, [6e-4] * 3, surface="felt")
    made = Assets(
        [pillow, ball], tmp_path / "meshes", True, 0.02, nodes={"pillow": inner}, cells={"pillow": whole[None]},
        follow_nodes={"pillow": np.tile(whole, (4, 1))}, follow_weights={"pillow": np.eye(4)}, cover_nodes={"pillow": corners - middle},
        cover_faces={"pillow": faces},
    )  # fmt: skip
    return made.save(tmp_path / "assets")


def test_the_module_hands_on_what_was_drawn_and_from_where(cushion, tmp_path):
    said = {
        "holds_for": {"engine": "superdex@1.2.0"},
        "from": "another clip",
        "file": "draws-9.json",
        "sha256": "ab" * 32,
    }
    Params({}, TABLE | said).save(tmp_path / "table")
    inputs = {"assets": cushion, "table": tmp_path / "table"}
    call(modules.material, inputs, tmp_path / "out", {"take": {"layer": 3, "layer_only": 1}})
    got = Params.load(tmp_path / "out" / "params")
    assert got.values["/materials/pillow:young"].value == 1100
    assert got.values["/materials/pillow:young"].engine == "superdex"
    assert [r["set"] for r in got.fit["draws"]] == ["layer"] * 3 + ["layer_only"]
    assert got.fit["sha256"] == "ab" * 32
    Params({}, {"names": []}).save(tmp_path / "poor")
    with pytest.raises(Refused, match="no_material"):
        call(modules.material, inputs | {"table": tmp_path / "poor"}, tmp_path / "out", {"take": {"layer": 1}})
