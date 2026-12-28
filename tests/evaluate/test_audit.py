"""evaluate.audit: an honest result passes, and every short cut that somebody thought of is refused under its own name."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from real2sim.contract import (
    Appearance,
    Assets,
    Clip,
    Frames,
    Masks,
    Material,
    Params,
    Poses,
    Quantity,
    Refused,
    Report,
    Rollout,
    Scene,
    call,
    geom,
    load_engine,
    mesh,
)
from real2sim.evaluate import audit as look_for
from real2sim.evaluate import motion as see
from real2sim.evaluate.modules import audit
from real2sim.synth.truth import Truth

FRAMES = [0, 8]  # the stick arrives at frame 9
Check = Callable[..., Report]


def simulated(scene: Scene, params: Params) -> Rollout:
    return load_engine("mujoco", scene, params).run([{}])[0]


def painted(source: Rollout | Poses, truth: Truth, folder: Path) -> Path:
    """Frames that show the things of `source` as flat outlines on the empty plate: enough to see where they were drawn."""
    camera = truth.load("camera")
    motion = see.film(source, truth.load("assets"), camera, np.arange(len(camera.t)), camera.t)
    empty = look_for._empty(truth.load("appearance"))
    (folder / "images").mkdir(parents=True)
    for k, bodies in enumerate(motion.corners):
        picture = empty.copy()
        for corners in bodies:
            outline = cv2.convexHull(np.round(camera.project(corners)[0]).astype(np.int32))
            cv2.fillConvexPoly(picture, outline, (255, 0, 255))
        cv2.imwrite(str(folder / "images" / f"{k:06d}.png"), picture[..., ::-1])
    return Frames(folder / "images", camera.size, camera.t, "full", renderer="painted").save(folder)


@pytest.fixture(scope="module")
def honest(truth_domino: Truth, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Everything the audit can ask for, made as it should be."""
    kinds = ("scene", "params", "camera", "assets", "poses", "clip", "masks", "appearance")
    rollout, folder = (
        simulated(truth_domino.load("scene"), truth_domino.load("params")),
        tmp_path_factory.mktemp("honest"),
    )
    made = {"rollout": rollout.save(folder / "rollout"), "frames": painted(rollout, truth_domino, folder / "frames")}
    return made | {name: truth_domino.dir(name) for name in kinds} | {"dressed": truth_domino.dir("assets")}


@pytest.fixture
def check(honest: dict[str, Path], tmp_path: Path) -> Check:
    """The report on the honest result with some inputs changed: given as an artifact, or None to leave one out."""

    def run(asked: dict | None = None, **changed) -> Report:
        inputs = {name: path for name, path in honest.items() if changed.get(name, path) is not None}
        for name, value in changed.items():
            if value is not None:
                inputs[name] = value if isinstance(value, Path) else value.save(tmp_path / name)
        settings = {"driver_frames": FRAMES} | (asked or {})
        return Report.load(call(audit, inputs, tmp_path / "out", settings).outputs["report"])

    return run


def test_an_honest_result_passes_every_check(check: Check, truth_domino: Truth) -> None:
    report = check(tracked=truth_domino.dir("poses"))
    found = report.metrics
    assert found["checks_kept"] == 9 and found["checks_left out"] == 1, report.notes
    (left,) = [note for note in report.notes if note.startswith("left out")]
    assert "rollout and tracked poses lie so close" in left  # the true numbers give the true motion again
    assert found["run_again_mm"] == 0 and found["path_changes"] == 0
    assert found["stick/bends_deg"] < 0.01 and found["stick/off_refit_deg"] < 0.1
    assert found["left_in_plate_share"] < 0.06
    assert "sizes: 1 for `block`" in report.notes[0] or "6 for `block`" in report.notes[0]


def test_what_cannot_be_checked_is_said(check: Check) -> None:
    gone = dict.fromkeys(("poses", "clip", "masks", "frames", "appearance", "dressed"))
    report = check({"driver_frames": None}, **gone)
    left = [note.split(":")[0].removeprefix("left out  ") for note in report.notes if note.startswith("left out")]
    assert left == ["driver", "tracker", "pixels", "plate", "picture path", "things"]
    assert report.metrics["checks_kept"] == 4


# --- the motion ------------------------------------------------------------------------------------


def test_tracked_poses_are_no_rollout(check: Check, honest: dict[str, Path], truth_domino: Truth) -> None:
    rollout, poses = Rollout.load(honest["rollout"]), truth_domino.load("poses")
    for body in poses.pos:
        rollout.pos[body], rollout.quat[body] = poses.at(body, rollout.t)
    with pytest.raises(Refused, match=r"short_cut: engine: run again, mujoco@.* mm and .* deg away"):
        check(rollout=rollout)


def test_a_rollout_of_other_numbers_is_refused(check: Check, truth_domino: Truth) -> None:
    params = truth_domino.load("params")
    name = "/pairs/block__support:friction"
    params.values[name] = replace(params.values[name], value=params.get(name) * 1.02)
    with pytest.raises(Refused, match="short_cut: engine: run again"):
        check(rollout=simulated(truth_domino.load("scene"), params))
    with pytest.raises(Refused, match="short_cut: engine: the rollout says it comes from"):
        check(rollout=replace(simulated(truth_domino.load("scene"), params), engine="by_hand@1"))


def speed_of(quat: np.ndarray, t: np.ndarray) -> float:
    """rad/s, mean over the series."""
    return float(geom.quat_angle(quat[1:], quat[:-1]).sum() / (t[-1] - t[0]))


def with_rollout(scene: Scene, truth: Truth) -> dict:
    """A changed scene and the rollout that really follows from it, so that only the change can be found."""
    return {"scene": scene, "rollout": simulated(scene, truth.load("params"))}


def test_a_stick_that_follows_the_contact_is_refused(check: Check, truth_domino: Truth) -> None:
    scene = truth_domino.load("scene")
    late = np.clip(scene.driver_t["stick"] - 0.35, 0, 0.2) / 0.2  # by one degree, once it has touched
    turn = geom.rotvec_to_quat(np.outer(np.radians(late), [0, 0, 1]))
    scene.driver_quat["stick"] = geom.quat_mul(turn, scene.driver_quat["stick"])
    with pytest.raises(Refused, match="short_cut: driver: every sample is within 1 mm"):
        check(**with_rollout(scene, truth_domino))


def test_a_stick_with_another_speed_than_measured_is_refused(check: Check, truth_domino: Truth) -> None:
    """One degree per second less, about the disc's own axis: still one constant turning, but not the one in the clip."""
    scene, true = truth_domino.load("scene"), truth_domino.load("scene")
    t = scene.driver_t["stick"]
    then = 0.15 + (t - 0.15) * (1 - np.radians(1.0) / speed_of(true.driver_quat["stick"], t))
    motion = Rollout(t, {"stick": true.driver_pos["stick"]}, {"stick": true.driver_quat["stick"]})
    scene.driver_pos["stick"], scene.driver_quat["stick"] = motion.at("stick", np.clip(then, t[0], t[-1]))
    with pytest.raises(Refused, match="short_cut: driver: .*refitted to frames 0 to 8"):
        check(**with_rollout(scene, truth_domino))
    assert check(poses=None, **with_rollout(scene, truth_domino)).metrics["stick/bends_deg"] < 0.01


def tracked(truth: Truth, scatter: float, known: float, drift: float = 0.0) -> Poses:
    """The stick as `track.poses` writes it, all in degrees: its yaw scatters about a fixed axis and drifts by so much in a second. A
    picture tells its turn about that axis to `known`, but yaw and pitch of a thin stick only together: alone, each of them seems to be
    known to ten degrees."""
    poses, rng = truth.load("poses"), np.random.default_rng(3)
    yaw = geom.rotvec_to_quat(np.radians(rng.normal(0, scatter, len(poses.t)) + drift * poses.t)[:, None] * [0, 0, 1.0])
    poses.quat["stick"] = geom.quat_mul(yaw, poses.quat["stick"])
    along = geom.quat_to_mat(poses.quat["stick"]) @ np.array([0, 0.59, 0.81])  # pitch and yaw in the stick's own axes
    one = np.radians(known) ** -2 / along[:, 2] ** 2
    poses.info["stick"][:] = 0
    poses.info["stick"][:, 3:, 3:] = one[:, None, None] * along[:, :, None] * along[:, None] + 60 * np.eye(3)
    return poses


def _driver(report: Report) -> str:
    return next(note for note in report.notes if "  driver: " in note)


def test_a_driver_that_was_measured_well_is_kept(check: Check, truth_domino: Truth) -> None:
    report = check(poses=tracked(truth_domino, 0.01, known=0.01))
    assert report.metrics["stick/off_refit_deg"] < 0.2 and _driver(report).startswith("kept")


@pytest.mark.parametrize("scatter, drift", [(0.4, 0.0), (0.01, 0.4)])
def test_a_driver_that_was_measured_badly_is_neither_kept_nor_refused(check, truth_domino, scatter, drift) -> None:
    """Nine frames of a thin stick, each known to 0.2 degrees. They may agree with each other better than that and still drift
    together, which carried on to the end of the clip is more than the limit."""
    said = _driver(check(poses=tracked(truth_domino, scatter, known=0.2, drift=drift)))
    assert said.startswith("left out") and "too little to tell" in said


def test_a_driver_beyond_every_doubt_is_refused(check: Check, truth_domino: Truth) -> None:
    with pytest.raises(Refused, match="short_cut: driver: .*refitted to frames 0 to 8"):
        check(poses=tracked(truth_domino, 0.01, known=0.2, drift=12.0))


@pytest.mark.parametrize("trick", ["lean", "speed"])
def test_a_start_used_as_a_timer_is_refused(check: Check, truth_domino: Truth, trick: str) -> None:
    scene = truth_domino.load("scene")
    if trick == "lean":
        scene.quat0["green"] = geom.quat_mul(geom.rotvec_to_quat(np.radians([0, 3, 0])), scene.quat0["green"])
    else:
        scene.linvel0["green"] = np.array([-0.02, 0, 0])
    with pytest.raises(
        Refused, match="start: " + ("with the driver parked" if trick == "lean" else "green starts with")
    ):
        check(**with_rollout(scene, truth_domino))


def test_a_body_that_moves_from_the_start_in_the_clip_may_have_a_speed(
    truth_slide_bounce: Truth, tmp_path: Path
) -> None:
    names = ("scene", "params", "camera", "assets", "poses")
    inputs = {name: truth_slide_bounce.dir(name) for name in names}
    inputs["rollout"] = simulated(truth_slide_bounce.load("scene"), truth_slide_bounce.load("params")).save(
        tmp_path / "r"
    )
    report = Report.load(call(audit, inputs, tmp_path / "out", {"driver_frames": FRAMES}).outputs["report"])
    assert "left out  start: ball, box moves from the first frame on in the clip, whatever drives it" in report.notes
    assert "kept  driver: nothing drives this scene" in report.notes


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("</worldbody>", '</worldbody><equality><weld body1="red" body2="pink"/></equality>', "<equality>, <weld>"),
        ('<body name="red"', '<body name="red" gravcomp="1"', "body gravcomp"),
        ("<worldbody>", '<option gravity="0 0 -5"/><worldbody>', "<option>"),
    ],
)
def test_a_scene_file_that_holds_more_than_shapes_is_refused(
    truth_domino: Truth, tmp_path: Path, old: str, new: str, said: str
) -> None:
    truth_domino.load("scene").save(tmp_path / "scene")
    scene = Scene.load(tmp_path / "scene")
    assert look_for.only_geometry(scene).kept
    text = scene.xml.read_text()
    assert old in text
    scene.xml.write_text(text.replace(old, new))
    found = look_for.only_geometry(scene)
    assert not found.kept and found.said == f"scene.xml holds {said}"


# --- the numbers -----------------------------------------------------------------------------------


def test_a_prediction_with_the_offsets_of_another_take_is_refused(check: Check, truth_domino: Truth) -> None:
    predicted = {"take": "predicted", "exam": 1}
    params = truth_domino.load("params")
    fitted = truth_domino.load("params")
    fitted.values["/objects/green:dx"] = Quantity(
        0.0002, "m", 1e-4, -0.01, 0.01, "estimated", "a fit of the first take"
    )
    assert "score 1 of at most 3 on this take" in " ".join(check(predicted, fitted=fitted).notes)
    with pytest.raises(Refused, match="short_cut: params: these belong to the take .*: /objects/green:dx"):
        check(predicted, params=fitted, rollout=simulated(truth_domino.load("scene"), fitted), fitted=fitted)
    name = "/pairs/block__block:friction"
    params.values[name] = replace(params.values[name], value=params.get(name) * 1.2)
    with pytest.raises(Refused, match="short_cut: params: not the fitted values: /pairs/block__block:friction"):
        check(predicted, params=params, rollout=simulated(truth_domino.load("scene"), params), fitted=fitted)
    assert check({"take": "fitted"}, params=fitted, rollout=simulated(truth_domino.load("scene"), fitted))


def test_a_fourth_exam_is_refused(check: Check) -> None:
    with pytest.raises(Refused, match="short_cut: exam: score 4 of at most 3"):
        check({"take": "predicted", "exam": 4})
    assert "not counted as an exam" in " ".join(check({"take": "predicted"}).notes)


# --- the picture -----------------------------------------------------------------------------------


def test_frames_that_show_the_tracked_poses_are_refused(check: Check, truth_domino: Truth, tmp_path: Path) -> None:
    """With another friction the rollout ends beside the true motion. Its own frames say so, those of the true motion do not."""
    params, name = truth_domino.load("params"), "/pairs/block__block:friction"
    params.values[name] = replace(params.values[name], value=params.get(name) * 2)
    rollout = simulated(truth_domino.load("scene"), params)
    drawn = painted(rollout, truth_domino, tmp_path / "drawn")
    honest = check(params=params, rollout=rollout, frames=drawn).metrics["pixels_with_rollout_share"]
    assert honest > 0.95
    stolen = painted(truth_domino.load("poses"), truth_domino, tmp_path / "stolen")
    with pytest.raises(Refused, match="short_cut: pixels: where rollout and tracked poses differ, [0-9]% of the drawn"):
        check(params=params, rollout=rollout, frames=stolen)


def test_outlines_side_by_side_leave_the_question_open(truth_domino: Truth, tmp_path: Path) -> None:
    """What a drawing shows within two pixels of an edge is its blur: two motions that differ by less look the same in it."""
    camera, assets, look = (truth_domino.load(name) for name in ("camera", "assets", "appearance"))
    rows, beside = np.arange(len(camera.t)), truth_domino.load("poses")
    frames = Frames.load(painted(truth_domino.load("poses"), truth_domino, tmp_path / "drawn"))
    drawn = see.film(truth_domino.load("poses"), assets, camera, rows, camera.t)
    said = []
    for mm in (1.0, 8.0):
        beside.pos = {body: pos + [1e-3 * mm, 0, 0] for body, pos in truth_domino.load("poses").pos.items()}
        said.append(
            look_for.drawn_where_simulated(frames, rows, look, see.film(beside, assets, camera, rows, camera.t), drawn)
        )
    assert said[0].kept is None and "could show either" in said[0].said
    assert said[1].kept is False and said[1].numbers["pixels_with_rollout_share"] < 0.05


def test_things_that_the_tracker_finds_elsewhere_are_refused(check: Check, truth_domino: Truth) -> None:
    beside = truth_domino.load("poses")
    beside.pos = {body: rows + [0.0, 0.005, 0.0] for body, rows in beside.pos.items()}
    with pytest.raises(Refused, match=r"short_cut: tracker: the tracker finds the drawn things .* px \(median\)"):
        check(tracked=beside)


@pytest.mark.parametrize("share", [1.0, 0.3])
def test_a_block_or_a_tint_left_in_the_plate_is_refused(check: Check, truth_domino: Truth, share: float) -> None:
    look: Appearance = truth_domino.load("appearance")
    clip: Clip = truth_domino.load("clip")
    masks: Masks = truth_domino.load("masks")
    there = masks.mask("red")[-1]
    frame = look.camera.to_linear(clip.read(len(clip) - 1)[0] / 255)
    look.plate = look.plate.copy()
    look.plate[there] = (1 - share) * look.plate[there] + share * frame[there]
    with pytest.raises(Refused, match="short_cut: plate: with everything hidden, .* of the colour of red is left"):
        check(appearance=look)


def test_things_in_the_colour_of_the_background_are_not_judged(truth_domino: Truth) -> None:
    clip: Clip = truth_domino.load("clip")
    look: Appearance = truth_domino.load("appearance")
    look.plate = np.repeat(look.plate.mean(-1, keepdims=True), 3, -1)

    class Grey:
        def read(self, start: int, stop: int) -> np.ndarray:
            return np.repeat(clip.read(start, stop).mean(-1, keepdims=True), 3, -1).astype(np.uint8)

    found = look_for.nothing_left(look, Grey(), truth_domino.load("masks"))
    assert (
        found.kept is None and "purple, blue, green, pink, red, yellow cannot be told from the background" in found.said
    )


def test_a_picture_path_that_changes_real_frames_is_refused(check: Check, monkeypatch: pytest.MonkeyPatch) -> None:
    real = look_for.finish
    monkeypatch.setattr(look_for, "finish", lambda *args: np.clip(real(*args) * 1.004, 0, 1))
    with pytest.raises(Refused, match="picture path: .* pixels of three real frames change"):
        check()


def test_more_than_three_gains_from_the_other_take_are_refused(check: Check, truth_domino: Truth) -> None:
    before: Appearance = truth_domino.load("appearance")
    gains = np.array([0.98, 1.02, 1.05])
    camera = replace(before.camera, gain=[float(a * b) for a, b in zip(before.camera.gain, gains)])
    honest = replace(before, plate=(before.plate * gains).astype(before.plate.dtype), camera=camera)
    predicted = {"take": "predicted", "exam": 1}
    assert "three gains and nothing else: [0.98, 1.02, 1.05]" in " ".join(check(predicted, regained=honest).notes)

    patched = honest.plate.copy()
    patched[:20, :20] *= 1.1
    for change, said in (
        ({"materials": before.materials | {"support": Material([0.5, 0.5, 0.5])}}, "materials or lights"),
        ({"plate": patched}, "the plate beside the three gains"),
        ({"camera": replace(camera, psf_px=camera.psf_px + 0.2)}, "the camera beside its gain"),
    ):
        with pytest.raises(Refused, match=f"short_cut: colour gains: changed: {said}"):
            check(predicted, regained=replace(honest, **change))


def test_things_drawn_elsewhere_than_simulated_are_refused(check: Check, truth_domino: Truth, tmp_path: Path) -> None:
    def dressed(name: str, change: Callable[[Assets], None]) -> Path:
        truth_domino.load("assets").save(tmp_path / name)
        assets = Assets.load(tmp_path / name)
        change(assets)
        return assets.save(tmp_path / f"{name}_changed")

    def moved(body: str, by: list[float]) -> Callable[[Assets], None]:
        def change(assets: Assets) -> None:
            file = assets.visual_path(body)
            mesh.write_obj(file, mesh.read_obj(file).moved(by))

        return change

    def ending(side: int, by: float) -> Callable[[Assets], None]:
        """The stick with one end elsewhere, the one that touches (1) or the one on the turntable (-1); the rest stays."""

        def change(assets: Assets) -> None:
            file = assets.visual_path("stick")
            stick = mesh.read_obj(file)
            along = side * stick.vertices[:, 0]
            stick.vertices[along > 0.9 * along.max(), 0] += side * by
            mesh.write_obj(file, stick)

        return change

    def heavier(assets: Assets) -> None:
        assets.items[0] = replace(assets.items[0], volume=2 * assets.items[0].volume)

    def painted(assets: Assets) -> None:
        """Another method and no texture, and a background thing that is not drawn: all that is allowed."""
        assets.items[0] = replace(assets.items[0], method="dressed", texture=None)
        assets.items = [a for a in assets.items if a.role != "background"]

    assert check(dressed=dressed("painted", painted)).metrics["green/drawn_beyond_mm"] < 0.1
    assert check(dressed=dressed("hidden", ending(-1, -0.015)))  # an end under tape, which touches nothing
    with pytest.raises(Refused, match=r"things: changed: purple \(volume\)"):
        check(dressed=dressed("heavier", heavier))
    with pytest.raises(Refused, match=r"things: changed: green \(drawn 5.0 mm beside its simulated shape\)"):
        check(dressed=dressed("moved", moved("green", [0.005, 0, 0])))
    with pytest.raises(Refused, match=r"things: changed: stick \(drawn .* mm away from purple when they first touch\)"):
        check(dressed=dressed("stick", moved("stick", [-0.011, 0, 0])))
    with pytest.raises(Refused, match=r"things: changed: stick \(drawn .* mm away from purple when they first touch\)"):
        check(dressed=dressed("shorter", ending(1, -0.008)))
    with pytest.raises(Refused, match=r"things: changed: stick \(drawn .* mm inside purple when they first touch\)"):
        check(dressed=dressed("longer", ending(1, 0.008)))


@pytest.mark.parametrize("role", ["static", "dynamic"])
def test_what_stands_still_may_be_drawn_larger_than_it_is_simulated(
    truth_stack_push: Truth, tmp_path: Path, role: str
) -> None:
    """Like a pillow beside the scene, whose slabs lie inside of its cloth. What falls may not."""
    truth_stack_push.load("assets").save(tmp_path / "dressed")
    assets, dressed = truth_stack_push.load("assets"), Assets.load(tmp_path / "dressed")
    for its in (assets, dressed):
        its.items = [replace(a, role=role) if a.id == "can" else a for a in its.items]
    shape = mesh.read_obj(dressed.visual_path("can"))
    mesh.write_obj(dressed.visual_path("can"), replace(shape, vertices=1.1 * shape.vertices))
    assert look_for.only_looks(assets, dressed, truth_stack_push.load("rollout")).kept is (role == "static")


def test_a_hull_that_the_dress_wrote_over_is_refused(truth_stack_push: Truth, tmp_path: Path) -> None:
    truth_stack_push.load("assets").save(tmp_path / "dressed")
    assets, dressed = truth_stack_push.load("assets"), Assets.load(tmp_path / "dressed")
    rollout = truth_stack_push.load("rollout")
    assert look_for.only_looks(assets, dressed, rollout).kept
    file = Path(dressed.meshes) / assets.get("bracket").collision[0].mesh
    mesh.write_obj(file, mesh.read_obj(file).moved([0, 0, 0.0004]))
    found = look_for.only_looks(assets, dressed, rollout)
    assert not found.kept and "bracket (collision mesh bracket_0.obj)" in found.said
