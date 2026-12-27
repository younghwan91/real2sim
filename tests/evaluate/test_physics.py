"""evaluate.physics against the synthetic domino: what is right scores zero, and every known mistake moves the numbers that
should see it and no other."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Camera, Poses, Refused, Report, Rollout, call, geom
from real2sim.evaluate import motion as see
from real2sim.evaluate.modules import physics
from real2sim.synth.truth import Truth

INPUTS = ("rollout", "poses", "camera", "assets")
TIMES = {"first_tips_frames", "others_rms_frames", "others_max_frames", "all_rest_frames"}
PLACES = {"rest_rms_share", "rest_max_share", "rest_seen_rms_share"}
HEIGHT = 0.075  # m, of a block

Score = Callable[..., Report]


@pytest.fixture
def score(truth_domino: Truth, tmp_path: Path) -> Score:
    """The report on the true rollout, or on one that a test has changed."""

    def run(change: Callable[[Rollout], None] = lambda rollout: None, **more: Path) -> Report:
        rollout = truth_domino.load("rollout")
        change(rollout)
        inputs = {name: truth_domino.dir(name) for name in INPUTS} | {"rollout": rollout.save(tmp_path / "in")} | more
        return Report.load(call(physics, inputs, tmp_path / "out").outputs["report"])

    return run


def blocks(truth: Truth) -> list[str]:
    return [a.id for a in truth.load("assets").items if a.role == "dynamic"]


def film(truth: Truth) -> see.Motion:
    poses = truth.load("poses")
    return see.film(poses, truth.load("assets"), truth.load("camera"), poses.frames, poses.t)


def late(rollout: Rollout, bodies: list[str], frames: int = 1) -> None:
    """These bodies do everything this many frames later."""
    rows = round(frames / 30 / (rollout.t[1] - rollout.t[0]))
    for i in bodies:
        for table in (rollout.pos, rollout.quat):
            table[i] = np.concatenate([np.repeat(table[i][:1], rows, 0), table[i][:-rows]])


def test_the_true_motion_scores_zero(score: Score) -> None:
    found = score().metrics
    assert found["same_order"] == found["same_arrangement"] == found["starts_within_2_frames"] == 1
    for name in TIMES | PLACES | {"track_rms_px", "track_p95_px", "track_share_of_still"}:
        assert found[name] == pytest.approx(0, abs=0.03), name
    assert found["before_contact_px"] < 0.1 and found["before_contact_deg"] < 0.1
    assert found["overlap_above_1mm_ms"] <= 10


def test_a_scene_that_never_moves_is_the_yardstick(score: Score) -> None:
    found = score().metrics
    assert found["still/track_share_of_still"] == pytest.approx(1)
    assert found["still/same_order"] == found["still/same_arrangement"] == 0
    assert found["still/first_tips_frames"] is None
    assert found["still/rest_rms_share"] > 0.3


@pytest.mark.parametrize(("axis", "degrees"), [("vertical", 45), ("vertical", 90), ("vertical", 180), ("its own", 90)])
def test_a_block_that_ends_turned_shows_in_one_number_only(
    score: Score, truth_domino: Truth, axis: str, degrees: float
) -> None:
    """Turned about the vertical, or by 90 degrees about its long axis: on its narrow side."""

    def turn(rollout: Rollout) -> None:
        rows = rollout.t > rollout.t[-1] - 0.4
        long = geom.quat_to_mat(rollout.quat["green"][-1])[:, 2] if axis == "its own" else np.array([0.0, 0, 1])
        by = geom.rotvec_to_quat(np.radians(degrees) * long)
        rollout.quat["green"][rows] = geom.quat_mul(by, rollout.quat["green"][rows])

    right, found = score().metrics, score(turn).metrics
    assert right["rest_turned_deg"] < 0.1 and found["rest_turned_deg"] == pytest.approx(degrees, abs=0.1)
    for name in PLACES | TIMES | {"track_rms_px"}:
        assert found[name] == pytest.approx(right[name], abs=1e-6), name


def test_a_block_that_stands_1_mm_off_shows_in_the_places_only(score: Score) -> None:
    def move(rollout: Rollout) -> None:
        rollout.pos["green"][:, 0] += 1e-3

    found = score(move).metrics
    assert found["rest_max_share"] == pytest.approx(1e-3 / HEIGHT, rel=0.1)
    assert 0 < found["rest_rms_share"] < found["rest_max_share"]
    assert found["track_p95_px"] > 0.5
    assert found["same_order"] == found["same_arrangement"] == 1
    for name in TIMES:
        assert found[name] == pytest.approx(0, abs=0.03), name


def test_a_fall_that_comes_one_frame_late_shows_in_the_times_only(score: Score, truth_domino: Truth) -> None:
    every = score(lambda rollout: late(rollout, blocks(truth_domino))).metrics
    assert every["first_tips_frames"] == pytest.approx(1, abs=0.05)
    assert every["others_max_frames"] == pytest.approx(0, abs=0.05)
    one = score(lambda rollout: late(rollout, ["green"])).metrics
    assert one["first_tips_frames"] == pytest.approx(0, abs=0.05)
    assert one["others_max_frames"] == pytest.approx(1, abs=0.05)
    assert one["others_rms_frames"] == pytest.approx(1 / np.sqrt(5), abs=0.05)
    for found in (every, one):
        assert found["same_arrangement"] == 1
        assert found["track_rms_px"] > 1
        for name in PLACES:
            assert found[name] == pytest.approx(0, abs=1e-3), name


def test_wrong_friction_passes_by_the_times_and_fails_where_things_rest(score: Score, truth_domino: Truth) -> None:
    more = {
        name: truth_domino.dir(kind) for name, kind in (("scene", "scene"), ("params", "params"), ("prior", "params"))
    }
    report = score(**more)
    found = report.metrics
    assert found["wrong_friction/same_order"] == 1 and found["wrong_friction/others_max_frames"] < 2
    assert found["wrong_friction/rest_rms_share"] > 0.04 or not found["wrong_friction/same_arrangement"]
    assert found["first_guess/others_max_frames"] < 1  # here the first guess is the truth, run by the other engine
    assert not any("is not scored" in note for note in report.notes)


def test_what_is_missing_is_said(score: Score) -> None:
    report = score()
    assert sum("is not scored" in note for note in report.notes) == 2
    assert not any(name.startswith(("first_guess", "wrong_friction", "other_take")) for name in report.metrics)


def test_another_take_is_scored_by_the_same_code(score: Score, truth_domino: Truth, truth_domino_take2: Truth) -> None:
    found = score(other_poses=truth_domino.dir("poses")).metrics
    assert found["other_take/track_rms_px"] == 0 and found["other_take/same_arrangement"] == 1
    found = score(other_poses=truth_domino_take2.dir("poses")).metrics
    assert found["other_take/track_rms_px"] > 1 and found["other_take/rest_max_share"] > 0


def test_a_row_that_falls_by_itself_is_seen_before_the_contact(score: Score) -> None:
    def fall_early(rollout: Rollout) -> None:
        early = np.minimum(np.arange(len(rollout.t)) + 100, len(rollout.t) - 1)
        for table in (rollout.pos, rollout.quat):
            table["purple"] = table["purple"][early]

    found = score(fall_early).metrics
    assert found["before_contact_px"] > 1 and found["before_contact_deg"] > 0.5


def test_refusals(score: Score, truth_domino: Truth, tmp_path: Path) -> None:
    camera: Camera = truth_domino.load("camera")
    no_scale = replace(camera, metric=False, scale_anchor="none").save(tmp_path / "no_scale")
    with pytest.raises(Refused, match="no_scale"):
        score(camera=no_scale)
    moving = replace(camera, T_world_cam=np.repeat(camera.T_world_cam[None], len(camera.t), 0)).save(
        tmp_path / "moving"
    )
    with pytest.raises(Refused, match="moving_camera"):
        score(camera=moving)
    poses: Poses = truth_domino.load("poses")
    for table in (poses.pos, poses.quat, poses.info, poses.state):
        table.pop("green")
    with pytest.raises(Refused, match="missing_body: no motion for green"):
        score(poses=poses.save(tmp_path / "without_green"))


def test_poses_that_skip_the_fall_are_refused(score: Score, truth_domino: Truth, tmp_path: Path) -> None:
    """As `register` hands them out: measured while everything stands and after it lies. A gap of two frames is no reason."""

    def without(first: int, last: int, bodies: list[str]) -> Path:
        poses: Poses = truth_domino.load("poses")
        for i in bodies:
            for table, nothing in ((poses.pos, np.nan), (poses.quat, np.nan), (poses.info, 0), (poses.state, 3)):
                table[i][first : last + 1] = nothing
        return poses.save(tmp_path / f"without_{first}_{last}_{len(bodies)}")

    with pytest.raises(Refused, match="not_tracked: .*purple between frames 5 and 51.*yellow"):
        score(poses=without(6, 50, blocks(truth_domino)))
    green = int(see.passes(film(truth_domino), see.TIPS)[2])
    with pytest.raises(Refused, match="not_tracked: .*green"):
        score(poses=without(green - 1, green + 1, ["green"]))
    found = score(poses=without(green, green + 1, ["green"])).metrics
    assert found["others_max_frames"] < 1 and found["same_order"] == 1
