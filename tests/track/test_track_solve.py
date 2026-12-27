"""The parts of `solve` that a single frame cannot show: what is known about the ends of a clip and about its shutter."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Clip, Poses, Refused, geom
from real2sim.track.modules import shutter_of
from real2sim.track.series import Crew
from real2sim.track.shot import Shutter
from real2sim.track.solve import _pick, _start, laid, quiet_end, scene_of, solve, still

UPRIGHT = np.array([1.0, 0, 0, 0])


@pytest.fixture(scope="module")
def scene(truth_domino):
    return scene_of(*(truth_domino.load(k) for k in ("clip", "masks", "camera", "assets")))


def test_the_quiet_end_begins_after_the_last_motion(scene, truth_domino):
    poses = truth_domino.load("poses")
    ids = [i for i in scene.forms if np.isfinite(poses.pos[i][-1, 0])]
    moving = [f for f in range(1, len(poses.frames)) for i in ids
              if np.linalg.norm(poses.pos[i][f] - poses.pos[i][f - 1]) > 1e-3
              or geom.quat_angle(poses.quat[i][f], poses.quat[i][f - 1]) > 0.02]  # fmt: skip
    first, last = quiet_end(Crew(scene, 1), ids, (0, 8)) or (len(poses.frames), len(poses.frames) - 1)
    assert last == len(poses.frames) - 1 and first > max(moving) - 2


def test_a_frame_the_start_does_not_know_has_no_poses():
    pos, quat = np.zeros((3, 3)), np.tile(UPRIGHT, (3, 1))
    start = Poses(
        np.arange(3),
        np.arange(3) / 30,
        {"a": pos},
        {"a": quat},
        {"a": np.zeros((3, 6, 6))},
        {"a": np.zeros(3, int)},
        metric=True,
    )
    assert set(_pick(start, ["a"], 2)) == {"a"} and _pick(start, ["a"], 59) == {}


def test_the_shutter_is_given_or_refused():
    silent, knows = (
        Clip("a.mp4", (64, 36), np.arange(3) / 30, exposure_s=e, readout_s=r) for e, r in ((None, None), (0.02, 0.01))
    )
    assert shutter_of(silent, 0.015, 0.0) == Shutter(0.015, 0.0)
    assert shutter_of(knows, None, None) == Shutter(0.02, 0.01) and shutter_of(knows, 0.015, None) == Shutter(
        0.015, 0.01
    )
    for given in ((None, None), (0.015, None), (None, 0.03)):
        with pytest.raises(Refused) as refused:
            shutter_of(silent, *given)
        assert refused.value.code == "no_shutter"


def _shaken(pose, rng, mm: float, rad: float):
    pos, quat = pose
    return pos + rng.normal(0, 1e-3 * mm, 3), geom.quat_mul(geom.rotvec_to_quat(rng.normal(0, rad, 3)), quat)


def _off(assets, camera, i, pose, true) -> tuple[float, float]:
    """mm across the ray and degrees; a box looks the same after half a turn."""
    off, ray = pose[0] - true[0], true[0] - camera.T(0)[:3, 3]
    turns = geom.box_turns(np.array(assets.get(i).collision[0].size))
    angle = min(geom.quat_angle(geom.quat_mul(pose[1], turn), true[1]) for turn in turns)
    return 1e3 * float(np.linalg.norm(off - off @ ray / (ray @ ray) * ray)), float(np.degrees(angle))


def test_resting_blocks_are_found_from_a_start_that_is_off(scene, truth_domino):
    poses, assets, last = truth_domino.load("poses"), truth_domino.load("assets"), len(scene.frames) - 1
    true, rng = _pick(poses, list(scene.forms), last), np.random.default_rng(0)
    start = {i: _shaken(pose, rng, 1.0, 0.01) for i, pose in true.items()}
    found = still(Crew(scene, 1), _start(start), (last - 5, last), Shutter(0.015, 0.030))
    for i, one in found.look.items():
        mm, deg = _off(assets, scene.camera, i, one.pose, true[i])
        # 0.48 mm at worst (pink) with the old synthetic truth, 0.48 and 0.51 on two computers with that of the new contact rule
        assert mm < 0.6 and deg < 1.7, i


@pytest.mark.slow
def test_a_block_that_the_track_left_on_an_edge_is_laid_flat(scene, truth_domino):
    """Rolled by 45 degrees about its long side, it fills nearly the same place in the picture."""
    poses, assets, last = truth_domino.load("poses"), truth_domino.load("assets"), len(scene.frames) - 1
    true = _pick(poses, list(scene.forms), last)
    lies = [i for i, (_, quat) in true.items() if np.abs(geom.quat_to_mat(quat)[2]).max() > 0.9999]
    if not lies:
        pytest.skip("no block lies flat at the end of this clip")
    i, (pos, quat) = lies[0], true[lies[0]]
    along = geom.quat_to_mat(quat)[:, int(np.argmax(assets.get(i).collision[0].size))]
    wrong = true | {i: (pos + [0, 0, 0.004], geom.quat_mul(geom.rotvec_to_quat(np.pi / 4 * along), quat))}
    found = laid(Crew(scene, 1), wrong, (last - 5, last), Shutter(0.015, 0.030))
    mm, deg = _off(assets, scene.camera, i, found.look[i].pose, true[i])
    assert mm < 0.5 and deg < 2


@pytest.mark.parametrize("count", [10, pytest.param(18, marks=pytest.mark.slow)])
def test_the_whole_way_on_the_first_frames(truth_domino, count):
    """In ten frames only the stick moves, in eighteen the first block tips; where it ends nobody says."""
    clip, masks, camera, assets, true = (truth_domino.load(k) for k in ("clip", "masks", "camera", "assets", "poses"))
    rng = np.random.default_rng(0)
    clip = replace(clip, t=clip.t[:count])
    masks = replace(masks, frames=masks.frames[:count], bits={i: some[:count] for i, some in masks.bits.items()})
    pos, quat = ({i: x[i][:8].copy() for i in x} for x in (true.pos, true.quat))
    blocks = [a.id for a in assets.items if a.role == "dynamic"]
    for i in blocks:
        pos[i][:], quat[i][:] = _shaken((pos[i][0], quat[i][0]), rng, 0.7, 0.009)
    info, state = {i: np.zeros((8, 6, 6)) for i in pos}, {i: np.zeros(8, int) for i in pos}
    start = Poses(true.frames[:8], true.t[:8], pos, quat, info, state, metric=True)
    out, _ = solve(
        clip,
        masks,
        camera,
        assets,
        start,
        Shutter(clip.exposure_s, clip.readout_s),
        workers=1,
    )
    assert out.check() == [] and (out.exposure_s, out.readout_s) == (clip.exposure_s, clip.readout_s)
    for i in blocks:
        assert (out.state[i] == 0).all()
        for f in range(count):
            mm, deg = _off(assets, camera, i, (out.pos[i][f], out.quat[i][f]), (true.pos[i][f], true.quat[i][f]))
            assert (mm < 2 and deg < 6) if i == "purple" else (mm < 1 and deg < 2), (i, f)
    assert (out.state["stick"] == 0).sum() >= 5


@pytest.mark.slow
def test_where_two_blocks_end_is_found_without_being_told(truth_domino):
    """The last 24 frames: the first block still slides off the second and drops on the table."""
    clip, masks, camera, assets, true = (truth_domino.load(k) for k in ("clip", "masks", "camera", "assets", "poses"))
    begin, blocks, rng = len(clip) - 24, ("purple", "blue"), np.random.default_rng(0)
    clip = replace(clip, first_frame=begin, t=clip.t[begin:] - clip.t[begin])
    bits = {i: some[begin:] for i, some in masks.bits.items() if i in blocks}
    masks = replace(masks, frames=np.arange(24), bits=bits, objects=[one for one in masks.objects if one.id in blocks])
    known = {i: _shaken((true.pos[i][begin], true.quat[i][begin]), rng, 0.5, 0.009) for i in blocks}
    pos, quat = ({i: some[k][None] for i, some in known.items()} for k in (0, 1))
    start = Poses(
        np.zeros(1, int),
        np.zeros(1),
        pos,
        quat,
        {i: np.zeros((1, 6, 6)) for i in blocks},
        {i: np.zeros(1, int) for i in blocks},
        metric=True,
    )
    out, _ = solve(clip, masks, camera, assets, start, Shutter(clip.exposure_s, clip.readout_s), workers=1)
    for i in blocks:
        for f in (0, 23):
            mm, deg = _off(
                assets, camera, i, (out.pos[i][f], out.quat[i][f]), (true.pos[i][begin + f], true.quat[i][begin + f])
            )
            assert mm < 1 and deg < 3, (i, f)


@pytest.mark.slow
@pytest.mark.parametrize("knows_the_end", [True, False])
def test_every_block_is_found_in_every_frame(truth_domino, knows_the_end):
    clip, masks, camera, assets, true = (truth_domino.load(k) for k in ("clip", "masks", "camera", "assets", "poses"))
    rng, count, blocks = np.random.default_rng(0), len(clip), [a.id for a in assets.items if a.role == "dynamic"]
    pos, quat = ({i: np.full_like(x[i], np.nan) for i in x} for x in (true.pos, true.quat))
    for rows in [np.arange(8), np.arange(count - 6, count)][: 1 + knows_the_end]:
        for i in true.pos:
            pose = true.pos[i][rows[-1]], true.quat[i][rows[-1]]
            pos[i][rows], quat[i][rows] = (
                _shaken(pose, rng, 0.7, 0.009) if i in blocks else (true.pos[i][rows], true.quat[i][rows])
            )
    state = {i: np.where(np.isfinite(pos[i][:, 0]), 0, 3) for i in pos}
    start = Poses(true.frames, true.t, pos, quat, {i: np.zeros((count, 6, 6)) for i in pos}, state, metric=True)
    out, _ = solve(clip, masks, camera, assets, start, Shutter(clip.exposure_s, clip.readout_s), workers=2)
    assert out.check() == []
    rest, moving = [], []
    for i in blocks:
        for f in np.flatnonzero(np.isfinite(true.pos[i][:, 0]) & (out.state[i] == 0))[1:-1]:
            speed = np.linalg.norm(true.pos[i][f + 1] - true.pos[i][f - 1])
            speed += 0.04 * geom.quat_angle(true.quat[i][f + 1], true.quat[i][f - 1])
            here = _off(assets, camera, i, (out.pos[i][f], out.quat[i][f]), (true.pos[i][f], true.quat[i][f]))
            (rest if speed < 1e-4 else moving).append(here)
        assert (out.state[i][np.isfinite(true.pos[i][:, 0])] == 0).mean() > 0.95, i
    print(
        "at rest",
        np.percentile(rest, (50, 90, 100), 0).round(2),
        "moving",
        np.percentile(moving, (50, 90, 100), 0).round(2),
    )
    assert (np.median(rest, 0) < [0.5, 0.5]).all() and (np.max(rest, 0) < [3, 5]).all()
    assert (np.median(moving, 0) < [2, 1.5]).all() and (np.percentile(moving, 90, 0) < [4, 5]).all()
