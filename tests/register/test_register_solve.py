"""`register.solve` and `register.place` against the hidden truth of synthetic clips, without a start by hand."""

import numpy as np
import pytest
import register_truth as rt

from real2sim.contract import Refused, call, geom
from real2sim.register import calibrate, modules, still
from real2sim.register.fit import Picture

SIZE = (640, 360)


@pytest.fixture(scope="module")
def truth(synth):
    return synth("domino", size=SIZE, views=())


@pytest.fixture(scope="module")
def solved(truth, tmp_path_factory):
    out = tmp_path_factory.mktemp("solve")
    return out, rt.solve(truth, out).notes


@pytest.mark.slow
def test_camera_and_scene(truth, solved):
    out, notes = solved
    off = rt.scene_errors(truth, out)
    assert abs(off["focal_percent"]) < 4 and np.abs(off["principal_px"]).max() < 6
    assert abs(off["pitch_deg"]) < 0.5 and abs(off["roll_deg"]) < 0.3
    assert notes["cues"]["lid"]["used"] and notes["residual_median_px"] < 0.3


@pytest.mark.slow
def test_blocks_and_driver(truth, solved):
    off = rt.errors(truth, solved[0])
    assert np.abs(off.place_mm - off.common_mm).max() < 1.5 and np.abs(off.yaw_deg).max() < 1.5
    assert np.abs(off.size).max() < 0.05
    assert abs(off.stick_deg[0]) < 2 and abs(off.stick_deg[1]) < 1.5


@pytest.mark.slow
def test_blocks_at_rest_are_read_the_right_way_or_not_at_all(truth, solved):
    assert all(turn < 15 for _, turn, _ in rt.rest_errors(truth, solved[0]).values())


@pytest.mark.slow
def test_another_take_with_the_camera_of_the_first(truth, solved, synth, tmp_path):
    other = synth("domino", take=1, size=SIZE, views=())
    rt.place(other, solved[0], tmp_path)
    first, second = rt.errors(truth, solved[0]), rt.errors(other, solved[0], tmp_path)
    np.testing.assert_allclose(second.common_mm, first.common_mm, atol=1)  # the camera's part, the same in both takes
    assert np.abs(second.place_mm - second.common_mm).max() < 1.5


@pytest.mark.slow
def test_lying_blocks_are_not_stood_on_a_corner(truth):
    """At the true camera: some readings that stand a block on one corner fit its few visible edges better than the truth."""
    T, turn = rt._to_level(truth)
    clip, masks, assets, poses, camera = (truth.load(k) for k in ("clip", "masks", "assets", "poses", "camera"))
    eye, K = T @ camera.T(), camera.K
    ids = [a.id for a in assets.items if a.role == "dynamic"]
    size = np.mean([assets.get(i).collision[0].size for i in ids], 0)
    lens = np.array([np.log(K[0, 0]), K[0, 2], K[1, 2], np.arcsin(-eye[2, 2]), 0, np.log(eye[2, 3])])
    count, radius = len(ids), assets.get(ids[0]).collision[0].rounding
    state = calibrate.State(clip.size, lens, size, np.zeros((count, 3)), radius, np.tile([1.0, 0, 0, 0], (count, 1)),
                            np.zeros((count, 5)))  # fmt: skip
    picture = Picture(still.median(clip, *rt.REST), clip.size)
    read = modules._lying(modules._outlines(masks, ids, rt.REST[1] - 1), ids, state, picture)
    assert len(read) >= 3
    for b, (_, quat) in read.items():
        true = geom.quat_mul(turn, poses.quat[ids[b]][rt.REST[0] + 2])
        assert np.degrees(geom.quat_angle(geom.quat_mul(quat, geom.box_turns(size)), true).min()) < 15


@pytest.mark.parametrize(
    "change, code", [({"size_m": None}, "no_known_size"), ({"size_m": [0.02, 0.03, 0.08]}, "different_sizes")]
)
def test_sizes_it_cannot_use_are_refused(truth_domino, tmp_path, change, code):
    objects = rt.objects(truth_domino)
    objects[0] = {k: v for k, v in (objects[0] | change).items() if v is not None}
    with pytest.raises(Refused, match=code):
        rt.solve(truth_domino, tmp_path, objects=objects)


def test_a_held_out_clip_needs_its_frames_named(truth_domino_take2, truth_domino, tmp_path):
    inputs = {k: truth_domino_take2.dir(k) for k in ("clip", "masks")}
    inputs |= {k: truth_domino.dir(k) for k in ("camera", "assets", "poses")}
    with pytest.raises(Refused, match="still_unknown"):
        call(modules.place, inputs, tmp_path, {})
