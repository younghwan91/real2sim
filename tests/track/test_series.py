"""The bookkeeping around the fits: which frames are still, where two tracks are joined, who rests when."""

import numpy as np

from real2sim.contract import Asset, Camera, Poses, Shape, geom
from real2sim.track.chain import Belief, Motion, certain
from real2sim.track.film import Form, form_of
from real2sim.track.series import Found, Rest, Scene, Track, flat, join, moves, paths, plates
from real2sim.track.solve import stretch

UPRIGHT = np.array([1.0, 0, 0, 0])


def _poses(known: dict[str, list[int]], count: int = 12) -> Poses:
    pos = {i: np.full((count, 3), np.nan) for i in known}
    quat = {i: np.full((count, 4), np.nan) for i in known}
    for i, frames in known.items():
        pos[i][frames], quat[i][frames] = [0.1, 0.2, 0.3], UPRIGHT
    state = {i: np.where(np.isfinite(pos[i][:, 0]), 0, 3) for i in known}
    info = {i: np.zeros((count, 6, 6)) for i in known}
    return Poses(np.arange(count), np.arange(count) / 30, pos, quat, info, state, metric=True)


def _scene(frames: np.ndarray, **more) -> Scene:
    corners = 0.01 * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    none = np.zeros((0, 2), int)
    form = Form(corners, none, none, np.zeros((0, 3)), np.zeros(0), 0.0, np.full(3, 0.02))
    T = np.eye(4)
    T[2, 3] = -1.0
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    return Scene(frames, None, (0, 0), Camera((640, 480), K, T, np.zeros(1), metric=True), {"a": form}, 1 / 30, **more)


def test_stretch_ends_where_the_start_ends_or_moves():
    start = _poses({"a": [0, 1, 2, 3, 9, 10, 11], "b": [0, 1, 2, 3, 4]})
    assert stretch(start, ["a", "b"], 12) == (0, 3)
    assert stretch(start, ["a", "b"], 12, from_end=True) == (9, 11)
    start.pos["a"][2] += 0.001
    assert stretch(start, ["a", "b"], 12) == (0, 1)
    assert stretch(_poses({"a": [0]}), ["a"], 12, from_end=True) is None


def test_a_start_with_fewer_rows_than_the_clip():
    start = _poses({"a": [0, 1, 2]}, count=3)
    assert stretch(start, ["a"], 12) == (0, 2)
    assert stretch(start, ["a"], 12, from_end=True) is None


def test_join_takes_the_better_way_at_every_time():
    ways, cost = {}, {}
    for way, wrong in ((1, range(3, 6)), (-1, range(3))):  # each way loses the body after a while
        ways[way] = Track.empty(["a"], 6)
        for f in range(6):
            ways[way].put(f, {"a": certain((np.array([0.05 if f in wrong else 0.0, 0, 0]), UPRIGHT))})
        cost[way] = {f: {"a": 5.0 if f in wrong else 1.0} for f in range(6)}
    joined = join(_scene(np.zeros((6, 4, 4, 3), np.uint8)), ways[1], ways[-1], cost, range(6))
    np.testing.assert_allclose(joined.rows("a")[0], 0)


def test_join_keeps_what_only_one_way_saw():
    ways = {way: Track.empty(["a"], 6) for way in (1, -1)}
    for f in range(3):
        ways[1].put(f, {"a": certain((np.zeros(3), UPRIGHT))})
    joined = join(_scene(np.zeros((6, 4, 4, 3), np.uint8)), ways[1], ways[-1], {1: {}, -1: {}}, range(6))
    assert np.isfinite(joined.rows("a")[0][:, 0]).tolist() == [True] * 3 + [False] * 3


def test_moves_finds_when_a_square_starts_to_slide_and_ignores_a_shadow():
    frames = np.full((20, 40, 60, 3), 90, np.uint8)
    masks = np.zeros((20, 40, 60), bool)
    for f in range(20):
        x = 20 + max(0, f - 10)
        masks[f, 12:28, x : x + 12] = True
        frames[f][masks[f]] = [200, 60, 40]
        if f > 4:
            frames[f] = (frames[f] * 0.97).astype(np.uint8)
    scene = _scene(frames, bits={"a": np.packbits(masks, axis=-1)})
    assert 8 <= moves(scene, "a", np.arange(4), range(4, 20)) <= 11


def test_rest_knows_a_body_outside_its_motion_only():
    here, there = (np.zeros(3), UPRIGHT), (np.ones(3), UPRIGHT)
    rest = Rest({"a": here, "b": here}, {"a": there}, {"a": 3, "b": 5}, {"a": 7, "b": 9})
    assert set(rest.known(2)) == {"a", "b"} and set(rest.known(4)) == {"b"} and not rest.known(6)
    assert rest.known(8)["a"] is there


def _fit(x: float, value: float) -> Found:
    look = {"a": Belief((np.array([x, 0, 0]), UPRIGHT), Motion(), np.eye(12))}
    return Found(look, {"a": np.eye(6)}, {}, {"a": value}, {"a": 0.0}, value, {}, {}, {}, {})


def test_paths_leave_a_stretch_that_was_misread_the_same_way():
    """The track has the body 30 mm off in frames 3 to 6. Every single frame fits a little better at the right place."""
    track = Track.empty(["a"], 10)
    for f in (0, 9):
        track.put(f, {"a": certain((np.zeros(3), UPRIGHT))})
    found = {f: [_fit(0.03, 40.0), _fit(0.0, 32.0)] for f in range(1, 9)}
    found[5][1] = _fit(0.0, 48.0)  # and once worse, which must not make it jump there and back
    assert [paths(found, track, 1 / 30)[f]["a"].look["a"].pose[0][0] for f in range(1, 9)] == [0.0] * 8


def test_plate_comes_from_the_nearest_frame_that_shows_it():
    frames = np.zeros((30, 24, 40, 3), np.uint8)
    frames[:] = (100 + np.arange(30))[:, None, None, None]  # it gets lighter all the time
    masks = np.zeros((30, 24, 40), bool)
    for f in range(30):
        masks[f, 6:18, f : f + 8] = True  # a body on its way to the right
        frames[f][masks[f]] = [250, 0, 0]
    scene = _scene(frames, bits={"a": np.packbits(masks, axis=-1)})
    scene.plates = plates(frames, lambda f: masks[f], span=30)
    scene.free = scene.uncovered()
    image, known = scene.plate(15)
    assert known.all() and np.ptp(image, axis=-1).max() == 0  # nothing of the body is left in it
    assert abs(int(image[0, 20, 0]) - 115) <= 2  # never covered
    assert abs(int(image[12, 11, 0]) - 118) <= 2  # just behind the body: free a few frames later
    assert abs(int(image[12, 28, 0]) - 113) <= 2  # just ahead of it: free a few frames earlier


def test_a_leaning_box_is_set_level_or_flat():
    box = Shape("box", size=[0.015, 0.025, 0.075], rounding=0.001)
    form = form_of(Asset("a", "dynamic", [box], "a.obj", 2.8e-5, [5e-4, 5e-4, 7e-5]))
    tipped = geom.quat_mul(
        geom.rotvec_to_quat(np.array([0, 0.5, 0])), UPRIGHT
    )  # about its 25 mm side, which stays level
    wrong = geom.quat_mul(geom.rotvec_to_quat(np.array([0.4, 0, 0])), tipped)
    for pose, onto, want in (
        ((np.array([0, 0, 0.05]), wrong), 0.0, tipped),
        ((np.array([0, 0, 0.05]), tipped), 1.0, UPRIGHT),
    ):
        found = flat(form, pose, onto)
        assert min(geom.quat_angle(quat, want) for _, quat in found) < (0.02 if onto else 0.2)
        for pos, quat in found:
            low = (form.corners @ geom.quat_to_mat(quat).T)[:, 2].min() + pos[2] - form.radius
            assert abs(low) < 1e-9
