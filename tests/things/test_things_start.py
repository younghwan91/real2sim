"""`things.start`: how everything sets out, against drawn clips whose first state is known, and what may never have a say in it."""

import re
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import (
    Asset,
    Assets,
    Camera,
    Clip,
    Poses,
    Refused,
    Rollout,
    Scene,
    Shape,
    call,
    geom,
    mesh,
)
from real2sim.scene.modules import build
from real2sim.things import conditions
from real2sim.things.kinds import Body
from real2sim.things.modules import start
from real2sim.things.start import Start
from real2sim.things.touch import TABLE, Touch

SMALL, UPRIGHT = (384, 216), np.array([1.0, 0, 0, 0])
NEEDED = ("clip", "masks", "camera", "assets", "poses")


@pytest.fixture(scope="module")
def rolled(synth):
    """A ball comes in from the left, is all there in frame 4 and touches the cup in frame 15; a book lies there."""
    return synth("roll_into", size=SMALL, frames=24, views=())


@pytest.fixture(scope="module")
def dropped(synth):
    """A box is let go in frame 0 and lands on its edge 2 ms after frame 5 has been taken."""
    return synth("edge_drop", size=SMALL, frames=24, views=())


def _begun(truth, t0: float, folder: Path, poses: Poses | None = None):
    """Notes, and the scene that `scene.build` makes of what `things.start` hands on."""
    inputs = {name: truth.dir(name) for name in NEEDED}
    if poses is not None:
        inputs["poses"] = poses.save(folder / "poses")
    job = call(start, inputs, folder / "start", {"t0": t0})
    given = {name: truth.dir(name) for name in ("camera", "assets")} | {"poses": job.outputs["poses"]}
    made = call(build, given, folder / "scene", {"t0": t0, "driver_frames": [0, 1000]})
    return job.notes, Scene.load(made.outputs["scene"])


def _true(truth, i: str, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(3,) m/s and rad/s at the clip time t."""
    pos, quat = truth.load("rollout").at(i, t + np.array([-1e-3, 1e-3]))
    return (pos[1] - pos[0]) / 2e-3, geom.quat_to_rotvec(geom.quat_mul(quat[1], geom.quat_conj(quat[0]))) / 2e-3


def test_a_ball_rolls_in_and_all_else_lies_there(rolled, tmp_path):
    notes, scene = _begun(rolled, 0.1333, tmp_path)
    assert [notes[i]["sets_out"] for i in ("ball", "cup", "book")] == ["rolls", "rests", "rests"]
    assert notes["ball"]["looked_until_frame"] <= 15
    speed, spin = _true(rolled, "ball", 0.1333)
    assert scene.linvel0["ball"] == pytest.approx(speed, abs=0.03) and scene.angvel0["ball"] == pytest.approx(
        spin, abs=2
    )
    assert not scene.linvel0["cup"].any() and set(scene.pos0) == {"ball", "cup"}


def _nearer(truth, i: str, share: float) -> Poses:
    """The poses as somebody sees them who takes thing i for so much nearer than it is: in the picture hardly anything changes."""
    poses, eye = truth.load("poses"), truth.load("camera").T()[:3, 3]
    poses.pos[i] = poses.pos[i] - share * (poses.pos[i] - eye)
    return poses


def test_what_seems_to_hang_low_over_the_table_rolls_on_it(rolled, tmp_path):
    notes, scene = _begun(rolled, 0.1333, tmp_path, _nearer(rolled, "ball", 0.03))
    assert notes["ball"]["sets_out"] == "rolls" and notes["ball"]["looked_until_frame"] > 11
    assert scene.linvel0["ball"] == pytest.approx(_true(rolled, "ball", 0.1333)[0], abs=0.03)


def test_what_seems_to_lie_on_the_table_and_rises_flies(truth_slide_bounce, tmp_path):
    """The ball just after its first bounce, taken for so much further away that it seems to touch the table."""
    notes, scene = _begun(truth_slide_bounce, 0.2333, tmp_path, _nearer(truth_slide_bounce, "ball", -0.09))
    assert notes["ball"]["sets_out"] == "flies" and notes["ball"]["on"] is None
    assert scene.linvel0["ball"] == pytest.approx(_true(truth_slide_bounce, "ball", 0.2333)[0], abs=0.1)


def test_a_falling_box_has_a_spin(dropped, tmp_path):
    notes, scene = _begun(dropped, 0.0333, tmp_path)
    speed, spin = _true(dropped, "box", 0.0333)
    sigma = np.array([notes["box"]["m_s"][1], notes["box"]["rad_s"][1]])
    assert notes["box"]["sets_out"] == "flies" and notes["box"]["looked_until_frame"] == 5
    assert (np.abs(scene.linvel0["box"] - speed) < 3 * sigma[0] + 0.01).all() and sigma[0].max() < 0.2
    assert (np.abs(scene.angvel0["box"] - spin) < 3 * sigma[1] + 0.1).all() and sigma[1].max() < 1


def test_nothing_after_the_first_touch_has_a_say(rolled, tmp_path, monkeypatch):
    """With noise in the place of all later frames, and other masks and poses there, the start is the same to the last digit."""
    given = [rolled.load(name) for name in NEEDED]

    def way() -> tuple[np.ndarray, int]:
        begun = Start(*given, first=4, folder=tmp_path)
        begun.set_out()
        one = begun.free["ball"]
        return np.r_[one.pos, one.quat, one.vel, one.spin, one.slows], begun.looked["ball"]

    (clear, last), read, rng = way(), Clip.read, np.random.default_rng(0)
    after, noise = last + 1, rng.integers(0, 255, (24, *SMALL[::-1], 3), np.uint8)
    mixed = lambda clip, a=0, b=None, *more: np.concatenate([read(clip, 0, after), noise[after:]])[a:b]
    monkeypatch.setattr(Clip, "read", mixed)
    masks, poses = given[1], given[4]
    bits = masks.bits["ball"].copy()
    bits[after:] = rng.integers(0, 255, bits[after:].shape, np.uint8)
    masks.bits["ball"] = bits
    poses.pos["ball"][after + 1 :] += 0.05
    assert 10 < last < 16 and (way()[0] == clear).all()


def test_a_driver_is_heard_until_it_touches_something(truth_stack_push, tmp_path):
    notes, scene = _begun(truth_stack_push, 0.0, tmp_path)
    assert notes["pusher"]["free_until_frame"] < 12, "it touches the bracket in frame 11"
    true = truth_stack_push.load("scene")
    way = lambda one: np.diff(
        [np.interp([0.0, 1.0], one.driver_t["pusher"], one.driver_pos["pusher"][:, k]) for k in range(3)]
    )[:, 0]
    assert way(scene) == pytest.approx(way(true), abs=0.012)
    assert abs(way(scene)[2]) < 0.002, "what is pushed along goes level"


def test_what_stands_on_something_touches_it_and_no_more(truth_stack_push, tmp_path):
    poses = truth_stack_push.load("poses")
    poses.pos["can"] = poses.pos["can"] + [0, 0, 0.002]
    poses.info["can"] = np.tile(np.diag(1 / np.repeat([0.003, 0.05], 3) ** 2), (len(poses.t), 1, 1))
    notes, scene = _begun(truth_stack_push, 0.0, tmp_path, poses)
    assert notes["can"]["on"] == "bracket" and notes["bracket"]["on"] == TABLE
    touch = Touch(truth_stack_push.load("assets"), tmp_path / "touch")
    at = {i: (scene.pos0[i], scene.quat0[i]) for i in ("can", "bracket")}
    assert touch.gap("can", at["can"], "bracket", at["bracket"]).wide == pytest.approx(0, abs=1e-5)
    assert touch.gap("bracket", at["bracket"], TABLE).wide == pytest.approx(0, abs=1e-5)


def _start(assets: Assets, ways: dict, sure: dict[str, float], folder: Path) -> Start:
    """Six frames, a camera 60 cm away. `ways`: positions (6, 3) and one turn of each thing, `sure`: sigmas in m and rad."""
    many = lambda x: np.tile(x, (6, *[1] * np.ndim(x)))
    poses = Poses(
        np.arange(6),
        np.arange(6) / 30,
        {i: np.asarray(pos) for i, (pos, _) in ways.items()},
        {i: many(quat) for i, (_, quat) in ways.items()},
        {i: many(np.eye(6) / s**2) for i, s in sure.items()},
        {i: np.zeros(6, int) for i in ways},
        metric=True,
    )
    looks = geom.look_at(np.array([0, 0, 0.3]), np.array([0, 0.5, 0]))
    camera = Camera((640, 360), np.array([[600.0, 0, 320], [0, 600, 180], [0, 0, 1]]), looks, poses.t)
    return Start(None, None, camera, assets, poses, 0, folder / "touch")


def _boxes(folder: Path, apart: float) -> Start:
    """Two boxes of 40 mm side by side; the place of the second one is four times as sure as that of the first."""
    folder.mkdir(exist_ok=True)
    items = [Body("box", np.array([0.04, 0.04, 0.04]), 0.001).asset(i, "dynamic", "", folder)[0] for i in "ab"]
    ways = {i: (np.tile([x, 0.5, 0.02], (6, 1)), UPRIGHT) for i, x in (("a", 0.0), ("b", apart))}
    return _start(Assets(items, folder, metric=True), ways, {"a": 0.002, "b": 0.001}, folder)


def test_things_that_seem_to_be_in_each_other_are_moved_apart(tmp_path):
    begun = _boxes(tmp_path / "in", 0.038)
    begun.set_out()
    a, b = (begun.free[i].pos for i in "ab")
    assert b[0] - a[0] == pytest.approx(0.04, abs=1e-5)
    assert a[0] == pytest.approx(-0.0016, abs=1e-4) and b[0] == pytest.approx(0.0384, abs=1e-4)  # by their covariances
    beside = _boxes(tmp_path / "beside", 0.045)
    beside.set_out()
    assert beside.free["b"].pos[0] == pytest.approx(0.045)


@pytest.mark.parametrize("steep", [5.0, 15.0])
def test_what_begins_on_a_slope_is_refused(steep, tmp_path):
    """A box of 4 cm slides down a wedge."""
    folder, rise = tmp_path / "meshes", np.tan(np.radians(steep))
    folder.mkdir()
    corners = np.array([[x, y, z] for y in (-0.1, 0.1) for x, z in ((0, 0), (0.3, 0), (0, 0.3 * rise))])
    volume, middle, inertia = mesh.solid(mesh.hull(corners))
    mesh.write_obj(folder / "wedge.obj", mesh.hull(corners).moved(-middle))
    wedge = Asset(
        "wedge", "static", [Shape("convex", mesh="wedge.obj")], "wedge.obj", volume, np.diag(inertia).tolist()
    )
    box = Body("box", np.array([0.04, 0.04, 0.04]), 0.001).asset("box", "dynamic", "", folder)[0]
    leans = geom.rotvec_to_quat(np.radians([0, steep, 0]))
    over = geom.quat_to_mat(leans)[:, 2] * 0.02
    places = np.array([[x, 0.5, (0.3 - x) * rise] for x in np.linspace(0.08, 0.2, 6)]) + over
    ways = {"wedge": (np.tile(middle + [0, 0.5, 0], (6, 1)), UPRIGHT), "box": (places, leans)}
    with pytest.raises(Refused, match="on_a_slope: box begins on a slope of wedge.*on the level"):
        _start(Assets([wedge, box], folder, metric=True), ways, dict.fromkeys(ways, 0.001), tmp_path).set_out()


def _on_the_edge(folder: Path, high: np.ndarray, seen: int = 6) -> Start:
    """A ball rolls away from the camera, 3 cm per frame, towards the end of the table at y = 0.6 m. It is `seen` in so many frames."""
    folder.mkdir()
    ball = Body("sphere", np.array([0.04])).asset("ball", "dynamic", "", folder)[0]
    pos = np.stack([np.zeros(6), 0.45 + 0.03 * np.arange(6), 0.02 + high], 1)
    pos[seen:] = np.nan
    assets = Assets([ball], folder, metric=True, support=[[1.0, 0.6], [-1.0, 0.6], [-1.0, 0.0], [1.0, 0.0]])
    return _start(assets, {"ball": (pos, UPRIGHT)}, {"ball": 0.001}, folder)


def test_what_leaves_the_table_is_refused(tmp_path):
    """Nothing holds a ball there any more, but in the engine the table has no end."""
    with pytest.raises(Refused, match="over_the_edge: ball is below the table from frame 3 on.*come to rest there"):
        _on_the_edge(tmp_path / "falls", np.array([0, 0, 0, -0.06, -0.1, -0.16])).stays("ball")
    with pytest.raises(Refused, match="over_the_edge: ball goes over the end of the table after frame 4"):
        _on_the_edge(tmp_path / "gone", np.zeros(6), seen=5).stays("ball")
    _on_the_edge(tmp_path / "rolls", np.zeros(6)).stays("ball")
    _on_the_edge(tmp_path / "lost", np.zeros(6), seen=2).stays(
        "ball"
    )  # in the middle of the table: only its mask is gone


def test_refusals_say_what_to_film_instead(rolled, tmp_path):
    with pytest.raises(Refused, match="comes_in_later: ball is seen only from frame .*Let things come in"):
        _begun(rolled, 0.0, tmp_path / "early", _without(rolled, "ball", 5))
    with pytest.raises(Refused, match="too_few_frames: ball moves freely in only .*Let it come from further away"):
        _begun(rolled, 0.42, tmp_path / "late")


def _without(truth, i: str, first: int) -> Poses:
    poses = truth.load("poses")
    poses.pos[i][:first], poses.quat[i][:first], poses.info[i][:first], poses.state[i][:first] = np.nan, np.nan, 0, 2
    return poses


def test_every_refusal_of_the_chain_is_a_condition():
    """The page shows the conditions to people before they pay, so none may be missing there."""
    code = "\n".join(file.read_text(encoding="utf-8") for file in Path(conditions.__file__).parent.glob("*.py"))
    used = set(re.findall(r'refused\(\s*"(\w+)"', code))
    assert used and used <= {code for code, one in conditions.CONDITIONS.items() if one.must}
    assert {"driver_not_steady"} < set(conditions.CONDITIONS)  # refused by `scene.build`
    for one in conditions.CONDITIONS.values():
        assert one.takes.endswith(".") and one.instead.endswith(".") and one.told_by in ("look", "person", "run")


def test_the_rollout_agrees_with_the_true_one(rolled, tmp_path):
    """From the start that was read off, with the true numbers, the engine goes where the clip goes."""
    from real2sim.contract import load_engine

    _, scene = _begun(rolled, 0.1333, tmp_path)
    made = load_engine("mujoco", scene, rolled.load("params")).run([{}])[0]
    true, t = rolled.load("rollout"), np.array([0.4, 0.6])
    assert isinstance(made, Rollout)
    assert made.at("ball", t)[0] == pytest.approx(true.at("ball", t)[0], abs=0.008)
