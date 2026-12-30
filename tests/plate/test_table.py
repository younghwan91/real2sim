"""The table without the light of the things, and the filling of what no picture shows."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import call, geom
from real2sim.plate.background import LUMA, background
from real2sim.plate.fill import away_from, carry_over, invent
from real2sim.plate.modules import build
from real2sim.plate.table import View, _right_light, evened, table_of, top_of
from real2sim.synth.truth import Truth

SIZE = (120, 400)
TABLE = np.ones(SIZE, bool)
COLOUR = np.array([0.35, 0.2, 0.1], np.float32)


def levels(light: np.ndarray) -> np.ndarray:
    return np.clip(geom.linear_to_srgb(light), 0, 1) * 255


def missed(shown: np.ndarray, truth: Truth) -> np.ndarray:
    """(H, W) by how many levels of brightness a plate, as display values, misses the true one."""
    true = truth.load("appearance")
    return np.abs((shown - true.camera.to_display(true.plate)) @ LUMA * 255)


def first_plate(truth: Truth, table: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """What `background` alone misses, and how many frames showed each pixel."""
    made = background(truth.load("clip").read(), truth.load("masks"), table=table)
    return missed(truth.load("appearance").camera.encode(made.light), truth), made.count


def test_the_shadows_of_the_resting_blocks_are_gone(truth_domino, tmp_path):
    before, count = first_plate(truth_domino, None)
    assert np.quantile(before[count >= 5], 0.99) > 40  # the row's shadow is there
    names = ("clip", "masks", "poses", "camera", "assets")
    call(build, {name: truth_domino.dir(name) for name in names}, tmp_path)
    made = build.outputs["appearance"].load(tmp_path / "appearance")
    after, count = missed(made.camera.to_display(made.plate), truth_domino), made.plate_count
    assert np.median(after[count >= 5]) < 1 and np.quantile(after[count >= 5], 0.95) < 3
    assert np.quantile(after[count >= 5], 0.99) < 10
    assert np.quantile(after[count < 5], 0.95) < 25


def test_a_driver_that_never_leaves_its_place_is_not_in_the_plate(truth_stack_push):
    scene = [truth_stack_push.load(name) for name in ("camera", "assets", "poses")]
    after, count = first_plate(truth_stack_push, table_of(*scene))
    always = truth_stack_push.load("masks").mask("pusher").all(0)
    assert always.sum() > 500 and (count[always] == 0).all()
    # The synthetic truth changed with the engine's contact rule: the can ends 0.5 mm elsewhere, and the patch at the foot of the
    # bracket that is off by more than 5 levels grew from 0.5 to 1.2 % of the table. 99 %: 2.95 before; 5.3 and 6.9 on two computers.
    assert np.quantile(after[count >= 5], 0.99) < 8
    assert np.quantile(after[always], 0.95) < 25


def test_only_the_support_counts_as_table(truth_domino):
    camera = truth_domino.load("camera")
    table = table_of(camera, truth_domino.load("assets"), truth_domino.load("poses"))
    y, x = np.mgrid[: table.shape[0], : table.shape[1]] + 0.5
    rays = np.stack([x, y, np.ones_like(x)], -1) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    assert not table[rays[..., 2] >= 0].any()  # above the horizon
    assert 0.3 < table.mean() < 0.9


def test_a_table_with_corners_ends_there(truth_domino):
    camera, assets = truth_domino.load("camera"), truth_domino.load("assets")
    near, far = 0.3, 0.6  # m in front of the camera
    assets.support = [[0.1, far], [-2.0, far], [-2.0, near], [0.1, near]]
    y, x = np.mgrid[: camera.size[1], : camera.size[0]] + 0.5
    rays = np.stack([x, y, np.ones_like(x)], -1) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    places = camera.T()[:2, 3] - rays[..., :2] * (camera.T()[2, 3] / rays[..., 2])[..., None]
    inside = (rays[..., 2] < 0) & (places[..., 0] < 0.1) & (places[..., 1] > near) & (places[..., 1] < far)
    assert (top_of(camera, assets) == inside).all() and 0.05 < inside.mean() < 0.95


@pytest.mark.parametrize("shaded", [0, 1])
def test_the_brighter_state_is_right(shaded):
    light = np.broadcast_to(COLOUR, (*SIZE, 3)).copy()
    dark, far = light.copy(), np.full(SIZE, 1000.0)
    dark[40:80, 100:200] *= 0.8
    near = np.where(dark[..., 0] < light[..., 0], 12.0, far)  # nearer than FAR, further than CLOSE
    states = [View(light, TABLE, near), View(light, TABLE, near)]
    states[shaded] = View(dark, TABLE, near)
    right, known = _right_light(*states, TABLE)
    assert known[50:70, 120:180].all() and np.allclose(right[known], COLOUR, rtol=0.02)


def test_neither_state_is_right_where_a_thing_glows():
    light = np.broadcast_to(COLOUR, (*SIZE, 3)).copy()
    glow = light.copy()
    glow[40:80, 100:200] *= [1.2, 1.0, 1.0]
    near = np.full(SIZE, 12.0)
    _, known = _right_light(View(glow, TABLE, near), View(light, TABLE, near), TABLE)
    assert not known[45:75, 110:190].any() and known[:, 250:].all()


def test_a_shadow_that_one_state_alone_shows_is_not_believed():
    light = np.broadcast_to(COLOUR, (*SIZE, 3)).copy()
    hidden = TABLE.copy()
    hidden[30:90, 100:260] = False  # in the last state a thing lies there
    before = light.copy()
    before[45:75, 120:180] *= 0.6
    far, near = np.full(SIZE, 1000.0), np.where(hidden, 12.0, 0.0)
    _, known = _right_light(View(light, hidden, near), View(before, TABLE, far), TABLE)
    assert not known[50:70, 130:170].any()
    assert known[45:75, 245:258].all()  # as bright as the table around it


def test_a_mark_on_the_table_stays_and_a_shadow_beside_it_goes():
    y, x = np.mgrid[: SIZE[0], : SIZE[1]]
    grain = 1 + 0.08 * np.sin((x + 0.2 * y) / 1.3) + 0.08 * np.sin(x / 4.1) + 0.06 * np.sin(x / 7.3 + 1)
    true = (COLOUR * grain[..., None]).astype(np.float32)
    mark, shadow = np.s_[59:61, 202:207], np.s_[40:80, 120:160]  # as large as the one on the table of the real clip
    true[mark] *= 0.2
    hidden = TABLE.copy()
    hidden[40:80, 100:300] = False  # a thing lies there in the end
    before = true.copy()
    before[shadow] *= 0.6  # and one threw its shadow there in the beginning
    states = [View(true, hidden, away_from(~hidden)), View(before, TABLE, np.full(SIZE, 15.0))]
    light, shown = evened(states, TABLE)
    assert shown[mark].all()
    assert levels(light)[mark].mean() == pytest.approx(levels(true)[mark].mean(), abs=8)
    assert levels(light)[shadow].mean() == pytest.approx(levels(true)[shadow].mean(), abs=3)


def test_what_is_carried_over_meets_its_surroundings():
    source = np.full((*SIZE, 3), 0.2, np.float32)
    seen = np.zeros(SIZE, bool)
    seen[:, :200] = True
    light, shown = carry_over(np.where(seen[..., None], 2 * source, 0), seen, source, TABLE)
    assert shown.all()
    assert light[60, 200, 0] == pytest.approx(0.2 * 2 ** np.exp(-1 / 12), rel=0.02)
    assert light[60, 300, 0] == pytest.approx(0.2, rel=0.02)
    assert (np.diff(light[60, 200:300, 0]) <= 1e-6).all()


@pytest.mark.parametrize("period", [2, 4, 8])
def test_a_hole_continues_the_grain_around_it(period):
    y, x = np.mgrid[: SIZE[0], : SIZE[1]]
    stripes = 0.3 + 0.05 * np.sin(2 * np.pi * (x + 0.2 * y) / period) + 0.0002 * x
    light = np.repeat(stripes[..., None], 3, 2).astype(np.float32)
    seen = TABLE.copy()
    seen[40:80, 200:230] = False
    filled = levels(invent(np.where(seen[..., None], light, 0), seen))[~seen]
    true = levels(light)[~seen]
    assert (filled - true).std() < 0.2 * true.std()


def test_a_dark_hole_takes_no_grain_from_a_bright_wall_beside_it():
    rng = np.random.default_rng(0)
    light = np.full((*SIZE, 3), 0.04, np.float32) * rng.normal(1, 0.02, (*SIZE, 1)).astype(np.float32)
    light[:45] = 0.5 * rng.normal(1, 0.15, (45, SIZE[1], 1))
    seen = TABLE.copy()
    seen[60:88, 150:220] = False
    filled = levels(invent(np.where(seen[..., None], light, 0), seen))[~seen]
    lid = levels(light)[60:110, 20:140]
    assert abs(filled.mean() - lid.mean()) < 1.5 and filled.std() < 2 * lid.std()
