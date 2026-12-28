"""A skin that goes with a course."""

from dataclasses import replace

import numpy as np
import pytest
from test_car_surface import sheet

from real2sim.car.look import Worn
from real2sim.car.look.draft import Draft
from real2sim.car.look.surface import refine
from real2sim.car.look.worn import upright
<<<<<<< HEAD
from real2sim.contract import Course, Refused, Rollout, geom, mesh
=======
from real2sim.contract import Course, geom, mesh
>>>>>>> origin/develop

TURN = geom.rotvec_to_quat(np.array([0.1, -0.4, 0.3]))


@pytest.fixture(scope="module")
def worn():
    """A sheet with a box on it that is set down turned in the world; then its far half is folded up, and one element is lost."""
    nodes, faces = sheet(lambda x, y: 0.2 * x * x, across=16)
    gone = np.full(len(faces), np.inf)
    gone[40] = 0.012
    fine = refine(nodes, faces, lost=np.isfinite(gone))
    draft = Draft.of(nodes, fine, ["paint"], np.zeros(len(fine.faces), int), fine.owner)
    draft.until = gone[fine.owner]
    box = mesh.box((0.02, 0.02, 0.05)).moved((0.05, 0.06, 0.03))
    draft.add(
        box.vertices, box.faces, "box", np.flatnonzero(np.linalg.norm(nodes[:, :2] - [0.05, 0.06], axis=1) < 0.04)
    )
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = geom.quat_to_mat(TURN), [1.0, 5.0, 0.7]
    t = np.arange(-2, 4) * 0.01
    far = np.maximum(nodes[:, 0] - 0.1, 0)
    places = []
    for now in t:
        x = nodes + np.array([15.0 * now, 0, 0])
        x[:, 2] += 20 * far * max(now, 0)
        places.append(geom.transform(T, x))
    x0 = places[0].astype(np.float32)
    strain = np.zeros((len(t), len(faces)), np.uint8)
    strain[3:, 80] = 255
    course = Course(t=t, x0=x0, move=np.stack([Course.way(x, x0) for x in places]), strain=strain, t_strain=t,
                    gone=gone.astype(np.float32), engine="mock@0")  # fmt: skip
    return Worn(draft.skin(), course), T, nodes


def test_before_the_touch_it_is_the_rest_shape_on_its_way(worn):
    worn, T, _ = worn
    now = worn.surface(np.array([-0.02, -0.013]))
    want = geom.transform(T, worn.skin.rest + np.array([15.0 * -0.013, 0, 0]))
    assert now.shape == (2, len(worn.skin.rest), 3) and now.dtype == np.float32
    assert np.abs(now[1] - want).max() < 2e-4


def test_a_stiff_piece_keeps_its_shape(worn):
    worn, T, _ = worn
    its = worn.skin.stiff == 0
    now, rest = worn.surface(0.03)[its].astype(float), worn.skin.rest[its].astype(float)
    away = lambda x: np.linalg.norm(x[:, None] - x[None], axis=2)
    assert np.abs(away(now) - away(rest)).max() < 1e-5
    assert np.abs(now - geom.transform(T, rest + np.array([0.45, 0, 0]))).max() < 3e-4


def test_a_piece_that_has_come_loose_goes_its_own_way(worn):
    worn, _, _ = worn
    named = replace(worn.skin, source={"pieces": {"box": 0}})
    t = np.linspace(-0.03, 0.05, 81)
    turned = geom.rotvec_to_quat(np.stack([0 * t, 0 * t, 9.0 * t], 1))
    loose = Rollout(
        t=t, pos={"box": np.stack([t, 0 * t + 2, 0 * t + 1], 1)}, quat={"box": turned}, overlap=0 * t, engine="mock@0"
    )
    now, its = Worn(named, worn.course, loose).surface(np.array([0.0, 0.02])), worn.skin.stiff == 0
    for k, at in enumerate((0.0, 0.02)):
        want = worn.skin.rest[its] @ geom.quat_to_mat(geom.rotvec_to_quat(np.array([0, 0, 9.0 * at]))).T + [at, 2, 1]
        assert np.abs(now[k, its] - want).max() < 1e-5
    assert np.array_equal(now[:, ~its], worn.surface(np.array([0.0, 0.02]))[:, ~its])
    turn, shift = Worn(named, worn.course).pose("box", 0.02)
    assert np.abs(worn.skin.rest[its] @ turn.T + shift - worn.surface(0.02)[its]).max() < 1e-5
    with pytest.raises(Refused, match="wing"):
        Worn(named, worn.course, replace(loose, pos={"wing": loose.pos["box"]}, quat={"wing": turned}))


def test_what_broke_away_is_no_longer_there_and_what_was_strained_is_worn(worn):
    worn, _, _ = worn
    lost = worn.skin.element == 40
    assert worn.there(0.0).all() and (worn.there(0.02) == ~lost).all()
    assert worn.wear(0.0).max() == 0
    torn = np.unique(worn.skin.faces[worn.skin.element == 80])
    wear = worn.wear(0.03)
    assert (
        wear[torn].max() > 0.999
        and wear[np.setdiff1d(np.arange(len(wear)), np.r_[torn, worn.skin.faces[lost].ravel()])].max() == 0
    )


def test_it_leaves_the_skin_as_it_is(worn):
    worn, _, _ = worn
    before = {name: getattr(worn.skin, name).copy() for name in ("rest", "shares", "on", "faces")}
    again = Worn(worn.skin, worn.course)
    assert all(np.array_equal(getattr(worn.skin, name), value) for name, value in before.items())
    assert np.array_equal(again.surface(0.02), worn.surface(0.02))
    assert (
        np.allclose(np.einsum("vk->v", worn.skin.shares), 1, atol=1e-5)
        and np.abs(again.surface(-0.02) - worn.surface(-0.02)).max() == 0
    )


def folded(noise: float, angle: float) -> Worn:
    """A sheet of 20 mm elements that trembles by `noise` m from node to node at the last moment and is folded by `angle` along x = 0."""
    nodes, faces = sheet(lambda x, y: 0 * x, across=31, along=21, step=0.02)
    nodes[:, 0] -= 0.3
    fine = refine(nodes, faces)
    draft = Draft.of(nodes, fine, ["paint"], np.zeros(len(fine.faces), int), fine.owner)
    later = nodes + np.random.default_rng(0).normal(0, noise, nodes.shape)
    beyond = later[:, 0] > 0
    turn = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0, -angle, 0.0])))
    later[beyond] = later[beyond] @ turn.T
    x0 = nodes.astype(np.float32)
    course = Course(t=np.array([0.0, 1.0]), x0=x0, move=np.stack([Course.way(x, x0) for x in (nodes, later)]), t_strain=np.zeros(1),
                    strain=np.zeros((1, len(faces)), np.uint8), gone=np.full(len(faces), np.inf, np.float32), engine="mock@0")  # fmt: skip
    return Worn(draft.skin(), course)


def test_a_mirror_does_not_show_what_trembles_from_node_to_node():
    worn = folded(3e-4, 0.0)
    off = lambda n: np.median(np.degrees(np.arccos(np.abs(n[:, 2]).clip(0, 1))))
    places = worn.surface(1.0)
    raw, calm = off(upright(places, worn.skin.faces)), off(worn.normals(places))
    assert raw > 0.8 and calm < raw / 3 + 0.01


def test_a_fold_stays_a_fold():
    """One element away from its line the sheet mirrors as if there were no fold, and as many degrees lie between both sides as before."""
    worn = folded(3e-4, np.radians(70))
    n, x = worn.normals(worn.surface(1.0)), worn.skin.rest[:, 0]
    turned = np.degrees(np.arctan2(n[:, 0], n[:, 2]))
    left, right = (np.median(turned[np.abs(x - side) < 0.003]) for side in (-0.02, 0.02))
    print(f"one element before the line {left:.1f}, behind it {right:.1f} degrees")
    assert abs(left) < 0.05 * 70 and abs(abs(right) - 70) < 0.05 * 70


def test_the_mirror_of_a_car_that_nothing_has_happened_to_is_its_own(worn):
    worn, _, _ = worn
    places = worn.surface(-0.01)
    assert np.abs(worn.normals(places) - upright(places, worn.skin.faces)).max() < 2e-3


def test_who_has_no_paint_keeps_the_normals_of_the_places(worn):
    """A driver in a shirt is a skin on its way, too."""
    worn, _, _ = worn
    dressed = Worn(replace(worn.skin, groups=["shirt", "belt"]), worn.course)
    places = dressed.surface(0.03)
    assert np.array_equal(dressed.normals(places), upright(places, dressed.skin.faces))
