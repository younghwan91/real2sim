from dataclasses import astuple, replace

import numpy as np
import pytest
from drawn import FROM_THE_FRONT, LIGHT, photo, state

from real2sim.contract import Poses, Refused, geom
from real2sim.register import stick
from real2sim.register.disc import Disc
from real2sim.register.fit import Picture

PINE = np.array([0.55, 0.38, 0.20])
FORM = stick.Form(x=0.13, y=0.53, z=0.042, slope=0.02, aside=-0.003, wide=0.004, high=0.003, tip=0.15, taper=0.015)


def turning(rate=-0.42):
    return stick.Turning(FORM, 0.3, rate, np.full(11, 1e-3), 0.3, 1.0, None, np.r_[astuple(FORM), 0.3, rate])


def test_the_form_comes_back_from_asset_and_poses():
    t = np.arange(60) / 30
    pos, quat = turning().at(t)
    poses = Poses(np.arange(60), t, {"stick": pos}, {"stick": quat}, {"stick": np.zeros((60, 6, 6))},
                  {"stick": np.zeros(60, int)}, metric=True)  # fmt: skip
    np.testing.assert_allclose(astuple(stick.form_of(FORM.body()[0], poses, "stick")), astuple(FORM), atol=1e-5)


def test_a_body_that_does_not_turn_about_the_vertical_is_refused():
    t = np.arange(60) / 30
    quat = geom.rotvec_to_quat(t[:, None] * [1.0, 0, 0])
    poses = Poses(np.arange(60), t, {"stick": np.zeros((60, 3))}, {"stick": quat}, {"stick": np.zeros((60, 6, 6))},
                  {"stick": np.zeros(60, int)}, metric=True)  # fmt: skip
    with pytest.raises(Refused, match="driver_not_found"):
        stick.form_of(FORM.body()[0], poses, "stick")


def test_the_tip_runs_on_a_circle_about_the_axis():
    t = np.linspace(0, 8, 50)
    pos, quat = turning().at(t)
    body, _ = FORM.body()
    far = np.argmax(np.linalg.norm(body.vertices[:, :2], axis=1))
    tip = np.einsum("fij,j->fi", geom.quat_to_mat(quat), body.vertices[far]) + pos
    reach = np.linalg.norm(tip[:, :2] - [FORM.x, FORM.y], axis=1)
    np.testing.assert_allclose(reach, reach[0], atol=1e-9)
    np.testing.assert_allclose(tip[:, 2], tip[0, 2], atol=1e-9)


@pytest.mark.parametrize("light", [LIGHT, FROM_THE_FRONT], ids=["even", "front"])
@pytest.mark.parametrize("taper", [0.012, 0.0005])
def test_a_stick_ends_where_it_is_seen_to_end(taper, light):
    """Pointed or cut off square, on a lid, in ten frames before the contact and five after everything rests. Light from the
    front makes the end of a square stick brighter than its top: the edge between both is not where the stick ends."""
    lid = Disc(0.09, 0.50, 0.06, 0.04, 0.06)
    form = stick.Form(lid.x, lid.y, lid.height + 0.002, 0.0, 0.0, wide=0.004, high=0.0036, tip=0.1, taper=taper)
    scene, made, t = state(lid), form.body()[0], np.r_[np.arange(10), np.arange(80, 90, 2)] / 30
    true = stick.Turning(form, np.radians(240), np.radians(-24), np.zeros(11), 0, 1, None, np.zeros(13))
    seen, camera = [], scene.view()
    for now, group, pos, quat in zip(t, t > 2, *true.at(t)):
        shown = replace(made, vertices=made.vertices @ geom.quat_to_mat(quat).T + pos)
        picture = np.round(255 * geom.linear_to_srgb(photo(scene, on_top=(shown, PINE), light=light))).astype(np.uint8)
        there, turned = form.place(true.angle + true.rate * now)
        ends = there + np.outer([0.02, 0.095], geom.quat_to_mat(turned)[:, 0])
        seen.append(stick.Sight(float(now), int(group), Picture(picture, camera.size), camera.project(ends)[0]))
    found = stick.turning(seen, camera, lid, taper=stick.POINT if taper > 0.002 else stick.SQUARE)
    assert found.form.tip == pytest.approx(form.tip, abs=0.0015)
    assert found.rate == pytest.approx(true.rate, abs=np.radians(0.5))


def test_on_lid_and_how_it_changes():
    values, lid = np.r_[astuple(FORM), 0.3, -0.4], np.array(astuple(Disc(0.131, 0.529, 0.07, 0.04, 0.071)))
    miss, rows = stick.on_lid(values, lid)
    np.testing.assert_allclose(miss[:2], [-0.001, 0.001], atol=1e-12)
    for k in range(16):
        there, back = (stick.on_lid(values + h[:11], lid + h[11:])[0] for h in _steps(k))
        np.testing.assert_allclose((there - back) / 2e-6, rows[:, k], atol=1e-7)


def _steps(k: int) -> tuple[np.ndarray, np.ndarray]:
    """One of the nine numbers of the form or of the seven of the disc, changed both ways."""
    h = np.zeros(18)
    h[k if k < 9 else k + 2] = 1e-6
    return h, -h


def test_a_steady_turn_is_told_from_one_that_was_held_up():
    seen = [stick.Sight(t, int(t > 3), None, None) for t in (0.0, 1.0, 2.0, 5.0, 6.0, 7.0)]
    even = np.r_[astuple(FORM), 0.3, -0.4, 0.3 - 2 * np.pi, -0.4]
    held = even + np.r_[np.zeros(11), 0.05, 0]
    np.testing.assert_allclose(stick.later(seen, even) @ even, [-2 * np.pi, 0], atol=1e-9)
    np.testing.assert_allclose(stick.steady(seen, even)[1], 0, atol=1e-6)
    np.testing.assert_allclose((stick.later(seen, held) @ held)[0] + 2 * np.pi, 0.05, atol=1e-9)
