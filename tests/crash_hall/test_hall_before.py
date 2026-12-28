"""What stands on the glass before a car that passes, told from the car."""

import numpy as np
import pit_toys as toys
import pytest

from real2sim.contract import Appearance, CameraProfile, Light, Material, Refused
from real2sim.crash.hall import before, below, cover, room
from real2sim.crash.hall.passing import Passing, lamplight

CAMERA = CameraProfile()


def pictures(film, frames):
    return {f: CAMERA.to_linear(film[f] / 255).astype(np.float32) for f in frames}


@pytest.fixture(scope="module")
def passed():
    sheet, impact, camera = toys.underside()
    film = toys.film(CAMERA)
    return film, Passing(camera, sheet, impact, cover.Hull.of(sheet), pictures(film, range(21)))


def test_the_sheet_comes_out_clean(passed):
    """The median of the pictures knows the paint, and neither the seam nor the speck."""
    _, passing = passed
    off = np.abs(passing.behind(passing.picture(passing.light), 10) - toys.behind(toys.paint(), 0.1) - toys.HAZE)
    for place in (toys.SEAM, toys.SPECK, np.s_[:, 120:200]):
        assert np.nanmedian(off[place]) < 0.03


def test_the_light_along_the_way_comes_back(passed):
    found = lamplight(passed[1], CAMERA)
    slope = np.polyfit(np.arange(toys.SIZE[0]), found[20:180].mean(0), 1)[0]
    assert slope == pytest.approx(0.6 / toys.SIZE[0], rel=0.15)


def test_dirt_seams_ropes_and_haze_come_back(passed):
    film, passing = passed
    front, true = before.layer(film, passing, CAMERA, [toys.ROPE]), toys.glass()
    for scene in (0.05, 0.3):
        drawn = scene * (1 - front[..., 3:]) + front[..., :3]
        off = np.abs(drawn - true.before(np.full_like(true.own, scene))).mean(-1)
        assert np.median(off) < 0.01 and np.quantile(off, 0.95) < 0.02
        for place in (toys.SEAM, toys.SPECK, toys.IMAGE):
            assert off[place].mean() < 0.02
    faint = 1 - front[130:170, 101:104, 3]
    np.testing.assert_allclose(np.median(faint, 0), 0.9 * 0.98, atol=0.03)  # a seam goes on, and there is some haze
    assert front[60:90, 201:205, 3].max() < 0.06  # between a speck and what lies below it nothing goes on
    clean = front[150:190, 120:190]
    np.testing.assert_allclose(np.median(clean[..., :3]), toys.HAZE, atol=0.01)
    assert np.median(clean[..., 3]) < 0.06


def test_letters_give_way_to_what_is_above_and_below(passed):
    film, passing = passed
    printed = film.copy()
    printed[:, 60:70, 60:140:3] = 255
    front = before.layer(printed, passing, CAMERA, [toys.ROPE], letters=[[50, 58, 150, 72]])
    assert (front[60:70, 101:104, 3] > 0.4).all()  # the seam goes on
    assert front[60:70, 60:95, 3].max() < 0.1
    at_the_edge = before.layer(film, passing, CAMERA, [toys.ROPE], letters=[[50, 180, 150, 200]])
    np.testing.assert_allclose(at_the_edge[180:, 60:140], at_the_edge[179:180, 60:140].repeat(20, 0), atol=1e-6)


def test_the_floor_is_followed_after_the_touch():
    """It slows down from picture to picture, and what is behind the front half of the car is not looked at any more."""
    sheet, impact, camera = toys.underside()
    way = np.concatenate([np.arange(21) * 0.01, 0.2 + np.cumsum(0.01 - 0.0004 * np.arange(1, 13))])
    film = toys.film(CAMERA, way)
    passing = Passing(camera, sheet, impact, cover.Hull.of(sheet), pictures(film, [*range(21), *range(22, 33, 2)]))
    assert list(passing.gone)[-1] == 32
    found = np.array([passing.gone[f] for f in range(22, 33, 2)])
    np.testing.assert_allclose(found, way[22:33:2] - toys.SPEED * impact.touch_s.value, atol=0.001)
    car = passing.picture(passing.light)
    off = np.abs(passing.behind(car, 32) - toys.behind(toys.paint(), way[32]) - toys.HAZE).mean(-1)
    assert np.nanmedian(off[:, :150]) < 0.03 and np.isnan(off[:, 300:]).all()


def test_a_film_that_begins_with_the_touch_is_refused(passed):
    sheet, impact, camera = toys.underside()
    with pytest.raises(Refused, match="not_passing"):
        Passing(camera, sheet, impact, cover.Hull.of(sheet), pictures(passed[0], range(18, 26)))


def test_the_look_from_below(passed, tmp_path):
    film = passed[0].copy()
    film[:, 160:166, 290:310:2] = 255
    sheet, impact, camera = toys.underside()
    textures = tmp_path / "above" / "textures"
    textures.mkdir(parents=True)
    panes = room.banks(room.read("mga"), room.frame(impact.obstacle.T_world), 20.0)
    room.store(panes, textures / room.FILE)
    above = Appearance({"obstacle": Material([0.7] * 3)}, [Light("world", [0.004] * 3)], CAMERA, textures=textures)
    facts = below.Facts("mga", ropes=[toys.ROPE], gain=[0.7, 0.5, 0.5], empty=[[0, 2, 280, 0, 320, 200]], letters=[[284, 156, 316, 170]])  # fmt: skip
    made, note = below.look(film, camera, sheet, impact, above, facts, tmp_path / "textures")
    assert made.check() == [] and made.front.shape == (200, 320, 4)
    assert made.camera.gain == [0.7, 0.5, 0.5] and made.materials == above.materials
    pit = made.lights[-1]
    assert pit.pos[2] < -1 and (made.textures / pit.picture).exists()
    assert (made.plate_count[:80, 290] == 2).all() and (made.plate_count[:, :280] == 0).all()
    assert (made.plate_count[156:170, 284:316] == 0).all() and made.plate[160:166, 290:310].max() < 0.7
    assert np.isfinite(made.plate).all() and note["seen_behind"] == pytest.approx(40 / 320, abs=0.02)
    assert [p.name for p in room.load(made.textures / room.FILE)][-1] == "pit"
