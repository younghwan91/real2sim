"""Two sewn pillows whose places are known, drawn from a camera that is known, and found again."""

import numpy as np
import pytest

pytest.importorskip("real2sim.softshape")

from real2sim.fall import lying
from real2sim.softshape import pillow, raster

CUT, GATHERED, LITRES, SIZE, FOCAL = (0.66, 0.508), 0.08, 31.0, (1280, 720), 1070.0
TILT, ROLL, HEIGHT = np.radians(12.0), np.radians(1.0), 0.40
PLACES = {"left": (1, 0.030, 0.66, -0.04), "right": (-1, 0.040, 0.68, 0.03)}
CLOCK = np.arange(4) / 30


@pytest.fixture(scope="module")
def seen():
    camera = lying.View(TILT, ROLL, HEIGHT, FOCAL).camera(SIZE, CLOCK, 0.01)
    sewn = pillow._sewn(CUT, LITRES, GATHERED)
    shapes = {i: lying._laid(sewn, *place) for i, place in PLACES.items()}
    drawn = {i: raster.look(s.vertices, s.faces, camera) for i, s in shapes.items()}
    masks = {
        i: np.isfinite(d.depth) & (d.depth <= np.min([x.depth for x in drawn.values()], 0)) for i, d in drawn.items()
    }
    seams = {}
    for i, s in shapes.items():
        uv = camera.project(s.vertices[s.front])[0]
        uv = uv[np.argsort(uv[:, 1])]
        rows = np.arange(600.0, 718.0)
        seams[i] = np.stack([np.interp(rows, uv[:, 1], uv[:, 0]), rows], 1)
    return lying.Seen(SIZE, masks, seams)


def found(seen, litres):
    return lying.lie(
        seen, CUT, GATHERED, litres, FOCAL, CLOCK, 0.01, (np.radians(14.0), np.radians(2.0)), (0.0, np.radians(1.5))
    )


@pytest.mark.slow
def test_camera_and_pillows_are_found_together(seen):
    got = found(seen, LITRES)
    assert np.degrees(abs(got.down - TILT)) < 0.7
    assert abs(got.camera.T()[2, 3] - HEIGHT) < 0.008
    assert got.off_px[0] < 1.5
    for name, (_, x, y, _) in PLACES.items():
        middle = got.shapes[name].vertices[got.shapes[name].front]
        assert np.linalg.norm(middle[len(middle) // 2, :2] - [x, y]) < 0.02


@pytest.mark.slow
def test_the_crests_say_a_little_about_the_filling(seen):
    fits = [found(seen, litres) for litres in (27.0, 31.0, 35.0)]
    assert min(fits, key=lambda f: f.off_px[0]).litres == LITRES
    litres, sigma = lying.filling(fits, (33.0, 1.5))
    assert LITRES < litres < 33.0
    assert 1.0 < sigma < 1.5
