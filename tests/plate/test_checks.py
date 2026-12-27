"""The look check list on films whose numbers are known."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.plate.checks import one_film, smear, table_ratio, two_films

HEIGHT, WIDTH = 240, 320


def shown(light: np.ndarray) -> np.ndarray:
    return np.round(np.clip(geom.linear_to_srgb(light), 0, 1) * 255).astype(np.uint8)


def table() -> np.ndarray:
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    return (0.3 + 0.03 * np.sin(x / 3) + 0.0003 * y)[..., None] * np.array([1.0, 0.7, 0.4])


@pytest.mark.parametrize(("bow", "blur"), [(3.0, 12.0), (5.0, 32.0), (0.0, 6.0)])
def test_smear_of_a_falling_edge(bow, blur):
    rows = np.arange(HEIGHT)
    u = np.clip((rows - 60) / 120, 0, 1)
    edge = 130 + 40 * u - 4 * bow * u * (1 - u)
    x = np.arange(WIDTH) + 0.5
    share = np.clip((x - edge[:, None]) / blur + 0.5, 0, 1)[..., None]
    thing = np.array([0.6, 0.5, 0.05])
    picture = 0.9 * table() * (1 - share) + thing * share  # the falling thing shades the table a little
    nothing = np.zeros((HEIGHT, WIDTH), bool)
    film, things = {0: shown(table()), 50: shown(picture)}, {0: nothing}
    guess = [[130, 60], [170, 180], blur * 1.3, blur * 0.8]
    found = smear(film, things, 50, guess, [0, 1])
    assert found[0] == pytest.approx(bow, abs=0.3)
    assert found[1] == pytest.approx(blur, abs=0.08 * blur)


@pytest.fixture(scope="module")
def scene():
    """A round shadow at the foot of a thing that stands on the left first and on the right later."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    things, light = {}, {}
    for frame in range(10):
        left = 60 if frame < 5 else 200
        things[frame] = (np.abs(x - left) < 12) & (np.abs(y - 90) < 40)
        shadow = 1 - 0.3 * np.exp(-((x - left - 5) ** 2 + (y - 145) ** 2) / 300)
        light[frame] = np.where(things[frame][..., None], [0.5, 0.05, 0.05], table() * shadow[..., None])
    places = {
        "standing": [0, 5], "fallen": [5, 10], "encoded": [0, 4], "not_table": [[0, 0, WIDTH, 20]],
        "driver_window": [260, 20, 50, 50], "driver_frames": [0, 9],
        "edges": {"left": [[48, 60], [48, 120]]}, "faces": {"front": [[50, 55], [70, 55], [70, 125], [50, 125]]},
        "sheen": {}, "smear": {}, "shadow": {"foot": [60, 140, 10, 10]}, "still": {"far": [100, 180, 60, 40]},
    }  # fmt: skip
    return {f: shown(v) for f, v in light.items()}, things, places


def test_numbers_of_one_film(scene):
    film, things, places = scene
    found = one_film(film, things, places)
    assert found["face/front/level/r"] == pytest.approx(shown(np.array([0.5]))[0], abs=0.5)
    assert found["edge/left/px"] < 0.3
    assert found["shadow/foot/g"] == pytest.approx(0.73, abs=0.03)
    assert found["identical/far"] == 1


def test_a_film_equals_itself_and_not_one_without_shadow(scene):
    film, things, places = scene
    same = two_films(film, film, things, places)
    assert set(same.values()) == {0.0}
    bare = {f: shown(np.where(things[f][..., None], [0.5, 0.05, 0.05], table())) for f in film}
    apart = two_films(film, bare, things, places)
    assert apart["ratio/below_feet/error/r"] > 0.02 and apart["driver/0/off_share"] == 0


def test_missing_frames_are_none(scene):
    film, things, places = scene
    fall = {f: film[f] for f in (3, 4)}
    assert table_ratio(fall, things, places) is None
    assert two_films(film, fall, things, places)["ratio/table/error/r"] is None
    assert one_film(fall, things, places)["identical/far"] is None
