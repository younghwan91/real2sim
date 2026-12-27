"""Table and wall around things that never leave them, and runs that are no film. Nothing is drawn here."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Appearance, Refused, geom
from real2sim.contract.look import Layers, behind
from real2sim.contract.module import REGISTRY, call
from real2sim.render import modules, surfaces

SIZE = (90, 160)


def _layers(shadow: np.ndarray, alpha: np.ndarray | None = None) -> Layers:
    three = np.repeat(shadow[..., None], 3, -1).astype(np.float32)
    none = np.zeros_like(three)
    return Layers(
        none, np.zeros(SIZE, np.float32) if alpha is None else alpha, 0.7 * three, 0.7 * np.ones_like(three), none, none
    )


@pytest.fixture
def scene(tmp_path):
    """A table of 0.4 whose real shadow at rest is deeper and ends elsewhere than ours, on the left; on the right all is well."""
    x = np.tile(np.arange(SIZE[1]), (SIZE[0], 1))
    ours = np.where(x < 40, 0.6, 1.0)
    real = np.where(x < 46, 0.45, 1.0)
    film = np.repeat((0.4 * real)[..., None], 3, -1).astype(np.float32)
    (tmp_path / "textures").mkdir()
    surfaces.keep(tmp_path / "textures", film, np.ones(SIZE, bool))
    look = Appearance(
        plate=np.full((*SIZE, 3), 0.4, np.float32), plate_count=np.ones(SIZE, int), textures=tmp_path / "textures"
    )
    return look, _layers(ours), film, x


def test_at_rest_the_surfaces_are_the_film(scene) -> None:
    look, rest, film, _ = scene
    made = behind(surfaces.settled(rest, rest, look), look)
    off = 255 * np.abs(geom.linear_to_srgb(made) - geom.linear_to_srgb(film))
    print(f"off by {off.max():.2f} levels at most")
    assert off.max() < 0.5


def test_what_was_wrong_at_rest_is_forgotten_where_the_light_changes(scene) -> None:
    """The shadow on the left goes away: nothing of the old edge may stay. A new one comes on the right."""
    look, rest, film, x = scene
    now = _layers(np.where(x > 120, 0.5, 1.0))
    made = behind(surfaces.settled(now, rest, look), look).mean(-1) / 0.4
    print(
        "left, where the shadow was:",
        made[45, [5, 20, 38, 42, 45]].round(3),
        "middle:",
        made[45, 90].round(3),
        "right:",
        made[45, 150].round(3),
    )
    assert np.abs(made[:, :30] - 1).max() < 0.05
    assert np.abs(made[:, 36:46] - 1).max() < 0.12
    assert np.abs(made[:, 80:100] - film[:, 80:100].mean(-1) / 0.4).max() < 0.02
    assert np.abs(made[:, 135:] - 0.5).max() < 0.02


def test_a_look_without_a_film_of_the_surfaces_stays_as_it_is(scene) -> None:
    look, rest, _, x = scene
    now = _layers(np.where(x > 120, 0.5, 1.0))
    assert surfaces.settled(now, rest, replace(look, textures=None)) is now


def test_a_thing_led_by_hand_is_no_film(truth_domino_simple, tmp_path, monkeypatch) -> None:
    """A force held on a block says that somebody moved it; on the finger that pushes, it is just a number of the run."""
    truth = truth_domino_simple
    assets, rollout = truth.load("assets"), truth.load("rollout")
    drawn = {
        "pictures": [{"png": b"", "plate_share": 1.0, "relit_share": 0.0}],
        "seconds": 1.0,
        "device": "none",
        "renderer": "none",
        "took": [],
    }
    monkeypatch.setattr(modules, "draw", lambda job, what: drawn | {"pictures": drawn["pictures"] * len(what[0])})
    roles = {a.role: a.id for a in assets.items}
    given = {name: truth.dir(name) for name in ("assets", "camera", "appearance")}
    for role in ("dynamic", "driver"):
        folder = tmp_path / role
        replace(rollout, driver_force={roles[role]: np.zeros((len(rollout.t), 3))}).save(folder / "rollout")
        with pytest.raises(Exception) as stopped:
            call(REGISTRY["render.frames"], given | {"rollout": folder / "rollout"}, folder / "out", {"pick": [0]})
        led = isinstance(stopped.value, Refused) and stopped.value.code == "no_result"
        assert led == (role == "dynamic"), stopped.value
