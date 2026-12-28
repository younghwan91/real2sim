"""From a picture to a pillow that the engine can start from: `softshape.build`, `scene.build`, first numbers, SuperDex."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "softshape"))
from test_softshape_build import film, recipe

from real2sim.contract import Assets, Masks, Params, Scene, call, load_engine
from real2sim.scene.modules import build as put_together
from real2sim.softshape.modules import build as sewn
from real2sim.sysid.priors import table
from real2sim.sysid.soft import Lost, doubted, evenly, many

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(importlib.util.find_spec("superdex") is None, reason="runs where the engine is, see engine.yml"),
]


def made(folder: Path) -> tuple[Scene, Assets, dict]:
    """The scene of two pillows that were made from a drawn film, without the weight above them."""
    pillows, _ = film(folder)
    given = {name: folder / name for name in ("clip", "masks", "camera")}
    job = call(sewn, given, folder / "out", recipe(pillows))
    assets = Assets.load(job.outputs["assets"])
    assets.items = [a for a in assets.items if "pillow" in a.id]
    given = {"camera": job.outputs["camera"], "assets": assets.save(folder / "pillows"), "poses": job.outputs["poses"]}
    return Scene.load(call(put_together, given, folder / "scene").outputs["scene"]), assets, job.notes


@dataclasses.dataclass(frozen=True)
class Start:
    """Whether a pillow starts with a set of numbers, for another process: how far beside the picture, how far it moves, its smallest cell."""

    scene: Scene
    params: Params

    def __call__(self, numbers: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float] | Lost:
        with warnings.catch_warnings(record=True) as told:
            run = load_engine("superdex", self.scene, self.params, push=2.5).run([numbers])[0]
        if run is None:
            return Lost(str(told[-1].message))
        moved = np.concatenate([x["pillow"][-1] - x["pillow"][0] for x in (run.soft, run.cover)])
        spread = 1e3 * np.quantile(np.linalg.norm(moved, axis=1), (0.5, 0.95, 1))
        return np.array(run.settings["start_beside_mm"]["pillow"]), spread, float(run.squeeze.min())


def test_a_pillow_made_from_a_picture_lies_still_with_any_first_guess(tmp_path: Path) -> None:
    """With the first guess itself, and with sixteen random sets around it as `sysid.soft` draws them, from the loosest top to an even filling."""
    scene, assets, notes = made(tmp_path)
    assert notes["pillow"]["least_area"] > 0.4, "no corner is crushed"
    params = table(Masks.load(tmp_path / "masks"), assets, {"support": "wood"}, fluffed=["pillow"])
    unknowns = doubted(params, scene, "pillow", ("exponent", "loss", "bending"), 0.0)
    rows = [
        {u.name: u.value(x) for u, x in zip(unknowns, row)} for row in evenly(np.random.default_rng(0), unknowns, 16)
    ]
    loose = [row["/objects/pillow:fluffed_share"] for row in rows]
    assert min(loose) < 0.03 and max(loose) > 0.3
    for row, said in zip([{}, *rows], many(Start(scene, params), [{}, *rows], 4, 1500.0), strict=True):
        print({name.rpartition(":")[2]: float(f"{x:.3g}") for name, x in row.items()}, said)
        assert not isinstance(said, Lost), said.why
        beside, moved, smallest = said
        assert beside[0] < 3 and moved[1] < 1 and smallest > 0.05
