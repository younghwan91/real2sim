"""From a picture to a pillow that the engine can start from: `softshape.build`, `scene.build`, first numbers, SuperDex."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "softshape"))
from test_softshape_build import film, recipe

from real2sim.contract import Assets, Masks, Scene, call, load_engine
from real2sim.scene.modules import build as put_together
from real2sim.softshape.modules import build as sewn
from real2sim.sysid.priors import table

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


def test_a_pillow_made_from_a_picture_lies_still(tmp_path: Path) -> None:
    scene, assets, notes = made(tmp_path)
    assert notes["pillow"]["least_area"] > 0.4, "no corner is crushed"
    params = table(Masks.load(tmp_path / "masks"), assets, {"support": "wood"})
    run = load_engine("superdex", scene, params).run([{}])[0]
    assert run is not None, "it starts"
    moved = {
        i: np.linalg.norm(x - x[0], axis=2).max(0)
        for i, x in (("filling", run.soft["pillow"]), ("cover", run.cover["pillow"]))
    }
    print(
        notes["pillow"],
        run.settings["start_beside_mm"],
        run.settings["unsolved_share"],
        f"smallest cell {run.squeeze.min():.3f}",
    )
    print(
        {i: (1e3 * np.quantile(x, [0.5, 0.95, 1])).round(2).tolist() for i, x in moved.items()},
        "mm moved in",
        scene.duration,
        "s: 50, 95, 100 %",
    )
    assert run.squeeze.min() > 0 and all(np.quantile(x, 0.95) < 1e-3 for x in moved.values())
