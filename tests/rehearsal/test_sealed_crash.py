"""The sealed test of the crash, rehearsed on films that anybody may see: `recipes/crash-sealed.toml` up to the camera, with another film in the place
of the sealed one. That one is probably 768 x 512 and was taken by a camera whose place nobody knows, so these are, too.

    git push origin HEAD:slow/rehearsal && gh run watch       # a quarter of an hour on four cores; nothing of the sealed test is opened
"""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import pytest

from real2sim.contract import Impact
from real2sim.core import PROJECT, clips, runner
from real2sim.core.discover import discover
from real2sim.core.recipe import load
from real2sim.core.store import Store

pytestmark = pytest.mark.slow

STANDS = {"from_wall": 1.65, "beside": 6.19, "above": 1.48}  # as the recipe assumes it
OFF = [{}] + [
    {name: by} for name, by in itertools.product(STANDS, (-0.3, 0.3))
]  # m, by how much the assumption is wrong
DRAWN = """
extends = "{project}/recipes/mock-crash.toml"
[steps.staged]
params = {{ speed = 11.056, pictures = 24 }}
"""
REHEARSAL = """
extends = "{project}/recipes/crash-sealed.toml"
[inputs]
clip = {{ path = "{film}", holdout = true }}
[facts]
day = "5 June 2007" # so that `cut` lets it pass
trigger_picture = 21
stands = {{ {stands}, sigma = 0.3, f_px = 1900.0 }}
"""


@pytest.fixture(scope="session")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    """One for all processes that share the work: the model of the car is read once."""
    discover()
    wanted = [
        file for file in clips.files("nhtsa-yaris-5677") if file.name.endswith(("yaris-coarse-v1l.zip", "C013.avi"))
    ]
    assert len(wanted) == 2 and not clips.fetch(wanted)
    return Store(tmp_path_factory.getbasetemp().parent / "rehearsal-store")


def small(film: Path, to: Path) -> Path:
    """As large as the sealed film, in pixels and in bytes for each picture."""
    how = ["-vf", "scale=768:512", "-c:v", "mpeg4", "-b:v", "470k"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), *how, str(to)], check=True)
    return to


def run(recipe: str, folder: Path, store: Store, until: str) -> Path:
    (folder / f"{until}.toml").write_text(recipe)
    record = runner.run(load(folder / f"{until}.toml", until=until), store, folder / until, say=lambda _: None)
    row = record["steps"][until]
    assert row["status"] in ("done", "cached"), row.get("refusal") or row.get("error") or record["steps"]
    print(row.get("notes"))
    return folder / until / "artifacts"


def found(film: Path, folder: Path, store: Store, off: dict[str, float]) -> Impact:
    stands = ", ".join(f"{name} = {value + off.get(name, 0.0):.2f}" for name, value in STANDS.items())
    recipe = REHEARSAL.format(project=PROJECT, film=film, stands=stands)
    return Impact.load(run(recipe, folder, store, "camera") / "camera.impact")


@pytest.mark.parametrize("off", OFF, ids=str)
def test_the_open_film(store: Store, tmp_path: Path, off: dict[str, float]) -> None:
    """Its laboratory measured 56.3 km/h. Whole and with the place of its camera known, its first touch comes out between 20.3 and 20.8 ms."""
    whole = PROJECT / "data/clips/nhtsa-yaris-5677/films/v05677C013.avi"
    impact = found(small(whole, tmp_path / "small.avi"), tmp_path, store, off)
    assert impact.speed.value * 3.6 == pytest.approx(56.3, rel=0.005)
    assert impact.touch_s.value == pytest.approx(0.0205, abs=0.0007) and impact.touch_s.sigma < 0.0007


@pytest.mark.parametrize("off", OFF, ids=str)
def test_a_drawn_film_at_the_speed_of_the_sealed_one(store: Store, tmp_path: Path, off: dict[str, float]) -> None:
    """Its camera stands 0.14 m nearer than the recipe assumes, and is wrong by `off` on top of that."""
    truth = run(DRAWN.format(project=PROJECT), tmp_path, store, "shot")
    film, staged = truth / "shot.clip" / "film.mp4", Impact.load(truth / "staged.impact")
    impact = found(small(film, tmp_path / "small.avi"), tmp_path, store, off)
    assert impact.speed.value == pytest.approx(staged.speed.value, rel=0.005)
    assert impact.touch_s.value == pytest.approx(staged.touch_s.value, abs=0.0007) and impact.touch_s.sigma < 0.0007
