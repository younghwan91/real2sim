"""The solver itself, with our law in it: a cover with the stiffness that was meant, and a small pillow under a weight. Runs in the image of
`engines.zozo`, which .github/workflows/zozo.yml builds for a computer without a graphics card."""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zozo_small as small

from real2sim.cli import main
from real2sim.contract import Assets, Rollout
from real2sim.engines.zozo import Numbers, bodies, press, surface

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("frontend") is None, reason="runs where the solver is, see .github/workflows/zozo.yml"
)
LONG, WIDE = 0.15, 0.05  # m, of a strip


def test_there_is_one_solver_and_nothing_to_fall_back_to() -> None:
    from frontend import App

    [backend] = App.list_backends()
    print(App.probe_backend(backend))
    assert App.get_backend() == backend


def strip(degrees: float, edge: float = 0.005) -> tuple[SimpleNamespace, np.ndarray]:
    """A strip cut out of a panel whose triangles lie along the yarns, at this angle to them, and how far along it each node lies."""
    line = np.arange(-0.1, 0.1 + edge / 2, edge)
    flat, n = np.stack(np.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2), len(line)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    b, c, d = a + n, a + n + 1, a + 1
    even = (np.indices((n - 1, n - 1)).sum(0).ravel() % 2 == 0)[:, None]
    one, two = (
        np.where(even, np.stack([a, b, c], 1), np.stack([a, b, d], 1)),
        np.where(even, np.stack([a, c, d], 1), np.stack([b, c, d], 1)),
    )
    faces, angle = np.concatenate([one, two]), np.radians(degrees)
    along = flat @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    inside = (np.abs(along[faces].mean(1)) < [LONG / 2, WIDE / 2]).all(1)
    used, faces = np.unique(faces[inside], return_inverse=True)
    x = np.column_stack([along[used], np.full(len(used), 0.5)])
    return SimpleNamespace(faces=faces.reshape(-1, 3), flat=flat[used], unloaded=x), along[used, 0]


@pytest.mark.parametrize(("degrees", "load"), [(0.0, 6.0), (90.0, 6.0), (45.0, 0.5)])
def test_the_cover_is_as_stiff_as_was_meant(degrees: float, load: float) -> None:
    """Pulled with `load` N/m: K along a yarn, 4 G / (1 + 2 G / K) along the bias of a strip that is free to get narrower. The loads are small, or
    another row of nodes would come over the line behind which the force pulls."""
    from frontend import App

    cloth, along = strip(degrees)
    numbers, x = Numbers(), cloth.unloaded
    app = App.create("strip")
    scene = app.scene.create()
    cover = press._add_cover(functools.partial(press.put, app, scene), cloth, x, False, numbers)
    cover.pin(np.flatnonzero(along < -LONG / 2 + 0.006).tolist())
    corners = x[cloth.faces]
    size = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    mass = np.bincount(cloth.faces.ravel(), np.repeat(size / 3, 3)) * numbers.cover_kg_m2
    line = float(np.unique(np.round(along, 6))[-4:-2].mean())  # between two rows of nodes
    push = float(load * size.sum() / LONG / mass[along > line].sum())
    scene.force_field.script(
        f"def eval(x, y, z, t):\n    if x > {line!r}:\n        return ({push!r}, 0.0, 0.0)\n    return (0.0, 0.0, 0.0)\n"
    )
    fixed = scene.build()
    session = app.session.create(fixed)
    for key, value in {"gravity": [0, 0, 0], "dt": 1 / 60, "frames": 90, "fps": 60.0, "min-newton-steps": 4}.items():
        session.param.set(key, value)
    session = session.build()
    session.start(blocking=True)
    now = np.asarray(session.get.vertex(90)[0], float)[fixed._map_by_name["cover"]]
    inner = np.abs(along) < 0.03
    stretch = np.polyfit(along[inner], (now - x)[inner, 0], 1)[0]
    ratio = numbers.cover_shear / numbers.cover
    meant = 4 * numbers.cover_shear / (1 + 2 * ratio) if degrees == 45 else numbers.cover
    print(f"at {degrees:g} degrees: {load / stretch:.0f} N/m, meant {meant:.0f}")
    assert load / stretch == pytest.approx(meant, rel=0.05 if degrees == 45 else 0.01)


def test_a_weight_presses_a_small_pillow(
    scene: tuple[Assets, Rollout], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a step of a recipe, `r2s run --local` inside of the image: so it runs on a computer without a graphics card."""
    assets, run = scene
    assets.save(tmp_path / "assets"), run.save(tmp_path / "rollout")
    recipe = tmp_path / "folds.toml"
    recipe.write_text(
        '[inputs]\nrollout = "rollout"\nassets = "assets"\n\n[steps.folds]\nuse = "engines.zozo.folds"\n'
        '\n[results]\nfolds = "folds"\n'
    )
    monkeypatch.setenv("R2S_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("R2S_STORE", str(tmp_path / "store"))
    assert main(["run", str(recipe), "--local"]) == 0
    [folder] = (tmp_path / "runs").glob("folds-*")
    made = Rollout.load(folder / "artifacts" / "folds.rollout")
    before, after = (made.surface(assets, "cushion", t) for t in (0.0, small.END))
    foot = run.at("stone", small.END)[0]
    under = np.linalg.norm(after[:, :2] - foot[:2], axis=1) < 0.02
    top = before[:, 2] > before[under, 2].mean()
    sunk = small.SPEED * (small.END - small.TOUCH)
    assert (before - after)[under & top, 2].max() == pytest.approx(sunk, abs=0.005), "the cloth is under the foot"
    assert after[:, 2].min() > -0.003, "and not under the table"
    faces = np.load(assets.meshes / "cushion_panels.npz")["drawn_faces"]
    assert len(surface.crossings(after[: faces.max() + 1].astype(float), faces)) == 0


def test_it_goes_on_from_a_sample_of_its_own(scene: tuple[Assets, Rollout]) -> None:
    """As after a stop: a new scene, half the step, and the speed that things had is lost. It ends where the run in one piece does."""
    assets, run = scene
    made = bodies.cut(assets, run, "cushion", "stone", small.TOUCH, Numbers())
    pos, quat = run.at("stone", np.arange(round(0.3 * small.HZ), round(small.END * small.HZ) + 1) / small.HZ)
    pos = pos - made.origin
    whole, _ = press._go_on(made, (made.cloth.start, made.filling.start), 0, pos, quat, small.HZ, Numbers())
    assert len(whole) == len(pos) - 1
    cut = len(whole) - 8  # in the middle of the press
    rest, why = press._go_on(made, whole[cut - 1], 1, pos[cut:], quat[cut:], small.HZ, Numbers())
    assert len(rest) == 8, why
    apart = np.linalg.norm(rest[-1][0] - whole[-1][0], axis=1)
    print("mm apart at the end: median", 1e3 * np.median(apart), "at most", 1e3 * apart.max())
    assert np.median(apart) < 2e-4 and apart.max() < 1e-3
