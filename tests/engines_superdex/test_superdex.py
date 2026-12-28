"""The SuperDex adapter against formulas and against its own promises.

The engine is not installed on the host. What needs it is skipped there and runs in the engine's image, see `on_modal.py`.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "engines"))
from checks import G, Thing, build
from test_filling import grid

from real2sim.contract import Params, Quantity, Refused, Rollout, Rope, Scene, Shape, Soft, call, load_engine, mesh
from real2sim.engines.superdex import cloth, filling, woven
from real2sim.engines.superdex.modules import rollout

installed = pytest.mark.skipif(
    importlib.util.find_spec("superdex") is None, reason="runs in the engine's image, see above"
)
UP = [1.0, 0, 0, 0]
FOAM = {"young": 1200.0, "poisson": 0.0}
OURS = Path("/opt/real2sim-superdex")


def scene(
    folder: Path, seconds: float, nodes: np.ndarray, cells: np.ndarray, things: dict[str, Thing], **changes
) -> Scene:
    """One soft thing of foam, `block`, and rigid ones of steel."""
    base = build(folder, {i: dataclasses.replace(x, surface="steel") for i, x in things.items()}, seconds)
    soft = changes.pop("soft", Soft("solid", material="foam"))
    made = dataclasses.replace(
        base,
        roles=base.roles | {"block": "dynamic"},
        surfaces=base.surfaces | {"block": "foam"},
        soft={"block": soft},
        soft0={"block": nodes},
        cells={"block": cells},
        soft_hz=60.0,
        **changes,
    )
    assert made.problems() == []
    return made


def numbers(foam: dict, friction: float = 0.0, **more: float) -> Params:
    """`more`: names of what belongs to a thing, with `__` for the slash and the colon."""
    names = {f"/materials/foam:{k}": v for k, v in foam.items()} | {f"/objects/block:{k}": v for k, v in more.items()}
    names |= {f"/pairs/{k}:friction": friction for k in ("foam__steel", "foam__support", "steel__support")}
    return Params({k: Quantity(float(v), "1", 0, -1, 1e9, "truth", "test") for k, v in names.items()})


def simulate(scene: Scene, params: Params, **settings: float) -> Rollout:
    steel = "steel" in scene.surfaces.values()
    params = Params({k: q for k, q in params.values.items() if steel or "steel" not in k})
    made = load_engine("superdex", scene, params, **settings).run([{}])[0]
    assert made is not None and made.problems() == []
    return made


def press(speed: float, height: float) -> dict[str, Thing]:
    """A slab whose underside is at `height` at the start and goes straight down."""
    way = lambda t: (np.stack([0 * t, 0 * t, height + 0.01 - speed * t], -1), np.tile(UP, (len(t), 1)))
    return {"slab": Thing(Shape("box", [0.3, 0.3, 0.02]), (0, 0, height + 0.01), role="driver", motion=way)}


def pillow(n: int = 12) -> dict:
    """Two square panels sewn together around a filling that ends 2 mm inside; `soft`, nodes, cells and the cloth."""
    side, thick = 0.3, 0.1
    line = np.linspace(-side / 2, side / 2, n + 1)
    flat = np.stack(np.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    rim = np.abs(flat).max(1) > side / 2 - 1e-9
    number = np.arange(len(flat))
    lower = np.where(rim, number, len(flat) + np.cumsum(~rim) - 1)
    high = lambda x, y: thick / 2 * ((1 - (2 * x / side) ** 2) * (1 - (2 * y / side) ** 2)) ** 0.5
    top = high(*flat.T)
    x = np.concatenate([np.c_[0.96 * flat, thick / 2 + top], np.c_[0.96 * flat, thick / 2 - top][~rim]])
    x[:, 2] -= x[:, 2].min()
    upper = []
    for i, j in np.ndindex(n, n):  # diagonals in turn, so that at every corner one runs into it
        a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
        upper += [[a, b, b + 1], [a, b + 1, a + 1]] if (i + j) % 2 == 0 else [[a, b, a + 1], [b, b + 1, a + 1]]
    upper = np.array(upper)
    faces = np.concatenate([upper, lower[upper][:, ::-1]])
    nodes, cells = grid((2, 2, 2), (6, 6, 3))
    nodes[:, 2] -= 1
    inside = 0.96 * side / 2 * 0.9 * nodes[:, :2]
    nodes = np.c_[inside, thick / 2 + nodes[:, 2] * (high(*inside.T) - 2.5e-3)]
    return {
        "nodes": nodes, "cells": cells, "soft": Soft("solid", thickness=3e-4, material="foam", cover="loose"),
        "cover0": {"block": x}, "cover_faces": {"block": faces},
        "cover_flat": {"block": np.concatenate([flat, flat[~rim]])},
    }  # fmt: skip


CLOTH = {"cover": 3000.0, "cover_shear": 45.0, "bending": 2e-5, "rub": 0.4}

# --- without the engine ------------------------------------------------------------------------------


def test_what_it_cannot_do_it_refuses(tmp_path: Path) -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (2, 2, 2))
    plain = scene(tmp_path, 1.0, nodes, cells, press(0.01, 0.1))
    good = numbers(FOAM)
    load_engine("superdex", plain, good)
    for change, word in (
        ({"/materials/foam:young": -1.0}, "impossible_value"),
        ({"/materials/wool:young": 1.0}, "unknown_parameter"),
        ({"/materials/foam:cover_shear": 45.0}, "no_yarns"),
    ):
        values = good.values | {k: Quantity(v, "1", 0, -9, 1e9, "truth", "test") for k, v in change.items()}
        with pytest.raises(Refused) as told:
            load_engine("superdex", plain, Params(values))
        assert told.value.code == word
    for lacking, word in (("/materials/foam:poisson", "no_material"), ("/pairs/foam__steel:friction", "no_friction")):
        with pytest.raises(Refused) as told:
            load_engine("superdex", plain, Params({k: q for k, q in good.values.items() if k != lacking}))
        assert told.value.code == word


def test_finer_cloth_keeps_the_old_nodes_and_the_area() -> None:
    made = pillow(4)
    x, faces, flat = made["cover0"]["block"], made["cover_faces"]["block"], made["cover_flat"]["block"]
    (places, cut), small = cloth.finer([x, flat], faces, 2)
    assert np.array_equal(places[: len(x)], x) and len(small) == 16 * len(faces)
    assert mesh.sizes(places, small).sum() == pytest.approx(mesh.sizes(x, faces).sum())
    assert len(mesh.seam(small, cut)) == 4 * len(mesh.seam(faces, flat))


# --- with the engine ---------------------------------------------------------------------------------


@installed
def test_the_library_has_the_laws_of_the_formulas(monkeypatch: pytest.MonkeyPatch) -> None:
    import superdex.physics

    monkeypatch.setenv("LD_LIBRARY_PATH", f"{superdex.physics.__path__[0]}/_native")
    assert filling.check([str(OURS / "filling_check")]) and woven.check([str(OURS / "woven_check")])


@installed
@pytest.mark.parametrize(
    "foam",
    [FOAM, {"young": 1200.0, "poisson": 0.2, "exponent": 3.0}, FOAM | {"tension": 0.01}],
    ids=["plain", "fibres", "weak"],
)
def test_a_squeezed_cube_follows_the_formula(foam: dict, tmp_path: Path) -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (4, 4, 4))
    made = simulate(scene(tmp_path, 3.0, nodes, cells, press(0.025, 0.101)), numbers(foam, density=30.0), push=1e-3)
    x, up = made.soft["block"].astype(float), made.driver_force["slab"][:, 2]
    height = (x[:, nodes[:, 2] > 0.099, 2].mean(1) - x[:, nodes[:, 2] < 1e-9, 2].mean(1)) / 0.1
    for long in (0.8, 0.6, 0.4) if "tension" not in foam else (0.8,):  # then it slips away sideways, nothing holds it
        k = np.abs(height - long).argmin()
        stress, _ = filling.squeezed(height[k], foam["young"], foam["poisson"], foam.get("exponent", 3.0))
        assert np.interp(made.soft_t[k], made.t, up) == pytest.approx(-stress * 0.01, rel=0.03), (
            f"at {long} of its height"
        )


@installed
def test_a_loose_top_gives_way_first(tmp_path: Path) -> None:
    """Two springs in a row: the pressure is the same in both, and what they give adds up."""
    nodes, cells = grid((0.1, 0.1, 0.1), (3, 3, 10))
    block = scene(tmp_path, 2.0, nodes, cells, press(0.025, 0.101))
    made = simulate(block, numbers(FOAM, density=30.0, fluffed=0.04, fluffed_share=0.1), push=1e-3)
    x, up = made.soft["block"].astype(float), made.driver_force["slab"][:, 2]
    height = x[:, nodes[:, 2] > 0.099, 2].mean(1) - x[:, nodes[:, 2] < 1e-9, 2].mean(1)
    shorter = lambda pressure, mu: (np.sqrt((pressure / mu) ** 2 + 4) - pressure / mu) / 2  # of mu (1/l - l) = pressure
    for k in np.abs(height[:, None] - [0.09, 0.08, 0.07]).argmin(0):
        pressure = np.interp(made.soft_t[k], made.t, up) / 0.01
        assert height[k] == pytest.approx(0.06 * shorter(pressure, 600) + 0.04 * shorter(pressure, 60), abs=2e-3)


@installed
@pytest.mark.parametrize("cover", [{}, {"cover": 800.0}, CLOTH], ids=["bare", "tied", "loose"])
def test_a_pillow_stands_still_where_it_was_seen(cover: dict, tmp_path: Path) -> None:
    made = pillow()
    nodes, cells, soft = made.pop("nodes"), made.pop("cells"), made.pop("soft")
    if "rub" not in cover:
        made, soft = {}, Soft("solid", thickness=3e-4, material="foam")
        nodes = nodes - [0, 0, nodes[:, 2].min()]
    one = scene(tmp_path, 1.0, nodes, cells, {}, soft=soft, **made)
    rest = simulate(one, numbers(FOAM | cover, 0.4, density=40.0))
    for name, seen in (("soft", nodes), ("cover", one.cover0.get("block"))):
        if seen is not None:
            x = getattr(rest, name)["block"]
            assert np.abs(x[0] - seen).max() < 2e-4
            assert np.linalg.norm(x - x[0], axis=2).max() < 1e-3, name
    assert rest.squeeze.min() > 0.3


def two_pillows(folder: Path, aside: float) -> tuple[Scene, Params]:
    """One on the round top of another, `aside` m from its middle."""
    made = pillow(8)
    up = lambda x: x + [aside, 0, 0.097]
    base = scene(folder, 0.5, made.pop("nodes"), made.pop("cells"), {}, **made)
    both = lambda table, move=lambda x: x: table | {"upper": move(table["block"])}
    two = dataclasses.replace(
        base,
        roles=both(base.roles),
        surfaces=both(base.surfaces),
        soft=both(base.soft),
        soft0=both(base.soft0, up),
        cells=both(base.cells),
        cover0=both(base.cover0, up),
        cover_faces=both(base.cover_faces),
        cover_flat=both(base.cover_flat),
    )
    params = numbers(FOAM | CLOTH, 0.4, density=40.0)
    params.values |= {"/objects/upper:density": params.values["/objects/block:density"]}
    params.values["/pairs/foam__foam:friction"] = params.values["/pairs/foam__support:friction"]
    return two, params


@installed
def test_a_pillow_carries_another_one(tmp_path: Path) -> None:
    two, params = two_pillows(tmp_path, 0.0)
    rest = simulate(two, params)
    for name in ("block", "upper"):
        x = rest.cover[name]
        assert np.linalg.norm(x - x[0], axis=2).max() < 1e-3, name


@installed
def test_a_pillow_that_slides_off_has_no_start(tmp_path: Path) -> None:
    """Two centimetres beside the middle of the round top the upper one comes to rest four to seven centimetres away."""
    two, params = two_pillows(tmp_path, 0.02)
    params = Params({k: q for k, q in params.values.items() if "steel" not in k})
    with pytest.warns(UserWarning, match="a run is given up: no rest"):
        assert load_engine("superdex", two, params).run([{}]) == [None]


@installed
def test_a_band_lets_a_ball_down_on_a_pillow(tmp_path: Path) -> None:
    made = pillow()
    nodes, cells = made.pop("nodes"), made.pop("cells")
    ball = {"ball": Thing(Shape("sphere", [0.05]), (0.01, 0, 0.18))}
    rope = Rope(
        "strap", "ball", [0, 0, 0.05], [0.01, 0, 0.83], speed=0.1, start=0.2, let_go=0.4, stretch=1.34, length=0.6,
        width=0.05, turn=0.2,
    )  # fmt: skip
    block = scene(tmp_path, 3.0, nodes, cells, ball, ropes=[rope], **made)
    params = numbers(FOAM | CLOTH, 0.4, density=40.0)
    params.values["/objects/ball:density"] = Quantity(4000.0, "1", 0, -1, 1e9, "truth", "test")
    down = simulate(block, params)
    share = down.rope_pull["strap"] / (4000 * mesh.solid(mesh.sphere(0.05))[0] * G)
    assert share[down.t < 0.2] == pytest.approx(1, abs=0.02)
    assert np.diff(down.rope_top["strap"][:, 2]).max() < 1e-9, "the hand never goes up"
    assert share[-1] == pytest.approx(0.4, abs=0.08), "it stops when it feels no more than this"
    assert {(c["a"], c["b"]) for c in down.contacts} == {("ball", "block")}
    assert down.overlap.max() < 2e-3 and down.squeeze.min() > 0
    assert rope.turned(UP, down.quat["ball"][-1]) > 0.02, "the band turns it"


@installed
def test_a_twisted_band_turns_its_weight_back(tmp_path: Path) -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (2, 2, 2))
    weight = {"weight": Thing(Shape("box", [0.1] * 3), (1.0, 0, 0.5))}
    rope = Rope(
        "strap",
        "weight",
        [0, 0, 0.05],
        [1.0, 0, 1.15],
        speed=0.0,
        start=0.0,
        width=0.1,
        turn=0.5,
        stretch=1.34,
        length=0.6,
    )
    made = simulate(scene(tmp_path, 3.0, nodes, cells, weight, ropes=[rope]), numbers(FOAM, 0.4, density=30.0))
    slow = np.sqrt(G * 0.1**2 / (12 * 0.6 * 0.1**2 / 6))  # rad/s: it swings as a torsion pendulum does
    turned = [rope.turned(UP, now) for now in made.quat["weight"]]
    np.testing.assert_allclose(turned, 0.5 * (1 - np.cos(slow * made.t)), atol=0.03)
    np.testing.assert_allclose(
        made.pos["weight"], [[1.0, 0, 0.5]] * len(made.t), atol=3e-3, err_msg="and it hangs still"
    )


@installed
def test_the_same_numbers_give_the_same_bytes(tmp_path: Path) -> None:
    made = pillow(6)
    nodes, cells = made.pop("nodes"), made.pop("cells")
    one = scene(tmp_path, 0.3, nodes, cells, press(0.1, 0.105), **made)
    engine = load_engine("superdex", one, numbers(FOAM | CLOTH, 0.4, density=40.0))
    first, other, again = engine.run([{}, {"/materials/foam:young": 900.0}, {}])
    assert np.array_equal(first.cover["block"], again.cover["block"])
    assert np.array_equal(first.soft["block"], again.soft["block"])
    assert not np.array_equal(first.soft["block"], other.soft["block"])


@installed
def test_the_step_of_a_recipe_runs(tmp_path: Path) -> None:
    made = pillow(6)
    nodes, cells = made.pop("nodes"), made.pop("cells")
    scene(tmp_path, 0.5, nodes, cells, press(0.1, 0.12), **made).save(tmp_path / "scene")
    numbers(FOAM | CLOTH, 0.4, density=40.0).save(tmp_path / "params")
    job = call(
        rollout, {"scene": tmp_path / "scene", "params": tmp_path / "params"}, tmp_path / "out", {"iterations": 6}
    )
    down = Rollout.load(tmp_path / "out/rollout")
    assert down.settings["iterations"] == 6 and down.cover["block"].shape[1] == len(made["cover0"]["block"])
    assert job.notes["moves_before_the_touch_mm"] < 1 and 0 < job.notes["smallest_squeeze"] < 1
