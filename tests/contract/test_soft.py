"""Things that bend, the ropes that hold them or something else, and what engines and renderers read of both."""

import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import (
    ArtifactError,
    Asset,
    Assets,
    Camera,
    Params,
    Poses,
    Quantity,
    Refused,
    Rollout,
    Rope,
    Scene,
    Shape,
    Soft,
    Tracks,
    firmness,
    geom,
    mesh,
    only_simulated,
    placed,
    rescale,
)
from real2sim.synth import pillow

SIZE = np.array([0.3, 0.2, 0.1])
WHERE = np.array([0.4, 1.0, 0.05])  # the pillow's centre of mass, it lies on the table
GRIP = [0.0, 0.0, 0.12]  # where the strap holds the weight, above its centre of mass


def brick(counts=(4, 3, 3), size=SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and tetrahedra of a box around the origin."""
    axes = [np.linspace(-s / 2, s / 2, n) for s, n in zip(size, counts)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    number = np.arange(len(nodes)).reshape(counts)
    cells = []
    for corner in itertools.product(*(range(n - 1) for n in counts)):
        for order in itertools.permutations(range(3)):  # from corner to corner along the three axes
            way = np.cumsum([corner, *np.eye(3, dtype=int)[list(order)]], axis=0)
            cells.append([number[tuple(p)] for p in way])
    cells = np.array(cells)
    turned = mesh.sizes(nodes, cells) < 0
    cells[turned] = cells[turned][:, [0, 2, 1, 3]]
    return nodes, cells


@pytest.fixture
def assets(tmp_path: Path) -> Assets:
    """A pillow whose drawn mesh is finer and a little larger than its body, a weight, and the strap that lets it down."""
    folder = tmp_path / "meshes"
    folder.mkdir()
    weight, strap = mesh.box((0.1, 0.1, 0.1), 0.01), mesh.box((0.03, 0.002, 1.0)).moved((0, 0, 0.5))
    skin = mesh.box(SIZE + 0.01, 0.02)
    for name, made in (("pillow", skin), ("weight", weight), ("strap", strap)):
        mesh.write_obj(folder / f"{name}.obj", made)
    nodes, cells = brick()
    which, shares = mesh.hang(skin.vertices, nodes)
    pillow = Asset("pillow", "dynamic", [], "pillow.obj", float(SIZE.prod()), [], surface="cotton",
                   soft=Soft("solid", thickness=0.0005, material="fibre", patches={"corner": [0, 1]}))  # fmt: skip
    held = Asset("weight", "dynamic", [Shape("box", [0.1] * 3, rounding=0.01)], "weight.obj", 1e-3, [0.0017] * 3)
    return Assets(
        [pillow, held, Asset("strap", "drawn", [], "strap.obj", 0.0, [])],
        folder,
        metric=True,
        nodes={"pillow": nodes},
        cells={"pillow": cells},
        follow_nodes={"pillow": which},
        follow_weights={"pillow": shares.astype(np.float32)},
        support=[[-1.0, 0.2], [1.0, 0.2], [1.0, 2.0], [-1.0, 2.0]],
    )


@pytest.fixture
def scene(assets: Assets, tmp_path: Path) -> Scene:
    folder = tmp_path / "mjcf"
    folder.mkdir()
    (folder / "scene.xml").write_text('<mujoco><worldbody><body name="weight"/></worldbody></mujoco>')
    return Scene(
        folder,
        {"pillow": "dynamic", "weight": "dynamic"},
        {"pillow": "cotton", "weight": "iron"},
        True,
        duration=1.0,
        pos0={"weight": WHERE + [0, 0, 0.3]},
        quat0={"weight": np.array([1.0, 0, 0, 0])},
        linvel0={"weight": np.zeros(3)},
        angvel0={"weight": np.zeros(3)},
        soft={"pillow": assets.get("pillow").soft},
        soft0={"pillow": assets.nodes["pillow"] + WHERE},
        cells=dict(assets.cells),
        ropes=[Rope("strap", "weight", GRIP, [0.4, 1.0, 1.47], speed=0.1, start=0.2)],
        support=assets.support,
    )


@pytest.fixture
def rollout(scene: Scene) -> Rollout:
    """The weight goes down at 0.1 m/s, and the pillow gets flat in step with it."""
    t, soft_t = np.arange(481) / 480, np.arange(61) / 60
    down = np.zeros((len(t), 3))
    down[:, 2] = -0.1 * t
    pos, x = scene.pos0["weight"] + down, scene.soft0["pillow"]
    flat = 1 - 0.5 * soft_t[:, None] * [0, 0, 1.0]
    return Rollout(
        t,
        {"weight": pos},
        {"weight": np.tile([1.0, 0, 0, 0], (len(t), 1))},
        0 * t,
        engine="toy@1",
        soft_t=soft_t,
        soft={"pillow": (x * flat[:, None]).astype(np.float32)},
        unloaded={"pillow": x.astype(np.float32)},
        squeeze=1 - 0.5 * t,
        rope_top={"strap": scene.ropes[0].top + down},
        rope_low={"strap": pos + GRIP},
        rope_pull={"strap": 9.81 * (1 - t)},
        driver_force={"weight": down * [0, 0, -500.0]},
    )


# --- files ------------------------------------------------------------------------------------------------------------


def test_soft_things_and_ropes_survive_a_round_trip(assets: Assets, scene: Scene, rollout: Rollout, tmp_path) -> None:
    for name, value in (("assets", assets), ("scene", scene), ("rollout", rollout)):
        back = type(value).load(value.save(tmp_path / "out" / name))
        type(value).load(back.save(tmp_path / "again" / name))
        for f in dataclasses.fields(value):
            old, new = getattr(value, f.name), getattr(back, f.name)
            if f.metadata.get("store") == "arrays":
                assert set(old) == set(new)
                for i in old:
                    np.testing.assert_array_equal(new[i], old[i])
                    assert new[i].dtype == old[i].dtype
            elif f.metadata.get("store") is None:
                assert new == old


OLD = {  # what the files said before anything could bend
    "assets": {"type", "spec", "items", "meshes", "metric", "size_sigma", "arrays"},
    "scene": {"type", "spec", "mjcf", "roles", "surfaces", "metric", "t0", "duration", "record_hz", "arrays"},
    "rollout": {"type", "spec", "contacts", "engine", "settings", "arrays"},
    "camera": {"type", "spec", "size", "metric", "scale_sigma", "scale_anchor", "residual_px", "arrays"},
    "appearance": {"type", "spec", "materials", "lights", "camera", "textures", "painted_on", "arrays"},
}


def test_an_artifact_without_soft_things_is_written_as_before(truth_domino, tmp_path) -> None:
    for name, keys in OLD.items():
        said = json.loads((truth_domino.load(name).save(tmp_path / name) / f"{name}.json").read_text())
        assert set(said) == keys, name
        assert not [a for a in said["arrays"] if a.split("/")[0] in ("soft", "soft_t", "nodes", "cells", "squeeze")]
        if name == "assets":
            assert all("soft" not in a for a in said["items"])
        if name == "appearance":
            assert "gain_t" not in said["camera"] and all("through" not in m for m in said["materials"].values())


# --- what is refused --------------------------------------------------------------------------------------------------


def edit(table: np.ndarray, *where: int, to: float | np.ndarray) -> np.ndarray:
    table = np.array(table)
    table[where] = to
    return table


def soft(value: Assets | Scene, **change: object) -> None:
    """Another `Soft` for the pillow."""
    if isinstance(value, Assets):
        value.items = [dataclasses.replace(a, soft=dataclasses.replace(a.soft, **change)) if a.soft else a
                       for a in value.items]  # fmt: skip
    else:
        value.soft = {i: dataclasses.replace(s, **change) for i, s in value.soft.items()}


def thing(value: Assets, i: str, **change: object) -> None:
    value.items = [dataclasses.replace(a, **change) if a.id == i else a for a in value.items]


def body(value: Assets | Scene, name: str, table: np.ndarray) -> None:
    getattr(value, name)["pillow"] = table


def rope(value: Scene, **change: object) -> None:
    value.ropes = [dataclasses.replace(value.ropes[0], **change)]


REFUSED = {
    "assets": {
        "1 of 72 cells are flat or turned": lambda a: body(
            a, "cells", edit(a.cells["pillow"], 3, to=a.cells["pillow"][3][[1, 0, 2, 3]])
        ),
        "every node belongs to a cell": lambda a: body(a, "nodes", np.vstack([a.nodes["pillow"], [0, 0, 0.2]])),
        "cells must be numbers of nodes": lambda a: body(a, "cells", edit(a.cells["pillow"], 0, 0, to=99)),
        r"cells has shape \(72, 3\)": lambda a: body(a, "cells", a.cells["pillow"][:, :3]),
        "nodes is not finite": lambda a: body(a, "nodes", edit(a.nodes["pillow"], 5, 1, to=np.nan)),
        "add up to 1": lambda a: body(a, "follow_weights", a.follow_weights["pillow"] * 1.01),
        "follow_weights is not finite": lambda a: body(a, "follow_weights", a.follow_weights["pillow"] * np.nan),
        "numbers of the 36 nodes of `outside`": lambda a: body(
            a, "follow_nodes", edit(a.follow_nodes["pillow"], 0, 0, to=36)
        ),
        "follow_nodes has shape": lambda a: body(a, "follow_nodes", a.follow_nodes["pillow"][:-1]),
        "follow_weights has shape": lambda a: body(a, "follow_weights", a.follow_weights["pillow"][:, :-1]),
        "hangs up to .* mm beside": lambda a: body(a, "follow_weights", np.roll(a.follow_weights["pillow"], 1, 0)),
        "nodes, cells must cover exactly the soft things": lambda a: [a.nodes.clear(), a.cells.clear()],
        "volume is 1 m": lambda a: thing(a, "pillow", volume=1.0),
        "beside the origin of the asset frame": lambda a: body(a, "nodes", a.nodes["pillow"] + WHERE),
        "its cells are its only shape": lambda a: thing(a, "pillow", collision=[Shape("sphere", [0.1])]),
        "a soft thing is dynamic": lambda a: thing(a, "pillow", role="static"),
        "weight has no collision shape": lambda a: thing(a, "weight", collision=[]),
        "patch 'corner' must be a name for some": lambda a: soft(a, patches={"corner": [0, 36]}),
        "bad material name": lambda a: soft(a, material="Fibre"),
        "a solid with a thickness": lambda a: soft(a, thickness=-1.0),
        "only a solid has a loose cover": lambda a: covered(a, thickness=0.0),
        "gathered 0.1 is a share": lambda a: soft(a, gathered=0.1),
        "expected one of": lambda a: soft(a, kind="jelly"),
        "counter-clockwise": lambda a: setattr(a, "support", a.support[::-1]),
        "support has shape": lambda a: setattr(a, "support", [[0.0, 0.0, 0.0]] * 4),
    },
    "scene": {
        "lowest node lies 2.0 mm below the table": lambda s: [
            setattr(s, "support", []),
            body(s, "soft0", s.soft0["pillow"] - [0, 0, 0.002]),
        ],
        "soft and must not be in scene.xml": lambda s: s.xml.write_text(
            '<mujoco><worldbody><body name="weight"/><body name="pillow"/></worldbody></mujoco>'
        ),
        "scene.xml has no body weight": lambda s: s.xml.write_text("<mujoco/>"),
        "pos0 must cover exactly the dynamic rigid bodies": lambda s: s.pos0.update(pillow=np.zeros(3)),
        "soft0 and cells must cover": lambda s: s.soft0.clear(),
        "a scene names its material": lambda s: soft(s, material=""),
        "multiple of soft_hz": lambda s: setattr(s, "soft_hz", 100.0),
        "neither background nor drawn": lambda s: [s.roles.update(strap="drawn"), s.surfaces.update(strap="strap")],
        "object id weight appears twice": lambda s: rope(s, id="weight"),
        "table is no dynamic thing": lambda s: rope(s, body="table"),
        "needs one of the patches of pillow": lambda s: rope(s, body="pillow"),
        r"patches of pillow, \['corner'\], and no point": lambda s: rope(s, body="pillow", point=None, patch="edge"),
        "it needs a point": lambda s: rope(s, point=None),
        "and no patch": lambda s: rope(s, patch="corner"),
        "speed -0.1": lambda s: rope(s, speed=-0.1),
        "width 0.7 m": lambda s: rope(s, width=0.7),
        "turn 4.0 rad": lambda s: rope(s, turn=4.0),
        "a band on a rigid thing": lambda s: rope(s, body="pillow", point=None, patch="corner", width=0.05),
        "let_go 1.0": lambda s: rope(s, let_go=1.0),
        "upper end must be above": lambda s: rope(s, top=[0.4, 1.0, 0.1]),
        "top must be a place": lambda s: rope(s, top=[0.4, 1.0]),
        "drift a speed": lambda s: rope(s, drift=[0.0, 0.0, 0.1]),
        "needs a length": lambda s: rope(s, stretch=1.3),
        "has the length of its first state": lambda s: rope(s, length=1.0),
        "pulls with 0.33 of the body's weight": lambda s: rope(s, stretch=1.3, length=1.2),
        "rows of": lambda s: rope(s, path=[[0.1, 0, 0, 1], [0.0, 0, 0, 1]]),
        "from t0 or earlier to `start`": lambda s: rope(s, path=[[0.0, 0.4, 1.0, 1.5], [0.1, 0.4, 1.0, 1.47]]),
    },
    "rollout": {
        "pushes with up to 5 N": lambda r: r.rope_pull.update(strap=edit(r.rope_pull["strap"], 7, to=-5.0)),
        "must cover the same ropes": lambda r: r.rope_low.clear(),
        "soft_t must start with t": lambda r: setattr(r, "soft_t", r.soft_t / 2),
        "soft_t must be uniform": lambda r: setattr(r, "soft_t", r.soft_t**2),
        "squeeze has shape": lambda r: setattr(r, "squeeze", None),
        "unloaded covers": lambda r: r.unloaded.clear(),
        r"unloaded/pillow has shape \(35, 3\)": lambda r: r.unloaded.update(pillow=r.unloaded["pillow"][:-1]),
        "soft/pillow is not finite": lambda r: r.soft.update(pillow=r.soft["pillow"] * np.nan),
        "belong to soft things": lambda r: [r.soft.clear(), r.unloaded.clear()],
        "driver_force knows pillow": lambda r: r.driver_force.update(pillow=r.driver_force["weight"]),
        "driver_force/weight is not finite": lambda r: r.driver_force.update(weight=np.nan * r.driver_force["weight"]),
        "drawn knows": lambda r: r.drawn.update(weight=r.soft["pillow"]),
        "cover knows": lambda r: r.cover.update(weight=r.soft["pillow"]),
        "cover/pillow is not finite": lambda r: r.cover.update(pillow=r.soft["pillow"] * np.nan),
        r"drawn/pillow has shape \(35, 3\)": lambda r: r.drawn.update(pillow=r.soft["pillow"][0, 1:]),
        "object id strap appears twice": lambda r: [t.update(strap=t["weight"]) for t in (r.pos, r.quat)],
    },
}


@pytest.mark.parametrize(("name", "message"), [(name, m) for name, cases in REFUSED.items() for m in cases])
def test_what_an_engine_or_a_renderer_could_misread_is_refused(request, tmp_path, name: str, message: str) -> None:
    value = request.getfixturevalue(name)
    assert value.check() == []
    REFUSED[name][message](value)
    with pytest.raises(ArtifactError, match=message):
        value.save(tmp_path / "bad")


def test_a_thing_may_hang_over_the_edge_of_a_table_that_has_one(scene: Scene) -> None:
    body(scene, "soft0", scene.soft0["pillow"] - [0, 0, 0.03])
    assert scene.support and scene.check() == []


@pytest.mark.parametrize("kind", ["sheet", "strand"])
def test_sheets_and_strands(kind: str) -> None:
    x = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]])
    cells = np.array([[0, 1, 2], [0, 2, 3]] if kind == "sheet" else [[0, 1], [1, 2], [2, 3]])
    thing = Soft(kind, thickness=0.002)
    assert thing.check(x, cells) == []
    want = [0.005 * 0.002] * 2 if kind == "sheet" else [0.1 * np.pi * 1e-6] * 3
    np.testing.assert_allclose(thing.volumes(x, cells), want)
    assert dataclasses.replace(thing, thickness=0.0).check(x, cells) == [f"a {kind} with a thickness of 0.0 m"]
    if kind == "sheet":
        cells[1] = cells[1][::-1]
        assert thing.check(x, cells) == ["neighbouring triangles of a sheet must face the same way"]


# --- what is read -----------------------------------------------------------------------------------------------------


def test_nodes_between_two_samples_and_for_the_first_shutter(rollout: Rollout) -> None:
    x = rollout.soft["pillow"].astype(float)
    assert rollout.nodes("pillow", 0.5).shape == x[0].shape
    many = rollout.nodes("pillow", np.array([[0.0, 1.5 / 60, 9.0], [-0.01, -0.05, -7.0]]))
    assert many.shape == (2, 3, *x[0].shape)
    np.testing.assert_allclose(many[0], [x[0], (x[1] + x[2]) / 2, x[-1]], atol=1e-7)
    np.testing.assert_allclose(many[1], [x[0] - k * (x[1] - x[0]) for k in (0.6, 3, 3)], atol=1e-7)


def test_the_drawn_mesh_bends_with_the_nodes(assets: Assets) -> None:
    x, seen = assets.nodes["pillow"], mesh.read_obj(assets.visual_path("pillow")).vertices
    np.testing.assert_allclose(assets.drawn("pillow", x), seen, atol=1e-6)
    turned = lambda p: p @ np.array([[1, 0.2, 0], [0, 0.9, -0.3], [0.1, 0, 0.5]]) + WHERE
    np.testing.assert_allclose(assets.drawn("pillow", turned(x)), turned(seen), atol=1e-6)
    both = assets.drawn("pillow", np.stack([x, turned(x)]))
    np.testing.assert_allclose(both, [seen, turned(seen)], atol=1e-6)


def test_a_cover_that_the_engine_solved_is_drawn_instead(assets: Assets, rollout: Rollout) -> None:
    t = np.array([0.0, 0.26, 0.9])
    plain = rollout.surface(assets, "pillow", t)
    np.testing.assert_array_equal(plain, assets.drawn("pillow", rollout.nodes("pillow", t)))
    waves = np.sin(np.arange(plain.shape[1]))
    rollout.drawn["pillow"] = assets.drawn("pillow", rollout.soft["pillow"])
    rollout.drawn["pillow"][..., 2] += 0.004 * rollout.soft_t[:, None] * waves
    assert rollout.check() == []
    off = rollout.surface(assets, "pillow", t) - plain
    np.testing.assert_allclose(off[..., 2], 0.004 * t[:, None] * waves, atol=1e-6)
    for wrong in (rollout.drawn["pillow"][:, ::-1], rollout.drawn["pillow"][:, :-1]):
        rollout.drawn["pillow"] = wrong
        with pytest.raises(ArtifactError, match="does not begin as the visual mesh"):
            rollout.surface(assets, "pillow", t)


def test_a_rope_is_drawn_from_its_lower_to_its_upper_end(rollout: Rollout) -> None:
    sway = rollout.rope_low["strap"] + 0.3 * rollout.t[:, None] * [1, -0.5, 0]
    rollout.rope_low["strap"] = sway
    t = np.array([0.0, 0.123, 1.0])
    pos, quat = rollout.at("strap", t)
    assert pos.shape == (3, 3) and quat.shape == (3, 4)
    top = np.stack([np.interp(t, rollout.t, x) for x in rollout.rope_top["strap"].T], -1)
    length = np.linalg.norm(top - pos, axis=1)
    np.testing.assert_allclose(pos + geom.quat_to_mat(quat)[:, :, 2] * length[:, None], top, atol=1e-9)
    np.testing.assert_allclose(quat[0], [1, 0, 0, 0], atol=1e-12)
    assert rollout.at("strap", 0.5)[1].shape == (4,)


def test_the_hand_and_the_length_of_its_strap(scene: Scene) -> None:
    (strap,) = scene.ropes
    np.testing.assert_allclose(scene.held(strap), WHERE + [0, 0, 0.42])
    np.testing.assert_allclose([strap.upper(t)[2] for t in (0.0, 0.2, 0.7)], [1.47, 1.47, 1.42])
    np.testing.assert_allclose([strap.pace(share) for share in (1.0, 0.2, 0.125, 0.05, 0.0)], [0.1, 0.1, 0.05, 0, 0])
    np.testing.assert_allclose(dataclasses.replace(strap, drift=[0.02, -0.03]).upper(0.7), [0.41, 0.985, 1.42])
    by_corner = dataclasses.replace(strap, body="pillow", point=None, patch="corner")
    np.testing.assert_allclose(scene.held(by_corner), scene.soft0["pillow"][:2].mean(0))


def test_the_hand_goes_the_measured_way_and_then_by_the_rule(scene: Scene) -> None:
    rope(scene, path=[[0.0, 0.41, 1.0, 1.50], [0.1, 0.40, 1.0, 1.49], [0.2, 0.4, 1.0, 1.47]], drift=[0.02, 0.0])
    assert scene.check() == []
    (strap,) = scene.ropes
    np.testing.assert_allclose([strap.upper(t) for t in (-1, 0.05, 0.2, 0.3)],
                               [[0.41, 1, 1.5], [0.405, 1, 1.495], [0.4, 1, 1.47], [0.402, 1, 1.46]])  # fmt: skip
    top, t, dt = strap.upper(0.0), 0.0, 0.01
    for k in range(60):
        top, t = strap.next(top, t, dt, share=1.0 if k < 40 else 0.125, free=k < 30), t + dt
        if k == 29:
            np.testing.assert_allclose(top, [0.402, 1, 1.46], atol=1e-9)
    np.testing.assert_allclose(top, [0.402, 1, 1.46 - 0.01 - 0.01], atol=1e-9, err_msg="sideways until the first touch")
    assert strap.next(top, t, dt, share=0.05, free=False).tolist() == top.tolist(), "the hand feels nothing and rests"
    moved = placed(scene, {"/objects/weight:dx": 0.1})
    assert moved.check() == [] and moved.ropes[0].path[1] == pytest.approx([0.1, 0.5, 1.0, 1.49])


def test_a_rubber_band_pulls_by_the_law_of_rubber(scene: Scene) -> None:
    rope(scene, stretch=1.34, length=1.0)
    assert scene.check() == []
    (band,) = scene.ropes
    low = np.array([0.3, 0.2, 0.1])
    up = lambda long: low + [0, 0, long]
    assert band.pull(up(1.0), low) == pytest.approx(1) and band.pull(up(1 / 1.34), low) == 0 == band.pull(up(0.5), low)
    assert band.pull(up(0.5), low, longer=9.0) == 0 == band.pull(up(0.76), low, longer=-9.0), "it never pushes"
    for share in (0.1, 0.68, 1.0, 1.4):
        assert band.pull(up(band.reach(share)), low) == pytest.approx(share)
    # A body on it swings with the frequency of its slope and loses an eighth of its energy with every swing.
    x, v, dt, way = 0.0, 0.0, 1e-3, []
    for _ in range(4000):
        v += geom.GRAVITY * (band.pull(up(1.02 - x), low, longer=-v) - 1) * dt
        x += v * dt
        way.append(x - 0.02)
    ups = [k for k in range(1, 3999) if way[k] > way[k - 1] and way[k] >= way[k + 1]]
    stiff = geom.GRAVITY * (1 + 2 / 1.34**3) / (1.34 - 1.34**-2) * 1.34
    assert (ups[2] - ups[0]) * dt / 2 == pytest.approx(2 * np.pi / np.sqrt(stiff), rel=0.01)
    assert (way[ups[2]] / way[ups[0]]) ** 2 == pytest.approx(0.88**2, abs=0.02)
    with pytest.raises(ValueError, match="does not stretch"):
        dataclasses.replace(band, stretch=1.0).pull(up(1.0), low)
    softer = placed(scene, {"/ropes/strap:stretch": 1.5}).ropes[0]
    assert softer.stretch == 1.5 and softer.pull(up(1.0), low) == pytest.approx(1), "the same length under the weight"


def test_a_twisted_band_turns_its_body_back(scene: Scene) -> None:
    """A flat band is many threads side by side. Turned by a, each spans a slanted way, and what hangs on them is lifted: the
    moment is the weight times how fast it rises with the turn."""
    band = dataclasses.replace(scene.ropes[0], width=0.05, turn=0.2)
    long, side = 0.66, np.linspace(-0.025, 0.025, 2001)

    def high(a: float) -> float:  # of the body below the hand, by threads that keep their length and share the weight
        apart = 2 * np.abs(side) * np.sin(a / 2)
        return float(np.mean(-np.sqrt(long**2 - apart**2)))

    for turned in (0.1, 0.2, 0.35):
        a = turned - band.turn
        slope = (high(a + 1e-4) - high(a - 1e-4)) / 2e-4
        assert band.twist(130.0, long, turned) == pytest.approx(-130 * slope, rel=0.01, abs=1e-6)
    assert dataclasses.replace(band, width=0.0).twist(130.0, long, 3.0) == 0
    start = geom.rotvec_to_quat([0.05, 0.03, 1.0])
    for turn in (-2.0, 0.0, 0.4, 3.0):
        now = geom.quat_mul(geom.rotvec_to_quat([0, 0, turn]), start)
        assert band.turned(start, now) == pytest.approx(turn) == band.turned(start, -now)
    scene.ropes = [band]
    assert scene.check() == []
    with pytest.raises(Refused, match="turn freely on a rope; strap resists"):
        only_simulated(scene, {}, {"young"})
    only_simulated(scene, {}, {"young", "twist"})


def test_what_belongs_to_one_take_moves_soft_things_and_ropes_too(scene: Scene) -> None:
    nothing = placed(scene, {"/materials/fibre:young": 3e3, "/objects/weight:density": 7e3})
    np.testing.assert_array_equal(nothing.soft0["pillow"], scene.soft0["pillow"])
    assert nothing.ropes == scene.ropes
    values = {"/objects/pillow:dx": 0.01, "/objects/pillow:dyaw": np.pi / 2, "/ropes/strap:let_go": 0.12}
    values |= {"/objects/weight:dx": -0.02, "/objects/weight:dy": 0.03, "/objects/weight:dyaw": 0.5}
    before = scene.soft0["pillow"].copy()
    moved = placed(scene, values)
    x, y, z = (before - WHERE).T
    np.testing.assert_allclose(moved.soft0["pillow"], np.stack([-y, x, z], 1) + WHERE + [0.01, 0, 0], atol=1e-12)
    np.testing.assert_allclose(
        moved.ropes[0].top, [0.38, 1.03, 1.47], atol=1e-12, err_msg="it hangs straight as before"
    )
    assert moved.ropes[0].let_go == 0.12 and scene.ropes[0].let_go == 0.05
    np.testing.assert_array_equal(scene.soft0["pillow"], before, err_msg="the scene itself must not change")
    assert moved.check() == []


def test_names_of_materials_and_ropes(tmp_path) -> None:
    number = Quantity(0.1, "1", 0.1, 0, 2, "estimated", "test")
    shared = ("/materials/fibre:young", "/materials/fibre:poisson", "/materials/fibre:exponent",
              "/materials/fibre:tension", "/materials/fibre:loss", "/materials/fibre:cover", "/materials/fibre:slack",
              "/materials/fibre:cover_shear", "/materials/fibre:rub", "/materials/paper:bending",
              "/objects/pillow:fluffed_share")  # fmt: skip
    one_take = ("/ropes/strap:let_go", "/ropes/strap:stretch", "/objects/pillow:dx", "/objects/pillow:fluffed")
    params = Params(dict.fromkeys((*shared, *one_take), number))
    assert set(Params.load(params.save(tmp_path / "p")).shared().values) == set(shared)
    for wrong in ("/objects/pillow:young", "/materials/fibre:density", "/ropes/strap:speed"):
        with pytest.raises(ArtifactError, match="bad parameter name"):
            Params({wrong: number}).save(tmp_path / "q")


def sewn(n: int) -> dict[str, np.ndarray]:
    """A cover of two panels with n x n nodes, the seam's in both: as it is seen, its triangles, and where it was cut."""
    line = np.linspace(-1, 1, n)
    place = np.stack(np.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    inner = np.abs(place).max(1) < 1
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]
    out = np.outer(line[1:] + line[:-1], line[1:] + line[:-1])[..., None] > 0  # so that no triangle lies in a corner
    halves = [((a, b, c), (a, b, d)), ((a, c, d), (b, c, d))]
    upper = np.concatenate([np.where(out, np.stack(x, -1), np.stack(y, -1)).reshape(-1, 3) for x, y in halves])
    lower = np.where(inner, n * n + np.cumsum(inner) - 1, k.ravel())[upper][:, ::-1]
    seen = np.c_[place * SIZE[:2] / 2, SIZE[2] / 2 * (1 - place**2).prod(1)]
    return {
        "nodes": np.concatenate([seen, seen[inner] * [1, 1, -1]]),
        "faces": np.concatenate([upper, lower]),
        "flat": 0.6 * SIZE[:2] * np.concatenate([place, place[inner]]),
    }


def covered(value: Assets | Scene, **more: object) -> None:
    """The pillow with a loose cover and, in `Assets`, a finer drawn mesh that hangs on it."""
    soft(value, cover="loose", **more)
    cloth = sewn(13)
    for name, table in cloth.items():
        at = "cover0" if name == "nodes" and isinstance(value, Scene) else f"cover_{name}"
        getattr(value, at)["pillow"] = table + WHERE if at == "cover0" else table
    if isinstance(value, Assets):
        fine = sewn(37)
        uv = 0.5 + fine["flat"][fine["faces"]]
        mesh.write_obj(value.meshes / "cover.obj", mesh.Mesh(fine["nodes"], fine["faces"], uv))
        thing(value, "pillow", visual="cover.obj")
        which, shares = np.empty((2, len(fine["nodes"]), 12))
        for side in (0, 1):  # panel by panel, the seam's nodes with both
            mine = np.unique(cloth["faces"][(mesh.turned(cloth["flat"], cloth["faces"]) < 0) == side])
            here = np.unique(fine["faces"][(mesh.turned(fine["flat"], fine["faces"]) < 0) == side])
            here = here[fine["nodes"][here, 2] != 0] if side else here  # and what lies on it is drawn with one
            near, shares[here] = mesh.hang(fine["flat"][here], cloth["flat"][mine])
            which[here] = mine[near]
        value.follow_nodes["pillow"], value.follow_weights["pillow"] = which.astype(int), shares


def test_a_loose_cover_has_a_mesh_and_a_cut_of_its_own(assets: Assets, scene: Scene, tmp_path) -> None:
    for value in (assets, scene):
        covered(value, gathered=0.08)
        back = type(value).load(value.save(tmp_path / value.TYPE))
        assert vars(back.items[0].soft if value is assets else back.soft["pillow"])["gathered"] == 0.08
        np.testing.assert_array_equal(back.cover_flat["pillow"], value.cover_flat["pillow"])
        good = value.cover_faces["pillow"]
        value.cover_faces["pillow"] = good[:, ::-1]
        assert "must all look outwards" in value.check()[0]
        value.cover_faces["pillow"] = good[1:]
        assert "sewn together along one closed line" in value.check()[0]
        value.cover_faces["pillow"] = good
        value.cover_flat.clear()
        assert "gathers need cover_flat" in value.check()[0]
        soft(value, gathered=0.0)
        assert value.check() == [], "the shape that is seen may be all that is known"
        soft(value, cover="tied")
        assert "belong to every loose cover and to no other: []" in value.check()[0]
        soft(value, cover="loose")
        for table in (value.cover_faces, value.cover0 if value is scene else value.cover_nodes):
            table.clear()
        assert "belong to every loose cover" in value.check()[0], "an engine must not have to invent one"


def test_the_cloth_moves_and_lies_with_its_pillow(scene: Scene) -> None:
    covered(scene)
    moved = placed(scene, {"/objects/pillow:dx": 0.02})
    np.testing.assert_allclose(moved.cover0["pillow"], scene.cover0["pillow"] + [0.02, 0, 0])
    scene.support, scene.cover0["pillow"] = [], scene.cover0["pillow"] - [0, 0, 0.002]
    assert "lowest node lies 2.0 mm below the table" in scene.check()[0]


def test_what_is_seen_hangs_on_a_loose_cover(assets: Assets, scene: Scene, rollout: Rollout) -> None:
    covered(assets)
    covered(scene)
    with pytest.raises(ArtifactError, match="hangs on 290 nodes, not on 36"):
        rollout.surface(assets, "pillow", 0.5)
    flat, cloth = scene.cover_flat["pillow"], scene.cover0["pillow"]
    fold = lambda x: 0.004 * np.sin(x[:, 0] / 0.02)[None] * rollout.soft_t[:, None]
    rollout.cover["pillow"] = np.repeat(cloth[None], len(rollout.soft_t), 0)
    rollout.cover["pillow"][..., 2] += fold(flat)
    assert rollout.check() == []
    seen, fine = rollout.surface(assets, "pillow", 1.0), sewn(37)
    np.testing.assert_allclose(seen, fine["nodes"] + WHERE + [0, 0, 1] * fold(fine["flat"])[-1, :, None], atol=8e-4)
    assert assets.outside("pillow")[0].shape == rollout.outside("pillow", 0.5).shape == (290, 3)

    corners = fine["faces"][::50]  # places in the middle of triangles, and one a little above the cloth
    places = fine["nodes"][corners].mean(1)
    places[0, 2] += 1e-3
    which, shares = assets.tie("pillow", places)
    t = np.arange(2) / 30
    n = len(places)
    known = np.ones((2, n), bool)
    tracks = Tracks((640, 480), ["pillow"], np.arange(2), t, np.ones((2, n, 2)), known, 1.0 * known, np.zeros(n, int),
                    np.zeros(n, int), known[0], which, shares, {"pillow": mesh.digest(scene.cover_faces["pillow"])})  # fmt: skip
    assert tracks.check() == []
    with pytest.raises(ArtifactError, match="tied to another mesh"):
        tracks.ties("pillow", assets.cells["pillow"])
    columns, which, shares = tracks.ties("pillow", assets.outside("pillow")[1])
    now = mesh.carry(rollout.outside("pillow", 1.0), which, shares)
    np.testing.assert_allclose(now[1:], seen[corners[columns[1:]]].mean(1), atol=1e-9)


def test_an_engine_refuses_what_it_would_pass_over(scene: Scene) -> None:
    reads = {"young", "poisson", "density"}
    fine = {"/materials/fibre:young": 3e3, "/materials/fibre:slack": 0.0, "/materials/fibre:tension": 1.0}
    only_simulated(scene, fine | {"/ropes/strap:let_go": 0.3, "/objects/weight:dx": 0.01}, reads)
    with pytest.raises(Refused, match="nothing with /materials/fibre:slack = 0.13"):
        only_simulated(scene, fine | {"/materials/fibre:slack": 0.13}, reads)
    only_simulated(scene, fine | {"/drivers/tongs:leads": 0.0}, reads)
    with pytest.raises(Refused, match="nothing with /drivers/tongs:leads = 1"):
        only_simulated(scene, fine | {"/drivers/tongs:leads": 1.0}, reads)
    only_simulated(scene, fine | {"/objects/pillow:fluffed": 0.0, "/objects/pillow:fluffed_share": 1.0}, reads)
    with pytest.raises(Refused, match="nothing with /objects/pillow:fluffed = 0.04"):
        only_simulated(scene, fine | {"/objects/pillow:fluffed": 0.04}, reads)
    covered(scene)
    with pytest.raises(Refused, match="loose is that of pillow"):
        only_simulated(scene, fine, reads)
    only_simulated(scene, fine, reads, loose=True)


def test_only_a_cover_whose_yarns_are_known_is_woven(scene: Scene) -> None:
    woven = {"/materials/fibre:young": 3e3, "/materials/fibre:cover_shear": 45.0}
    with pytest.raises(Refused, match="nothing with /materials/fibre:cover_shear = 45"):
        only_simulated(scene, woven, {"young"})
    reads = {"young", "cover_shear"}
    with pytest.raises(Refused, match="how the yarns run in the cover of pillow"):
        only_simulated(scene, woven, reads, loose=True)  # it is tied to the filling
    covered(scene)
    only_simulated(scene, woven, reads, loose=True)
    scene.cover_flat.clear()
    with pytest.raises(Refused, match="how the yarns run"):
        only_simulated(scene, woven, reads, loose=True)


def test_a_pillow_that_was_shaken_up_is_loose_at_the_top(scene: Scene) -> None:
    nodes, cells = brick((4, 3, 21))
    scene.soft0["pillow"], scene.cells["pillow"] = nodes @ geom.quat_to_mat([0.6, 0, 0, 0.8]).T + WHERE, cells
    deep = SIZE[2] / 2 - nodes[cells].mean(1)[:, 2]
    names = ("/objects/pillow:fluffed", "/objects/pillow:fluffed_share")
    for value in ({}, dict(zip(names, (0.0, 0.1))), dict(zip(names, (0.04, 1.0)))):
        np.testing.assert_array_equal(firmness(scene, value, "pillow"), 1)
    firm = firmness(scene, dict(zip(names, (0.04, 0.1))), "pillow")
    np.testing.assert_allclose(
        firm, np.interp(deep, [0.035, 0.045], [0.1, 1]), atol=0.1, err_msg="over 1 cm, not faster"
    )
    assert (firm[deep < 0.035] == 0.1).all() and (firm[deep > 0.045] == 1).all()
    middle = firmness(scene, dict(zip(names, (deep[0], 0.1))), "pillow")[0]
    assert middle == pytest.approx(0.55), "half way where the loose part ends"


def test_rescale_knows_bodies_covers_tables_and_point_maps(assets: Assets, tmp_path) -> None:
    np.savez_compressed(tmp_path / "points.npz", xyz=np.ones((3, 4, 3), np.float32), confidence=np.full((3, 4), 0.5))
    K, T = np.array([[60.0, 0, 32], [0, 60, 24], [0, 0, 1]]), geom.look_at([0, -1, 1], [0, 0, 0])
    camera = Camera((64, 48), K, T, np.arange(2) / 30, points=tmp_path / "points.npz")
    camera = Camera.load(camera.save(tmp_path / "camera"))
    poses = Poses(np.arange(2), np.arange(2) / 30)
    big = rescale(camera, assets, poses, 2.0, 0.04, "known_size", tmp_path / "big" / "meshes")
    assert big[1].check() == [] and big[1].support[0] == [-2.0, 0.4]
    assert big[1].get("pillow").soft == dataclasses.replace(assets.get("pillow").soft, thickness=0.001)
    np.testing.assert_allclose(big[1].nodes["pillow"], 2 * assets.nodes["pillow"])
    with np.load(Camera.load(big[0].save(tmp_path / "far")).points) as seen:
        assert seen["xyz"].dtype == np.float32 and (seen["xyz"] == 2).all() and (seen["confidence"] == 0.5).all()


# --- the body as a mesh -----------------------------------------------------------------------------------------------


def test_the_surface_of_a_solid_looks_outwards() -> None:
    nodes, cells = brick()
    skin = mesh.Mesh(nodes, mesh.surface(cells))
    volume, com, _ = mesh.solid(skin)
    assert volume == pytest.approx(SIZE.prod()) == pytest.approx(mesh.sizes(nodes, cells).sum())
    np.testing.assert_allclose(com, mesh.middle(nodes, cells), atol=1e-12)
    a, b, c = np.moveaxis(nodes[skin.faces], 1, 0)
    assert (np.cross(b - a, c - a) * (a + b + c)).sum(1).min() > 0, "a face looks inwards"
    assert len(skin.faces) == 2 * 2 * (3 * 2 + 3 * 2 + 2 * 2)
    sheet = np.array([[0, 1, 2]])
    assert mesh.surface(sheet) is sheet and len(mesh.surface(sheet[:, :2])) == 0


def test_the_seam_of_a_cloth_is_listed_once_around() -> None:
    cloth = sewn(9)
    way = mesh.seam(cloth["faces"], cloth["flat"])
    around = cloth["flat"][way]
    step = np.roll(around, -1, 0) - around
    assert way[0] == 0 and len(way) == len(set(way.tolist())) == 32
    np.testing.assert_allclose(
        np.abs(step).sum(1), np.tile(np.repeat(SIZE[:2] * 1.2 / 8, 8), 2), err_msg="node by node"
    )
    assert (
        np.abs(cloth["nodes"][way, 2]).max() == 0 and (around[:, 0] * step[:, 1] - around[:, 1] * step[:, 0] > 0).all()
    )
    upper = mesh.turned(cloth["flat"], cloth["faces"]) > 0
    assert (cloth["nodes"][cloth["faces"]][upper][..., 2] >= 0).all() and upper.sum() * 2 == len(upper)
    apart = pillow.skin(6, 24)  # two halves that only touch
    with pytest.raises(ValueError, match="one closed line"):
        mesh.seam(apart.faces, apart.vertices[:, :2])


def test_how_far_the_surface_lies_above_a_place() -> None:
    skin = pillow.skin(40, 160)
    rng = np.random.default_rng(2)
    points = rng.uniform(-0.6, 0.6, (400, 3)) * pillow.HALF  # inside of |x/a|^3 + |y/b|^3 + |z/c|^2.2 = 1
    top = pillow.HALF[2] * (1 - (np.abs(points[:, :2] / pillow.HALF[:2]) ** 3).sum(1)) ** (1 / 2.2)
    np.testing.assert_allclose(mesh.below(points, skin.vertices, skin.faces), top - points[:, 2], atol=5e-4)
    beside = [[0.5, 0.0, 0.0], [0.0, 0.0, 0.2]]  # nothing above the one, and the other lies over it
    np.testing.assert_array_equal(mesh.below(np.array(beside), skin.vertices, skin.faces), 0)


def test_the_nearest_place_on_a_mesh_is_found_beside_large_triangles_too() -> None:
    rng = np.random.default_rng(1)
    vertices = np.concatenate([rng.normal(0, 0.05, (60, 3)), rng.normal(0, 1.0, (30, 3))])
    faces = np.concatenate([rng.permutation(60).reshape(-1, 3), 60 + rng.permutation(30).reshape(-1, 3)])
    points = rng.normal(0, 0.6, (200, 3))
    corners, shares = mesh.lay(points, vertices, faces)
    assert shares.min() >= 0 and np.allclose(shares.sum(1), 1)
    off = np.linalg.norm((vertices[corners] * shares[..., None]).sum(1) - points, axis=1)
    fine = np.array([(i, j, 40 - i - j) for i in range(41) for j in range(41 - i)]) / 40
    tried = np.linalg.norm(np.einsum("sc,fcx->fsx", fine, vertices[faces])[None] - points[:, None, None], axis=-1)
    assert (off <= tried.min((1, 2)) + 1e-12).all() and (tried.min((1, 2)) - off).max() < 0.05


def test_a_drawn_mesh_keeps_the_folds_of_a_coarser_cloth() -> None:
    """Folds four edges long. The corners of its triangle alone would draw them as facets, and lose half of them."""
    grid = lambda n: np.stack(np.meshgrid(*[np.linspace(-0.2, 0.2, n)] * 2, indexing="ij"), -1).reshape(-1, 2)
    fold = lambda x: np.c_[x, 0.003 * np.sin(2 * np.pi * (0.8 * x[:, 0] + 0.6 * x[:, 1]) / 0.04)]
    cloth, seen = grid(41), grid(97)
    which, shares = mesh.hang(seen, cloth)
    inside = np.abs(seen).max(1) < 0.18
    assert which.shape == (97**2, 12)
    off = np.linalg.norm(mesh.carry(fold(cloth), which, shares) - fold(seen), axis=1)[inside]
    assert np.sqrt((off**2).mean()) < 0.12 * 0.003 / np.sqrt(2)


def test_tied_points_follow_every_linear_motion() -> None:
    nodes, _ = brick()
    points = np.random.default_rng(0).uniform(-0.6, 0.6, (500, 3)) * SIZE  # some lie outside
    which, shares = mesh.hang(points, nodes)
    assert which.shape == shares.shape == (500, 32) and np.abs(shares).sum(1).max() < 5
    linear = lambda p: p @ np.array([[1, 0.2, 0], [0, 0.9, -0.3], [0.1, 0, 0.2]]) + WHERE
    np.testing.assert_allclose(mesh.carry(linear(nodes), which, shares), linear(points), atol=1e-9)
    np.testing.assert_allclose(shares.sum(1), 1)
    sheet = np.stack([*np.meshgrid(np.arange(5.0), np.arange(5.0)), np.zeros((5, 5))], -1).reshape(-1, 3)
    beside = mesh.carry(sheet, *mesh.hang([[1.3, 2.2, 0.1]], sheet))
    np.testing.assert_allclose(beside, [[1.3, 2.2, 0]], atol=1e-9, err_msg="tied to the nearest place on the sheet")


@pytest.mark.parametrize("what", ["sheet", "solid"])
def test_a_bent_thing_shows_no_facets(what: str) -> None:
    """White cloth, bent over a roll. A sheet with nodes every 10 mm, a cushion of 22 cm with 910 nodes 3 to 5 cm apart."""
    size, roll = ((0.18, 0.12, 0.0), 0.15) if what == "sheet" else ((0.6, 0.4, 0.22), 0.4)

    def bent(p: np.ndarray) -> np.ndarray:
        angle, far = p[..., 0] / roll, roll + p[..., 2]
        return np.stack([far * np.sin(angle), p[..., 1], far * np.cos(angle)], -1)

    def shown(p: np.ndarray) -> np.ndarray:
        """Display levels of every small face under a lamp and a sky."""
        n = np.cross(np.diff(p, axis=0)[:, :-1], np.diff(p, axis=1)[:-1])
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        lamp = np.array([-0.5, -0.6, 0.62]) / np.linalg.norm([-0.5, -0.6, 0.62])
        return 255 * geom.linear_to_srgb(0.75 * np.clip(n @ lamp, 0, None) + 0.25 * (0.5 + 0.5 * n[..., 2]))

    if what == "sheet":
        nodes = np.stack(
            [*np.meshgrid(*(np.linspace(-s / 2, s / 2, n) for s, n in zip(size, (19, 13)))), np.zeros((13, 19))], -1
        )
    else:
        nodes = brick((13, 10, 7), np.array(size))[0]
    nodes = nodes.reshape(-1, 3)
    x, y = np.meshgrid(*(np.linspace(-0.4 * s, 0.4 * s, 90) for s in size[:2]), indexing="ij")
    fine = np.stack([x, y, 0 * x + size[2] / 2], -1)
    drawn = mesh.carry(bent(nodes), *mesh.hang(fine.reshape(-1, 3), nodes)).reshape(fine.shape)
    steps = np.abs(np.diff(shown(drawn), axis=0) - np.diff(shown(bent(fine)), axis=0))
    assert np.quantile(steps, 0.99) < 1.0, "a step between two neighbouring faces that a smooth cloth does not have"


def test_a_body_is_named_by_its_cells() -> None:
    _, cells = brick()
    assert mesh.digest(cells) == mesh.digest(cells.astype(np.int32)) != mesh.digest(cells[::-1])
