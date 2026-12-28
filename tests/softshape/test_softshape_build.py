"""The whole module on a drawn film of a scene that is known: two pillows, a kettlebell that comes down, table and wall."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from softshape_mock import SIZE, apart, camera, look, pillow
from test_softshape_kettlebell import WIDTH, truth

from real2sim.contract import Assets, Camera, Clip, Masks, ObjectInfo, Poses, Refused, call, geom, media, mesh
from real2sim.softshape import kettlebell as kb
from real2sim.softshape import modules, raster
from real2sim.softshape.bend import on_top
from real2sim.softshape.crossing import crossing
from real2sim.softshape.skin import _tube

SPOT, WALL = np.array([-0.13, 0.90]), 1.30
TABLE = np.array([[-0.33, 0.58], [0.40, 0.58], [0.40, WALL], [-0.33, WALL]])
CUT = {"panel": [0.508, 0.66], "gathered": 0.08, "cover_m": 0.0003, "cord_m": 0.0045}


def film(folder, wall_seen=1.0):
    """Six frames; in the last one the foot touches the left pillow. The point map has the wall `wall_seen` times as far away as it is."""
    eye = camera()
    pillows = {
        "pillow": pillow((0.508, 0.66), 36, (-0.13, 0.9), 0.02, 0.08),
        "pillow_right": pillow((0.508, 0.66), 36, (0.37, 0.9), 0.0, 0.08),
    }
    form, top = truth(), on_top(pillows["pillow"], SPOT)[2]
    foot = -form.profile()[1].min()
    poses = {
        f: (np.array([*SPOT, top + foot + 0.012 * (5 - f)]), geom.rotvec_to_quat(np.array([0, 0, 0.2 + 0.05 * f])))
        for f in range(6)
    }
    parts, _ = kb.meshes(form, (0.15, 0.85))
    still = [(s.vertices, s.faces, (0.80, 0.78, 0.76), i) for i, s in pillows.items()]
    still += [
        (c.vertices, c.faces, (0.03, 0.03, 0.09), i)
        for i, s in pillows.items()
        for c in [_tube(s.vertices[s.seam], 0.00225)[0]]
    ]
    still += [(np.insert(TABLE, 2, 0, axis=1), np.array([[0, 1, 2], [0, 2, 3]]), (0.45, 0.27, 0.12), None)]
    still += [
        (
            np.array([[-2, WALL, -0.5], [2, WALL, -0.5], [2, WALL, 1.5], [-2, WALL, 1.5]]),
            np.array([[0, 1, 2], [0, 2, 3]]),
            (0.55, 0.55, 0.57),
            None,
        )
    ]
    light = np.array([-0.6, -0.5, 0.62])
    pictures, shown, depth = [], {i: [] for i in ("pillow", "pillow_right", "kettlebell")}, None
    for pos, quat in poses.values():
        things = still + [
            (p.vertices @ geom.quat_to_mat(quat).T + pos, p.faces, (0.02, 0.02, 0.02), "kettlebell")
            for p in parts.values()
        ]
        starts = np.cumsum([0] + [len(t[0]) for t in things])
        vertices, faces = (
            np.concatenate([t[0] for t in things]),
            np.concatenate([t[1] + s for t, s in zip(things, starts)]),
        )
        color = np.concatenate([np.tile(t[2], (len(t[1]), 1)) for t in things])
        owner = np.concatenate([np.full(len(t[1]), ["", *shown].index(t[3] or "")) for t in things])
        c = vertices[faces]
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        bright = (0.35 + 0.65 * np.clip(n @ light, 0, 1))[:, None] * color
        seen = raster.look(vertices, faces, eye, 2.0)
        fine = np.where(seen.face[..., None] >= 0, bright[seen.face], 0)
        picture = cv2.resize(fine.astype(np.float32), SIZE, interpolation=cv2.INTER_AREA)
        pictures.append((geom.linear_to_srgb(picture) * 255).astype(np.uint8))
        whose = np.where(seen.face >= 0, owner[seen.face], 0)[1::2, 1::2]
        for k, i in enumerate(shown, 1):
            shown[i].append(whose == k)
        depth = seen.depth if depth is None else depth
    media.write_video(folder / "film.mp4", np.stack(pictures), 30)
    t = np.arange(6) / 30
    Clip(folder / "film.mp4", SIZE, t, static_camera=True).save(folder / "clip")
    roles = {"pillow": "dynamic", "pillow_right": "static", "kettlebell": "dynamic"}
    infos = [ObjectInfo(i, i, r, "owner") for i, r in roles.items()]
    Masks(infos, SIZE, np.arange(6), {i: Masks.pack(np.stack(m)) for i, m in shown.items()}).save(folder / "masks")
    raster_depth = 1 / (
        1.15 / depth[2::5, 2::5] - 0.08
    )  # a network's lengths: inverse depth off by a factor and an offset
    first = np.any([m[0] for m in shown.values()], 0)[2::5, 2::5]
    raster_depth[~first & (depth[2::5, 2::5] > depth[2::5, 2::5][first].max())] *= wall_seen
    h, w = raster_depth.shape
    x, y = np.meshgrid((np.arange(w) + 0.5) * SIZE[0] / w - 640, (np.arange(h) + 0.5) * SIZE[1] / h - 360)
    xyz = np.stack([x / 1070, y / 1070, np.ones_like(x)], -1) * raster_depth[..., None]
    np.savez(folder / "points.npz", xyz=xyz.astype(np.float32), confidence=np.ones((h, w), np.float32))
    Camera(
        SIZE, eye.K, eye.T(), t, metric=True, scale_anchor="known_size", scale_sigma=0.02, points=folder / "points.npz"
    ).save(folder / "camera")
    return pillows, poses


def recipe(pillows) -> dict:
    eye = camera()
    pixel = lambda xy: eye.project(np.append(xy, 0.0)[None])[0][0].tolist()
    objects = []
    for i, role in (("pillow", "dynamic"), ("pillow_right", "static")):
        uv = eye.project(pillows[i].vertices[pillows[i].front])[0]
        uv = uv[(uv > 1).all(1) & (uv < np.array(SIZE) - 1).all(1)][::4]
        objects.append(
            {
                "id": i,
                "label": i,
                "role": role,
                "surface": "cotton",
                "material": "pillow",
                "sewn": {**CUT, "piping": uv.tolist()},
            }
        )
    objects.append(
        {"id": "kettlebell", "label": "weight", "role": "dynamic", "surface": "iron", "mass_kg": 13.6, "width_m": WIDTH}
    )
    objects.append({"id": "strap", "label": "strap", "role": "drawn", "strap": {"width_m": 0.025}})
    a, b, c, d = TABLE
    table = {
        "front": [pixel(a + 0.1 * (b - a)), pixel(a + 0.9 * (b - a))],
        "left": [pixel(a + 0.05 * (d - a)), pixel(a + 0.2 * (d - a))],
    }
    table["right"] = [pixel(b + 0.05 * (c - b)), pixel(b + 0.2 * (c - b))]
    return {"objects": objects, "weight_frames": [1, 2, 3], "touch_frame": 5, "table": table, "nodes": 1500}


@pytest.mark.slow
@pytest.mark.parametrize("wall_seen", [1.0, 0.85])
def test_a_known_scene_comes_back(tmp_path, wall_seen):
    pillows, poses = film(tmp_path, wall_seen)
    job = call(modules.build, {i: tmp_path / i for i in ("clip", "masks", "camera")}, tmp_path / "out", recipe(pillows))
    assets, placed = Assets.load(job.outputs["assets"]), Poses.load(job.outputs["poses"])
    assert {a.id: a.role for a in assets.items} == {
        "pillow": "dynamic", "pillow_right": "static", "kettlebell": "dynamic", "strap": "drawn", "wall": "background",
    }  # fmt: skip
    # the weight: where it was, and as heavy as it is
    middle = kb.volume(truth())[1]
    for f in (1, 2, 3):
        true = poses[f][0] + geom.quat_to_mat(poses[f][1]) @ middle
        assert np.linalg.norm(placed.pos["kettlebell"][f] - true) < 5e-3
    assert assets.get("kettlebell").volume == pytest.approx(kb.volume(truth())[0], rel=0.02)
    # the pillow: the cloth under the foot, the part that nobody saw, the body on the table
    drawn = mesh.read_obj(assets.visual_path("pillow")).vertices + placed.pos["pillow"][0]
    with np.load(assets.meshes / "pillow_panels.npz") as z:
        cloth = drawn[: len(z["drawn_flat"])]
        assert np.allclose(z["size"], CUT["panel"]) and float(z["gathered"]) == CUT["gathered"]
    near = np.linalg.norm(cloth[:, :2] - SPOT, axis=1) < 0.02
    assert abs(cloth[near, 2].max() - on_top(pillows["pillow"], SPOT)[2]) < 3e-3
    # two bodies: a cloth that lies on the table and nowhere goes through itself, and a filling 2 mm inside of it
    nodes = assets.nodes["pillow"] + placed.pos["pillow"][0]
    assert (np.abs(nodes[:, 2] - 0.002) < 1e-6).sum() > 20 and nodes[:, 2].min() > 0.0019
    soft, x = assets.get("pillow").soft, assets.cover_nodes["pillow"] + placed.pos["pillow"][0]
    assert soft.cover == "loose" and soft.gathered == CUT["gathered"] and soft.thickness == CUT["cover_m"]
    assert (np.abs(x[:, 2]) < 1e-9).sum() > 20 and x[:, 2].min() > -1e-9
    assert not len(crossing(x, assets.cover_faces["pillow"]))
    with np.load(assets.meshes / "pillow_panels.npz") as z:
        assert not len(crossing(cloth, z["drawn_faces"]))
    assert np.isnan(placed.pos["pillow"]).any() == (len(placed.t) > 6)
    # the room
    assert np.abs(np.array(assets.support)[:2] - TABLE[:2]).max() < 0.02
    wall = mesh.read_obj(assets.visual_path("wall")).vertices[:, 1]
    behind = drawn[:, 1].max()
    assert behind < wall.min() and (wall_seen < 1 or np.abs(wall - WALL).max() < 0.03)
    assert abs(behind - pillows["pillow"].vertices[:, 1].max()) < 0.03  # no wall presses it that is not there
    assert json.loads((assets.meshes / "pillow_sheet.json").read_text())["fine"] == 3.0


@pytest.mark.slow
def test_it_refuses_what_it_cannot_do(tmp_path):
    pillows, _ = film(tmp_path)
    inputs = {i: tmp_path / i for i in ("clip", "masks", "camera")}
    want = recipe(pillows)
    with pytest.raises(Refused, match="no_pillow"):
        call(modules.build, inputs, tmp_path / "a", {**want, "objects": want["objects"][2:]})
    with pytest.raises(Refused, match="no_mask"):
        call(modules.build, inputs, tmp_path / "b", {**want, "frame": 9})
    bare = Camera.load(tmp_path / "camera")
    bare.points = None
    bare.save(tmp_path / "bare")
    (tmp_path / "bare" / "points.npz").unlink(missing_ok=True)
    with pytest.raises(Refused, match="no_points"):
        call(modules.build, {**inputs, "camera": tmp_path / "bare"}, tmp_path / "c", want)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["loose", "tied"])
def test_a_pillow_becomes_assets_that_pass(kind, tmp_path):
    """Without the fit: from a known shape, half as large as a pillow, to nodes, cover and what is drawn."""
    from real2sim.softshape import pillow as method

    eye, true = camera(), pillow((0.254, 0.33), 4.5, (-0.13, 0.9), 0.02, 0.08)
    seen = look(eye, {"pillow": true})
    see = method.evidence(eye, "pillow", seen.masks, seen.lines["pillow"], seen.points, np.inf)
    thing = {"role": "dynamic", "material": "pillow", "sewn": {**CUT, "cover": kind}}
    folder = tmp_path / "meshes"
    folder.mkdir()
    made = modules._Made(folder)
    weight = SimpleNamespace(spot=SPOT)
    want = {"nodes": 700, "cloth_m": 0.0127, "edge_cells": None}
    modules._add_pillows(made, eye, {"pillow": method.Bent(true, 0.0045, see)}, {"pillow": thing}, weight, want)
    cloth = {i: dict(zip(("cover_nodes", "cover_faces", "cover_flat"), c)) for i, c in made.covers.items()}
    more = {k: {i: c[k] for i, c in cloth.items()} for k in ("cover_nodes", "cover_faces", "cover_flat")}
    assets = Assets(
        made.items, folder, True, 0.02, made.nodes, made.cells, follow_nodes=made.follow, follow_weights=made.shares, **more
    )  # fmt: skip
    assert assets.problems() == []
    assert assets.get("pillow").soft.cover == kind and ("pillow" in assets.cover_nodes) == (kind == "loose")
    low = (assets.nodes["pillow"] + made.places["pillow"])[:, 2].min()
    assert low == pytest.approx(0.002 if kind == "loose" else 0.0, abs=1e-4)
    assets.save(tmp_path / "set")
    want = {"nodes": 700, "edge_cells": {"front": 3}, "spot": (SPOT - made.places["pillow"][:2]).tolist()}
    if kind == "tied":
        with pytest.raises(Refused, match="no_loose_cover"):
            call(modules.fill, {"assets": tmp_path / "set"}, tmp_path / "new", want)
        return
    assert made.notes["pillow"]["body"]["through_the_cover"] == 0
    assert len(assets.cover_nodes["pillow"]) == 2 * 21 * 27 - 2 * (20 + 26)  # 0.254 and 0.33 m in steps of 0.0127
    # only the filling anew: in the same cover, in the same frame, with more cells at the front
    new = Assets.load(call(modules.fill, {"assets": tmp_path / "set"}, tmp_path / "new", want).outputs["assets"])
    assert np.array_equal(new.cover_nodes["pillow"], assets.cover_nodes["pillow"])
    assert len(new.nodes["pillow"]) > 1.1 * len(assets.nodes["pillow"])
    assert not np.array_equal(new.nodes["pillow"][:10], assets.nodes["pillow"][:10])


def test_the_width_of_the_weight_is_read_in_both_spellings():
    assert modules._width({"width_m": 0.148}) == modules._width({"size_m": [0.148], "kind": "round"}) == 0.148
    assert modules._width({"mass_kg": 13.6}) is None


def test_sides_are_those_of_the_flat_panels():
    seam = np.array([[-0.25, -0.33], [0.0, -0.33], [0.25, 0.0], [0.0, 0.33], [-0.25, 0.1]])
    assert modules._cells_beside(seam, None) is None
    assert modules._cells_beside(seam, 3).tolist() == [3.0] * 5
    assert modules._cells_beside(seam, {"front": 4, "left": 2}).tolist() == [4.0, 4.0, 0.0, 0.0, 2.0]
    with pytest.raises(Refused, match="no_such_side"):
        modules._cells_beside(seam, {"top": 4})


def test_helpers_measure_what_they_say():
    one = pillow((0.5, 0.65), 34, (-0.12, 0.9), 0.0)
    same = apart(one, one, camera())
    assert np.quantile(same["hidden"], 0.95) < 2e-3
    higher = apart(one, one.at(one.vertices + [0, 0, 0.01]), camera())
    assert 0.004 < np.median(higher["hidden"]) < 0.0105
