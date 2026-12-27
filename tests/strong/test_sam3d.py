"""SAM 3D Objects without its weights: what we make of its answer, against shapes, places and pictures that are known exactly.

The thing is two ellipsoids in one, so the picture of it (outline and depth) follows from a formula and not from our own drawing.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from real2sim.contract import Assets, Camera, Clip, Masks, ObjectInfo, Poses, Refused, call, geom, media, mesh
from real2sim.strong.sam3d import model, modules, place
from real2sim.strong.sam3d.model import Body, placed
from real2sim.strong.sam3d.solid import skin, solid

LUMPS = [  # middle, half axes, in the thing's own frame: lengths of the model, which are within 0.5 of the origin
    (np.array([0.0, 0.0, -0.05]), np.array([0.45, 0.3, 0.2])),
    (np.array([0.25, 0.05, 0.12]), np.array([0.16, 0.12, 0.2])),
]
STEP = 1 / 200


def field(points: np.ndarray, shrink: float = 0.0) -> np.ndarray:
    """Above 0 inside; about the distance to the surface."""
    return np.max(
        [(1 - np.linalg.norm((points - c) / (r - shrink), axis=-1)) * (r - shrink).min() for c, r in LUMPS], 0
    )


def grid(low: float = -0.5) -> np.ndarray:
    line = np.arange(low - 4 * STEP, 0.5 + 4 * STEP, STEP)
    return np.stack(np.meshgrid(line, line, line, indexing="ij"), -1)


def surface(values: np.ndarray, points: np.ndarray) -> mesh.Mesh:
    made = skin(values, 0.0)
    return mesh.Mesh(made.vertices * STEP + points[0, 0, 0], made.faces)


def is_closed(m: mesh.Mesh) -> bool:
    ways = np.concatenate([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]])
    number = len(m.vertices)
    return np.array_equal(np.sort(ways[:, 0] * number + ways[:, 1]), np.sort(ways[:, 1] * number + ways[:, 0]))


def made(step: int) -> mesh.Mesh:
    """The thing with its vertices `step` times STEP apart."""
    points = grid()[::step, ::step, ::step]
    rough = skin(field(points), 0.0)
    return mesh.Mesh(rough.vertices * step * STEP + points[0, 0, 0], rough.faces)


@pytest.fixture(scope="module")
def thing() -> mesh.Mesh:
    return made(2)


def test_skin_of_a_ball() -> None:
    points = grid()
    ball = surface(0.3 - np.linalg.norm(points, axis=-1), points)
    assert is_closed(ball)
    assert mesh.solid(ball)[0] == pytest.approx(4 / 3 * np.pi * 0.3**3, rel=3e-3)
    assert np.abs(np.linalg.norm(ball.vertices, axis=1) - 0.3).max() < 0.1 * STEP


def test_a_hollow_thing_with_a_hole_becomes_solid() -> None:
    points = grid()
    wall = np.minimum(field(points), -field(points, shrink=4 * STEP))
    hole = np.linalg.norm(points - LUMPS[0][0] - [0, 0, 0.2], axis=-1) < 0.02
    hollow = surface(np.where(hole, -STEP, wall), points)
    full = mesh.solid(surface(field(points), points))[0]
    assert mesh.solid(hollow)[0] < 0.4 * full
    whole = solid(hollow.vertices, hollow.faces)
    assert is_closed(whole)
    assert mesh.solid(whole)[0] == pytest.approx(full, rel=0.02)


def test_what_the_model_cuts_off_gets_a_lid() -> None:
    """Two walls that end at the end of the model's volume, as a flat foot does."""
    points = grid()
    raised = points - [0, 0, 0.35 - 0.5]  # the lower part of the thing lies outside of the volume
    wall = np.minimum(field(raised), -field(raised, shrink=4 * STEP))
    open_ = surface(np.where(points[..., 2] < -0.5, -STEP, wall), points)
    whole = solid(open_.vertices, open_.faces)
    cut = np.where(points[..., 2] < -0.5, 0, field(raised) > 0).sum() * STEP**3
    assert is_closed(whole)
    assert mesh.solid(whole)[0] == pytest.approx(cut, rel=0.03)


def test_an_open_shell_is_refused() -> None:
    points = grid()
    bowl = np.minimum(0.3 - np.linalg.norm(points, axis=-1), np.linalg.norm(points, axis=-1) - 0.28)
    half = surface(np.where(points[..., 2] > 0, -STEP, bowl), points)
    with pytest.raises(Refused, match="open_shape"):
        solid(half.vertices, half.faces)


def test_the_models_axes() -> None:
    """PyTorch3D: rows of points times the quaternion's matrix, x to the left, y up."""
    turn, scale, at = placed(np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)]), np.array([1.0, 2.0, 5.0]), np.full(3, 2.0))
    body = Body(np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]), np.zeros((0, 3), int), np.zeros((2, 3)), turn, scale, at)
    # a quarter turn about z as a matrix is [[0, -1, 0], [1, 0, 0], [0, 0, 1]]; rows: x -> (0, -1, 0), y -> (1, 0, 0)
    np.testing.assert_allclose(body.seen(), [[-1.0, -(2.0 - 0.2), 5.0], [-(1.0 + 0.2), -2.0, 5.0]], atol=1e-12)


SIZE, SCALE = (640, 360), 0.5  # px; metres per length of the model


@pytest.fixture(scope="module")
def eye() -> Camera:
    K = np.array([[600.0, 0, 320], [0, 600, 180], [0, 0, 1]])
    return Camera(SIZE, K, geom.look_at([0.1, -1.2, 0.5], [0.0, 0.0, 0.1]), np.arange(2) / 30.0)


@pytest.fixture(scope="module")
def truth(eye: Camera) -> dict:
    """The thing on the table, and what the camera sees of it: every ray cut with both ellipsoids."""
    R = geom.quat_to_mat(geom.rotvec_to_quat([0.0, 0.0, 0.6]))
    at = np.array([0.03, 0.05, 0.25 * SCALE])  # its lowest point lies at z = 0
    T = geom.invert(eye.T())
    x, y = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
    rays = np.stack([(x - 320) / 600, (y - 180) / 600, np.ones_like(x)], -1) @ eye.T()[:3, :3].T @ R / SCALE
    start = (eye.T()[:3, 3] - at) @ R / SCALE
    depth = np.full(x.shape, np.inf)
    for c, r in LUMPS:
        a, b = (rays / r**2 * rays).sum(-1), (rays / r**2 * (start - c)).sum(-1)
        inside = b**2 - a * ((((start - c) / r) ** 2).sum() - 1)
        depth = np.minimum(depth, np.where(inside > 0, (-b - np.sqrt(np.maximum(inside, 0))) / a, np.inf))
    points = np.stack([(x - 320) / 600, (y - 180) / 600, np.ones_like(x)], -1) * depth[..., None]
    turn = T[:3, :3] @ R
    return {"mask": np.isfinite(depth), "points": np.where(np.isfinite(points), points, np.nan), "turn": turn, "place": T[:3, :3] @ at + T[:3, 3]}  # fmt: skip


def put(thing: mesh.Mesh, turn: np.ndarray, scale: float, at: np.ndarray) -> mesh.Mesh:
    return mesh.Mesh(scale * thing.vertices @ turn.T + at, thing.faces)


def off(body: mesh.Mesh, truth: dict, eye: Camera) -> np.ndarray:
    """How far the body's outline lies beside the true one, px."""
    seen = place.sight(truth["mask"], np.zeros_like(truth["mask"]), eye, None)
    return np.abs(place.beside(place.draw(place.skin_of(body), eye, 2.0), seen.rim)[0])


@pytest.mark.parametrize("step", [1, 4], ids=["fine", "coarse"])
def test_the_outline_of_the_thing_in_its_place(truth: dict, eye: Camera, step: int) -> None:
    """The coarse one has 5 px from vertex to vertex: seen as points alone it would be full of holes."""
    body = put(made(step), truth["turn"], SCALE, truth["place"])
    beside = off(body, truth, eye)
    assert np.median(beside) < 0.3 and np.percentile(beside, 95) < 0.8
    seen = place.sight(truth["mask"], np.zeros_like(truth["mask"]), eye, truth["points"])
    drawn = place.draw(place.skin_of(body), eye)
    near = place.nearest(drawn, seen.inner)
    assert (near >= 0).all()
    depth = place.skin_of(body).x[near, 2]
    assert np.percentile(np.abs(depth / seen.depth - 1), 95) < 0.01  # the near side, not the far one through a gap


@pytest.mark.parametrize("known", ["points", "table only"])
def test_a_body_put_down_wrongly_finds_its_place(thing: mesh.Mesh, truth: dict, eye: Camera, known: str) -> None:
    """The start is off by 20 degrees, 40 px, 15 % in size and 20 % in distance, about as far as the model's own is."""
    wrong = geom.quat_to_mat(geom.rotvec_to_quat(np.radians(20) * np.array([0.5, 0.7, 0.5])))
    start = put(thing, wrong @ truth["turn"], 1.2 * 1.15 * SCALE, 1.2 * (truth["place"] + [0.06, 0.03, 0.0]))
    seen = place.sight(truth["mask"], np.zeros_like(truth["mask"]), eye, truth["points"])
    assert seen.stands
    if known == "table only":
        seen.depth[:] = np.nan
    moved = mesh.Mesh(place.fit(start, seen, eye)(start.vertices), start.faces)
    assert np.percentile(off(moved, truth, eye), 95) < 0.8
    miss = np.linalg.norm(moved.vertices - put(thing, truth["turn"], SCALE, truth["place"]).vertices, axis=1)
    assert np.median(miss) < 0.005 and miss.max() < 0.02  # of a thing 0.45 m long, 1.3 m away


def test_a_thing_of_another_shape_is_bent_to_the_seen_outline(thing: mesh.Mesh, truth: dict, eye: Camera) -> None:
    x = thing.vertices + [[0, 0, 0.06]] * np.exp(-(((thing.vertices[:, :1] + 0.1) / 0.15) ** 2))  # a hump on its back
    other = put(mesh.Mesh(x, thing.faces), truth["turn"], SCALE, truth["place"])
    seen = place.sight(truth["mask"], np.zeros_like(truth["mask"]), eye, truth["points"])
    body = mesh.Mesh(place.fit(other, seen, eye)(other.vertices), thing.faces)
    bent = place.bend(body, seen, eye)
    assert np.percentile(off(body, truth, eye), 95) > 1.5
    assert np.percentile(off(bent, truth, eye), 95) < 0.8
    np.testing.assert_array_equal(bent.vertices[:, 2], body.vertices[:, 2])  # sideways only
    assert is_closed(bent)


def test_a_hidden_thing_is_refused(truth: dict, eye: Camera) -> None:
    with pytest.raises(Refused, match="hidden"):
        place.sight(truth["mask"], ~truth["mask"], eye, None)


def test_known_width_of_something_round(eye: Camera) -> None:
    """A ball of 0.1 m that was taken for one 1.3 times as far away and as large. Its sides: where rays touch it."""
    at = np.array([0.1, 0.05, 1.2])
    away = np.linalg.norm(at)
    ball = mesh.sphere(0.1, 4000)
    wrong = mesh.Mesh(1.3 * (ball.vertices + at), ball.faces)
    side = np.cross(at, [0, 1, 0]) / np.linalg.norm(np.cross(at, [0, 1, 0]))
    half = np.arcsin(0.1 / away)
    rays = [np.cos(half) * at / away + way * np.sin(half) * side for way in (-1, 1)]
    assert place.farther(wrong, eye, place.pixels(np.array(rays), eye).tolist(), 0.2) == pytest.approx(
        1 / 1.3, rel=0.01
    )


@pytest.fixture
def run(thing: mesh.Mesh, truth: dict, eye: Camera, tmp_path, monkeypatch):
    """The module on a clip of two pictures, with a model that imagines the given shapes and puts them down wrongly."""
    media.write_video(tmp_path / "video.mp4", np.full((2, SIZE[1], SIZE[0], 3), 90, np.uint8), 30)
    np.savez(
        tmp_path / "points.npz", xyz=truth["points"].astype(np.float32), confidence=truth["mask"].astype(np.float32)
    )
    mask = np.stack([truth["mask"], np.zeros_like(truth["mask"])])
    clip = Clip(tmp_path / "video.mp4", SIZE, eye.t)
    masks = Masks([ObjectInfo("thing", "thing", "dynamic")], SIZE, np.arange(2), {"thing": Masks.pack(mask)})
    hump = thing.vertices + [[0, 0, 0.08]] * np.exp(-(((thing.vertices[:, :1] + 0.1) / 0.15) ** 2))
    wrong = geom.quat_to_mat(geom.rotvec_to_quat(np.radians(15) * np.array([0.5, 0.7, 0.5]))) @ truth["turn"]
    shapes, asked = {"hump": hump, "true": thing.vertices}, {}
    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(modules, "solid", functools.partial(solid, cells=60))  # as coarse as the shapes are here

    def start(points: bool = True, imagined: tuple[str, ...] = ("true",), **params):
        def imagine(_network, picture, seen, points, seeds):
            asked.update(picture=picture.shape, seen=seen, points=points, seeds=seeds)
            for name in imagined:
                at = 1.2 * (truth["place"] + [0.05, 0.02, 0])
                yield Body(shapes[name], thing.faces, 0 * shapes[name], wrong, 1.3 * SCALE, at)

        monkeypatch.setattr(model, "imagine", imagine)
        camera = Camera(eye.size, eye.K, eye.T_world_cam, eye.t, points=tmp_path / "points.npz" if points else None)
        given = {"clip": clip, "masks": masks, "camera": camera}
        inputs = {name: value.save(tmp_path / "in" / name) for name, value in given.items()}
        job = call(
            modules.whole, inputs, tmp_path / "out", {"thing": "thing", "tries": len(imagined), **params}, seed=4
        )
        return job, Assets.load(tmp_path / "out/assets"), Poses.load(tmp_path / "out/poses"), asked

    return start


def in_view(eye: Camera, assets: Assets, poses: Poses) -> mesh.Mesh:
    """What was saved, in the camera's axes."""
    saved = mesh.read_obj(assets.visual_path("thing"))
    assert is_closed(saved)
    np.testing.assert_allclose(mesh.solid(saved)[1], 0, atol=1e-6)
    return mesh.Mesh(geom.transform(geom.invert(eye.T()), saved.vertices + poses.pos["thing"][0]), saved.faces)


def test_the_module_keeps_the_try_that_fits(run, thing: mesh.Mesh, truth: dict, eye: Camera) -> None:
    job, assets, poses, asked = run(imagined=("hump", "true"))
    assert asked["seeds"] == [4, 5] and asked["picture"] == (SIZE[1], SIZE[0], 3)
    assert (asked["seen"] == truth["mask"]).all() and np.isnan(asked["points"][~truth["mask"]]).all()
    assert job.notes["seed"] == 5
    volume, middle, _ = mesh.solid(put(thing, truth["turn"], SCALE, truth["place"]))
    assert assets.get("thing").volume == pytest.approx(volume, rel=0.04)
    np.testing.assert_allclose(poses.pos["thing"][0], geom.transform(eye.T(), middle), atol=0.006)
    assert np.percentile(off(in_view(eye, assets, poses), truth, eye), 95) < 0.8
    assert abs(job.notes["lowest"]) < 0.005 and job.notes["hull_over_volume"] > 1
    assert poses.state["thing"].tolist() == [0, 3] and np.isnan(poses.pos["thing"][1]).all()


def test_the_module_without_a_point_map(run, truth: dict, eye: Camera) -> None:
    """The thing gets the width that is said, whatever the model thought, and still fills its outline."""
    with pytest.raises(Refused, match="no_depth"):
        run(points=False)
    row = np.flatnonzero(truth["mask"][200])
    sides = [[float(row[0]), 200.5], [float(row[-1] + 1), 200.5]]
    _, assets, poses, asked = run(points=False, known={"px": sides, "m": 0.3})
    assert asked["points"] is None
    body = in_view(eye, assets, poses)
    assert place.farther(body, eye, sides, 0.3) == pytest.approx(1, rel=0.01)
    assert np.percentile(off(body, truth, eye), 95) < 0.8


def test_the_module_refuses_what_is_not_seen(run) -> None:
    with pytest.raises(Refused, match="no_mask"):
        run(frame=1)
    with pytest.raises(ValueError, match="thing"):
        run(thing="cup")
