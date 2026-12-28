"""The pieces of `shapes.dress`, each on numbers that are known."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import Camera, Poses, Refused, geom, mesh
from real2sim.shapes import bake, draw, tape, wood
from real2sim.shapes.film import Film
from real2sim.shapes.patch import Patch, Surface, write_obj
from real2sim.shapes.turn import Lid, Turn, carried, from_poses, lid

MM = 1e-3


def rod() -> wood.Rod:
    x = np.linspace(0, 60, 7) * MM
    one = np.ones(7) * MM
    return wood.Rod(x, 0 * x, 1.6 * one, 4 * one, 3 * one, rounding=0.5 * MM)


def test_the_lid_of_a_leaning_disc() -> None:
    disc = mesh.cylinder(0.07, 0.04)
    lean = geom.quat_to_mat(geom.rotvec_to_quat([0.006, -0.004, 0]))
    top = lid(mesh.Mesh(disc.vertices @ lean.T + [0.2, 0.1, 0.02], disc.faces))
    assert abs(top.radius - 0.07) < 1e-4
    assert np.allclose(top.lean, (0.004, 0.006), atol=2e-5)
    corner = lean @ [0.05, 0.03, 0.02] + [0.2, 0.1, 0.02]
    assert abs(top.under(*corner[:2]) - corner[2]) < 1e-6


def test_a_thing_on_a_ball_is_refused() -> None:
    with pytest.raises(Refused, match="no_disc"):
        lid(mesh.sphere(0.05))


def turning(angle: np.ndarray, t: np.ndarray) -> Poses:
    pos = np.array([0.1, 0.2, 0.05]) + 0.04 * np.stack([np.cos(angle), np.sin(angle), 0 * angle], -1)
    quat = geom.rotvec_to_quat(np.c_[np.zeros((len(t), 2)), angle])
    return Poses(np.arange(len(t)), t, {"it": pos}, {"it": quat}, {"it": np.tile(np.eye(6), (len(t), 1, 1))},
                 {"it": np.zeros(len(t), int)})  # fmt: skip


def test_the_axis_comes_from_the_poses() -> None:
    t = np.arange(20) / 10
    turn = from_poses(turning(0.3 - 0.8 * t, t), "it", Lid(0.1, 0.2, 0.05, 0.07, (0.01, 0.0)))
    assert np.allclose([turn.x, turn.y, turn.z, turn.angle, turn.rate], [0.1, 0.2, 0.05, 0.3, -0.8], atol=1e-6)


def test_a_thing_that_stands_still_has_no_axis() -> None:
    t = np.arange(20) / 10
    with pytest.raises(Refused, match="does_not_turn"):
        from_poses(turning(0 * t, t), "it", Lid(0.1, 0.2, 0.05, 0.07, (0.0, 0.0)))


def test_frames_without_a_pose_do_not_count() -> None:
    """A tracker leaves out a frame in which it saw too little of the stick."""
    t = np.arange(20) / 10
    poses = turning(0.3 - 0.8 * t, t)
    turn = from_poses(poses, "it", Lid(0.1, 0.2, 0.05, 0.07, (0.0, 0.0)))
    for row in (0, 7, 8):
        poses.pos["it"][row], poses.quat["it"][row] = np.nan, np.nan
    camera = Camera((640, 360), np.array([[800.0, 0, 320], [0, 800, 180], [0, 0, 1]]),
                    geom.look_at([0.1, -0.3, 0.3], [0.1, 0.2, 0.05]), t)  # fmt: skip
    nothing = np.zeros((20, 2, 2), bool)
    film = Film(camera, np.arange(20), t, np.zeros((20, 2, 2, 3), np.uint8), (0, 0), 1, nothing)
    points = np.random.default_rng(0).normal(0, 0.03, (30, 3)) * [1, 1, 0.1]
    angle, shift, off = carried(film, turn, poses, "it", points)
    assert list(off) == [f for f in range(20) if f not in (0, 7, 8)] and max(off.values()) < 1e-3
    np.testing.assert_allclose([angle, *shift], [0, -0.04, 0, 0], atol=1e-6)


def test_inside_undoes_world() -> None:
    turn = Turn(0.1, -0.2, 0.05, 0.4, -1.1, (0.01, -0.02))
    points = np.random.default_rng(0).normal(0, 0.05, (30, 3))
    assert np.allclose(turn.inside(turn.world(points, 1.7), 1.7), points)


def test_wood_from_a_mesh_has_its_size() -> None:
    body = mesh.box((0.1, 0.004, 0.003), 0.0008)
    made = wood.from_mesh(body, -0.03, 5e-3)
    assert np.allclose(made.width[:-1], 0.004) and np.allclose(made.height[:-1], 0.003)  # its very end is rounded
    assert abs(made.x[-1] - 0.05) < 1e-9
    assert abs(made.rounding - 0.0008) < 2e-4


WOOD, SHADED, DISC = (200.0, 165.0, 120.0), (110.0, 90.0, 66.0), (60.0, 60.0, 64.0)


def line(*parts: tuple[int, tuple[float, float, float]]) -> np.ndarray:
    return np.concatenate([np.tile(np.array(colour), (count, 1)) for count, colour in parts])


def test_the_edges_of_wood_with_a_side_in_shade() -> None:
    """The bright top alone is half as wide as the wood is expected to be; a mirror image below it is no part of the wood."""
    behind = line((181, DISC))
    lit = line((60, DISC), (30, WOOD), (91, DISC))
    shaded = line((60, DISC), (30, WOOD), (30, SHADED), (61, DISC))
    assert np.allclose(wood._bar(lit, behind, np.array(WOOD), 30), (59.5, 89.5), atol=0.6)
    assert np.allclose(wood._bar(shaded, behind, np.array(WOOD), 60), (59.5, 119.5), atol=0.6)
    assert np.allclose(wood._bar(shaded, behind, np.array(WOOD), 30), (59.5, 89.5), atol=0.6)


def test_no_wood_has_no_edges() -> None:
    behind = line((181, DISC))
    darker = line((60, DISC), (60, (30.0, 30.0, 34.0)), (61, DISC))
    assert wood._bar(behind, behind, np.array(WOOD), 40) is None
    assert wood._bar(darker, behind, np.array(WOOD), 40) is None


def strip(**more) -> dict:
    flat = [{"y": -14, "z": 0.1}, {"y": 14, "z": 0.1}]
    return {"name": "s", "along": [8, 40], "knots": flat, "outline": [[10, -10], [38, -10], [38, 10], [10, 10]], **more}


def test_tape_lies_on_the_wood_and_on_the_disc() -> None:
    """A flat strip laid over the stick: nowhere inside it, down on the disc a little way beside it."""
    skin = rod().patch(0, 60 * MM, "stick")
    laid = tape.draped(tape.sheet(strip(), rod(), np.zeros(3)), [skin])
    y, z = np.moveaxis(laid.points / MM, -1, 0)[1:]
    over = np.abs(y) < 1.4
    assert (z[over] > 3.1).all() and (z[over] < 3.6).all()  # the top of the wood is at 3.1 mm
    assert (z[np.abs(y) > 4.5] > 0.02).all() and (z[np.abs(y) > 4.5] < 0.15).all()
    slope = np.abs(np.diff(z, axis=0) / np.diff(y, axis=0))
    assert slope.max() < 3.2


def test_the_same_seed_gives_the_same_creases() -> None:
    skin = rod().patch(0, 60 * MM, "stick")
    laid = tape.draped(tape.sheet(strip(), rod(), np.zeros(3)), [skin])
    a, b, c = (tape.crumpled(laid, 0.3, seed).points for seed in (1, 1, 2))
    assert (a == b).all() and np.abs(a - c).max() > 1e-4
    assert np.linalg.norm(a - laid.points, axis=-1).max() < 0.32 * MM
    assert a[..., 2].min() >= tape.LOW * MM - 1e-9


@pytest.mark.parametrize("knot", [{"y": 1}, {"y": 1, "beside": 2, "z": 0}, {"y": 1, "z": 0, "colour": 3}])
def test_a_knot_that_says_too_little_or_too_much(knot) -> None:
    with pytest.raises(Refused, match="bad_tape"):
        tape.sheet(strip(knots=[knot, knot]), rod(), np.zeros(3))


def test_tape_that_cannot_be_seen_is_refused() -> None:
    bare = tape.Above(np.array([0.0, -20.0]), np.ones((320, 400, 3)), np.full((320, 400), 20.0))
    with pytest.raises(Refused, match="no_tape"):
        tape.aligned([strip()], bare)


def test_an_outline_cuts_the_sheet() -> None:
    """The triangles that are left cover what the outline encloses, and their texture coordinates lie in the picture."""
    made = Surface([tape.sheet(strip(), rod(), np.zeros(3))]).pack(5e3)
    corners, uv, groups = made.triangles()
    area = np.abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]).sum() / 2
    assert abs(area - 28 * 20 * MM**2) < 0.02 * 28 * 20 * MM**2
    assert uv.min() > 0 and uv.max() < 1 and set(groups) == {"tape"}


def test_an_obj_file_keeps_the_surface(tmp_path) -> None:
    skin = rod().patch(0, 60 * MM, "stick")
    made = Surface([skin, wood.cap(skin, 0, "start"), wood.cap(skin, -1, "end")]).pack(4e3)
    write_obj(tmp_path / "it.obj", made)
    read = mesh.read_obj(tmp_path / "it.obj")
    corners, _, _ = made.triangles()
    assert len(read.faces) == len(corners)
    volume, middle, _ = mesh.solid(read)  # closed, with its faces to the outside
    assert abs(volume - 60 * (4 * 3 - (4 - np.pi) * 0.25) * MM**3) < 0.02 * 720 * MM**3
    assert np.allclose(middle, [30 * MM, 0, 1.6 * MM], atol=2e-4)
    assert (tmp_path / "it.obj").read_text().count("usemtl wood") == 1


def test_what_is_nearer_is_drawn_last() -> None:
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    corners = np.stack([np.c_[square[list(k)], np.full(3, z)] for z in (2.0, 1.0) for k in ((0, 1, 2), (0, 2, 3))])
    colours = np.array([[255.0, 0, 0]] * 2 + [[0, 255.0, 0]] * 2)
    made = draw.picture(corners, colours, lambda p: (p[..., :2], p[..., 2]), np.zeros((12, 12, 3)))
    assert (made[2:8, 2:8] == [0, 255, 0]).all() and (made[11, 11] == 0).all()
    assert abs(draw.outline(corners, lambda p: (p[..., :2], p[..., 2]), (12, 12)).sum() - 100) < 6


def test_a_patch_knows_its_texels() -> None:
    v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 2, 9), indexing="ij")
    flat = Patch(np.stack([u, v, 0 * u], -1), "wood", chart=(0, 0, 20, 10))
    points, normals, inside = flat.texels()
    assert np.allclose(points[0, 0], [0.05, 0.05, 0]) and np.allclose(points[-1, -1], [1.95, 0.95, 0])
    assert np.allclose(normals, [0, 0, 1]) and (inside > 0).all()


class Still:
    """What `bake` needs to know about the motion of a thing that lies still in the world."""

    def world(self, points: np.ndarray, t: float) -> np.ndarray:
        return points

    def directions(self, vectors: np.ndarray, t: float) -> np.ndarray:
        return vectors


def test_one_frame_colours_a_thing_that_lies_still() -> None:
    """A sheet on the table whose colour grows with x and y, half of it behind another object."""
    size = (320, 180)
    camera = Camera(size, np.array([[400.0, 0, 160], [0, 400, 90], [0, 0, 1]]),
                    geom.look_at(np.array([0, -0.3, 0.3]), np.zeros(3)), np.zeros(1))  # fmt: skip
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 11), np.linspace(-0.04, 0.04, 9))
    sheet = Surface([Patch(np.stack([x, y, 0 * x], -1), "cover")]).pack(1e3)
    pixel = np.stack(np.meshgrid(np.arange(320) + 0.5, np.arange(180) + 0.5), -1)
    ray = np.concatenate([pixel, np.ones((180, 320, 1))], -1) @ np.linalg.inv(camera.K).T @ camera.T()[:3, :3].T
    place = camera.T()[:3, 3] - ray * (camera.T()[2, 3] / ray[..., 2:])
    colours = np.stack([120 + 1000 * place[..., 0], 120 + 1000 * place[..., 1], 0 * place[..., 0] + 90], -1)
    hides = np.zeros((1, 180, 320), bool)
    hides[:, :, 160:] = True
    film = Film(camera, np.zeros(1, int), np.zeros(1), np.round(colours).clip(0, 255).astype(np.uint8)[None], (0, 0), 1,
                hides)  # fmt: skip
    texture = bake.bake(film, Still(), sheet, None, {})
    points = sheet.patches[0].texels()[0] * 1e3
    column, row, width, height = sheet.patches[0].chart
    found, seen = texture[row : row + height, column : column + width], points[..., 0] < -3
    assert np.abs(found[seen] - np.stack([120 + points[..., 0], 120 + points[..., 1], 0 * points[..., 0] + 90], -1)[seen]).max() < 2  # fmt: skip
    assert np.abs(found[~seen][:, 0] - 120).max() < 8  # taken from the nearest place that is seen
