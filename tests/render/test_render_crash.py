"""What a crash needs of the renderer, against scenes whose picture is known. What draws needs Blender, and skips itself without it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from real2sim import contract
from real2sim.car.look import Worn
from real2sim.contract import (
    Appearance,
    Camera,
    CameraProfile,
    Course,
    Frames,
    Haze,
    Impact,
    Light,
    Material,
    Obstacle,
    Quantity,
    Refused,
    Rollout,
    Skin,
    Structure,
    call,
    geom,
)
from real2sim.contract.look import finish
from real2sim.render import crash_layers
from real2sim.render.crash import floor_paint, scene_of
from real2sim.render.cycles import BLENDER
from real2sim.render.layers import Moment, _crop, bend, lamp, plain, whole
from real2sim.render.modules import crash_frames
from real2sim.render.parts import Part
from real2sim.render.plain import Plain

blender = pytest.mark.skipif(not Path(BLENDER).exists(), reason="Blender is only in the image `render`")
SIZE, FOCAL = (240, 160), 300.0
SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) - 0.5
WHITE = Material([1.0, 1.0, 1.0], roughness=1.0, ior=1.0)


def eye(dist=(0.0, 0.0, 0.0, 0.0, 0.0), axes=((1, 0, 0), (0, 0, -1), (0, 1, 0)), at=(0.0, 0.0, 0.0)) -> Camera:
    """Looks along +Y, +X to the right and +Z up. `axes`: right, down and ahead, when they are others."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.array(axes, float).T, at
    K = np.array([[FOCAL, 0, 131.0], [0, FOCAL, 74.0], [0, 0, 1]])
    return Camera(SIZE, K, T, np.array([0.0, 1.0]), np.array(dist))


def upright(x: float, z: float, wide: float, high: float, away: float) -> np.ndarray:
    """(4, 3) m, corners of a pane that faces the camera."""
    return np.stack([x + wide * SQUARE[:, 0], np.full(4, away), z + high * SQUARE[:, 1]], 1)


def panes(*corners: np.ndarray) -> Part:
    faces = np.arange(4 * len(corners)).reshape(-1, 4)
    return Part(np.concatenate(corners), faces, None, None, index=np.arange(len(corners)), rest=np.concatenate(corners))


def made(m: Material, **more: object) -> dict:
    return plain(m) | {"base_color": m.base_color} | more


def glowing(strength: float = 1.0) -> dict:
    return made(Material([0.0, 0.0, 0.0], roughness=1.0, ior=1.0, glow=[strength] * 3))


def still(shape: Part, **more: np.ndarray) -> dict[str, np.ndarray]:
    return {"places": shape.vertices.astype(np.float32), "way": np.zeros_like(shape.vertices, np.float32)} | more


def shown(
    shape: Part, materials: list[dict], camera: Camera, lamps=(), samples: int = 32, shutter: float = 0.0, **moved
) -> np.ndarray:
    scene = scene_of(camera, {"car": (shape, materials)}, {}, list(lamps), shutter)
    return whole(scene, Moment(scene.still, moves={"car": still(shape) | moved}), samples)


def middle(picture: np.ndarray) -> np.ndarray:
    y, x = np.indices(picture.shape) + 0.5
    return np.array([(picture * x).sum(), (picture * y).sum()]) / picture.sum()


def test_a_bent_lens_as_a_polynomial() -> None:
    assert bend(eye()) == []
    angles = np.array(bend(eye(dist=(-0.1, 0.01, 0, 0, 0))))
    came = np.linspace(0, 0.4, 9)
    lands = geom.distort(np.stack([came, 0 * came], -1), np.array([-0.1, 0.01, 0, 0, 0]))[:, 0]
    np.testing.assert_allclose(lands[:, None] ** np.arange(1, 5) @ angles, np.arctan(came), atol=0.05 / FOCAL)
    with pytest.raises(Refused, match="lens_distortion"):
        scene_of(eye(dist=(-0.1, 0, 0.01, 0, 0)), {"car": (panes(upright(0, 0, 1, 1, 2)), [glowing()])}, {}, [], 0.0)


def test_what_reaches_beyond_a_bent_lens_is_drawn_in_the_whole_picture() -> None:
    """Such a lens has no place for the corners of the box around a car close by."""
    camera = eye(dist=(0.068, -0.14, 0.0, 0.0, 0.0))
    near = np.array([[-2.0, 1.0, -1.0], [2.0, 1.0, 1.0]])
    assert np.isnan(camera.project(near)[0]).any()
    scene = SimpleNamespace(parts=[], camera=camera)
    assert _crop(scene, {}, moves={"car": {"places": near}}) == (0, 0, *SIZE)


@blender
def test_what_is_seen_through_a_bent_lens_lies_where_the_contract_says() -> None:
    camera = eye(dist=(-0.2, 0.02, 0, 0, 0))
    for x, z in ((-0.7, 0.4), (0.62, 0.42), (-0.7, -0.45), (0.6, -0.5), (0.0, 0.0)):
        place = upright(x, z, 0.03, 0.03, 2.0)
        want = camera.project(place.mean(0))[0]
        picture = shown(panes(place), [glowing()], camera, samples=256)[..., 3]
        np.testing.assert_allclose(middle(picture), want, atol=0.1, err_msg=f"{x}, {z}")


@blender
def test_the_blur_goes_from_where_a_thing_was_to_where_it_will_be() -> None:
    camera, place = eye(), upright(0.0, 0.0, 0.2, 0.2, 2.0)
    way = np.tile(np.float32([0.1, 0, 0]), (4, 1))
    row = shown(panes(place), [glowing()], camera, samples=512, shutter=0.001, way=way)[70:78, :, 3].mean(0)
    wide, smear = 0.2 * FOCAL / 2, 0.1 * FOCAL / 2
    x = np.arange(SIZE[0]) + 0.5 - 131.0
    want = np.clip((wide / 2 + smear / 2 - np.abs(x)) / smear, 0, 1)
    assert np.abs(row - want).max() < 0.08 and row.sum() == pytest.approx(wide, rel=0.01)


@blender
def test_a_face_that_broke_away_is_not_there() -> None:
    camera, shape = eye(), panes(upright(-0.2, 0, 0.2, 0.2, 2.0), upright(0.2, 0, 0.2, 0.2, 2.0))
    whole_, half = (shown(shape, [glowing()] * 2, camera, faces=np.int32(f))[..., 3]
                    for f in ([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 4, 4, 4]))  # fmt: skip
    assert half[:, 131:].max() == 0 and np.array_equal(half[:, :131] > 0, whole_[:, :131] > 0)


@blender
def test_the_picture_of_a_lamp_is_the_right_way_round(tmp_path: Path) -> None:
    """Its first row lies on the side of +y, its first column on that of -x, and it shines along -z."""
    board = np.zeros((20, 20, 3), np.float32)
    board[2:8, 2:8] = 1.0
    np.save(tmp_path / "board.npy", board)
    above = lamp(Light("area", [2.0] * 3, [0, 0, 2.0], size=[1.0, 1.0], picture="board.npy"), tmp_path) | {"seen": True}
    up = eye(axes=((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    picture = shown(panes(upright(0, 0, 0.001, 0.001, -5.0)), [glowing(0.0)], up, [above])[..., 0]
    np.testing.assert_allclose(middle(picture), up.project(np.array([-0.25, 0.25, 2.0]))[0], atol=0.1)


@blender
def test_the_picture_all_around_is_the_right_way_round(tmp_path: Path) -> None:
    """+Y in its middle column, +X right of it, up in its first row. White panes that face six ways say where its one bright place is."""
    around = np.zeros((8, 16, 3), np.float32)
    around[2, 9] = 1.0
    np.save(tmp_path / "around.npy", around)
    sky, light = lamp(Light("world", [1.0] * 3, picture="around.npy"), tmp_path), []
    for axis in range(3):
        for sign in (1, -1):
            faces, right = sign * np.eye(3)[axis], np.eye(3)[(axis + 1) % 3]
            down = np.cross(-faces, right)
            pane = SQUARE[:, :1] * right + SQUARE[:, 1:] * down
            before = eye(axes=(right, down, -faces), at=3 * faces)
            light.append(shown(panes(pane), [made(WHITE)], before, [sky], samples=64)[70:78, 127:135, 0].mean())
    from_ = np.array(light[::2]) - light[1::2]
    aside, above = np.deg2rad([1.5 * 360 / 16, 90 - 2.5 * 180 / 8])
    want = [np.cos(above) * np.sin(aside), np.cos(above) * np.cos(aside), np.sin(above)]
    np.testing.assert_allclose(from_ / np.linalg.norm(from_), want, atol=0.05)


@blender
def test_a_pane_lets_light_through_and_mirrors_on_both_faces(tmp_path: Path) -> None:
    """Straight on glass mirrors 4 % on a face, and a pane of two faces 7.7 %; the rest goes through, times the tint. The same from behind."""
    tint = [0.8, 0.9, 1.0]
    glass = made(Material(clear=tint, roughness=0.0, ior=1.5))
    window, lit = upright(0, 0, 0.5, 0.5, 1.0), upright(0, 0, 4.0, 4.0, 3.0)
    for corners in (window, window[::-1]):
        picture = shown(panes(corners, lit), [glass, glowing()], eye(), samples=256)
        np.testing.assert_allclose(picture[74, 131, :3], np.array(tint) * (1 - 0.0769), atol=0.01)
    alone = shown(panes(window), [glass], eye(), [lamp(Light("world", [1.0] * 3), None)], samples=256)
    assert alone[74, 131, 3] == pytest.approx(
        0.0769 + 0.9231 * (1 - np.mean(tint)), abs=0.02
    )  # the hall is seen through it


@blender
def test_cloth_scatters_a_share_of_the_light_to_its_other_side() -> None:
    """Under a sun that makes white chalk shine with 1: lit from behind the share that goes through is seen, from the front the rest."""
    cloth, sheet = made(Material([0.8] * 3, roughness=1.0, ior=1.0, through=0.25)), panes(upright(0, 0, 4, 4, 3.0))
    for turn, share in ((np.pi / 2, 0.75), (-np.pi / 2, 0.25)):
        quat = geom.rotvec_to_quat(np.array([turn, 0.0, 0.0])).tolist()
        sun = Light("sun", [1 / np.sin(0.005) ** 2] * 3, quat=quat, size=[0.01, 0.0])
        seen = shown(sheet, [cloth], eye(), [lamp(sun, None)])[74, 131, :3]
        np.testing.assert_allclose(seen, 0.8 * share, atol=0.01)


@blender
def test_a_lamp_seen_in_two_mirrors_is_as_bright_as_it_is() -> None:
    """Blender by itself cuts such light at ten."""
    side, up = np.array([0.6, 0, 0]), np.array([0, 0.6, 0.6])
    mirrors = [np.array([0, 2, z]) + a * side + b * up for z in (0.0, 2.0) for a, b in SQUARE]
    shape = panes(np.array(mirrors[:4]), np.array(mirrors[4:]), upright(0.0, 2.0, 3.0, 3.0, 5.0))
    mirror = made(Material([1.0] * 3, roughness=0.0, metallic=1.0))
    seen = shown(shape, [mirror, mirror, glowing(100.0)], eye(), samples=16)[74, 131, :3]
    np.testing.assert_allclose(seen, 100, rtol=0.05)


@blender
def test_as_much_paint_is_off_as_the_sheet_is_worn() -> None:
    shape = panes(upright(0, 0, 0.4, 0.3, 1.0))
    material = made(Material([0.0] * 3, roughness=1.0, ior=1.0), worn=glowing())
    for share in (0.0, 0.3, 0.7, 1.0):
        picture = shown(shape, [material], eye(), samples=64, wear=np.full(4, share, np.float32))
        assert picture[40:110, 90:170, 0].mean() == pytest.approx(share, abs=0.05)


@blender
def test_the_back_of_a_sheet_has_a_look_of_its_own() -> None:
    material = made(Material([0.0] * 3, roughness=1.0, ior=1.0), inner=glowing())
    place = upright(0, 0, 0.4, 0.3, 1.0)
    front, back = (shown(panes(p), [material], eye())[74, 131, 0] for p in (place, place[::-1]))
    assert sorted([round(float(front), 2), round(float(back), 2)]) == [0.0, 1.0]
    # The corners of `upright` go counter-clockwise for somebody who looks along +Y from the camera
    assert front == pytest.approx(0.0, abs=0.01)


# ---- a whole crash, of a board that slides towards a wall ----


BOARD = np.array([[x, 0.0, z] for x in (-1.2, -0.6, 0.0) for z in (0.0, 0.8)], np.float32)


def board(rest: np.ndarray = BOARD, groups: tuple[str, str] = ("left", "right")) -> tuple[Skin, Course, Impact]:
    """1.2 m wide and 0.8 high, 5 m ahead of the camera, 10 m/s along +X. Its right half is lost 20 ms after the touch."""
    faces = np.array([[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]], np.int32)
    never = np.full(4, np.inf, np.float32)
    until = never.copy()
    until[2:] = 0.02
    skin = Skin(
        rest=rest, faces=faces, uv=np.zeros((6, 2), np.float32), group=np.array([0, 0, 1, 1], np.int16), groups=list(groups),
        element=np.full(4, -1, np.int32), on=np.arange(6, dtype=np.int32)[:, None], shares=np.ones((6, 1), np.float32),
        since=-never, until=until, stiff=np.full(6, -1, np.int16),
    )  # fmt: skip
    t = np.array([-0.03, 0.0, 0.05])
    x = rest + np.array([0.0, 5.0, 0.0]) + 10 * t[:, None, None] * [1, 0, 0]
    x0 = x[0].astype(np.float32)
    course = Course(t=t, x0=x0, move=np.stack([Course.way(now, x0) for now in x]), strain=np.zeros((1, 1), np.uint8),
                    t_strain=np.zeros(1), gone=never[:1], engine="mock@0")  # fmt: skip
    at = np.eye(4)
    at[:3, 3] = [0.9, 5.0, 0.0]
    speed = Quantity(10.0, "m/s", 0.1, 0, 40, "truth", "a test")
    return skin, course, Impact(speed, np.eye(4), Obstacle("wall", at.tolist(), [0.3, 2.0, 1.2], 0.5), end_s=0.05)


def hall(**more: object) -> Appearance:
    grey = np.full((*SIZE[::-1], 3), 0.2, np.float32)
    matte = Material([0.4] * 3, roughness=1.0, ior=1.0)
    materials = {"support": matte, "obstacle": matte, "car/left": WHITE, "car/right": Material([0.6, 0.0, 0.0])}
    sky = Light("world", [0.2] * 3), Light("area", [30.0] * 3, [-0.6, 5.4, 3.0], size=[0.3, 0.3])
    return Appearance(materials, list(sky), CameraProfile(shutter_s=0.001), grey, np.ones(SIZE[::-1], int), **more)


@pytest.fixture(scope="module")
def low() -> Camera:
    """1 m above the floor, looking a little down."""
    tilt = 0.15
    down, ahead = [0, -np.sin(tilt), -np.cos(tilt)], [0, np.cos(tilt), -np.sin(tilt)]
    return eye(axes=((1, 0, 0), down, ahead), at=(0, 0, 1.0))


@blender
def test_the_board_is_where_the_course_has_it_and_throws_a_shadow(low: Camera) -> None:
    skin, course, impact = board()
    worn = Worn(skin, course)
    now = crash_layers(worn, impact, low, hall(), 0.01, samples=64)
    corners = low.project(worn.surface(0.01)[[0, 4, 5, 1]].astype(float))[0]
    area = 0.5 * abs(np.linalg.det([corners[2] - corners[0], corners[3] - corners[1]]))
    assert now.alpha.sum() == pytest.approx(area, rel=0.02)
    np.testing.assert_allclose(middle(now.alpha), corners.mean(0), atol=1.0)
    # The lamp stands behind the board and its shadow falls towards the camera, 15 cm of it
    under = np.round(low.project(np.array([-0.5, 4.93, 0.0]))[0]).astype(int)
    aside = np.round(low.project(np.array([-1.9, 3.2, 0.0]))[0]).astype(int)
    dark, open_ = now.shadow[under[1], under[0]].max(), now.shadow[aside[1], aside[0]].min()
    assert dark < 0.7 and open_ > 0.97
    alone = crash_layers(worn, impact, low, hall(), 0.01, samples=64, things_only=True)
    np.testing.assert_allclose(alone.alpha, now.alpha, atol=0.02)
    later = crash_layers(worn, impact, low, hall(), 0.03, samples=16, things_only=True)
    assert later.alpha.sum() < 0.6 * now.alpha.sum()  # its right half is lost


@blender
def test_who_rides_in_the_car_is_drawn_with_it(low: Camera) -> None:
    """A second skin with a course of its own, in the same light: a small green sheet half a metre before the board."""
    skin, course, impact = board()
    sheet, ride, _ = board((BOARD * [0.3, 1, 0.3] + [-0.7, -0.5, 0.3]).astype(np.float32), ("shirt", "belt"))
    look = hall()
    green = Material([0.02, 0.6, 0.02], roughness=1.0, ior=1.0)
    look.materials |= {"riders/shirt": green, "riders/belt": green, "car/right": WHITE}
    worn, riders = Worn(skin, course), Worn(sheet, ride)
    alone, both = (
        crash_layers(worn, impact, low, look, 0.01, samples=16, things_only=True, riders=r) for r in (None, riders)
    )
    is_green = lambda now: now.color[..., 1] > 3 * np.maximum(now.color[..., 0], 0.005)
    assert not is_green(alone).any()
    corners = low.project(riders.surface(0.01)[[0, 4, 5, 1]].astype(float))[0]
    area = 0.5 * abs(np.linalg.det([corners[2] - corners[0], corners[3] - corners[1]]))
    assert is_green(both).sum() == pytest.approx(area, rel=0.1)
    np.testing.assert_allclose(middle(is_green(both)), corners.mean(0), atol=1.0)


@blender
def test_what_has_come_loose_is_drawn_where_it_flies(low: Camera, tmp_path: Path) -> None:
    """The step hands the way of single pieces to the skin: a green cap before the board, which goes with it or rises above it."""
    small = (BOARD * [0.3, 1, 0.3] + [-0.7, -0.5, 0.2]).astype(np.float32)
    one, course, impact = board()
    x = np.concatenate([BOARD, small]) + [0.0, 5.0, 0.0] + 10 * course.t[:, None, None] * [1, 0, 0]
    skin = replace(
        one, rest=np.concatenate([BOARD, small]), faces=np.concatenate([one.faces, one.faces + 6]), uv=np.zeros((12, 2), np.float32),
        group=np.repeat(np.int16([0, 1]), 4), groups=["door", "cap"], element=np.full(8, -1, np.int32), on=np.arange(12, dtype=np.int32)[:, None],
        shares=np.ones((12, 1), np.float32), since=np.full(8, -np.inf, np.float32), until=np.full(8, np.inf, np.float32),
        stiff=np.repeat(np.int16([-1, 1]), 6), source={"pieces": {"cap": 1}},
    )  # fmt: skip
    course = replace(course, x0=x[0].astype(np.float32), move=np.stack([Course.way(now, x[0]) for now in x]))
    t = np.linspace(-0.03, 0.05, 9)
    way = np.array([0.0, 5.0, 0.4]) + 10 * t[:, None] * [1, 0, 0]
    loose = Rollout(
        t=t, pos={"cap": way}, quat={"cap": np.tile([1.0, 0, 0, 0], (9, 1))}, overlap=np.zeros(9), engine="a test@0"
    )
    look = hall()
    look.materials |= {"car/door": WHITE, "car/cap": Material([0.02, 0.6, 0.02], roughness=1.0, ior=1.0)}
    impact = replace(impact, touch_s=Quantity(0.0, "s", 0.001, 0, 1, "truth", "a test"))
    given = {"skin": skin, "course": course, "impact": impact, "camera": low, "appearance": look, "loose": loose}
    given = {name: its.save(tmp_path / name) for name, its in given.items()}
    for with_it, rises in ((given, 0.4), ({k: v for k, v in given.items() if k != "loose"}, 0.0)):
        call(crash_frames, with_it, tmp_path / f"out{rises}", {"pick": [0], "samples": 16, "quick": True})
        picture = Frames.load(tmp_path / f"out{rises}" / "frames").read(0, 1)[0].astype(float)
        green = picture[..., 1] > 1.5 * np.maximum(picture[..., 0], picture[..., 2])
        there = low.project(small.mean(0, keepdims=True) + [0.0, 5.0, rises])[0][0]
        np.testing.assert_allclose(middle(green), there, atol=1.5)


@blender
def test_smoke_is_laid_over_the_picture_and_said_to_be_there(low: Camera, tmp_path: Path) -> None:
    skin, course, impact = board()
    impact = replace(impact, touch_s=Quantity(0.0, "s", 0.001, 0, 1, "truth", "a test"))
    grey = np.full((1, 2, 2, 4), 0.25, np.float16) * np.float16([1, 1, 1, 2])
    haze = Haze(t=np.array([0.005]), light=grey, box=[0, 0, 60, 40], source={"about": "Only the gas is computed."})
    camera = replace(low, t=np.array([0.0, 0.01]))
    given = {"skin": skin, "course": course, "impact": impact, "camera": camera, "appearance": hall(), "haze": haze}
    given = {name: its.save(tmp_path / name) for name, its in given.items()}
    call(crash_frames, given, tmp_path / "out", {"pick": [0, 1], "samples": 8, "quick": True})
    frames = Frames.load(tmp_path / "out" / "frames")
    before, after = geom.srgb_to_linear(frames.read(0, 2)[:, 10, [20, 200], 0] / 255)
    np.testing.assert_allclose(before, [0.2, 0.2], atol=0.01)  # the plate; the smoke comes later
    np.testing.assert_allclose(after, [0.35, 0.2], atol=0.01)
    assert "Only the gas is computed." in frames.about


@blender
def test_a_camera_below_the_floor_looks_through_it() -> None:
    skin, course, impact = board()
    up = eye(axes=((1, 0, 0), (0, 1, 0), (0, 0, 1)), at=(-0.6, 5.0, -3.0))
    now = crash_layers(Worn(skin, course), impact, up, hall(), 0.0, samples=16)
    assert now.open[:, :80].max() == 0  # there is no floor; the wall stands on the right
    picture = finish(now, hall(), 0)
    np.testing.assert_allclose(geom.srgb_to_linear(picture[4, 4]), 0.2, atol=0.01)


def sheets(*parts: tuple[str, str, float, float]) -> tuple[Structure, Course, Impact]:
    """Upright sheets of 1.2 m x 0.8 m one behind the other, in the car's own frame, which come as the board does. Of each its name, its look,
    how far it is beside the middle of the car, m to the left, and its plastic strain, 0 to 1."""
    nodes = np.array(
        [[x, y, z] for *_, y, _ in parts for x, z in ((-1.2, 0), (0, 0), (0, 0.8), (-1.2, 0.8))], np.float32
    )
    count = len(parts)
    car = Structure(
        nodes=nodes, node_ids=np.arange(4 * count), shells=np.arange(4 * count, dtype=np.int32).reshape(-1, 4),
        shell_part=np.arange(count, dtype=np.int32), solids=np.empty((0, 8), np.int32), solid_part=np.empty(0, np.int32),
        parts=[contract.Part(k, name, look, look == "paint", 0.001, 7890.0, 2e8, 5.0) for k, (name, look, *_) in enumerate(parts, 1)],
    )  # fmt: skip
    _, course, impact = board()
    x = nodes + np.array([0.0, 5.0, 0.0]) + 10 * course.t[:, None, None] * [1, 0, 0]
    strain = np.array([[round(255 * strain) for *_, strain in parts]], np.uint8)
    course = replace(course, x0=x[0].astype(np.float32), move=np.stack([Course.way(now, x[0]) for now in x]), strain=strain,
                     gone=np.full(count, np.inf, np.float32))  # fmt: skip
    T = np.eye(4)
    T[:3, 3] = [0.0, 5.0, 0.0]
    return car, course, replace(impact, T_world_car=T)


def colour_at(drawing: Plain, camera: Camera, place: tuple[float, float, float], t: float) -> np.ndarray:
    x, y = np.round(camera.project(np.array([place]))[0][0]).astype(int)
    return drawing.at(t)[y - 3 : y + 3, x - 3 : x + 3].mean((0, 1))


@blender
@pytest.mark.parametrize("dress", ["car", "strain"])
def test_the_plain_film_needs_nothing_but_the_crash_and_a_camera(low: Camera, dress: str) -> None:
    drawing = Plain(
        *sheets(("doorfrontouterR", "paint", -0.3, 1.0), ("rail", "bare", 0.3, 1.0)),
        low,
        dress=dress,
        exposure_s=0.001,
        samples=16,
    )
    before, after = (colour_at(drawing, low, (-0.55, 4.7, 0.4), t) for t in (-0.02, 0.0))
    print(f"before {before.round()}, after {after.round()}")
    red = lambda color: color[0] > 1.4 * color[2]  # the paint, with the hall mirrored in its clear coat
    assert red(before) and red(after) == (dress == "car")  # or the steel behind it, stretched far, in its dark violet


@blender
def test_doors_and_wheels_before_the_cabin_fade_with_the_panels(low: Camera) -> None:
    """Their steel, too: what counts lies behind them. The door on the far side stays."""
    near, far = ("doorfrontinnerR", "bare", -0.3, 0.0), ("doorfrontinner", "bare", 0.3, 1.0)
    drawing = Plain(
        *sheets(near, ("tirefrontright", "rubber", -0.2, 0.0), far), low, dress="strain", exposure_s=0.0, samples=16
    )
    before, after = (colour_at(drawing, low, (-0.55, 4.7, 0.4), t) for t in (-0.02, 0.0))
    print(f"before {before.round()}, after {after.round()}")
    assert np.ptp(before) < 25  # grey steel without strain
    assert after[1] < 0.75 * after[2] and after.mean() < 0.6 * before.mean()  # the violet of the far door


@blender
def test_a_ghost_mirrors_no_lamp(low: Camera) -> None:
    """Few rays meet it, and each that found a lamp in it would leave a white speck."""
    before = [("doorfrontwindow", "glass", y, 0.0) for y in (-0.4, -0.35, -0.3)] + [("sidepanelR", "paint", -0.25, 0.0)]
    car, course, impact = sheets(*before, ("rail", "bare", 0.3, 0.0))
    impact.T_world_car[2, 3] = -2.6  # so low that the sheets mirror the lamps to the camera
    drawing = Plain(car, course, impact, low, dress="strain", exposure_s=0.0, samples=8)
    grey = drawing.at(0.0).astype(np.float32).mean(-1)
    near = np.median(np.stack([np.roll(grey, step, axis) for axis in (0, 1) for step in (-3, -2, 2, 3)]), 0)
    x, y = np.round(low.project(np.array([[-1.0, 4.7, 0.65], [-0.2, 4.7, 0.15]]))[0]).astype(int).T
    white = (grey - near)[y[0] : y[1], x[0] : x[1]] > 25
    print(f"{white.sum()} specks in {white.size} pixels")
    assert white.sum() <= 1


@blender
def test_who_rides_is_seen_in_the_bare_steel(low: Camera) -> None:
    """In the colours of their look, behind the panels that fade."""
    sheet, ride, _ = board((BOARD * [0.5, 1, 0.5] + [-0.3, 0.0, 0.2]).astype(np.float32), ("shirt", "belt"))
    green = Material([0.02, 0.6, 0.02], roughness=1.0, ior=1.0)
    look = Appearance({"riders/shirt": green, "riders/belt": green}, [], CameraProfile())
    given = sheets(("doorfrontouterR", "paint", -0.3, 0.0), ("rail", "bare", 0.3, 0.0))
    drawing = Plain(*given, low, dress="strain", exposure_s=0.0, samples=16, riders=Worn(sheet, ride), look=look)
    before, after = (colour_at(drawing, low, (-0.6, 5.0, 0.4), t) for t in (-0.02, 0.0))
    print(f"before {before.round()}, after {after.round()}")
    green = lambda color: color[1] > 1.5 * max(color[0], color[2])
    assert green(after) and not green(before)


@blender
def test_the_car_mirrors_the_floor_that_was_there(low: Camera) -> None:
    """The floor of the plate is bright on the left and dark on the right. Painted so, it looks as in the plate, and a mirror in the place of
    the board shows both."""
    skin, course, impact = board()
    look = hall()
    look.plate[:, :120], look.plate[:, 120:] = 0.3, 0.03
    look.lights[1].radiance[:] = [0.0] * 3  # an even sky alone
    mirror = Material([1.0] * 3, roughness=0.0, metallic=1.0)
    look.materials |= {"car/left": mirror, "car/right": mirror}
    impact = replace(
        impact, obstacle=replace(impact.obstacle, T_world=[[1, 0, 0, 90.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    )
    worn = Worn(skin, course)
    paint = floor_paint(worn, impact, low, look, samples=128)
    assert paint.off < 2  # levels
    even, true = (crash_layers(worn, impact, low, look, 0.01, samples=64, paint=p) for p in (None, paint))
    foot = low.project(worn.surface(0.01)[[0, 4]].astype(float))[0]
    row = int(foot[:, 1].mean()) - 6
    left, right = (slice(int(x) - 3, int(x) + 3) for x in (foot[0, 0] + 8, foot[1, 0] - 8))
    assert true.color[row, left].mean() > 4 * true.color[row, right].mean()
    assert even.color[row, left].mean() == pytest.approx(even.color[row, right].mean(), rel=0.1)
    assert np.abs(true.shadow - even.shadow).mean() < 0.01  # and the shadow on the floor stays what it was


@blender
def test_nothing_is_written_beside_what_was_given(low: Camera, tmp_path: Path) -> None:
    """A look may be the finished result of another step."""
    np.save(tmp_path / "board.npy", np.ones((2, 2, 3), np.float32))
    look = hall(textures=tmp_path)
    look.lights[1].picture = "board.npy"
    skin, course, impact = board()
    now = crash_layers(Worn(skin, course), impact, low, look, 0.0, samples=8)
    assert now.lit.max() > 0 and [file.name for file in tmp_path.iterdir()] == ["board.npy"]


@blender
@pytest.mark.parametrize("dist", [(0.0,) * 5, (-0.12, 0.05, 0.0, 0.0, -0.02)])
def test_the_paint_goes_on_beside_and_behind_the_camera_that_threw_it(dist: tuple[float, ...]) -> None:
    """Rays from the car land there too. The lower half of the picture is the floor; what stands above it must not lie on the floor behind the
    camera, and beside it, where the lens has long lost sight, the colour is still one."""
    first, above = eye(dist, at=(0, 0, 1.0)), eye(axes=((1, 0, 0), (0, -1, 0), (0, 0, -1)), at=(0, 0, 6.0))
    color = np.full((*SIZE[::-1], 3), 0.5, np.float32)
    color[: SIZE[1] // 2 - 10] = 0.9
    its = {"color": color, "shine": np.zeros(SIZE[::-1], np.float32), "rest": np.full_like(color, 0.1)}
    paint = SimpleNamespace(seen_from=lambda camera: (first, {"support": its}))
    far = panes(upright(0.0, 0.0, 0.1, 0.1, 50.0))
    floor = panes(np.array([[-9, -9, 0], [9, -9, 0], [9, 9, 0], [-9, 9, 0]], float))
    scene = scene_of(above, {"car": (far, [made(WHITE)])}, {"support": (floor, np.eye(4), made(WHITE))}, [lamp(Light("world", [1.0] * 3), None)], 0.0,
                     paint=paint)  # fmt: skip
    light = whole(scene, Moment(scene.still, moves={"car": still(far)}), 64)[..., :3]
    print(f"from {light.min():.3f} to {light.max():.3f}")
    assert light.min() > 0.5 and light.max() < 0.7
