"""What a crash needs of the renderer, against scenes whose picture is known. What draws needs Blender, and skips itself without it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Camera, Light, Material, Refused, geom
from real2sim.render.crash import scene_of
from real2sim.render.cycles import BLENDER
from real2sim.render.layers import Moment, bend, lamp, plain, whole
from real2sim.render.parts import Part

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
    scene = scene_of(camera, (shape, materials), {}, list(lamps), shutter)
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
        scene_of(eye(dist=(-0.1, 0, 0.01, 0, 0)), (panes(upright(0, 0, 1, 1, 2)), [glowing()]), {}, [], 0.0)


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
