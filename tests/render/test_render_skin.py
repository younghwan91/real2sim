"""The skin of soft and rigid things, against films whose paint and light are known. A small renderer of matte things without shadows
stands in for Blender, so these tests run anywhere."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest
from render_truth import Table, upright

import real2sim.render
from real2sim.contract import CameraProfile, Masks, Material, ObjectInfo, geom, media
from real2sim.contract.look import Layers
from real2sim.render import parts, skin

AWAY = 0.45  # m from the camera to the sheet
SUN = np.array([-0.6, -0.7, 0.4]) / np.linalg.norm([-0.6, -0.7, 0.4])
ASIDE = np.array([0.8, -0.5, 0.33]) / np.linalg.norm([0.8, -0.5, 0.33])


def _draped(x: np.ndarray, turn: float = 0.0) -> np.ndarray:
    """A sheet with two broad waves; `turn` rad about the upright axis."""
    wave = np.stack([x[:, 0], 0.012 * np.sin(45 * x[:, 0]) + 0.02 * np.cos(20 * x[:, 2]), x[:, 2]], -1)
    c, s = np.cos(turn), np.sin(turn)
    return wave @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [0, AWAY, 0]


class _Clip:
    """One picture, as a clip in which nothing moves."""

    def __init__(self, picture: np.ndarray, fine: np.ndarray) -> None:
        self.pictures = {p.shape[1]: np.round(255 * geom.linear_to_srgb(p)).astype(np.uint8) for p in (picture, fine)}
        self.size, self.t = picture.shape[1::-1], np.arange(3) / 30

    def read(self, start: int, stop: int, size: tuple[int, int]) -> np.ndarray:
        return self.pictures[size[0]][None]


class _Poses:
    def __init__(self, ids: list[str]) -> None:
        self.pos = {i: np.zeros((3, 3)) for i in ids}

    def at(self, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((*np.shape(t), 3)), np.broadcast_to([1.0, 0, 0, 0], (*np.shape(t), 4))


def _scene(folder: Path, size: tuple[int, int] = (320, 180)) -> Table:
    drawn, body = upright(0.2, 0.13, 60, 40), upright(0.2, 0.13, 24, 16)
    # `Table` takes the body as it lies in the file, so both are bent before they are written
    drawn, body = (dataclasses.replace(m, vertices=_draped(m.vertices)) for m in (drawn, body))
    return Table(folder, {}, size=size, sheets={"cloth": (drawn, body, lambda x, t: x)}, plate=0.3)


def _drawer(sun: np.ndarray, power: float, sky: float, folds: float = 0.0):
    """A renderer: light = sky + power x cosine to the sun, less in dark folds that the mesh does not have."""

    def layers(assets, camera, look, motion, t, samples=0, hide=(), things_only=False) -> Layers:
        width, height = camera.size
        placed = motion.surface(assets, "cloth", np.asarray(t))
        (part,) = parts.read(assets.visual_path("cloth")).values()
        s = skin.sight(camera, part, placed[part.lines])
        flat = dataclasses.replace(
            part, uv=np.stack([s.pixels[:, 0] / width, 1 - s.pixels[:, 1] / height], -1)[part.faces]
        )
        square = max(width, height)  # the picture as a texture whose charts are the pixels themselves
        flat.uv[..., 0] *= width / square
        flat.uv[..., 1] = 1 - (1 - flat.uv[..., 1]) * height / square
        w = skin.texels(flat, square)
        corner_uv = np.zeros((len(s.vertices), 2))
        corner_uv[part.faces.ravel()] = part.uv.reshape(-1, 2)
        uv = w.of(corner_uv)
        bright = sky + power * np.clip(w.of(s.normals) @ sun.astype(np.float32), 0, None)
        if folds:
            bright = bright * (1 - folds * np.exp(-0.5 * (((uv[:, 0] * 5) % 1 - 0.5) / 0.08) ** 2))
        m = look.materials["cloth"]
        color = np.broadcast_to(np.asarray(m.base_color, np.float32), (len(uv), 3))
        own = np.zeros((len(uv), 3), np.float32)
        if m.base_color_texture:
            file = Path(look.textures) / m.base_color_texture
            color, own = (_sampled(f, uv) for f in (file, file.with_name(f"{file.stem}.glow.png")))
        out, cover = np.zeros((square**2, 3), np.float32), np.zeros(square**2, np.float32)
        out[w.which], cover[w.which] = color * bright[:, None] + own, 1
        out, cover = (x.reshape(square, square, -1)[:height, :width] for x in (out, cover))
        one = np.full((height, width, 3), not things_only, np.float32)
        return Layers(out, cover[..., 0], one, one, 0 * one, 0 * one)

    return layers


def _sampled(file: Path, uv: np.ndarray) -> np.ndarray:
    picture = geom.srgb_to_linear(media.read_image(file) / np.float32(255)).astype(np.float32)
    return skin.at(picture, np.stack([uv[:, 0], 1 - uv[:, 1]], -1) * picture.shape[0])


def _pattern(size: int = 512) -> np.ndarray:
    y, x = (np.mgrid[:size, :size] + 0.5) / size
    checks = (np.floor(12 * x) + np.floor(8 * y)) % 2
    return np.stack([0.55 + 0.06 * checks, 0.52 + 0.05 * checks, 0.50 + 0.03 * checks], -1).astype(np.float32)


@pytest.fixture
def filmed(tmp_path, monkeypatch):
    """The scene, its film under the true light with folds nobody modelled, and a dresser that believes in another light."""
    table = _scene(tmp_path / "scene")
    (tmp_path / "true").mkdir()
    media.write_image(tmp_path / "true/cloth.png", np.round(255 * geom.linear_to_srgb(_pattern())).astype(np.uint8))
    media.write_image(tmp_path / "true/cloth.glow.png", np.zeros((8, 8, 3), np.uint8))
    true = dataclasses.replace(
        table.look,
        textures=tmp_path / "true",
        materials={**table.look.materials, "cloth": Material([0.5] * 3, "cloth.png")},
    )
    truth = _drawer(SUN, 0.6, 0.25, folds=0.6)
    motion = skin.Resting(table.assets, _Poses(["cloth"]), 0.0)
    large = dataclasses.replace(
        table.camera, size=(320 * skin.FINE, 180 * skin.FINE), K=np.diag([skin.FINE, skin.FINE, 1.0]) @ table.camera.K
    )
    shot, fine = (truth(table.assets, c, true, motion, 0.0) for c in (table.camera, large))
    picture = np.where(shot.alpha[..., None] > 0, shot.color, 0.3)
    clip = _Clip(picture, np.where(fine.alpha[..., None] > 0, fine.color, 0.3))
    masks = Masks([ObjectInfo("cloth", "cloth", "dynamic", "owner", "test")], table.size, np.arange(1), {"cloth": Masks.pack(shot.alpha[None] > 0)})  # fmt: skip
    monkeypatch.setattr(real2sim.render, "layers", _drawer(0.8 * SUN + 0.2 * ASIDE, 0.45, 0.2))
    look = dataclasses.replace(table.look, camera=CameraProfile())
    dresser = skin.Dresser(clip, masks, table.camera, table.assets, _Poses(["cloth"]), look, tmp_path / "textures", 0)
    return dresser, table, true, motion


def test_the_still_frame_comes_out_as_filmed(filmed) -> None:
    dresser, *_ = filmed
    errors = dresser.soft("cloth", turns=3, seed=0)
    print({k: round(v, 2) for k, v in errors.items()})
    assert errors["levels_off_median"] < 1.0
    assert errors["levels_off_95th"] < 5.0


def test_paint_stays_near_plain_cloth_and_holds_when_the_light_changes(filmed) -> None:
    """The light turns from left to right. A picture divided by a light without the folds would paint them black; what is wanted is what
    the film would show: the same cloth in the new light, its folds still a little darker."""
    dresser, table, true, motion = filmed
    dresser.soft("cloth", turns=3, seed=0)
    paint = geom.srgb_to_linear(media.read_image(dresser.folder / "cloth.png") / 255.0)
    plain = np.asarray(dresser.look.materials["cloth"].base_color)
    print("paint over plain cloth, 1 and 99 %:", np.percentile(paint / plain, [1, 99]).round(2))
    assert np.percentile(paint / plain, 99) < 1.5
    after = _drawer(ASIDE, 0.45, 0.2)(table.assets, table.camera, dresser.look, motion, 0.0)
    want = _drawer(ASIDE, 0.6, 0.25, folds=0.6)(table.assets, table.camera, true, motion, 0.0)
    core = cv2.erode((want.alpha > 0).astype(np.uint8), np.ones((13, 13))) > 0
    a, b = (255 * geom.linear_to_srgb(x.color[core]).mean(-1) for x in (after, want))
    print(f"other light: off by {np.abs(a - b).mean():.1f} levels, 95 % {np.percentile(np.abs(a - b), 95):.1f}")
    assert np.abs(a - b).mean() < 9
    assert np.percentile(np.abs(a - b), 95) < 25


def test_paint_and_own_light_make_the_picture() -> None:
    rng = np.random.default_rng(0)
    picture, light = rng.uniform(0.001, 0.9, (500, 3)), rng.uniform(0.0, 1.2, (500, 3))
    plain = np.array([0.6, 0.55, 0.5])
    paint, own = skin.parted(picture, light, np.maximum(light, 0.1), plain)
    assert np.allclose(paint * light + own, picture, atol=1e-9)
    assert (paint <= skin.TOP * plain + 1e-9).all() and (own >= 0).all()


def test_every_texel_finds_its_place(tmp_path) -> None:
    table = _scene(tmp_path)
    (part,) = parts.read(table.assets.visual_path("cloth")).values()
    w = skin.texels(part, 256)
    u, v = (w.which % 256 + 0.5) / 256, 1 - (w.which // 256 + 0.5) / 256
    corner_uv = np.zeros((len(part.vertices), 2))
    corner_uv[part.faces.ravel()] = part.uv.reshape(-1, 2)
    assert len(w.which) > 0.98 * 256**2
    assert np.abs(w.of(corner_uv) - np.stack([u, v], -1)).max() < 2 / 256


def test_unseen_cloth_goes_on_from_the_seen(tmp_path) -> None:
    table = _scene(tmp_path)
    (part,) = parts.read(table.assets.visual_path("cloth")).values()
    s = skin.sight(table.camera, part, part.vertices)
    known = s.vertices[:, 0] < 0
    values = np.where(known[:, None], [[0.2, 0.3, 0.4]], 0.0)
    out = skin.carried_on(s, known, values, 1e-9, np.ones(3))
    assert np.abs(out - [0.2, 0.3, 0.4]).max() < 1e-3


def test_a_coat_keeps_its_print_and_loses_the_mottle() -> None:
    rng = np.random.default_rng(1)
    size, level = 256, 0.001
    mottle = cv2.GaussianBlur(rng.standard_normal((size, size, 1)).astype(np.float32), (0, 0), 3)[..., None]
    paint = 0.012 + 0.7 * level * mottle / mottle.std() + np.zeros((1, 1, 3), np.float32)
    marks = np.zeros((size, size), bool)
    marks[100:140, 60:80] = marks[100:140, 100:120] = True
    paint[marks] += [0.002, 0.008, 0.016]
    out = skin.evened(
        paint.astype(np.float32), np.ones((size, size), bool), np.full((size, size), level, np.float32), 15.0
    )
    far = cv2.dilate(marks.astype(np.uint8), np.ones((41, 41))) == 0
    core = cv2.erode(marks.astype(np.uint8), np.ones((9, 9))) > 0
    print(
        "mottle left:",
        out[far].std() / paint[far].std(),
        "print left:",
        (out[core] - 0.012).mean(0) / [0.002, 0.008, 0.016],
    )
    assert out[far].std() < 0.35 * paint[far].std()
    assert ((out[core] - 0.012).mean(0)[1:] / [0.008, 0.016] > 0.85).all()


COAT, INK = np.array([0.014, 0.013, 0.013]), np.array([0.02, 0.05, 0.09])


class _Turning:
    """A rigid panel that has turned between two frames and come down: the border of the picture cuts it in the first one."""

    def __init__(self, turns: list[float]) -> None:
        self.pos, self.turns = {"panel": np.zeros((2, 3))}, turns

    def at(self, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = np.clip(np.round(np.asarray(t) * 30).astype(int), 0, 1)
        turn = np.asarray(self.turns)[frame][..., None] * np.array([0, 0, 1.0])
        height = np.asarray([0.08, 0.0])[frame][..., None] * np.array([0, 0, 1.0])
        return height + [0.0, AWAY, 0.0], geom.rotvec_to_quat(turn)


def test_a_rigid_thing_is_photographed_without_the_wall_behind_it(tmp_path, monkeypatch) -> None:
    """A black, bent panel with a print before a bright wall, seen from two sides. Its paint must be the print and the coat, up to the rim."""
    bent = upright(0.14, 0.11, 40, 24)
    turn = bent.vertices[:, 0] / 0.06
    bent = dataclasses.replace(
        bent, vertices=np.stack([0.06 * np.sin(turn), 0.06 * (1 - np.cos(turn)), bent.vertices[:, 2]], -1)
    )
    table = Table(tmp_path / "scene", {"panel": (bent, None)}, size=(640, 360))
    size = 512
    y, x = np.mgrid[:size, :size] / size
    ink = (np.abs(y - 0.5) < 0.08) & (np.abs(x - 0.45) < 0.12) & (np.floor(x * 40) % 2 == 0)
    true = np.where(ink[..., None], INK, COAT).astype(np.float32)
    (part,) = parts.read(table.assets.visual_path("panel")).values()

    def picture(camera, paint, t: float) -> tuple[np.ndarray, np.ndarray]:
        s = skin.sights(skin.Resting(table.assets, _Turning([-0.5, 0.6]), 0.0), camera, "panel", t)[""]
        width, height = camera.size
        owner, _, _ = skin.seen_faces([s], camera.size)
        flat = dataclasses.replace(
            part, uv=np.stack([s.pixels[:, 0] / width, 1 - s.pixels[:, 1] / width], -1)[part.faces]
        )
        front = s.slant[part.faces].min(1) > 0
        w = skin.texels(dataclasses.replace(flat, faces=part.faces[front], uv=flat.uv[front]), width)
        corner_uv = np.zeros((len(s.vertices), 2))
        corner_uv[part.faces.ravel()] = part.uv.reshape(-1, 2)
        uv, bright = w.of(corner_uv), 0.3 + 0.9 * np.clip(w.of(s.normals) @ SUN.astype(np.float32), 0, None)
        out = np.zeros((width * width, 3), np.float32)
        out[w.which] = paint(uv) * bright[:, None]
        return out.reshape(width, width, 3)[:height], owner >= 0

    large = dataclasses.replace(
        table.camera, size=(640 * skin.FINE, 360 * skin.FINE), K=np.diag([skin.FINE, skin.FINE, 1.0]) @ table.camera.K
    )
    printed = lambda uv: skin.at(true, np.stack([uv[:, 0], 1 - uv[:, 1]], -1) * size)
    shots = [[picture(c, printed, n / 30) for c in (table.camera, large)] for n in (0, 1)]
    clip = _Clip(np.zeros((360, 640, 3)), np.zeros((360 * skin.FINE, 640 * skin.FINE, 3)))
    clip.t = np.arange(2) / 30
    films = [
        {
            c.shape[1]: np.round(255 * geom.linear_to_srgb(np.where(m[..., None], c, 0.4))).astype(np.uint8)
            for c, m in shot
        }
        for shot in shots
    ]
    clip.read = lambda start, stop, size: films[start][size[0]][None]
    masks = Masks([ObjectInfo("panel", "panel", "dynamic", "owner", "test")], table.size, np.arange(2), {"panel": Masks.pack(np.stack([shot[0][1] for shot in shots]))})  # fmt: skip

    def layers(assets, camera, look, motion, t, samples=0, hide=(), things_only=False) -> Layers:
        color, cover = picture(camera, lambda uv: np.full((len(uv), 3), skin.WHITE, np.float32), float(t))
        one = np.ones_like(color) * (not things_only)
        return Layers(np.where(cover[..., None], color, 0), cover.astype(np.float32), one, one, 0 * one, 0 * one)

    monkeypatch.setattr(real2sim.render, "layers", layers)
    dresser = skin.Dresser(
        clip, masks, table.camera, table.assets, _Turning([-0.5, 0.6]), table.look, tmp_path / "textures", 0
    )
    shares = dresser.rigid("panel", [0, 1])
    made = geom.srgb_to_linear(media.read_image(dresser.folder / "panel.png") / 255.0)
    made = cv2.resize(made, (size, size), interpolation=cv2.INTER_AREA)
    seen_ink = cv2.erode(ink.astype(np.uint8), np.ones((5, 5))) > 0
    away = cv2.dilate(ink.astype(np.uint8), np.ones((31, 31))) == 0
    print(
        shares,
        "coat over truth, 1 / 50 / 99.9 %:",
        np.percentile(made[away] / COAT, [1, 50, 99.9]).round(2),
        "ink over truth:",
        np.median(made[seen_ink] / INK, 0).round(2),
    )
    assert shares["panel"] > 0.5
    assert np.percentile(made[away] / COAT, 99.9) < 1.5
    assert np.median(made[away] / COAT) == pytest.approx(1, abs=0.1)
    assert np.median(made[seen_ink] / INK, 0) == pytest.approx(np.ones(3), abs=0.25)
