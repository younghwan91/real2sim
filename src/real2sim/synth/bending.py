"""The clip `pillow`: a hand lets a weight down on a pillow, filmed like the rigid clips and with everything that is true
about it, followed places on the cloth included.

    truth = make("out/pillow")
    truth.load("tracks"), truth.load("rollout").nodes("pillow", 1.0)

What moves is one run of an engine, kept as a few modes of the nodes in a file that `r2s fetch mock-pillow` brings. So making
the clip needs no engine for soft things, and a fit of one is compared with numbers that it did not make itself.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import (
    Asset,
    Assets,
    Camera,
    CameraProfile,
    Clip,
    Masks,
    ObjectInfo,
    Params,
    Poses,
    Quantity,
    Refused,
    Rollout,
    Rope,
    Shape,
    Soft,
    Tracks,
    geom,
    media,
    mesh,
)
from ..core import PROJECT
from . import generate, physics, pillow, scenes
from .render import Eye, Renderer
from .stage import Body, Stage, View, body
from .truth import Truth

RUN = PROJECT / "data" / "clips" / "mock-pillow" / "run-1.npz"
# Not only in its source.json: a new run has to count as new code, or what was made from the old one would be used again.
RUN_SHA256 = "4b11908b6e02dd51dfd682393abf27cf0eadda3522c1cce7a1a9118e845f8a01"
CLOTH, PIPING, RUBBER = 0.62, 0.03, (0.02, 0.02, 0.022)  # linear
RINGS, CORD = 40, 0.975  # of the drawn cloth from its middle to the seam; the last one is the piping, 14 mm wide
PLACES = {"pillow": 60, "kettlebell": 20}  # followed on each
BAND = 0.04  # m, width of the rubber band under the whole weight


def run() -> dict[str, Any]:
    """The kept run in the frame of the table, the pillow's middle above its origin: `t` (T,), `pos`, `quat`, `top` of the
    weight and its strap, `pull`, `squeeze`, `overlap`; `soft_t` (S,), `soft` (S, N, 3), `unloaded` (N, 3); and `about`, the
    numbers it was made with."""
    if not RUN.is_file():
        # No refusal: that would be kept as the result of this step, also when the file is there
        raise FileNotFoundError(f"{RUN.name} is not here: uv run r2s fetch {RUN.parent.name}")
    if hashlib.sha256(held := RUN.read_bytes()).hexdigest() != RUN_SHA256:
        raise Refused("other_run", f"{RUN} is another run than the one that belongs to this code: move it away")
    kept = np.load(io.BytesIO(held))
    about = json.loads(str(kept["about"]))
    rigid, first, course, modes, unloaded = (kept[name] for name in ("rigid", "first", "course", "modes", "unloaded"))
    columns = np.split(rigid.astype(float), np.cumsum([3, 4, 3, 1, 1]), axis=1)
    made = dict(zip(("pos", "quat", "top", "pull", "squeeze", "overlap"), columns))
    made["quat"] /= np.linalg.norm(made["quat"], axis=1, keepdims=True)
    made |= {name: made[name][:, 0] for name in ("pull", "squeeze", "overlap")}
    soft = first + np.einsum(
        "sk,knj->snj", course, modes
    )  # `course` begins with zeros: the nodes that carry lie on the table
    clocks = {"t": np.arange(len(rigid)) / about["record_hz"], "soft_t": np.arange(len(soft)) / about["soft_hz"]}
    return made | clocks | {"soft": soft, "unloaded": unloaded, "about": about}


def make(
    out: str | Path,
    *,
    size: tuple[int, int] = (640, 360),
    fps: float = 30.0,
    frames: int | None = None,
    camera: CameraProfile = generate.LOOK,
    views: tuple[str, ...] = ("left", "right"),
    samples: int = 8,
    seed: int = 0,
    sun: Sequence[float] | None = None,
) -> Truth:
    """As `generate.make("pillow", ...)`. `seed` changes the light, the table, the cloth's pattern and which places are followed."""
    out = Path(out)
    out.mkdir(parents=True)
    kept, rng = run(), np.random.default_rng([99, seed])
    stage = _stage(kept, rng, sun)
    count = min(frames or 10**9, int(kept["soft_t"][-1] * fps + 1e-6))
    t = np.arange(count) / fps
    assets = _assets(stage, kept, out / "assets")
    params = _params(stage, kept)
    params.save(out / "params")
    rollout = _rollout(stage, kept)
    rollout.save(out / "rollout")
    _scene(stage, kept, assets, rollout, out / "scene", count / fps)

    motion = _motion(stage, rollout, assets)
    asked = {"scene": "pillow", "seed": seed, "take": 0}
    objects = [ObjectInfo(b.id, b.label, b.role, "owner", "synthetic") for b in stage.bodies]
    eyes = {name: Eye(stage.views[name].camera(size, t, np.zeros(5))) for name in ("main", *views)}
    renderer = Renderer(stage, size, samples)
    try:
        for index, (name, eye) in enumerate(eyes.items()):
            folder = out if name == "main" else out / "views" / name
            if name == "main":
                eye.camera.points = _points(renderer, eye.camera, motion, folder / "camera")
            eye.camera.save(folder / "camera")
            noise = int(np.random.SeedSequence([seed, 99, index]).generate_state(1)[0])
            seen, look = generate._film(renderer, eye, camera, motion, folder, noise, clean=name == "main")
            Clip(folder / "clip" / "clip.mp4", size, t, view=name, static_camera=True, exposure_s=camera.shutter_s,
                 readout_s=camera.readout_s, holdout=name != "main",
                 source={"synthetic": True, **asked}).save(folder / "clip")  # fmt: skip
            shown = {b.id: seen == i for i, b in enumerate(stage.bodies)}
            Masks(objects, size, np.arange(count), {i: Masks.pack(m) for i, m in shown.items()}).save(folder / "masks")
            if name == "main":
                _poses(stage, eye.camera, shown, rollout, camera).save(out / "poses")
                generate._write_appearance(stage, look, out / "appearance")
                _tracks(eye.camera, seen, motion, assets, camera, rng).save(out / "tracks")
    finally:
        renderer.close()
    note = {**asked, "size": size, "fps": fps, "samples": samples, "sun": sun, "camera": asdict(camera), "engine": rollout.engine,
            "physics": rollout.settings}  # fmt: skip
    (out / "note.json").write_text(json.dumps(note, indent=1) + "\n")
    return Truth(out)


def _points(renderer: Renderer, camera: Camera, motion: generate.Motion, folder: Path) -> Path:
    """`Camera.points` of the first picture, as `geometry.start` would have it, with a place for every second pixel."""
    K = camera.K / [[2], [2], [1]]
    half = Camera((camera.size[0] // 2, camera.size[1] // 2), K, camera.T_world_cam, camera.t)
    far = renderer.depth(half, renderer.place(*motion(np.zeros(1))))
    x, y = np.meshgrid(np.arange(half.size[0]) + 0.5, np.arange(half.size[1]) + 0.5)
    xyz = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1) * far[..., None]
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "points.npz", xyz=xyz.astype(np.float32), confidence=np.ones(far.shape, np.float32))
    return folder / "points.npz"


def draw(
    rollout: Rollout, camera: Camera, assets: Assets, folder: Path, *, look: CameraProfile, samples: int, seed: int,
    sun: Sequence[float] | None,
) -> None:  # fmt: skip
    """The film of `make("pillow", seed=seed, sun=sun)` with these things, moved by this rollout: `folder/frames`. A pillow with
    another mesh than the true one has no pattern."""
    kept, rng = run(), np.random.default_rng([99, seed])
    stage = _stage(kept, rng, sun)
    for n, b in enumerate(stage.bodies):
        own = mesh.read_obj(assets.visual_path(b.id))
        same = own.faces.shape == b.mesh.faces.shape and np.allclose(own.uv, b.mesh.uv, atol=1e-4)
        plain = {} if same or b.id != "pillow" else {"texture": None, "color": (CLOTH,) * 3}
        stage.bodies[n] = replace(b, mesh=own, **plain)
    renderer = Renderer(stage, camera.size, samples)
    try:
        generate._film(renderer, Eye(camera), look, _motion(stage, rollout, assets), folder, first_noise=0, clean=True)
    finally:
        renderer.close()


def _motion(stage: Stage, rollout: Rollout, assets: Assets) -> generate.Motion:
    about = run()["about"]

    def at(t: np.ndarray) -> tuple:
        still = np.zeros((*t.shape, 3)), np.broadcast_to([1.0, 0, 0, 0], (*t.shape, 4))
        poses = [still, rollout.at("kettlebell", t), still]
        bent = {0: rollout.surface(assets, "pillow", t), 2: _band(rollout, stage.bodies[2].mesh, about, t)}
        return *(np.stack(x, -2) for x in zip(*poses)), bent

    return at


def _band(rollout: Rollout, shape: mesh.Mesh, about: dict[str, Any], t: np.ndarray) -> np.ndarray:
    """(*t.shape, V, 3) m, world: the band from the handle to the hand. It lies flat on the handle, so it turns with the weight, and
    like all rubber it keeps its volume: `shape` is as long as the band is under the whole weight, and what is shorter is wider."""
    low, top = (
        np.stack([np.interp(t, rollout.t, x) for x in ends["strap"].T], -1)
        for ends in (rollout.rope_low, rollout.rope_top)
    )
    longer = np.linalg.norm(top - low, axis=-1) / about["strap_m"]
    size = np.stack([longer**-0.5, longer**-0.5, longer], -1)
    R = geom.quat_to_mat(rollout.at("kettlebell", t)[1])
    turn = np.arctan2(R[..., 1, 0], R[..., 0, 0])[..., None] * [0.0, 0.0, 1.0]
    quat = geom.quat_mul(geom.up_to(top - low), geom.rotvec_to_quat(turn))
    return (
        np.einsum("...ij,...vj->...vi", geom.quat_to_mat(quat), shape.vertices * size[..., None, :]) + low[..., None, :]
    )


# --- what is there ----------------------------------------------------------------------------------------------------


def _stage(kept: dict[str, Any], rng: np.random.Generator, sun: Sequence[float] | None = None) -> Stage:
    solid, bar = pillow.weight()
    weight = body("kettlebell", "black kettlebell", "dynamic", [(solid, Shape("convex", mesh="kettlebell_body.obj"))],
                  surface="iron", color=RUBBER)  # fmt: skip
    com = mesh.solid(solid)[1]
    weight = replace(weight, mesh=mesh.join(weight.mesh, bar.moved(-com)), pos=kept["pos"][0], quat=kept["quat"][0],
                     angvel=np.array(kept["about"]["angvel"]), density=kept["about"]["weight_kg"] / weight.volume)  # fmt: skip
    long = kept["about"]["strap_m"]
    none = {"shapes": [], "hulls": {}, "volume": 0.0, "inertia": np.zeros(3), "inertia_quat": np.array([1.0, 0, 0, 0])}
    strap = Body("strap", "black strap", "drawn", "strap", mesh.box((BAND, 0.002, long)).moved((0, 0, long / 2)),
                 color=RUBBER, soft=True, **none)  # fmt: skip
    skin = pillow.skin(RINGS, 96)
    skin.vertices = mesh.carry(kept["soft"][0], *mesh.hang(skin.vertices, _middled(kept["unloaded"])))
    cloth = Body("pillow", "white pillow with dark piping", "dynamic", "cotton", skin, color=(1, 1, 1),
                 texture=_cloth(rng), soft=True, **none)  # fmt: skip
    aim, views = np.array([0.0, 0.0, 0.16]), {}
    for name, side in (("main", 0), ("left", -32), ("right", 32)):
        azimuth, up = np.radians(-90 + side), np.radians(13)
        back = np.array([np.cos(azimuth) * np.cos(up), np.sin(azimuth) * np.cos(up), np.sin(up)])
        views[name] = View(0.95, (0.0, 0.0), geom.look_at(aim + 1.25 * back, aim))
    wall = mesh.box((4.0, 0.02, 3.0)).moved((0, 0.41, 0)), scenes.GREY
    stage = Stage("pillow", float(kept["soft_t"][-1]), [cloth, weight, strap], {}, views, scenes._lights(rng, 0.6),
                  scenes._wood(rng), {"wall": wall}, reach=0.55)  # fmt: skip
    return scenes.lit_from(stage, sun).in_world()


def _middled(unloaded: np.ndarray) -> np.ndarray:
    """The unloaded nodes with the pillow's middle at the origin, where `pillow.skin` has it."""
    return unloaded + pillow.body()[0][0] - unloaded[0]


def _cloth(rng: np.random.Generator, size: int = 1024) -> np.ndarray:
    """White cotton with a faint pattern that a tracker can hold on to, and dark piping along the seam."""
    import cv2

    noise = sum(
        0.05
        * cv2.resize(
            rng.standard_normal((n, 2 * n)).astype(np.float32), (2 * size, size), interpolation=cv2.INTER_CUBIC
        )
        for n in (24, 90)
    )
    y, x = (np.mgrid[:size, : 2 * size] + 0.5) / size
    image = np.where(_piping(np.stack([x % 1, y], -1)), PIPING, CLOTH * np.exp(noise))
    return np.round(255 * np.clip(geom.linear_to_srgb(image), 0, 1)).astype(np.uint8)[..., None].repeat(3, -1)


def _piping(image: np.ndarray) -> np.ndarray:
    """(...,) whether places (..., 2) in one half of the cloth's image lie on the piping."""
    return pillow.rim(image) > CORD


def _grouped(path: Path, cord: np.ndarray) -> None:
    """Puts the faces of an OBJ file, `cord` (F,) says which ones are piping, under a `usemtl` of their own, in their order."""
    lines = path.read_text().splitlines()
    rest = [line for line in lines if not line.startswith("f ")]
    names = np.where(cord, "piping", "cloth")
    for n, line in enumerate(line for line in lines if line.startswith("f ")):
        rest += [f"usemtl {names[n]}"] * (n == 0 or names[n] != names[n - 1]) + [line]
    path.write_text("\n".join(rest) + "\n")


def _assets(stage: Stage, kept: dict[str, Any], folder: Path) -> Assets:
    """Every thing in its own frame: the pillow's has the directions of the world."""
    meshes = folder / "meshes"
    meshes.mkdir(parents=True)
    nodes, cells = _in_world(stage, kept["soft"][0]), pillow.body()[1]
    middle, soft = mesh.middle(nodes, cells), Soft("solid", kept["about"]["cover_m"], "pillow")
    cloth, weight, strap = stage.bodies
    skin = replace(cloth.mesh, vertices=_in_world(stage, cloth.mesh.vertices) - middle)
    follow, shares = mesh.hang(skin.vertices, nodes - middle)
    for name, shape in {"pillow": skin, "kettlebell": weight.mesh, "strap": strap.mesh, **weight.hulls}.items():
        mesh.write_obj(meshes / f"{Path(name).stem}.obj", shape)
    _grouped(meshes / "pillow.obj", _piping(skin.uv.mean(1) * [2, 1] % 1))
    for b in stage.bodies:
        media.write_image(meshes / f"{b.id}.png", generate._paint(b.color) if b.texture is None else b.texture)
    wall, color = stage.background["wall"]
    mesh.write_obj(meshes / "wall.obj", wall)
    media.write_image(meshes / "wall.png", generate._paint(color))
    top = np.array([[-0.7, -0.45, 0], [0.7, -0.45, 0], [0.7, 0.25, 0], [-0.7, 0.25, 0]])  # as `render.TABLE`
    made = Assets(
        [
            Asset("pillow", "dynamic", [], "pillow.obj", float(soft.volumes(nodes, cells).sum()), [], surface="cotton",
                  texture="pillow.png", method="truth", soft=soft),
            Asset("kettlebell", "dynamic", weight.shapes, "kettlebell.obj", weight.volume, list(weight.inertia),
                  list(weight.inertia_quat), surface="iron", texture="kettlebell.png", method="truth"),
            Asset("strap", "drawn", [], "strap.obj", 0.0, [], surface="strap", texture="strap.png", method="truth"),
            Asset("wall", "background", [], "wall.obj", 0.0, [], texture="wall.png", method="truth"),
        ],
        meshes,
        metric=True,
        size_sigma=0.0,
        nodes={"pillow": nodes - middle},
        cells={"pillow": cells},
        follow_nodes={"pillow": follow.astype(np.int32)},
        follow_weights={"pillow": shares.astype(np.float32)},
        support=_in_world(stage, top)[:, :2].tolist(),
    )  # fmt: skip
    made.save(folder)
    return made


def _in_world(stage: Stage, points: np.ndarray) -> np.ndarray:
    return geom.transform(stage.T_world_table, points)


def _params(stage: Stage, kept: dict[str, Any]) -> Params:
    about, weight = kept["about"], stage.bodies[1]
    volume = mesh.sizes(kept["soft"][0], pillow.body()[1]).sum()

    def true(value: float, unit: str, low: float, high: float) -> Quantity:
        return Quantity(float(value), unit, 0.0, low, high, "truth", "synth.pillow")

    return Params(
        {
            "/objects/pillow:density": true(about["pillow_kg"] / volume, "kg/m^3", 1, 1000),
            "/objects/kettlebell:density": true(weight.density, "kg/m^3", 100, 20000),
            "/materials/pillow:young": true(about["young"], "Pa", 100, 1e5),
            "/materials/pillow:poisson": true(about["poisson"], "1", 0, 0.49),
            "/materials/pillow:exponent": true(about["exponent"], "1", -1, 6),
            "/materials/pillow:loss": true(about["loss"], "1", 0, 1),
            "/materials/pillow:cover": true(about["cover"], "N/m", 0, 1e5),
            **{f"/pairs/{pair}:friction": true(mu, "1", 0, 2) for pair, mu in about["friction"].items()},
            "/ropes/strap:let_go": true(about["let_go"], "1", 0, 0.9),
        },
        fit={"cells": {"pillow": mesh.digest(pillow.body()[1])}},
    )


def _rollout(stage: Stage, kept: dict[str, Any]) -> Rollout:
    about, turn = kept["about"], geom.mat_to_quat(stage.T_world_table[:3, :3])
    pos, quat = _in_world(stage, kept["pos"]), geom.quat_mul(turn, kept["quat"])
    low = pos + geom.quat_to_mat(quat) @ about["held"]
    return Rollout(
        kept["t"],
        {"kettlebell": pos},
        {"kettlebell": quat},
        kept["overlap"],
        about["contacts"],
        about["engine"],
        about["settings"],
        soft_t=kept["soft_t"],
        soft={"pillow": _in_world(stage, kept["soft"]).astype(np.float32)},
        unloaded={"pillow": _in_world(stage, kept["unloaded"]).astype(np.float32)},
        squeeze=kept["squeeze"],
        rope_top={"strap": _in_world(stage, kept["top"])},
        rope_low={"strap": low},
        rope_pull={"strap": np.maximum(kept["pull"], 0)},
    )


def _scene(stage: Stage, kept: dict[str, Any], assets: Assets, rollout: Rollout, folder: Path, seconds: float) -> None:
    """The first state of the run. The rigid part is written as for the rigid clips."""
    about, weight = kept["about"], stage.bodies[1]
    rigid = physics.write_scene(replace(stage, bodies=[weight]), folder, seconds)
    turn = stage.T_world_table[:2, :2]
    path = [[t, *_in_world(stage, np.array(place)).tolist()] for t, *place in about["path"]]
    band = Rope("strap", "kettlebell", about["held"], path[-1][1:], about["speed"], about["start"], about["let_go"],
                drift=(turn @ about["drift"]).tolist(), path=path, stretch=about["stretch"], length=about["strap_m"])  # fmt: skip
    replace(
        rigid,
        roles={"pillow": "dynamic", **rigid.roles},
        surfaces={"pillow": "cotton", **rigid.surfaces},
        record_hz=about["record_hz"],
        soft_hz=about["soft_hz"],
        soft={"pillow": assets.get("pillow").soft},
        soft0={"pillow": rollout.soft["pillow"][0].astype(float)},
        cells=dict(assets.cells),
        ropes=[band],
        support=assets.support,
    ).save(folder)


# --- what a perfect tracker would say -----------------------------------------------------------------------------------


def _poses(
    stage: Stage, camera: Camera, shown: dict[str, np.ndarray], rollout: Rollout, profile: CameraProfile
) -> Poses:
    """The weight in every frame that shows it; the pillow's one place until the weight touches it."""
    t, touch = camera.t, min(c["t"] for c in rollout.contacts if "kettlebell" in (c["a"], c["b"]))
    seen = {"kettlebell": shown["kettlebell"].any((1, 2)), "pillow": t < touch}
    middle = mesh.middle(rollout.soft["pillow"][0], pillow.body()[1])
    places = {
        "kettlebell": rollout.at("kettlebell", t),
        "pillow": (np.tile(middle, (len(t), 1)), np.tile([1.0, 0, 0, 0], (len(t), 1))),
    }
    return Poses(
        np.arange(len(t)),
        t,
        *({i: np.where(seen[i][:, None], places[i][k], np.nan) for i in seen} for k in (0, 1)),
        {i: 1e10 * np.eye(6) * seen[i][:, None, None] for i in seen},
        {i: np.where(seen[i], 0, 1) for i in seen},
        metric=True,
        exposure_s=profile.shutter_s,
        readout_s=profile.readout_s,
    )


def _tracks(
    camera: Camera, seen: np.ndarray, motion: Any, assets: Assets, profile: CameraProfile, rng: np.random.Generator
) -> Tracks:
    """Corners of the drawn meshes, chosen in the first frame, as they are seen in every frame: each at the time at which its
    row of the picture is read."""
    names = ["pillow", "kettlebell"]
    shapes = [mesh.read_obj(assets.visual_path(i)) for i in names]
    faces, rows = [m.faces for m in shapes], rows_of(profile.readout_s)

    def look(f: int, which: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Of some vertices of each body: their pixels, and whether frame f shows them."""
        pos, quat, bent = motion(camera.t[f] + rows * profile.readout_s)
        turned = np.einsum("nij,vj->nvi", geom.quat_to_mat(quat[:, 1]), shapes[1].vertices) + pos[:, 1, None]
        pixels, depth = zip(*(camera.project(x) for x in (bent[0], turned)))
        uv = [in_their_rows(p[:, w], camera.size[1]) for p, w in zip(pixels, which)]
        middle = [p[len(rows) // 2] for p in pixels], [d[len(rows) // 2] for d in depth]
        return uv, [_shows(seen[f], k, u) & _free(k, w, *middle, faces) for k, (u, w) in enumerate(zip(uv, which))]

    some = [rng.choice(len(m.vertices), min(1500, len(m.vertices)), replace=False) for m in shapes]
    first, shown = look(0, some)
    chosen = [some[k][_spread(np.flatnonzero(shown[k]), first[k], PLACES[i], rng)] for k, i in enumerate(names)]
    films = [look(f, chosen) for f in range(len(camera.t))]
    uv, visible = (np.stack([np.concatenate(film[k]) for film in films]) for k in (0, 1))
    body_of = np.repeat([0, 1], [len(c) for c in chosen])
    nodes, weights = (np.full((len(body_of), assets.follow_nodes["pillow"].shape[1]), x) for x in (-1, 0.0))
    for table, own in ((nodes, assets.follow_nodes), (weights, assets.follow_weights)):
        table[body_of == 0] = own["pillow"][chosen[0]]
    return Tracks(
        camera.size,
        names,
        np.arange(len(camera.t)),
        camera.t,
        uv,
        visible,
        np.full(uv.shape[:2], 0.02),
        body_of,
        np.zeros(len(body_of), int),
        np.linalg.norm(np.ptp(uv, axis=0), axis=-1) > 0.05,
        nodes,
        weights,
        {"pillow": mesh.digest(assets.cells["pillow"])},
    )


def rows_of(readout_s: float) -> np.ndarray:
    """(R,) places in a picture from its first row, -0.5, to its last, 0.5; one is enough when all are read at once."""
    return np.linspace(-0.5, 0.5, 9) if readout_s else np.zeros(1)


def in_their_rows(pixels: np.ndarray, height: int) -> np.ndarray:
    """(N, 2) where the picture shows places whose pixels are (R, N, 2) at the times of `rows_of`: where a place is seen says
    when its row is read, and that where it is."""
    uv, every = pixels[len(pixels) // 2], np.arange(pixels.shape[1])
    for _ in range(3 * (len(pixels) > 1)):
        at = np.clip(uv[:, 1] / height, 0, 1) * (len(pixels) - 1)
        n = np.minimum(at.astype(int), len(pixels) - 2)
        uv = pixels[n, every] + (pixels[n + 1, every] - pixels[n, every]) * (at - n)[:, None]
    return uv


def _shows(seen: np.ndarray, body: int, uv: np.ndarray) -> np.ndarray:
    """(N,) whether the picture shows this body around these pixels, one pixel to every side."""
    import cv2

    core = cv2.erode((seen == body).astype(np.uint8), np.ones((3, 3), np.uint8))
    x, y = np.floor(uv).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < seen.shape[1]) & (y < seen.shape[0])
    out = np.zeros(len(uv), bool)
    out[inside] = core[y[inside], x[inside]] > 0
    return out


def _free(
    body: int, which: np.ndarray, pixels: list[np.ndarray], depth: list[np.ndarray], faces: list[np.ndarray]
) -> np.ndarray:
    """(N,) whether nothing lies between the camera and these vertices of a body, by more than 3 mm."""
    p, z = pixels[body][which], depth[body][which]
    free = np.ones(len(which), bool)
    for uv, d, f in zip(pixels, depth, faces):
        corners, near = uv[f], 1 / d[f]
        low, high = corners.min(1), corners.max(1)
        n, t = np.nonzero(((low <= p[:, None]) & (p[:, None] <= high)).all(-1))
        ways = corners[t] - p[n, None]
        shares = np.stack([_cross(ways[:, k - 2], ways[:, k - 1]) for k in range(3)], -1)
        total = shares.sum(1)
        inside = (np.abs(total) > 1e-9) & ((shares >= 0).all(1) | (shares <= 0).all(1))
        n, t, shares = n[inside], t[inside], shares[inside] / total[inside, None]
        hidden = 1 / (shares * near[t]).sum(1) < z[n] - 0.003
        free[n[hidden]] = False
    return free


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _spread(which: np.ndarray, pixels: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """`count` of these vertices, each as far from the ones before it in the picture as can be."""
    picked = [int(rng.choice(which))]
    far = np.full(len(which), np.inf)
    while len(picked) < min(count, len(which)):
        far = np.minimum(far, np.linalg.norm(pixels[which] - pixels[picked[-1]], axis=1))
        picked.append(int(which[far.argmax()]))
    return np.sort(picked)
