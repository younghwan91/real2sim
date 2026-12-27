"""`track.tie`: followed places on the body of a soft thing, and light that wanders over it."""

from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np
import pytest

from real2sim.contract import Asset, Assets, Camera, Poses, Refused, Soft, Tracks, call, geom, mesh
from real2sim.track.modules import tied


def test_places_on_the_drawn_pillow_hang_where_they_are(truth_pillow, tmp_path):
    true, assets, camera = (truth_pillow.load(name) for name in ("tracks", "assets", "camera"))
    replace(true, nodes=None, weights=None, bound_to={}).save(tmp_path / "bare")
    inputs = {name: truth_pillow.dir(name) for name in ("camera", "assets", "poses")} | {"tracks": tmp_path / "bare"}
    job = call(tied, inputs, tmp_path / "out")
    columns, nodes, weights = Tracks.load(job.outputs["tracks"]).ties("pillow", assets.cells["pillow"])
    assert len(columns) > 0.8 * (true.object == true.objects.index("pillow")).sum()
    bent = np.stack([truth_pillow.load("rollout").nodes("pillow", t) for t in camera.t])
    off = np.linalg.norm(camera.project(mesh.carry(bent, nodes, weights))[0] - true.uv[:, columns], axis=-1)
    seen = true.visible[:, columns]
    assert np.median(off[seen]) < 0.2 and np.percentile(off[seen], 95) < 1.0


# --- a plain cloth that hangs still, with stitches on it and a shadow that slides over it ----------------------------

SIZE, FRAMES = (320, 240), 24
EYE = Camera(SIZE, np.array([[400.0, 0, 160], [0, 400.0, 120], [0, 0, 1]]), geom.look_at([0, 0, 0.3], [0, 1, 0.3]),
             np.arange(FRAMES) / 30, metric=True, scale_anchor="known_size")  # fmt: skip
STITCHES = np.array([[x, y] for x in range(50, 290, 40) for y in range(45, 210, 40)], float)


def _film() -> list[np.ndarray]:
    rng, y, x = np.random.default_rng(3), *(np.mgrid[: SIZE[1], : SIZE[0]] + 0.5)
    out = []
    for f in range(FRAMES):
        light = 0.6 + 0.05 * np.sin(x / 70)
        for a, b in STITCHES:
            light -= 0.35 * np.exp(-(((x - a) / 2.2) ** 2 + ((y - b) / 1.4) ** 2))
        edge = 95 + 2.5 * f  # the corner of a shadow, 2.5 px per frame
        light *= 1 - 0.45 / (1 + np.exp(-(np.minimum(edge - x, y - 124) / 1.5)))
        out.append(np.clip(255 * light + rng.normal(0, 0.8, x.shape), 0, 255).astype(np.uint8))
    return out


def _followed(film: list[np.ndarray]) -> Tracks:
    """What the tracker of OpenCV makes of it: it holds on to the stitches and to the shadow's corner alike."""
    start = np.concatenate([STITCHES, [[95.0, 124.0], [94.0, 126.0]]])
    uv = [start]
    for a, b in pairwise(film):
        uv.append(
            cv2.calcOpticalFlowPyrLK(a, b, np.float32(uv[-1])[:, None] - 0.5, None, winSize=(13, 13))[0][:, 0] + 0.5
        )
    uv, n = np.stack(uv).astype(float), len(start)
    return Tracks(SIZE, ["cloth"], np.arange(FRAMES), EYE.t, uv, np.ones((FRAMES, n), bool), np.full((FRAMES, n), 0.1),
                  np.zeros(n, int), np.zeros(n, int), np.ptp(uv, 0).max(-1) > 1)  # fmt: skip


@pytest.fixture
def cloth(tmp_path):
    grid = lambda nx, nz: np.stack(
        np.meshgrid(np.linspace(-0.36, 0.36, nx), [0.0], np.linspace(-0.27, 0.27, nz), indexing="ij"), -1
    ).reshape(-1, 3)
    nodes, skin = grid(10, 8), grid(28, 22)
    a = (np.arange(9)[:, None] * 8 + np.arange(7)).ravel()
    b = (np.arange(27)[:, None] * 22 + np.arange(21)).ravel()
    two = lambda k, n: np.concatenate([np.stack([k, k + n, k + n + 1], -1), np.stack([k, k + n + 1, k + 1], -1)])
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    faces = two(b, 22)
    mesh.write_obj(meshes / "cloth.obj", mesh.Mesh(skin, faces, np.zeros((len(faces), 3, 2))))
    follow, shares = mesh.hang(skin, nodes)
    asset = Asset("cloth", "dynamic", [], "cloth.obj", 0.72 * 0.54 * 0.002, [], soft=Soft("sheet", 0.002))
    Assets([asset], meshes, metric=True, nodes={"cloth": nodes}, cells={"cloth": two(a, 8)}, follow_nodes={"cloth": follow},
           follow_weights={"cloth": shares}).save(tmp_path / "assets")  # fmt: skip
    still = np.tile([0.0, 1.0, 0.3], (FRAMES, 1)), np.tile([1.0, 0, 0, 0], (FRAMES, 1))
    Poses(np.arange(FRAMES), EYE.t, *({"cloth": x} for x in still), {"cloth": np.tile(np.eye(6), (FRAMES, 1, 1))},
          {"cloth": np.zeros(FRAMES, int)}, metric=True).save(tmp_path / "poses")  # fmt: skip
    EYE.save(tmp_path / "camera")
    return {name: tmp_path / name for name in ("assets", "poses", "camera", "tracks")}


def test_the_edge_of_a_shadow_is_no_place_on_the_cloth(cloth, tmp_path):
    tracks = _followed(_film())
    way = np.linalg.norm(tracks.uv[-1] - tracks.uv[0], axis=1)
    assert way[-2:].min() > 30 and np.median(way[:-2]) < 0.5, (
        "the tracker has followed the shadow and held the stitches"
    )
    tracks.save(cloth["tracks"])
    job = call(tied, cloth, tmp_path / "out")
    out = Tracks.load(job.outputs["tracks"])
    free = out.nodes[:, 0] < 0
    assert free[-2:].all() and free[:-2].mean() < 0.1
    assert job.notes["cloth_wander"] == free.sum()
    columns, nodes, weights = out.ties("cloth", Assets.load(cloth["assets"]).cells["cloth"])
    world = mesh.carry(Assets.load(cloth["assets"]).nodes["cloth"] + [0.0, 1.0, 0.3], nodes, weights)
    assert np.abs(EYE.project(world)[0] - out.uv[0, columns]).max() < 0.05


def test_places_beside_the_cloth_or_chosen_too_late_are_not_tied(cloth, tmp_path):
    tracks = _followed(_film())
    uv = tracks.uv.copy()
    uv[:, 0] = [2.0, 2.0]  # the wall beside it
    poses = Poses.load(cloth["poses"])
    for table, empty in ((poses.pos, np.nan), (poses.quat, np.nan), (poses.info, 0.0), (poses.state, 3)):
        table["cloth"][5:] = empty  # something touches it from frame 5 on
    poses.save(cloth["poses"])
    replace(tracks, uv=uv, start=np.r_[0, 9, np.zeros(len(tracks.start) - 2, int)]).save(cloth["tracks"])
    job = call(tied, cloth, tmp_path / "out")
    assert job.notes["cloth_beside_the_mesh"] == 1 and job.notes["cloth_chosen_too_late"] == 1
    assert (Tracks.load(job.outputs["tracks"]).nodes[:2] < 0).all()


def test_nothing_to_tie_is_refused(cloth, tmp_path):
    replace(_followed(_film()), objects=["curtain"]).save(cloth["tracks"])
    with pytest.raises(Refused, match="nothing_tied"):
        call(tied, cloth, tmp_path / "out")
