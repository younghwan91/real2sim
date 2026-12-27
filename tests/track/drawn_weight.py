"""A drawn clip of a weight that is let down on something soft, with everything that is true about it. Numpy only, and none
of the code it is there to test: every ray is traced at its own time against a ball with a flat foot and a ring on top, so
rolling shutter and motion blur are exact."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real2sim.contract import Asset, Assets, Camera, Clip, Masks, ObjectInfo, Poses, Shape, geom, media, mesh

SIZE = (384, 216)
BALL, FOOT = 0.074, 0.060  # m: radius, and how far below its middle it is cut off
RING, BAR, UP = 0.058, 0.0165, 0.088  # m: radius of the ring's middle line, of its bar, height of its middle
PRINT = (
    np.array([[-33, -27, -9, 9], [-20, -6, 4, 9], [-20, -6, -9, -4], [2, 8, -9, 9], [15, 20, -9, 9], [20, 34, -9, -4]])
    / 1000
)
OVAL = np.array([0.085, 0.045, 0.032])  # m, half axes of the thing that lies there
EXPOSURE, READOUT = 0.012, 0.030
WALL, CLOTH, COAT, STEEL, INK = 0.34, 0.55, 0.012, 0.03, (0.03, 0.07, 0.11)


@dataclass
class Drawn:
    folder: Path
    poses: Poses  # the truth, also of the lying thing
    touch: int  # the first frame in which the weight touches

    def dir(self, name: str) -> Path:
        return self.folder / name


def weight() -> mesh.Mesh:
    ball = mesh.sphere(BALL, 4000).vertices
    ring = np.arange(96) * 2 * np.pi / 96
    foot = np.sqrt(BALL**2 - FOOT**2) * np.stack([np.cos(ring), np.sin(ring), 0 * ring], -1) - [0, 0, FOOT]
    around, across = np.meshgrid(ring, np.arange(32) * 2 * np.pi / 32, indexing="ij")
    far = RING + BAR * np.cos(across)
    bow = np.stack([far * np.cos(around), BAR * np.sin(across), UP + far * np.sin(around)], -1).reshape(-1, 3)
    a, b = np.meshgrid(np.arange(96), np.arange(32), indexing="ij")
    c, d = (a + 1) % 96, (b + 1) % 32
    corner = lambda i, j: (32 * i + j).ravel()
    faces = np.concatenate(
        [
            np.stack([corner(a, b), corner(a, d), corner(c, d)], -1),
            np.stack([corner(a, b), corner(c, d), corner(c, b)], -1),
        ]
    )
    solid = mesh.hull(np.concatenate([ball[ball[:, 2] > -FOOT], foot]))
    return mesh.join(solid, mesh.Mesh(bow, faces, np.zeros((len(faces), 3, 2))))


def camera(frames: int) -> Camera:
    eye = np.array([0.0, 0.0, 0.32])
    T = geom.look_at(eye, eye + [0, np.cos(np.radians(10)), -np.sin(np.radians(10))])
    K = np.array([[420.0, 0, 192], [0, 420.0, 108], [0, 0, 1]])
    return Camera(SIZE, K, T, np.arange(frames) / 30, metric=True, scale_anchor="known_size")


def way(frames: int, still: int, x: float, y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """(T, 3), (T, 4) at eight times per frame: it hangs still, sinks with a wavering speed, turns, and comes to rest."""
    f = np.arange(8 * frames) / 8
    go = np.clip(f - still, 0, None)
    end = np.clip(go - 10, 0, 7)  # a hand slows down over a quarter of a second
    sunk = 1e-3 * (3.0 * (np.minimum(go, 10) + end - end**2 / 14) + 0.8 * np.sin(np.minimum(go, 9.42) / 1.5))
    turn = np.radians(yaw + 14 * (1 - np.exp(-go / 9)))
    pos = np.stack([x + 0.002 * np.sin(go / 7), y - 0.0004 * go, 0.286 - sunk], -1)
    lean = geom.rotvec_to_quat(np.stack([np.radians(1.5) + 0 * f, np.radians(-4.0) + 0.01 * np.sin(go / 4), 0 * f], -1))
    return pos, geom.quat_mul(lean, geom.rotvec_to_quat(np.stack([0 * f, 0 * f, turn], -1)))


def make(folder: Path, *, frames: int = 22, still: int = 4, x: float = -0.05, y: float = 0.95, yaw: float = 3.0,
         oval: tuple[float, float, float] = (0.27, 0.98, 12.0), seed: int = 0) -> Drawn:  # fmt: skip
    """`oval`: x, y (m) and turn (degrees) of the lying thing; its asset was made where it lies by default."""
    rng, eye = np.random.default_rng(seed), camera(frames)
    pos, quat = way(frames, still, x, y, yaw)
    pictures, seen = [], []
    for f in range(frames):
        if 0 < f < still:  # as in a real clip that begins with one picture held
            pictures.append(pictures[0])
            seen.append(seen[0])
            continue
        picture, names = _picture(eye, pos, quat, f, oval, rng)
        pictures.append(picture)
        seen.append(names)
    folder.mkdir(parents=True, exist_ok=True)
    media.write_video(folder / "film.mp4", np.stack(pictures), 30, crf=6)
    clip = Clip(folder / "film.mp4", SIZE, eye.t, static_camera=True, exposure_s=EXPOSURE, readout_s=READOUT)
    objects = [ObjectInfo("weight", "a weight", "dynamic"), ObjectInfo("strap", "a strap", "drawn"),
               ObjectInfo("cloth", "something soft", "static"), ObjectInfo("oval", "a thing that lies there", "static")]  # fmt: skip
    bits = {o.id: Masks.pack(np.stack([names == k + 1 for names in seen])) for k, o in enumerate(objects)}
    clip.save(folder / "clip")
    eye.save(folder / "camera")
    Masks(objects, SIZE, np.arange(frames), bits).save(folder / "masks")
    _assets(folder)
    rest = np.array([[*oval[:2], OVAL[2]]]), geom.rotvec_to_quat(np.radians([[0, 0, oval[2]]]))
    table = lambda some, k: np.stack([some[k][::8] if len(some[k]) > 1 else np.repeat(some[k], frames, 0)])[0]
    things = {"weight": (pos, quat), "oval": rest}
    poses = Poses(np.arange(frames), eye.t, *({i: table(s, k) for i, s in things.items()} for k in (0, 1)),
                  {i: np.tile(np.eye(6), (frames, 1, 1)) for i in things}, {i: np.zeros(frames, int) for i in things}, metric=True)  # fmt: skip
    poses.save(folder / "poses")
    foot = pos[::8, 2] - FOOT * np.cos(np.radians(4.3)) - 0.044 * np.sin(np.radians(4.3))
    return Drawn(folder, poses, int(np.argmax(foot < CLOTH_TOP)))


CLOTH_TOP = 0.196  # m, where the weight meets the cloth


def _assets(folder: Path) -> None:
    meshes = folder / "meshes"
    meshes.mkdir(exist_ok=True)
    mesh.write_obj(meshes / "weight.obj", weight())
    lies = mesh.sphere(1.0, 1500)
    lies.vertices = lies.vertices * OVAL
    mesh.write_obj(meshes / "oval.obj", lies)
    Assets([Asset("weight", "dynamic", [Shape("sphere", [BALL])], "weight.obj", 0.0017, [0.004] * 3),
            Asset("oval", "static", [Shape("convex", mesh="oval.obj")], "oval.obj", 0.0005, [0.001] * 3)],
           meshes, metric=True).save(folder / "assets")  # fmt: skip


def _picture(
    eye: Camera, pos: np.ndarray, quat: np.ndarray, f: int, oval: tuple, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) uint8, and which thing every pixel shows: 1 weight, 2 strap, 3 cloth, 4 the lying one, 0 nothing."""
    (w, h), n = SIZE, 3
    y, x = (np.mgrid[: n * h, : n * w] + 0.5) / n
    order = (np.arange(n * h)[:, None] % n * n + np.arange(n * w)[None] % n + rng.random((n * h, n * w))) / n**2
    t = 8 * (f + 30 * ((y / h - 0.5) * READOUT + (order - 0.5) * EXPOSURE))
    light = np.repeat((WALL + 0.06 * x / w - 0.05 * y / h)[..., None], 3, -1)
    names = np.zeros(x.shape, int)
    way = (
        np.stack([(x - eye.K[0, 2]) / eye.K[0, 0], (y - eye.K[1, 2]) / eye.K[1, 1], np.ones_like(x)], -1)
        @ eye.T(0)[:3, :3].T
    )
    way /= np.linalg.norm(way, axis=-1, keepdims=True)
    start = eye.T(0)[:3, 3]

    # the lying oval
    R = geom.quat_to_mat(geom.rotvec_to_quat(np.radians([0, 0, oval[2]])))
    o, d = ((start - [oval[0], oval[1], OVAL[2]]) @ R) / OVAL, (way @ R) / OVAL
    a, b, c = (d * d).sum(-1), (d * o).sum(-1), (o * o).sum() - 1
    hit = (b * b - a * c > 0) & (b < 0)
    light[hit], names[hit] = CLOTH, 4

    # the weight, near where it can be
    near = eye.project(pos[8 * f] + np.array([[-0.09, 0, -0.09], [0.09, 0, 0.18]]))[0]
    some = np.nonzero((x > near[0, 0] - 8) & (x < near[1, 0] + 8) & (y > near[1, 1] - 10) & (y < near[0, 1] + 10))
    k = np.clip(t[some], 0, len(pos) - 1.001)
    i, u = k.astype(int), (k % 1)[:, None]
    p, q = pos[i] * (1 - u) + pos[i + 1] * u, quat[i] * (1 - u) + quat[i + 1] * u
    M = geom.quat_to_mat(q / np.linalg.norm(q, axis=1, keepdims=True))
    o, d = np.einsum("nji,nj->ni", M, start - p), np.einsum("nji,nj->ni", M, way[some])
    at, on = _march(o, d)
    turn, high = np.arctan2(at[:, 0], -at[:, 1]) * BALL, at[:, 2] - 0.004
    ink = (np.linalg.norm(at, axis=1) < BALL + 1e-3) & np.any(
        [(turn > r[0]) & (turn < r[1]) & (high > r[2]) & (high < r[3]) for r in PRINT], 0
    )
    steel = np.linalg.norm(at, axis=1) > BALL + 0.01
    tone = np.where(ink[:, None], INK, np.where(steel, STEEL, COAT)[:, None])
    where = tuple(s[on] for s in some)
    light[where], names[where] = tone[on], 1

    # the cloth in front of it, and the strap in front of its ring
    top = eye.project(np.array([[pos[8 * f, 0], pos[8 * f, 1] - 0.05, CLOTH_TOP]]))[0][0, 1]
    foot = eye.project((pos[8 * f] - [0, 0.04, FOOT])[None])[0][0, 1]
    front = y > top + 0.4 * max(foot - top, 0) * np.exp(-(((x - near.mean(0)[0]) / 60) ** 2)) + 0.01 * np.abs(x - 170)
    front &= x < 250
    light[front], names[front] = (CLOTH + 0.03 * np.sin(x / 9 + y / 5))[front, None], 3
    ring = eye.project((pos[8 * f] + geom.quat_to_mat(quat[8 * f]) @ [0.004, 0, UP + RING])[None])[0][0]
    strap = (np.abs(x - ring[0]) < 5) & (y < ring[1] + 12)
    light[strap], names[strap] = 0.01, 2

    light *= 1 + 0.12 * np.clip((f - 14) / 6, 0, 1)  # the camera's own brightening
    shown = light.reshape(h, n, w, n, 3).mean((1, 3))
    shown = 255 * geom.linear_to_srgb(shown) + rng.normal(0, 0.7, (h, w, 3))
    return np.clip(np.round(shown), 0, 255).astype(np.uint8), names[1::n, 1::n]


def _march(o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where rays meet the weight (N, 3), and whether they do: steps as long as the nearest surface is far."""
    middle = -(o * d).sum(1)
    far, alive = np.maximum(middle - 0.25, 0), np.arange(len(o))
    on = np.zeros(len(o), bool)
    for _ in range(90):
        p = o[alive] + far[alive, None] * d[alive]
        ball = np.maximum(np.linalg.norm(p, axis=1) - BALL, -FOOT - p[:, 2])
        ring = np.hypot(np.hypot(p[:, 0], p[:, 2] - UP) - RING, p[:, 1]) - BAR
        gap = np.minimum(ball, ring)
        far[alive] += gap
        on[alive[gap < 2e-5]] = True
        alive = alive[(gap >= 2e-5) & (far[alive] < middle[alive] + 0.25)]
        if not len(alive):
            break
    return o + far[:, None] * d, on
