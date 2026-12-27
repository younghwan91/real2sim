"""A motion that was simulated in a world of its own: read, said in our conventions, and put into our world.

    python -m real2sim.parents.world TAKE.npz TAKE.json OUT      # -> OUT/rollout, OUT/camera, still in a world of its own

Whoever built the other world hands over two files. TAKE.npz: `t` (T,) s, with frame k of the clip at k/30, `names` (N,), `pos` (T, N, 3) m,
`quat` (T, N, 4) w, x, y, z from body to world axes, `overlap` (T,) m. TAKE.json: `up`; `table`, the height of its top; `block_axes`, the edge
lengths of a block along its body's x, y and z; `contacts`, the first touch of every pair as `t`, `a`, `b`; `camera` with width, height, fx, fy,
cx, cy, OpenCV's terms `k1`... of its `distortion` if it has one, rotation and translation from world to camera, x to the right and y down;
`physics`, its settings. `parents.align` does the rest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from ..contract import Assets, Camera, Poses, Refused, Rollout, geom

FIRST = 10  # rows of measured poses whose mean is where a body starts
CLOSE = 20.0  # deg; a body that starts further off is not the same way up
WIDER = 1.1  # a row that is longer or shorter by more than this was not measured on the same clip


def read(motion: Path, about: Path, engine: str) -> tuple[Rollout, Camera]:
    """The table is at z = 0 with z up, and a block's body axes are its edges from the shortest to the longest."""
    said = json.loads(about.read_text())
    with np.load(motion, allow_pickle=False) as z:
        t, names, pos, quat, overlap = (z[key] for key in ("t", "names", "pos", "quat", "overlap"))
    upright = _turn_to(np.asarray(said["up"], float), np.array([0.0, 0, 1]))
    lift = np.array([0, 0, float(said["table"])])
    pos = pos.astype(float) @ upright.T - lift
    turns = upright @ geom.quat_to_mat(quat / np.linalg.norm(quat, axis=-1, keepdims=True))
    order = np.argsort(said["block_axes"])
    axes = np.eye(3)[:, order]
    axes[:, 0] *= np.linalg.det(axes)
    bodies = {}
    for k, name in enumerate(str(n) for n in names):
        bodies[name] = pos[:, k], geom.mat_to_quat(turns[:, k] if name == "stick" else turns[:, k] @ axes)
    support = {"table", "ground", "floor", "world", "plane"}
    contacts = [
        {"t": float(c["t"]), **dict(zip("ab", sorted("support" if c[s] in support else c[s] for s in "ab")))}
        for c in said["contacts"]
    ]
    made = Rollout(
        t.astype(float),
        {name: p for name, (p, _) in bodies.items()},
        {name: q for name, (_, q) in bodies.items()},
        overlap.astype(float),
        sorted(contacts, key=lambda c: c["t"]),
        engine,
        said["physics"] if isinstance(said["physics"], dict) else {"said": said["physics"]},
    )
    return made, _camera(said["camera"], upright, lift)


def _camera(said: dict, upright: np.ndarray, lift: np.ndarray) -> Camera:
    turn = geom.quat_to_mat(np.asarray(said["quat"])) if "quat" in said else np.asarray(said["rotation"], float)
    seen = np.eye(4)
    seen[:3, :3] = turn.reshape(3, 3) @ upright.T
    seen[:3, 3] = np.asarray(said["translation"], float) + seen[:3, :3] @ lift
    K = np.array([[said["fx"], 0, said["cx"]], [0, said["fy"], said["cy"]], [0, 0, 1.0]])
    lens = said.get("distortion") or {}
    dist = np.array([lens.get(term, 0.0) for term in ("k1", "k2", "p1", "p2", "k3")], float)
    size = int(said["width"]), int(said["height"])
    return Camera(size, K, geom.invert(seen), np.arange(240) / 30, dist, metric=True, scale_anchor="known_size")


def _turn_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation that takes the direction a to b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis, cosine = np.cross(a, b), float(a @ b)
    if np.linalg.norm(axis) < 1e-9:
        return np.eye(3) if cosine > 0 else np.diag([1.0, -1, -1])
    return geom.quat_to_mat(geom.rotvec_to_quat(axis / np.linalg.norm(axis) * np.arccos(np.clip(cosine, -1, 1))))


def align(rollout: Rollout, poses: Poses, assets: Assets) -> tuple[Rollout, dict[str, float], float]:
    """The rollout in our world, how far (m) each body still starts from its measured place, and the scale between the two worlds. One
    camera and a block's nominal size leave the scale open by a few per cent, so a difference in it is nobody's mistake."""
    ids = [a.id for a in assets.items if a.role == "dynamic"]
    missing = sorted(set(ids) - set(rollout.pos))
    if missing:
        raise Refused("missing_body", f"no motion for {', '.join(missing)}")
    ours = {i: _start(poses, i) for i in ids}
    a, b = np.stack([rollout.pos[i][0] for i in ids]), np.stack([ours[i][0] for i in ids])
    p, q = (a - a.mean(0))[:, :2], (b - b.mean(0))[:, :2]
    along, across = np.sum(p * q), np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    scale = float(np.hypot(along, across) / np.sum(p * p))
    if not 1 / WIDER < scale < WIDER:
        raise Refused("other_scale", f"its blocks stand {1 / scale:.2f} times as far apart as measured")
    turn = geom.rotvec_to_quat(np.array([0, 0, np.arctan2(across, along)]))
    R = scale * geom.quat_to_mat(turn)
    shift = (b.mean(0) - R @ a.mean(0)) * [1, 1, 0]  # both tables are at z = 0
    pos = {i: x @ R.T + shift for i, x in rollout.pos.items()}
    quat = {i: geom.quat_mul(turn, x) for i, x in rollout.quat.items()}
    for i in ids:
        turns = geom.box_turns(np.asarray(assets.get(i).collision[0].size))  # a box looks the same from both ends
        angle = [geom.quat_angle(geom.quat_mul(quat[i][0], turn), ours[i][1]) for turn in turns]
        if np.degrees(min(angle)) > CLOSE:
            raise Refused("other_start", f"{i} starts turned by {np.degrees(min(angle)):.0f} degrees")
        quat[i] = geom.quat_mul(quat[i], turns[int(np.argmin(angle))])
    made = Rollout(rollout.t, pos, quat, rollout.overlap, rollout.contacts, rollout.engine, rollout.settings)
    return made, {i: float(np.linalg.norm((pos[i][0] - ours[i][0])[:2])) for i in ids}, scale


def _start(poses: Poses, body: str) -> tuple[np.ndarray, np.ndarray]:
    seen = np.flatnonzero(np.isfinite(poses.pos[body]).all(1))[:FIRST]
    if not len(seen):
        raise Refused("no_start", f"{body} was not measured")
    quat = poses.quat[body][seen]
    quat = (quat * np.sign(quat @ quat[0])[:, None]).mean(0)
    return poses.pos[body][seen].mean(0), quat / np.linalg.norm(quat)


def overlap(rollout: Rollout, sizes: dict[str, np.ndarray]) -> np.ndarray:
    """(T,) m, how deep the blocks of these edge lengths are in each other and in the table, measured on sharp boxes: a check of what an
    engine says about itself. The driver is left out."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])
    for i, size in sizes.items():
        body = spec.worldbody.add_body(name=i)
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=np.asarray(size) / 2)
    model = spec.compile()
    data, deep = mujoco.MjData(model), np.zeros(len(rollout.t))
    places = np.concatenate([np.concatenate([rollout.pos[i], rollout.quat[i]], -1) for i in sizes], -1)
    for k, place in enumerate(places):
        data.qpos[:] = place
        mujoco.mj_fwdPosition(model, data)
        deep[k] = max(0.0, -data.contact.dist.min(initial=0))
    return deep


def _account(name: str, deep: np.ndarray, t: np.ndarray, limit: float = 1e-3) -> str:
    ends = np.flatnonzero(np.diff(np.concatenate([[0], deep > limit, [0]])))
    longest = (ends[1::2] - ends[::2]).max(initial=0) * (t[1] - t[0])
    return f"overlap, {name}: {1e3 * deep.max():.2f} mm at most, above 1 mm for {1e3 * longest:.1f} ms at a time"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m real2sim.parents.world", description=__doc__.split("\n")[0])
    parser.add_argument("motion", type=Path)
    parser.add_argument("about", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--engine", default="robosimstudio@0.1.0+c418751")
    args = parser.parse_args()
    rollout, camera = read(args.motion, args.about, args.engine)
    print(rollout.save(args.out / "rollout"), camera.save(args.out / "camera"))
    size = np.sort(json.loads(args.about.read_text())["block_axes"])
    measured = overlap(rollout, {i: size for i in rollout.pos if i != "stick"})
    print(_account("by its own account", rollout.overlap, rollout.t))
    print(_account("measured on sharp boxes, without the driver", measured, rollout.t))


if __name__ == "__main__":
    main()
