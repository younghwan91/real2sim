"""Ways to a good score that are no simulation, and one check for each of them.

Every check answers with a `Finding`. One that is broken refuses the whole report of `evaluate.audit`; one whose inputs are missing
is left out there, and the report says so.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from ..contract import (
    Appearance,
    Asset,
    Assets,
    Clip,
    Frames,
    Masks,
    Params,
    Poses,
    Refused,
    Rollout,
    Scene,
    geom,
    mesh,
)
from ..contract.look import Layers, finish
from . import motion as see
from . import physics as score
from .audit_finding import Finding
from .motion import Motion

SAME = 0.1, 0.1  # mm and deg between two runs of one engine with the same numbers
DRIVER_DEG = 0.5  # of a driver's sample from the constant motion that its frames before the contact show
SEEN_PX = 1.0  # at 640 px width: the median distance of the drawn things from the rollout
ASIDE = 2.0  # px of the frames: nearer than that to an outline a pixel may show either side of it
LEFT = 0.1  # share of a thing's own colour against its surroundings that the plate may still show
COLOURED = 0.015  # linear light, rms: a colour step below this drowns in noise
DRAWN = 0.02  # of the longest side: how far a side of the drawn shape may lie from the simulated one
EXAMS = 3

Film = Callable[[Rollout | Poses], Motion]


# --- the motion ------------------------------------------------------------------------------------


def run_again(rollout: Rollout, made: Rollout | None, engine: str) -> Finding:
    """Tracked poses, or a run with other numbers, handed on as the rollout."""
    if rollout.engine.partition("@")[0] != engine:
        return Finding(False, f"the rollout says it comes from {rollout.engine}, not from {engine}")
    if made is None:
        return Finding(False, f"{engine} blows up on this scene with these params, so the rollout is not theirs")
    if set(made.pos) != set(rollout.pos) or len(made.t) != len(rollout.t) or np.abs(made.t - rollout.t).max() > 1e-6:
        return Finding(False, "the engine run again has other bodies or another clock")
    # Places in m of everything that moves: bodies, nodes, loose covers, a skin solved by itself, both ends of the ropes
    moving = ("pos", "soft", "cover", "drawn", "rope_top", "rope_low")
    tables = [(getattr(made, name), getattr(rollout, name)) for name in moving]
    if any({i: x.shape for i, x in a.items()} != {i: x.shape for i, x in b.items()} for a, b in tables):
        return Finding(False, "the engine run again has other soft things, nodes or ropes")
    mm = max(1e3 * float(np.linalg.norm(a[i] - b[i], axis=-1).max()) for a, b in tables for i in a)
    deg = max(float(np.degrees(geom.quat_angle(made.quat[i], rollout.quat[i]).max())) for i in made.pos)
    said = f"run again, {made.engine} is at most {mm:.3g} mm and {deg:.3g} deg away"
    if made.settings != rollout.settings:
        said += f"; the rollout was made with other settings than the engine ships with: {rollout.settings}"
    return Finding(mm <= SAME[0] and deg <= SAME[1], said, {"run_again_mm": mm, "run_again_deg": deg})


GEOMETRY = {  # what scene.xml may say, docs/contract.md
    "mujoco": {"model"},
    "compiler": {"angle", "meshdir"},
    "size": {"nuser_geom"},
    "asset": set(),
    "mesh": {"name", "file"},
    "worldbody": set(),
    "body": {"name", "pos", "quat", "mocap"},
    "freejoint": {"name"},
    "inertial": {"pos", "quat", "mass", "diaginertia"},
    "geom": {"name", "type", "size", "pos", "quat", "mesh", "user"},
}


def only_geometry(scene: Scene) -> Finding:
    """A weld, a force or a switched-off gravity written into the scene."""
    strange = set()
    for part in ElementTree.parse(scene.xml).getroot().iter():
        extra = set(part.attrib) - GEOMETRY.get(part.tag, set())
        strange |= {f"{part.tag} {name}" for name in extra} if part.tag in GEOMETRY else {f"<{part.tag}>"}
    said = (
        f"scene.xml holds {', '.join(sorted(strange))}"
        if strange
        else "scene.xml holds shapes and masses, nothing else"
    )
    return Finding(not strange, said)


def stands_by_itself(
    scene: Scene,
    run: Callable[[Scene], Rollout | None],
    film: Film,
    real: Motion | None,
    swings: Callable[[Scene, Rollout], Finding] | None = None,
) -> Finding:
    """A lean or a speed at the start, used as a timer. With its drivers and hands parked, a scene at rest has to stay at rest.

    What hangs on a rope may move at the start, `audit_bends.built_from_the_start` looks at its speed, and it swings from its
    measured lean when the hand stands still: `swings` tells whether it does so by itself."""
    hangs = {r.body for r in scene.ropes}
    moves = {i for i in scene.pos0 if np.any(scene.linvel0[i]) or np.any(scene.angvel0[i])} - hangs
    measured = {body for body, row in zip(real.ids, see.starts(real)) if row <= 2} - hangs if real else set()
    if moves - measured:
        return Finding(False, f"{', '.join(sorted(moves - measured))} starts with a speed that nobody measured")
    if measured:
        return Finding(
            None, f"{', '.join(sorted(measured))} moves from the first frame on in the clip, whatever drives it"
        )
    at = {i: int(np.searchsorted(t, scene.t0)) for i, t in scene.driver_t.items()}
    parked = replace(
        scene,
        driver_pos={i: np.repeat(p[at[i]][None], len(p), 0) for i, p in scene.driver_pos.items()},
        driver_quat={i: np.repeat(q[at[i]][None], len(q), 0) for i, q in scene.driver_quat.items()},
        linvel0={i: v * (i not in hangs) for i, v in scene.linvel0.items()},
        angvel0={i: v * (i not in hangs) for i, v in scene.angvel0.items()},
        ropes=[
            replace(r, top=r.upper(scene.t0).tolist(), start=scene.t0, speed=0.0, drift=[0.0, 0.0], path=[])
            for r in scene.ropes
        ],
    )
    made = run(parked)
    if made is None:
        return Finding(False, "the engine blows up on the scene with its drivers parked")
    motion = film(made)
    stands = np.array([i not in hangs for i in motion.ids], bool)
    px, deg = score.moved(motion, np.ones(len(motion.t), bool), stands) if stands.any() else (0.0, 0.0)
    for _, _, places in see.soft_tables(made):
        px = max(px, float(np.linalg.norm(motion.seen(places) - motion.seen(places[0]), axis=-1).max()))
    without = " and ".join(["the driver parked"] * bool(at) + ["the hand parked"] * bool(hangs)) or "no driver"
    said = f"with {without}, {'whatever does not hang moves' if hangs else 'things move'} by up to {px:.2g} px and {deg:.2g} deg"
    numbers = {"parked_px": px, "parked_deg": deg}
    if hangs and swings:
        free = swings(parked, made)
        said, numbers = f"{said}; {free.said}", numbers | free.numbers
        if free.kept is False:
            return Finding(False, said, numbers)
    if px <= score.MOVED[0] and deg <= score.MOVED[1]:
        return Finding(True, said, numbers)
    return Finding(
        False if real else None, said + ("" if real else "; without poses nobody knows whether the clip shows that")
    )


def driver_carries_on(scene: Scene, poses: Poses | None, clock: np.ndarray, frames: tuple[int, int]) -> Finding:
    """A driver whose series follows the contact. It has to be one constant motion, the one its frames before the contact show. When
    three sigmas of what they show are more than the limit, they cannot tell, unless it is off by more than both."""
    if not scene.driver_t:
        return Finding(True, "nothing drives this scene")
    first, last = clock[frames[0]], clock[frames[1]]
    numbers: dict[str, float] = {}
    for body, t in scene.driver_t.items():
        pos, quat = scene.driver_pos[body], scene.driver_quat[body]
        inside = (t >= scene.t0) & (t <= scene.t0 + scene.duration)
        before = np.flatnonzero((t >= first) & (t <= last))
        placed = _carried_on(t, pos, quat, before)
        mm = 1e3 * float(np.linalg.norm(placed[0] - pos, axis=-1)[inside].max())
        deg = float(np.degrees(geom.quat_angle(placed[1], quat)[inside].max()))
        numbers |= {f"{body}/bends_mm": mm, f"{body}/bends_deg": deg}
        if poses is not None and body in poses.pos:
            rows = np.isfinite(poses.pos[body]).all(1) & (poses.frames >= frames[0]) & (poses.frames <= frames[1])
            if rows.sum() >= 5:
                doubt = _doubt(poses.info[body][rows], poses.t[rows], t, pos, quat)
                turned, sigma = _turning(poses.t[rows], poses.quat[body][rows], doubt, t[inside])
                off = np.degrees(geom.quat_angle(turned, quat[inside]))
                numbers |= {
                    f"{body}/off_refit_deg": float(off.max()),
                    f"{body}/refit_sigma_deg": float(np.degrees(sigma.max())),
                }
    bends, off, sigma = (
        max((v for name, v in numbers.items() if part in name), default=0.0)
        for part in ("/bends_", "/off_refit_", "/refit_sigma_")
    )
    said = f"every sample is within {bends:.2g} mm and deg of one constant motion"
    if off:
        said += f", and within {off:.2g} deg of the one refitted to frames {frames[0]} to {frames[1]}"
    if bends <= 0.1 and 3 * sigma > DRIVER_DEG and off <= DRIVER_DEG + 3 * sigma:
        return Finding(None, f"{said}, which is known to {3 * sigma:.2g} deg: too little to tell {DRIVER_DEG}", numbers)
    return Finding(bends <= 0.1 and off <= DRIVER_DEG, said, numbers)


def _carried_on(t: np.ndarray, pos: np.ndarray, quat: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The constant turning and shift that these rows show, at all times of the series."""
    middle, tau = rows[len(rows) // 2], t - t[rows[len(rows) // 2]]
    steps = geom.quat_to_rotvec(geom.quat_mul(quat[rows[1:]], geom.quat_conj(quat[rows[:-1]])))
    turned = geom.rotvec_to_quat(tau[:, None] * steps.sum(0) / (t[rows[-1]] - t[rows[0]]))
    # The origin goes around a centre that may shift evenly: linear in centre, shift and lever.
    still = np.broadcast_to(np.eye(3), (len(t), 3, 3))
    path = np.concatenate([still, tau[:, None, None] * still, geom.quat_to_mat(turned)], -1)
    found = np.linalg.lstsq(path[rows].reshape(-1, 9), pos[rows].reshape(-1), rcond=1e-12)[0]
    return path @ found, geom.quat_mul(turned, quat[middle])


def _doubt(info: np.ndarray, at: np.ndarray, t: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """(N,) rad: how well each picture tells the turn along the driver's own series `t`, `pos`, `quat`. All six numbers of a pose leave
    much more open: nobody can tell the yaw of a thin stick from its pitch, but its axis is fixed."""
    k = np.clip(np.searchsorted(t, at), 1, len(t) - 2)
    turn = geom.quat_to_rotvec(geom.quat_mul(quat[k + 1], geom.quat_conj(quat[k - 1])))
    way = np.concatenate([pos[k + 1] - pos[k - 1], turn], 1) / np.maximum(np.linalg.norm(turn, axis=1), 1e-9)[:, None]
    return 1 / np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", way, info, way), 1e-9))


def _turning(t: np.ndarray, quat: np.ndarray, doubt: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orientations at the times `at` of the constant turning through noisy ones, and the sigma of each in rad: a line through their
    rotation vectors, in which poses far off it count little. Each is known to its `doubt` or to the scatter of all, whichever is
    worse: neighbouring frames err together, so they agree with each other better than with the truth."""
    middle, tau = quat[len(quat) // 2], t - t[len(t) // 2]
    line = np.stack([np.ones_like(tau), tau], -1)  # the turn at `middle`, and per second
    away = geom.quat_to_rotvec(geom.quat_mul(quat, geom.quat_conj(middle)))
    weight = np.ones(len(t))
    for _ in range(10):
        found = np.linalg.solve(line.T * weight @ line, line.T * weight @ away)
        off = np.linalg.norm(away - line @ found, axis=1)
        spread = np.maximum(1.5 * np.median(off) + 1e-6, doubt)
        weight = 1 / (1 + (off / (3 * spread)) ** 2) / spread**2
    ahead = np.stack([np.ones_like(at), at - t[len(t) // 2]], -1)
    sigma = np.sqrt(np.einsum("na,ab,nb->n", ahead, np.linalg.inv(line.T * weight @ line), ahead))
    return geom.quat_mul(geom.rotvec_to_quat(ahead @ found), middle), sigma


# --- the numbers -----------------------------------------------------------------------------------


def shared_only(params: Params, fitted: Params | None) -> Finding:
    """Start offsets or a delay fitted to one take, or numbers fitted to nothing we know, used to predict another."""
    own = sorted(set(params.values) - set(params.shared().values))
    if own:
        return Finding(False, f"these belong to the take they were fitted on: {', '.join(own)}")
    if fitted is None:
        return Finding(True, "no start offset and no delay among the params")
    other = sorted(
        name
        for name in set(params.values) | set(fitted.shared().values)
        if params.values.get(name) != fitted.values.get(name)
    )
    said = (
        f"not the fitted values: {', '.join(other)}" if other else "the fitted values, without start offsets and delays"
    )
    return Finding(not other, said)


def few_exams(number: int) -> Finding:
    """A held-out take that is scored until it fits."""
    said = f"score {number} of at most {EXAMS} on this take" if number else "this score is not counted as an exam"
    return Finding(0 <= number <= EXAMS, said, {"exam": float(number)})


def counted(params: Params, assets: Assets) -> tuple[str, dict[str, float]]:
    """How many numbers were fitted and how many measured or guessed: a knob for every block fits everything."""
    kinds = Counter(q.provenance for q in params.values.values())
    own = len(params.values) - len(params.shared().values)
    sizes: dict[str, set] = {}
    for a in assets.items:
        if a.role == "dynamic":
            size = tuple((s.kind, *np.round(s.size, 5)) for s in a.collision)
            sizes.setdefault(a.surface or a.id, set()).add(size)
    shapes = ", ".join(f"{len(found)} for `{surface}`" for surface, found in sizes.items())
    said = f"{', '.join(f'{n} {kind}' for kind, n in sorted(kinds.items()))}; {own} of them for this take alone; sizes: {shapes}"
    return said, {f"numbers/{kind}": float(n) for kind, n in kinds.items()} | {"numbers/of_one_take": float(own)}


# --- the picture -----------------------------------------------------------------------------------


def tracked_where_simulated(tracked: Motion, sim: Motion) -> Finding:
    """A renderer that draws something else than the rollout. `tracked`: the real clip's tracker on the drawn frames."""
    rows = see.window(sim)
    apart = score.distance(tracked, sim)[rows]
    apart = apart[np.isfinite(apart)]
    if not len(apart):
        raise Refused("not_tracked", "the tracker found nothing in the drawn frames while the simulated things move")
    median, p95 = float(np.median(apart)), float(np.percentile(apart, 95))
    said = f"the tracker finds the drawn things {median:.2f} px (median) and {p95:.1f} px (95 %) from the rollout"
    return Finding(median <= SEEN_PX, said, {"tracked_median_px": median, "tracked_p95_px": p95})


def drawn_where_simulated(frames: Frames, rows: np.ndarray, look: Appearance, sim: Motion, real: Motion) -> Finding:
    """A renderer that draws the tracked poses. Where only one of the two motions puts a thing, the picture says which it shows.
    Pixels at the outline of the other one do not count: a drawn edge is smeared and rounded, and that is not a motion."""
    empty = _empty(look)
    votes = np.zeros(2)
    window = see.window(real)
    for k in range(window.start, window.stop, 3):
        at = np.flatnonzero(rows == sim.frame[k])
        if len(at):
            ours, theirs = (_silhouette(m, k, empty.shape[:2]) for m in (sim, real))
            shows = np.abs(frames.read(at[0], at[0] + 1)[0].astype(int) - empty).max(-1) > 30
            clear = _aside(ours, theirs) | _aside(theirs, ours)
            votes += (shows == ours)[clear].sum(), (shows == theirs)[clear].sum()
    if votes.sum() < 1000:
        return Finding(None, "rollout and tracked poses lie so close that the frames could show either")
    share = float(votes[0] / votes.sum())
    said = f"where rollout and tracked poses differ, {share:.0%} of the drawn pixels follow the rollout"
    return Finding(share > 0.5, said, {"pixels_with_rollout_share": share})


def _aside(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(H, W) bool: what only `one` covers, and not right beside `other`."""
    return one & (cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 5) > ASIDE)


def _silhouette(motion: Motion, row: int, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) bool: the outlines of the bodies' boxes."""
    made = np.zeros(shape, np.uint8)
    for corners in motion.corners[row]:
        points = motion.camera.project(corners)[0]
        if np.isfinite(points).all():
            cv2.fillConvexPoly(made, cv2.convexHull(np.round(points).astype(np.int32)), 1)
    return made > 0


def _empty(look: Appearance) -> np.ndarray:
    """(H, W, 3) uint8: the picture with every simulated thing hidden, through the function that makes all pictures."""
    flat, one = np.zeros_like(look.plate, dtype=np.float32), np.ones_like(look.plate, dtype=np.float32)
    quiet = replace(look, camera=replace(look.camera, noise=[0.0, 0.0], gain_t=[]))
    return np.round(finish(Layers(flat, flat[..., 0], one, one, flat, flat), quiet, 0) * 255).astype(np.uint8)


def nothing_left(look: Appearance, clip: Clip, masks: Masks) -> Finding:
    """A real block, or a tint of one, left in the plate: across the outline of a thing the picture without things may not change
    its colour the way the real one does. Brightness does not count, because grain, shadows and dark things behind change it too."""

    def light(picture: np.ndarray) -> np.ndarray:
        return look.camera.to_linear(cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 1) / 255)

    empty, pictures = light(_empty(look)), {}
    left: dict[str, float] = {}
    alike = []
    for body in masks.ids("dynamic"):
        shown = masks.mask(body)
        seen = np.flatnonzero(shown.sum((1, 2)) > 3e-4 * shown[0].size)
        for k in seen[np.linspace(0, len(seen) - 1, 5).astype(int)] if len(seen) else []:
            if k not in pictures:
                pictures[k] = light(clip.read(int(masks.frames[k]), int(masks.frames[k]) + 1)[0])
            (within, beside), (ours, around) = (_sides(p, shown[k]) for p in (pictures[k], empty))
            grey = beside / np.maximum(np.linalg.norm(beside, axis=-1, keepdims=True), 1e-6)
            real, made = (
                step - (step * grey).sum(-1, keepdims=True) * grey for step in (within - beside, ours - around)
            )
            if np.sqrt((real * real).sum(-1).mean()) > COLOURED:
                left[body] = max(left.get(body, 0.0), float((real * made).sum() / (real * real).sum()))
        if len(seen) and body not in left:
            alike.append(body)
    but = f"; {', '.join(alike)} cannot be told from the background by colour" if alike else ""
    if not left:
        return Finding(None, "the masks show no dynamic thing" if not alike else but.removeprefix("; "))
    worst = max(left, key=left.__getitem__)
    said = f"with everything hidden, {left[worst]:.1%} of the colour of {worst} is left at its outline, and less of the others"
    return Finding(left[worst] <= LEFT, said + but, {"left_in_plate_share": left[worst]})


def _sides(picture: np.ndarray, mask: np.ndarray, reach: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """(P, 3) each: the picture `reach` px inside and as far outside of every pixel of the mask's outline."""
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)
    slope = np.stack([cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)], -1)
    y, x = np.nonzero(mask & (cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0))
    inward = slope[y, x] / np.maximum(np.linalg.norm(slope[y, x], axis=-1, keepdims=True), 1e-6)
    sides = [np.stack([x, y], -1) + sign * reach * inward for sign in (1, -1)]
    height, width = mask.shape
    keep = np.all([(s >= 0).all(-1) & (s < (width - 1, height - 1)).all(-1) for s in sides], 0)
    whole = picture.astype(np.float32)
    within, beside = (cv2.remap(whole, s[keep].astype(np.float32)[None], None, cv2.INTER_LINEAR)[0] for s in sides)
    return within, beside


def same_path(look: Appearance, clip: Clip) -> Finding:
    """A file or an encoder that gives the simulation away: a real frame in place of the plate has to come out as it went in."""
    changed = 0
    for k in (0, len(clip) // 2, len(clip) - 1):
        real = clip.read(k, k + 1)[0]
        made = _empty(replace(look, plate=look.camera.to_linear(real / 255).astype(np.float32)))
        changed += int((made != real).any(-1).sum())
    return Finding(
        not changed,
        f"{changed} pixels of three real frames change on the way of our pictures",
        {"path_changes": changed},
    )


def only_gains(before: Appearance, after: Appearance) -> Finding:
    """More than three colour gains, and the curve of the camera's exposure, taken from the take that is to be predicted."""
    gains = np.array(after.camera.gain) / np.array(before.camera.gain)
    wrong = []
    if before.materials != after.materials or before.lights != after.lights:
        wrong.append("materials or lights")
    if replace(before.camera, gain=[], gain_t=[]) != replace(after.camera, gain=[], gain_t=[]):
        wrong.append("the camera beside its gain")
    if not np.array_equal(before.plate_count, after.plate_count) or not np.allclose(
        before.plate * gains, after.plate, rtol=2e-3, atol=1e-5
    ):
        wrong.append("the plate beside the three gains")
    if _bytes(before.textures) != _bytes(after.textures):
        wrong.append("textures")
    said = f"changed: {', '.join(wrong)}" if wrong else f"three gains and nothing else: {np.round(gains, 4).tolist()}"
    if after.camera.gain_t and after.camera.gain_t != before.camera.gain_t:
        curve = np.array(after.camera.gain_t).mean(1)
        said += (
            f"; the camera's exposure over time is this take's own, {curve.min():.3f} to {curve.max():.3f}, read from places where nothing "
            "simulated is"
        )
    return Finding(not wrong, said)


def _bytes(folder: Path | None) -> dict[str, str]:
    files = sorted(Path(folder).rglob("*")) if folder else []
    return {str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}


LOOKS = {"visual", "texture", "method"}  # what may differ between a thing as it is simulated and as it is drawn


def only_looks(assets: Assets, dressed: Assets, rollout: Rollout) -> Finding:
    """A thing that is drawn elsewhere, or in another shape, than it is simulated. What is only `background` is never simulated."""
    wrong = []
    simulated, drawn = ({a.id: a for a in s.items if a.role not in ("background", "drawn")} for s in (assets, dressed))
    if set(simulated) != set(drawn):
        return Finding(False, f"simulated are {', '.join(simulated)}, drawn {', '.join(drawn)}")
    if assets.metric != dressed.metric or assets.size_sigma != dressed.size_sigma:
        wrong.append("the scale")
    numbers: dict[str, float] = {}
    for body, ours in simulated.items():
        theirs = drawn[body]
        names = [
            f.name for f in fields(Asset) if f.name not in LOOKS and getattr(ours, f.name) != getattr(theirs, f.name)
        ]
        if ours.soft:
            tables = ("nodes", "cells", "cover_nodes", "cover_faces", "cover_flat", "follow_nodes", "follow_weights")
            of = [[getattr(its, t).get(body, []) for t in tables] for its in (assets, dressed)]
            names += [t for t, a, b in zip(tables, *of) if not np.array_equal(a, b)]
        for shape in ours.collision:
            if shape.mesh and _hash(assets, shape.mesh) != _hash(dressed, shape.mesh):
                names.append(f"collision mesh {shape.mesh}")
        if ours.collision:
            solid = np.concatenate(see.solids(assets, ours))
            look = mesh.read_obj(dressed.visual_path(body))
            shown = look.vertices
            short = max((shown.min(0) - solid.min(0)).max(), (solid.max(0) - shown.max(0)).max())
            wide = max((solid.min(0) - shown.min(0)).max(), (shown.max(0) - solid.max(0)).max())
            numbers[f"{body}/drawn_beyond_mm"] = 1e3 * float(max(wide, 0))
            # What drives may wear more than what touches, like the tape on the stick, and hide an end below it, but not where it
            # touches. What stands still may wear more, too. What falls may not.
            if ours.role == "driver":
                for other, gap in _where_it_touches(body, look, assets, rollout).items():
                    numbers[f"{body}/drawn_from_{other}_mm"] = 1e3 * gap
                    if abs(gap) > DRAWN * np.ptp(np.concatenate(see.solids(assets, simulated[other])), axis=0).max():
                        side = "inside" if gap < 0 else "away from"
                        names.append(f"drawn {1e3 * abs(gap):.1f} mm {side} {other} when they first touch")
            elif (off := max(short, wide if ours.role == "dynamic" else 0.0)) > DRAWN * np.ptp(solid, axis=0).max():
                names.append(f"drawn {1e3 * off:.1f} mm beside its simulated shape")
        if names:
            wrong.append(f"{body} ({', '.join(names)})")
    said = (
        f"changed: {'; '.join(wrong)}"
        if wrong
        else "the drawn things differ from the simulated ones in visual mesh and texture only"
    )
    return Finding(not wrong, said, numbers)


def _where_it_touches(driver: str, look: mesh.Mesh, assets: Assets, rollout: Rollout) -> dict[str, float]:
    """For every dynamic body that the driver touches how far away the drawn driver is when they first touch, m; negative: how deep
    inside."""
    roles = {a.id: a.role for a in assets.items if a.collision}
    pairs = [(c["t"], c["b"] if c["a"] == driver else c["a"]) for c in rollout.contacts if driver in (c["a"], c["b"])]
    sides = np.sort(np.concatenate([look.faces[:, k] for k in ([0, 1], [1, 2], [2, 0])]), 1)
    ends = look.vertices[np.unique(sides, axis=0)]
    steps = np.ceil(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) / 1e-3).astype(int) + 1  # a point per mm of an edge
    along = np.concatenate([np.linspace(0, 1, n) for n in steps])[:, None]
    points = np.repeat(ends[:, 0], steps, 0) * (1 - along) + np.repeat(ends[:, 1], steps, 0) * along
    out = {}
    for t, other in pairs:
        if roles.get(other) == "dynamic":
            (pos, quat), (its_pos, its_quat) = (rollout.at(i, np.array([t])) for i in (driver, other))
            there = (points @ geom.quat_to_mat(quat[0]).T + pos[0] - its_pos[0]) @ geom.quat_to_mat(its_quat[0])
            walls = [ConvexHull(piece).equations for piece in see.solids(assets, assets.get(other))]
            out[other] = min(float((there @ w[:, :3].T + w[:, 3]).max(1).min()) for w in walls)
    return out


def _hash(assets: Assets, name: str) -> str:
    file = Path(assets.meshes) / name
    return hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else "missing"
