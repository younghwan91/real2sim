"""The steps of `shapes.dress`: undo the turn, fit the wood, lay the tape, read the colours off the frames."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..contract import Assets, Job, Refused, geom, media, mesh
from . import bake, tape, wood
from .film import Film, film
from .patch import Patch, Surface, write_obj
from .score import score
from .turn import Bare, Lid, Turn, bare, beside, carried, from_poses, lid, refine, rotated

MM = 1e-3
UNDER = 7e-3  # m by which the wood goes on below the end of the tape
RAISED = 7e-4  # m above the disc from which on something hides what lies behind it


@dataclass
class Bench:
    """What the steps hand on."""

    film: Film
    windows: np.ndarray  # (F,) which still stretch a frame of the film belongs to
    turn: Turn
    rod: wood.Rod
    clean: Bare | None = None
    shift: dict[str, np.ndarray] | None = None


def dressed(job: Job) -> Assets:
    p, assets = job.params, job.load("assets")
    if p["thing"] not in [a.id for a in assets.items]:
        raise Refused("no_such_thing", f"the assets have no {p['thing']!r}")
    began = time.perf_counter()

    def lap(step: str) -> None:
        nonlocal began
        now = time.perf_counter()
        job.notes.setdefault("spent_s", {})[step] = round(now - began, 1)
        began = now

    bench = _start(job, assets)
    lap("read")
    if p["tape"]:
        _measure_turn(job, bench, assets)
        lap("turn")
    _measure_wood(job, bench, assets)
    lap("wood")
    surface = _surface(job, bench)
    lap("tape")
    bench.shift["wood"] = wood.beside(bench.film, bench.turn, bench.rod, bench.windows, bench.shift.get("tape"))
    texture = bake.bake(bench.film, bench.turn, surface, bench.clean, bench.shift)
    lap("bake")
    if p["check"]:
        job.note(**score(job.load("clip"), job.load("masks"), p["thing"], bench.film, bench.turn, surface, texture,
                         **p["check"]))  # fmt: skip
        lap("check")
    return _saved(job, assets, bench, surface, texture)


def _start(job: Job, assets: Assets) -> Bench:
    """The film, and the turn and the wood as the poses and the asset say."""
    clip, masks, camera, poses, p = (*(job.load(k) for k in ("clip", "masks", "camera", "poses")), job.params)
    if p["thing"] not in poses.pos:
        raise Refused("no_pose", f"{p['thing']} has no poses")
    windows = p["still"] or [[0, len(clip)]]
    frames = np.arange(windows[0][0], min(windows[-1][1], len(clip)), p["step"])
    group = np.full(len(frames), -1)
    for k, (first, end) in enumerate(windows):
        group[(frames >= first) & (frames < end)] = k
    top = _disc(assets, p["disc"])
    turn = from_poses(poses, p["thing"], top)
    body = mesh.read_obj(assets.visual_path(p["thing"]))
    now = float(np.median(poses.t[np.isfinite(poses.pos[p["thing"]]).all(1)]))
    pos, quat = poses.at(p["thing"], now)
    corners = turn.inside(body.vertices @ geom.quat_to_mat(quat).T + pos, now)
    far = corners[np.argsort(-np.hypot(corners[:, 0], corners[:, 1]))[:4]].mean(0)
    middle = corners[:, :2] - corners[:, :2].mean(0)
    way = np.linalg.svd(middle, full_matrices=False)[2][0]
    way *= np.sign(way @ far[:2])
    ahead = float(np.arctan2(way[1], way[0]))
    turn = replace(turn, angle=turn.angle + ahead)
    body = replace(body, vertices=rotated(corners, -ahead))
    ends = [max(q[0] for q in strip["outline"]) * MM for strip in p["tape"]]
    start = max([body.vertices[:, 0].min(), *(e + 1.5e-3 for e in ends)])
    rounding = None if p["rounding_mm"] is None else p["rounding_mm"] * MM
    rod = wood.from_mesh(body, start, 6e-3, rounding)
    side = body.vertices[:, 1].mean()
    end = rod.x[-1] + wood.BEYOND
    tips = np.array([[end, side, 0.0], [end, side, corners[:, 2].max()]])
    ring = np.linspace(0, 2 * np.pi, 60)
    rim = np.stack([np.cos(ring), np.sin(ring), 0 * ring], 1) * (top.radius if p["tape"] else 0)
    places = [turn.world(tips, clip.t[frames][:, None]).reshape(-1, 3), turn.world(rim, 0.0)]
    seen = film(clip, camera, masks, p["thing"], frames, np.concatenate(places)).part(group >= 0)
    return Bench(seen, group[group >= 0], turn, rod, shift={})


def _disc(assets: Assets, name: str) -> Lid:
    if name not in [a.id for a in assets.items]:
        raise Refused("no_disc", f"the assets have no background object {name!r} for the thing to lie on")
    return lid(mesh.read_obj(assets.visual_path(name)))


def _pieces(job: Job) -> list[Patch]:
    """Wood beside the stick, as the recipe has it, with its outer cut end."""
    out = []
    for piece in job.params["pieces"]:
        x = np.linspace(*piece["along"], 6) * MM
        numbers = [tape.value(piece[k], x / MM) * MM for k in ("y", "z", "width", "height")]
        rod = wood.Rod(x, *numbers, rounding=piece.get("rounding", 0.4) * MM)
        skin = rod.patch(x[0], x[-1], piece["name"])
        out += [skin, wood.cap(skin, -1, f"{piece['name']}_end")]
    return out


def _strips(job: Job, bench: Bench, stick: Patch, move: np.ndarray | None = None) -> list[Patch]:
    """In the order of the recipe: each one lies over the wood and over those before it."""
    laid = [stick, *_pieces(job)]
    for k, strip in enumerate(job.params["tape"]):
        patch = tape.sheet(strip, bench.rod, np.zeros(3) if move is None else move)
        laid.append(tape.draped(tape.crumpled(patch, job.params["creases_mm"], job.seed + k), laid))
    return laid[-len(job.params["tape"]) :] if job.params["tape"] else []


def _hider(job: Job, bench: Bench):
    skin = bench.rod.patch(bench.rod.x[0], bench.rod.x[-1], "stick")
    return bake.hider(bench.film, bake.cloud([*_strips(job, bench, skin), *_pieces(job), skin], least=RAISED))


def _measure_turn(job: Job, bench: Bench, assets: Assets) -> None:
    radius = _disc(assets, job.params["disc"]).radius
    bench.clean = bare(bench.film, bench.turn, radius)
    began, reach = bench.turn, min(_reach(job) + 4e-3, 0.9 * radius)
    bench.turn, bench.shift["tape"], numbers = refine(bench.film, began, bench.clean, _hider(job, bench), reach)
    job.note(**numbers, axis_moved_mm=[round(float(bench.turn.x - began.x) / MM, 2),
                                       round(float(bench.turn.y - began.y) / MM, 2)])  # fmt: skip


def _measure_wood(job: Job, bench: Bench, assets: Assets) -> None:
    """The rod and a better turn; then the x axis is laid along the bare wood next to the tape."""
    disc = bench.shift.get("tape")
    rests = _disc(assets, job.params["disc"]).radius if job.params["rests"] else 0.0
    turn, rod, numbers = wood.fit(bench.film, bench.turn, bench.rod, bench.windows, disc, _reach(job), rests)
    ahead = wood.heading(rod)
    bench.rod, bench.turn = wood.turned(rod, ahead), replace(turn, angle=turn.angle + ahead)
    job.note(**numbers, axis_mm=[round(float(turn.x) / MM, 2), round(float(turn.y) / MM, 2)],
             deg_per_s=round(float(np.degrees(turn.rate)), 3))  # fmt: skip


def _reach(job: Job) -> float:
    """m from the axis to the outermost point of the tape."""
    corners = [np.asarray(s["outline"], float) for s in job.params["tape"]]
    return float(np.linalg.norm(np.concatenate(corners), axis=1).max()) * MM if corners else 0.0


def _surface(job: Job, bench: Bench) -> Surface:
    """All patches, with the tape's outline moved onto the one the frames show."""
    stick = bench.rod.patch(bench.rod.x[0] - (UNDER if job.params["tape"] else 0), bench.rod.x[-1], "stick")
    patches = [stick, wood.cap(stick, -1, "stick_end"), *_pieces(job)]
    if not job.params["tape"]:
        patches.append(wood.cap(stick, 0, "stick_start"))
    else:
        corners = np.concatenate([np.asarray(s["outline"], float) for s in job.params["tape"]])
        low, high = corners.min(0) - 4, corners.max(0) + 4
        hidden = _hider(job, bench)
        bench.shift["tape"] = beside(bench.film, bench.turn, bench.clean, hidden, _reach(job))
        view = tape.above(bench.film, bench.turn, bench.clean, hidden, low, high, bench.shift["tape"])
        np.savez(job.scratch / "above.npz", low=view.low, ratio=view.ratio, count=view.count)
        move, off = tape.aligned(job.params["tape"], view)
        patches += _strips(job, bench, stick, move)
        job.note(outline_moved_mm=np.round(move[:2], 2).tolist(), outline_turned_deg=round(float(np.degrees(move[2])), 2),
                 outline_off_mm=round(off, 2))  # fmt: skip
    return Surface(patches).pack(job.params["per_mm"] / MM)


def _saved(job: Job, assets: Assets, bench: Bench, surface: Surface, texture: np.ndarray) -> Assets:
    """The input assets with new files for the thing, in its own frame."""
    thing, poses = job.params["thing"], job.load("poses")
    points = np.concatenate([p.points.reshape(-1, 3)[::97] for p in surface.patches])
    angle, shift, off = carried(bench.film, bench.turn, poses, thing, points)
    folder = job.scratch / "meshes"
    shutil.copytree(Path(assets.meshes), folder, dirs_exist_ok=True)
    look, picture = f"{thing}_look.obj", f"{thing}_look.png"
    placed = [replace(p, points=rotated(p.points, angle) + shift) for p in surface.patches]
    write_obj(folder / look, Surface(placed, surface.texture))
    media.write_image(folder / picture, np.clip(np.round(texture), 0, 255).astype(np.uint8))
    items = [replace(a, visual=look, texture=picture) if a.id == thing else a for a in assets.items]
    some = np.linspace(0, len(off) - 1, 7).astype(int)
    job.note(faces=len(surface.triangles()[0]), texture_px=list(surface.texture),
             poses_off_px={f"frame_{bench.film.frames[i]}": round(float(off[i]), 1) for i in some})  # fmt: skip
    return replace(assets, items=items, meshes=folder)
