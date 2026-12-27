"""A sheet that a hand holds over something, as things of a scene: read from the frames before it touches anything, and from no others."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Assets, Camera, Clip, Poses, Refused, geom, media, mesh
from . import holder, outline, photo, pose, shape

CHUNK = 8  # pictures in full size that are in memory at a time
LONG = 0.3  # m, of the bar that stands for the holder
# m and rad, 1-sigma: sideways, up, along the view; about the axes across, up and along the view. The error along the view is that of
# the thing below, on which the distance hangs.
ERROR = np.array([3e-4, 3e-4, 0.02, np.radians(1.5), np.radians(1.5), np.radians(0.2)])


def found(
    clip: Clip, camera: Camera, assets: Assets, poses: Poses, folder: Path, p: dict[str, Any]
) -> tuple[Assets, Poses, dict[str, Any]]:
    """`p`: the params of `sheet.place`. The things of the scene with the sheet and its holder beside them, and their places."""
    first, last, flat_until = 0, int(p["last"]), int(p["flat_until"])
    moving = np.flatnonzero(np.arange(len(clip)) > p["still_until"])
    until = max(last, int(np.ceil(p["touch"])))
    frames = [first, *moving[moving <= until].tolist()]
    info = media.probe(clip.video)
    size, scale = (info["width"], info["height"]), info["width"] / clip.size[0]
    outlines, looks, colour = _seen(clip, frames, size, scale, p)
    traced = {k: o for k, o in outlines.items() if k <= flat_until}
    readout = (p["readout_s"] if p["readout_s"] is not None else clip.readout_s) or 0.0

    below = assets.get(p["below"])
    lies = poses.pos[below.id][first], poses.quat[below.id][first]
    ground = mesh.read_obj(assets.visual_path(below.id)).moved(*lies)
    hangs = pose.solve(traced, camera, 1.0, readout * clip.fps)
    x0, y0, x1, y1 = p["holder"]
    middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    moved = holder.follow(looks, tuple(round(v * scale) for v in p["holder"]))
    numbers, way = np.array(list(moved)), np.array(list(moved.values()))
    pixels, turns = way[:, :2] / scale, way[:, 2]
    then = np.array([np.interp(p["touch"], numbers, x) for x in pixels.T])
    still = outlines[first]
    centre, seen = pose.centre(still), np.isfinite(still.lower)
    side = np.stack([still.cols, still.lower], 1)[seen][:: max(1, seen.sum() // 25)]
    distance = holder.distance_at_touch(side, hangs.normal, centre, then, middle, ground, camera)

    made = shape.flat(still, hangs.normal, distance, tuple(p["jaws"]), camera, p["cell_m"], p["fine_m"])
    meshes = folder / "meshes"
    shutil.copytree(assets.meshes, meshes)
    paper = shape.sheet("sheet", made, p["thickness_m"], p["material"], p["surface"], "tongs", meshes)
    wide = distance * np.ptp(p["jaws"][:2]) / camera.K[0, 0]
    turn = geom.quat_to_mat(made.quat)
    jaws, axis = made.pos + turn @ [made.grip[0], 0, made.grip[1]], _axis(p["axis"], distance, camera)
    more = float(((jaws - made.pos - made.nodes[made.held] @ turn.T) @ axis).max())
    bar = shape.holder("tongs", wide, 0.01, LONG, more, "plastic", meshes)
    grip = jaws + axis * LONG / 2, geom.up_to(axis)
    media.write_image(
        meshes / "sheet.png", photo.on_sheet(_whole(clip, first, size), made, camera, scale, p["holder"], colour)
    )
    skin = _holder_skin(clip, looks, colour, size, scale, camera, grip, moved, p, meshes)
    mesh.write_obj(meshes / bar.visual, skin)
    paper, bar = (dataclasses.replace(a, texture=f"{a.id}.png") for a in (paper, bar))
    which, weights = mesh.hang(made.skin.vertices, made.nodes)
    out = dataclasses.replace(
        assets, items=[*assets.items, paper, bar], meshes=meshes,
        nodes=assets.nodes | {"sheet": made.nodes}, cells=assets.cells | {"sheet": made.cells},
        follow_nodes=assets.follow_nodes | {"sheet": which}, follow_weights=assets.follow_weights | {"sheet": weights},
    )  # fmt: skip

    used = numbers <= last
    way = holder.ways(pixels[used], middle, distance, camera)
    turned = np.array([holder.turned(a, camera) for a in turns[used]])
    # Which of the frames read belongs to every row of the poses, -1 after the last one; between the first two stands the still picture.
    rows = np.where(poses.frames <= last, np.searchsorted(numbers[used], poses.frames, side="right") - 1, -1)
    places = {"sheet": (made.pos, made.quat), "tongs": grip}
    # Everything the holder carries turns with it about the middle of its box.
    pivot = camera.T()[:3, 3] + distance * holder.rays(middle, camera)
    posed = _posed(poses, places, rows, way, turned, pivot, camera)
    notes = {
        "tilt_deg": np.degrees(hangs.tilt), "tilt_sigma_deg": np.degrees(hangs.sigma[0]),
        "turn_deg": np.degrees(hangs.turn), "turn_sigma_deg": np.degrees(hangs.sigma[1]), "outline_off": hangs.residual_px,
        "distance_m": distance, **{f"{side}_mm": 1e3 * long for side, long in made.sides.items()},
        "nodes": len(made.nodes), "held": len(made.held), "read_until": until,
    }  # fmt: skip
    return out, posed, {k: round(float(v), 4) for k, v in notes.items()}


def _seen(
    clip: Clip, frames: list[int], size: tuple[int, int], scale: float, p: dict[str, Any]
) -> tuple[dict[int, outline.Outline], dict[int, np.ndarray], np.ndarray]:
    """The outline of the sheet and the upper half of the picture in these frames, both in full size; and the colour of the sheet."""
    x, y = (round(v * scale) for v in p["colour_at"])
    outlines, looks, colour = {}, {}, None
    parts = [frames[:1], *(frames[k : k + CHUNK] for k in range(1, len(frames), CHUNK))]
    for part in parts:
        for k, picture in zip(part, clip.read(part[0], part[-1] + 1, size=size)):
            colour = np.median(picture[y - 8 : y + 8, x - 8 : x + 8].reshape(-1, 3), 0) if colour is None else colour
            looks[k] = picture[: size[1] // 2].copy()
            if k <= p["flat_until"]:
                sheet = outline.cover(picture, colour)
                hidden = p["holder"][0] - 4, p["holder"][2] + 4
                outlines[k] = outline.trace(picture, sheet, scale, hidden)
    return outlines, looks, colour


def _whole(clip: Clip, frame: int, size: tuple[int, int]) -> np.ndarray:
    return clip.read(frame, frame + 1, size=size)[0]


def _holder_skin(
    clip: Clip, looks: dict[int, np.ndarray], colour: np.ndarray, size: tuple[int, int], scale: float, camera: Camera,
    grip: tuple[np.ndarray, np.ndarray], moved: dict[int, np.ndarray], p: dict[str, Any], meshes: Path,
) -> mesh.Mesh:  # fmt: skip
    """What is drawn of the holder. Its photograph goes to `meshes`."""
    lower, wide = np.array(p["axis"][0], float), p["holder"][2] - p["holder"][0]
    if p["handle"] == "bar":
        frame = int(p["last"])
        picture, tip, larger = looks[frame], lower + moved[frame][:2] / scale, 1.0
    elif p["handle"] == "film" and p["handle_at"]:
        later = p["handle_at"]
        picture, tip, larger = _whole(clip, int(later["frame"]), size), np.array(later["tip"], float), later["size"]
    else:
        raise Refused("which_handle", "`handle` is bar, or film together with `handle_at`: frame, tip and size")
    ends, uv, image = photo.cut_out(picture, tip, colour, camera, scale, wide, p["handle"] == "bar")
    media.write_image(meshes / "tongs.png", image)
    return photo.standing(ends, uv, *grip, LONG, camera, lower, 1 / larger)


def _axis(points: list[list[float]], distance: float, camera: Camera) -> np.ndarray:
    """(3,) the direction of a bar that is seen from the first to the second pixel and does not lean along the view."""
    low, high = holder.rays(np.asarray(points, float), camera) * distance
    high = high * low[1] / high[1]
    return (high - low) / np.linalg.norm(high - low)


def _posed(
    poses: Poses,
    places: dict[str, tuple[np.ndarray, np.ndarray]],
    rows: np.ndarray,
    way: np.ndarray,
    turned: np.ndarray,
    pivot: np.ndarray,
    camera: Camera,
) -> Poses:
    """`poses` with these `places` of the still picture beside them, moved by `way` (F, 3) and `turned` (F, 4) about the `pivot`."""
    if len(poses.frames) < 2 or rows.max() < len(way) - 1:
        raise Refused(
            "other_frames", "the poses of the other things do not cover the frames in which the sheet is let down"
        )
    seen, table = rows >= 0, {name: dict(getattr(poses, name)) for name in ("pos", "quat", "info", "state")}
    view = camera.T()[:3, :3]
    axes = np.stack([view[:, 0], -view[:, 1], view[:, 2]], 1)  # sideways, up in the picture, along the view
    for name, (pos, quat) in places.items():
        moved, turns = np.full((len(rows), 3), np.nan), np.full((len(rows), 4), np.nan)
        spin = geom.quat_to_mat(turned[rows[seen]])
        moved[seen] = pivot + way[rows[seen]] + spin @ (pos - pivot)
        turns[seen] = geom.quat_mul(turned[rows[seen]], quat)
        whole = np.kron(np.eye(2), axes)
        sure = whole @ np.diag(1 / ERROR**2) @ whole.T
        table["pos"][name], table["quat"][name] = moved, turns
        table["info"][name] = np.where(seen[:, None, None], sure, 0.0)
        table["state"][name] = np.where(seen, 0, 1)
    return dataclasses.replace(poses, **table)
