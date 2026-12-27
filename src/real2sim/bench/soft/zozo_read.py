"""What a run of `zozo_press` says: the force on the weight and the folds beside it.

    python -m real2sim.bench.soft.zozo_read run.npz pillow.npz

The solver gives out places and no contact forces. The force on the weight is still in them: it is what the filling pushes up through a level
between table and foot less what the cover pulls down through it. With a weight function w(z) that is 0 near the table and 1 near the foot the
sum of w times the upright elastic force and the load of every node is just that, because inner contacts push both ways at one height. Three
different levels have to agree. Before the touch the sum should be 0: what is left there (up to 2 N) is what the few Newton steps leave over, and
is taken off.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .truth import lame
from .zozo_press import GRAVITY

LEVELS = ((0.02, 0.45), (0.1, 0.6), (0.2, 0.8))  # shares of the foot's height between which w goes from 0 to 1
RINGS = (0.09, 0.11, 0.13, 0.15)  # m round the weight
SECTORS = {"left": (125, 200), "right": (-20, 55)}  # degrees, 0 to the right, 90 away from the camera


def rest_of(places: np.ndarray, elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse edge matrices of cells or triangles without load, and their volumes or areas. A triangle's frame lies along its first edge."""
    corners = places[elements]
    edges = corners[:, 1:] - corners[:, :1]
    if elements.shape[1] == 4:
        edges = edges.transpose(0, 2, 1)
        return np.linalg.inv(edges), np.abs(np.linalg.det(edges)) / 6
    a, b = edges[:, 0], edges[:, 1]
    first = a / np.linalg.norm(a, axis=1, keepdims=True)
    normal = np.cross(a, b)
    size = np.linalg.norm(normal, axis=1)
    second = np.cross(normal / size[:, None], first)
    flat = np.stack([np.stack([(e * first).sum(1), (e * second).sum(1)], 1) for e in (a, b)], 2)
    return np.linalg.inv(flat), size / 2


def stretch_of(x: np.ndarray, elements: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    corners = x[elements]
    return (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ inverse


def on_nodes(count: int, elements: np.ndarray, inverse: np.ndarray, size: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """(count, 3) N: the elastic force on every node from the first Piola-Kirchhoff stress (a sheet's: N/m) of every element."""
    push = -size[:, None, None] * (stress @ inverse.transpose(0, 2, 1))
    force = np.zeros((count, 3))
    for k in range(push.shape[2]):
        for axis in range(3):
            force[:, axis] += np.bincount(elements[:, k + 1], push[:, axis, k], count)
            force[:, axis] -= np.bincount(elements[:, 0], push[:, axis, k], count)
    return force


def stress_log(stretch: np.ndarray, mu: np.ndarray, la: np.ndarray, end: float = 0.05) -> np.ndarray:
    """W = mu/2 (I2 - 3) - mu ln J + la/2 ln^2 J, with the logarithm of each main stretch going on as a parabola below `end`, as in the solver."""
    u, s, v = np.linalg.svd(stretch)
    turned_over = np.linalg.det(u @ v) < 0
    s[turned_over, 2] *= -1
    u[turned_over, :, 2] *= -1
    log = np.where(s > end, np.log(np.maximum(s, end)), np.log(end) + (s - end) / end - ((s - end) / end) ** 2 / 2)
    slope = np.where(s > end, 1 / np.maximum(s, end), (2 - s / end) / end)
    main = mu[:, None] * (s - slope) + la[:, None] * log.sum(1, keepdims=True) * slope
    return (u * main[:, None]) @ v


def stress_woven(stretch: np.ndarray, flat: np.ndarray, faces: np.ndarray, warp: float, shear: float) -> np.ndarray:
    """N/m: `warp` along each of two yarns that lie along x and y of the cut, `shear` between them (Baraff and Witkin 1998)."""
    e, g = flat[faces[:, 1]] - flat[faces[:, 0]], flat[faces[:, 2]] - flat[faces[:, 0]]
    e = np.where((e[:, 0] * g[:, 1] < e[:, 1] * g[:, 0])[:, None], e * [-1, 1], e)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    yarns = np.stack(
        [np.stack([e[:, 0], e[:, 1]], 1), np.stack([-e[:, 1], e[:, 0]], 1)], 1
    )  # in the triangle's own frame
    both = stretch @ yarns
    u, v = both[:, :, 0], both[:, :, 1]
    long_u, long_v = np.linalg.norm(u, axis=1, keepdims=True), np.linalg.norm(v, axis=1, keepdims=True)
    slant = shear * (u * v).sum(1, keepdims=True)
    along = np.stack([warp * u * (1 - 1 / long_u) + slant * v, warp * v * (1 - 1 / long_v) + slant * u], 2)
    return along @ yarns.transpose(0, 2, 1)


def on_the_weight(run: dict, pillow: dict, frames: list[float], still: float = 86.0) -> np.ndarray:
    """(frames, levels) N, upwards: only for the logarithmic law and the woven cover."""
    o, cells, faces = json.loads(str(run["settings"])), pillow["cells"], pillow["faces"]
    if o["law"] != "log" or not o["warp"]:
        raise ValueError("this reads the logarithmic law and the woven cover only")
    sag = pillow["sag_loose" if o["loose"] < 1 else "sag"] * o["density"] * GRAVITY / o["young"]
    inverse, volume = rest_of(pillow["filling"] - sag, cells)
    flat_inverse, area = rest_of(pillow["cut"], faces)
    young = o["young"] * (1 + (o["loose"] - 1) * pillow["loose"][cells].mean(1))
    mu, la = lame(young, o["poisson"])
    load = np.bincount(cells.ravel(), np.repeat(volume / 4, 4), len(sag)) * o["density"] * GRAVITY
    cloth_load = np.bincount(faces.ravel(), np.repeat(area / 3, 3), len(pillow["cut"])) * o["area"] * GRAVITY
    sole = pillow["weight"][:, 2].min()
    out = []
    for frame in [still, *frames]:
        i = int(np.argmin(np.abs(run["frame"] - frame)))
        x, y = run["cover"][i].astype(float), run["filling"][i].astype(float)
        push = on_nodes(len(y), cells, inverse, volume, stress_log(stretch_of(y, cells, inverse), mu, la))[:, 2]
        stress = stress_woven(stretch_of(x, faces, flat_inverse), pillow["flat"], faces, o["warp"], o["shear"])
        pull = on_nodes(len(x), faces, flat_inverse, area, stress)[:, 2]
        foot = np.interp(run["frame"][i], run["way_frame"], run["way_pos"][:, 2]) + sole
        row = []
        for low, high in LEVELS:
            share_y, share_x = (np.clip((z / foot - low) / (high - low), 0, 1) for z in (y[:, 2], x[:, 2]))
            weight_y, weight_x = share_y**2 * (3 - 2 * share_y), share_x**2 * (3 - 2 * share_x)
            row.append((weight_y * (push - load)).sum() + (weight_x * (pull - cloth_load)).sum())
        out.append(row)
    return np.array(out[1:]) - np.array(out[0])


def folds(cloth: np.ndarray, centre: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Ridges higher than 1 mm on rings round the weight, left and right behind it: how many, mm between them, their height in mm; means over
    the rings. `cloth`: nodes of the upper sheet."""
    height, found = LinearNDInterpolator(cloth[:, :2], cloth[:, 2]), {}
    for name, (low, high) in SECTORS.items():
        rows = []
        for radius in RINGS:
            angle = np.radians(np.linspace(low, high, int(np.radians(high - low) * radius / 0.001)))
            z = 1e3 * height(centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle))
            z = z[np.isfinite(z)]
            if len(z) < 40:
                continue
            fine = gaussian_filter1d(z - gaussian_filter1d(z, 28, mode="nearest"), 2)
            peaks, about = find_peaks(fine, prominence=1.0)
            apart = float(np.diff(peaks).mean()) if len(peaks) > 1 else np.nan
            rows.append((len(peaks), apart, float(np.median(about["prominences"])) if len(peaks) else 0.0))
        seen = np.ma.masked_invalid(np.array(rows or [(0, np.nan, 0.0)]))
        found[name] = tuple(float(v) for v in seen.mean(0).filled(np.nan))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("pillow", type=Path)
    parser.add_argument("--frames", type=float, nargs="+", default=[104, 112, 120, 129])
    given = parser.parse_args()
    run, pillow = dict(np.load(given.run)), dict(np.load(given.pillow))
    print(str(run["note"]))
    upper = pillow["side"] >= 0
    for frame, force in zip(given.frames, on_the_weight(run, pillow, given.frames), strict=True):
        i = int(np.argmin(np.abs(run["frame"] - frame)))
        centre = [np.interp(frame, run["way_frame"], run["way_pos"][:, k]) for k in range(2)]
        seen = folds(run["cover"][i][upper].astype(float), np.array(centre))
        said = ", ".join(
            f"{side} {n:.1f} folds {'-' if np.isnan(apart) else round(apart)} mm apart, {high:.1f} high"
            for side, (n, apart, high) in seen.items()
        )
        print(f"frame {frame:g}: {force.mean():.1f} N (levels {np.ptp(force):.1f} apart); {said}")


if __name__ == "__main__":
    main()
