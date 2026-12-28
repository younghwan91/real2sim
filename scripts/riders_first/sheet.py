"""Is the plume in the front window brighter than a white sheet at its place would be? And does the light that the grid lets through agree with rays
against every triangle of the car and its riders? python sheet.py GIVEN OUT"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from real2sim.contract import Appearance, Camera, Course, Skin, Structure, geom
from real2sim.debris import haze as H
from real2sim.debris import smoke as S
from real2sim.debris.numbers import Smoke

OPENED = ["doorfrontwindow", "doorwindowfrontleft"]
WHERE = {
    "front window": (830, 360, 1010, 480),
    "over the roof": (900, 230, 1100, 330),
    "hall ahead": (1100, 300, 1250, 420),
}
WHEN = (0.069, 0.0992, 0.1292)
WHITE = 0.9


def hit(origin, ways, a, ab, ac):
    """(R,) bool: whether anything of the triangles lies on the way, from 1 cm on to its end."""
    out = np.zeros(len(ways), bool)
    for k, way in enumerate(ways):
        p = np.cross(way, ac)
        det = (ab * p).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = origin[k] - a
        u = (s * p).sum(1) * inv
        q = np.cross(s, ab)
        v, t = (q @ way) * inv, (ac * q).sum(1) * inv
        far = 0.01 / np.linalg.norm(way)
        out[k] = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > far) & (t < 1)).any()
    return out


def sheet(normal, free, power, to_lamp):
    """(N,) what a white sheet gives off that looks along `normal` (N, 3)."""
    return WHITE / np.pi * (power * free * np.maximum((to_lamp * normal[:, None]).sum(-1), 0)).sum(1)


def main() -> None:
    given, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    n, ride, look = Smoke(), Course.load(given / "ride"), Appearance.load(given / "look-right")
    if not (ride.settings.get("vents") or {}).get("driver", {}).get("gas_kg"):
        ride.settings["vents"] = json.loads((Path(__file__).parent / "vents.json").read_text())
    car, course, riders, camera = (
        Structure.load(given / "structure"),
        Course.load(given / "course"),
        Skin.load(given / "riders"),
        Camera.load(given / "right"),
    )
    kept, solids, lit, seen, depths = [], {}, S.lit, S.seen, H.Eye.depth
    count = {"n": 0}

    def keep_lit(grid, R, shift, solid, *rest):
        solids["now"] = solid.copy()
        return lit(grid, R, shift, solid, *rest)

    begins = min(row["ms"][int(np.argmax(np.array(row["kg_s"]) > 0))] for row in ride.settings["vents"].values()) / 1e3
    end = float(min(course.t[-1], ride.t[-1]))
    times = np.unique(np.r_[np.arange(begins, min(S.SOON, end), 0.001), np.arange(S.SOON, end, S.LATER), end])
    wanted = {int(np.argmin(np.abs(times - t))) for t in WHEN}

    def keep_seen(eye, grid, R, shift, smoke, light, m2_g, depth):
        k = count["n"]
        count["n"] += 1
        if k in wanted:
            kept.append((float(times[k]), eye, grid, R, shift, smoke.copy(), light.copy(), solids["now"], depth.copy()))
            return seen(eye, grid, R, shift, smoke, light, m2_g, depth)
        return np.zeros((*eye.fine, 4), np.float32)

    # What is not wanted is not drawn either
    H.Eye.depth = lambda self, places: depths(self, places) if count["n"] in wanted else np.zeros((4, 4))
    S.lit, S.seen = keep_lit, keep_seen
    began = time.perf_counter()
    S.smoky(car, course, riders, ride, camera, look.lights, look.textures, OPENED, n)
    print("smoke", round(time.perf_counter() - began), "s", flush=True)
    parts = [
        p
        for lamp in look.lights
        if lamp.kind == "area"
        for p in ((lamp, *its) for its in H._parts(lamp, look.textures))
    ]
    there = np.array([not any(re.fullmatch(its, p.name) for its in OPENED) and p.look != "glass" for p in car.parts])
    shells = car.shells[there[car.shell_part]]
    faces = np.concatenate([shells[:, [0, 1, 2]], shells[shells[:, 2] != shells[:, 3]][:, [0, 2, 3]]])
    chance, rows = np.random.default_rng(1), []
    for t, eye, grid, R, shift, smoke, light, solid, depth in kept:
        x = course.nodes(t).astype(np.float32)
        y = ride.nodes(t).astype(np.float32)
        tri = np.concatenate([x[faces], y[riders.faces]])
        a, ab, ac = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        eye_at, steps = eye.T[:3, 3], np.arange(3.0, 10.0, 0.01)
        for name, (x0, y0, x1, y1) in WHERE.items():
            v, u = np.indices(eye.rough)
            px = np.stack([eye.box[0] + (u + 0.5) * H.ROUGH, eye.box[1] + (v + 0.5) * H.ROUGH], -1)
            its = np.argwhere((px[..., 0] > x0) & (px[..., 0] < x1) & (px[..., 1] > y0) & (px[..., 1] < y1))
            found = []
            for r, c in its[chance.permutation(len(its))[:400]]:
                stop = depth[int(px[r, c, 1]) - eye.box[1], int(px[r, c, 0]) - eye.box[0]]
                ways = steps[steps < min(stop, 1e9)]
                if not len(ways):
                    continue
                p = eye_at + ways[:, None] * eye.ways[r, c]
                at = (((p - shift) @ R - grid.low) / grid.cell - 0.5).T
                thick = (
                    ndimage.map_coordinates(smoke, at, order=1, cval=0.0)
                    * n.m2_g
                    * 0.01
                    * np.linalg.norm(eye.ways[r, c])
                )
                clear = np.exp(-np.r_[0, np.cumsum(thick)])
                share = clear[:-1] - clear[1:]
                if share.sum() > 0.15:
                    found.append(
                        (
                            share.sum(),
                            (share[:, None] * p).sum(0) / share.sum(),
                            float(
                                np.sqrt(
                                    (share * ((ways - (share * ways).sum() / share.sum()) ** 2)).sum() / share.sum()
                                )
                            ),
                        )
                    )
            found = sorted(found, key=lambda its: -its[0])[:: max(1, len(found) // 12)][:12]
            if not found:
                print(f"{1e3 * t:.0f} ms, {name}: nothing covers more than 15 %", flush=True)
                continue
            places = np.array([its[1] for its in found])
            rays = np.array([place - p for p in places for _, place, _, _ in parts])
            free = ~hit(np.repeat(places, len(parts), 0), rays, a, ab, ac).reshape(len(places), len(parts))
            grids = np.stack([H._free(grid, R, shift, solid, places, place) for _, place, _, _ in parts], 1) > 0
            power, turns, to_lamp = (
                np.zeros((len(places), len(parts))),
                np.zeros((len(places), len(parts))),
                np.zeros((len(places), len(parts), 3)),
            )
            to_eye = eye_at - places
            to_eye /= np.linalg.norm(to_eye, axis=1, keepdims=True)
            for k, (lamp, place, radiance, area) in enumerate(parts):
                way = places - place
                far = np.linalg.norm(way, axis=1)
                way /= far[:, None]
                down = np.maximum(way @ -geom.quat_to_mat(np.asarray(lamp.quat, float))[:, 2], 0)
                power[:, k] = down * area / far**2 * radiance.mean()
                turns[:, k] = (1 - n.ahead**2) / (
                    4 * np.pi * (1 + n.ahead**2 - 2 * n.ahead * (way * to_eye).sum(1)) ** 1.5
                )
                to_lamp[:, k] = -way
            glows = {
                how: (power * turns * np.maximum(f, n.thrown_back)).sum(1)
                for how, f in (("grid", grids), ("rays", free))
            }
            best = to_lamp[np.arange(len(places)), (power * free).argmax(1)]
            own = (places - shift) @ R
            for k, (cover, _, deep) in enumerate(found):
                row = {
                    "ms": round(1e3 * t), "where": name, "cover": round(float(cover), 2), "car": own[k].round(2).tolist(), "deep_m": round(deep, 2),
                    "plume_grid": round(float(cover * glows["grid"][k]), 3), "plume_rays": round(float(cover * glows["rays"][k]), 3),
                    "sheet_to_camera": round(float(sheet(to_eye, free, power, to_lamp)[k]), 3), "sheet_to_lamp": round(float(sheet(best, free, power, to_lamp)[k]), 3), "sheet_behind": round(float(sheet(-to_eye, free, power, to_lamp)[k]), 3),
                    "lamps_grid": round(float((power * grids)[k].sum() / power[k].sum()), 2), "lamps_rays": round(float((power * free)[k].sum() / power[k].sum()), 2),
                }  # fmt: skip
                rows.append(row)
                print(json.dumps(row), flush=True)
        np.savez_compressed(
            out / f"at-{round(1e3 * t)}.npz",
            smoke=smoke.astype(np.float16),
            light=light.astype(np.float16),
            solid=solid,
            R=R,
            shift=shift,
            low=grid.low,
            cell=grid.cell,
            t=t,
        )
    (out / "rows.json").write_text(json.dumps(rows))
    print("all", round(time.perf_counter() - began), "s", flush=True)


if __name__ == "__main__":
    main()
