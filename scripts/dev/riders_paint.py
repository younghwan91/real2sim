"""The paints of the riders, read off the film before the first touch as `car.look.paint` reads those of the car. For the trial branch.

    riders_paint.py GIVEN OUT       GIVEN is the artifact `given` of a film run with riders

They are drawn under the lamps of the hall twice, once all of white chalk and once black with their own gloss; what the film shows is the gloss plus
the light on the chalk times the colour of the paint. OUT gets `colors.json`, and window-*.png:
the film beside the drawing in these colours, 11 ms before the touch and 49 ms after it.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from real2sim.car.look import Worn
from real2sim.contract import Appearance, Camera, Course, Impact, Material, Rollout, Skin, geom
from real2sim.contract.look import blur, finish, lens
from real2sim.core import clips
from real2sim.render import crash
from real2sim.riders.paint import PAINTS

BEFORE, SHOWN = (10,), (10, 70)  # pictures that are measured, and that are drawn in the end
SAMPLES, EDGE, FEW = 64, 2, 30
CHALK = Material([0.5] * 3, roughness=1.0, ior=1.0)


def main(given: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    camera, impact, look = (
        Camera.load(given / "right"),
        Impact.load(given / "impact"),
        Appearance.load(given / "look-right"),
    )
    course, dummies, ride = Course.load(given / "course"), Skin.load(given / "riders"), Course.load(given / "ride")
    loose = Rollout.load(given / "loose") if (given / "loose").exists() else None
    worn, sitting = Worn(Skin.load(given / "skin"), course, loose), Worn(dummies, ride)
    floor, p = crash.floor_paint(worn, impact, camera, look, samples=32), look.camera
    groups = dummies.groups
    film = frames("films/v05677C013.avi", max(SHOWN) + 1)

    def window(n: int) -> tuple[int, int, int, int]:
        at, _ = camera.project(sitting.surface(float(impact.since(camera.t[n]))).astype(float))
        x0, y0, x1, y1 = *np.floor(at.min(0) - 40), *np.ceil(at.max(0) + 40)
        return max(int(x0), 0), max(int(y0), 0), min(int(x1), 1536), min(int(y1), 1024)

    def drawn(n: int, materials: dict, samples: int = SAMPLES, **more: object):
        crash._crop = lambda *_, **__: window(n)
        changed = replace(look, materials=look.materials | materials, **more)
        t = float(impact.since(camera.t[n]))
        return crash.crash_layers(
            worn,
            impact,
            camera,
            changed,
            t,
            samples=samples,
            quick=True,
            riders=sitting,
            paint=floor,
            things_only=bool(more),
        ), changed

    codes = np.stack(np.unravel_index(np.arange(len(groups)) + 1, (3, 3, 3)), 1) / 2.0
    found: dict[str, list] = {}
    for n in BEFORE:
        dark = {k: m if m.clear else Material([0.0] * 3, roughness=1.0, ior=1.0) for k, m in look.materials.items()}
        dark |= {
            f"riders/{g}": Material([0.0] * 3, roughness=1.0, ior=1.0, glow=c.tolist()) for g, c in zip(groups, codes)
        }
        now, _ = drawn(n, dark, 16, lights=[], front=None)
        off = np.linalg.norm(now.color[..., None, :] - codes, axis=-1)
        which = np.where(off.min(-1) < 0.1, off.argmin(-1), -1).astype(np.int16)
        around = np.ones((2 * EDGE + 1,) * 2, np.uint8)
        which = np.where(cv2.erode(which, around) == cv2.dilate(which, around), which, -1)
        soft = lambda now: blur(now.color * lens(p, now.alpha.shape), p.psf_px)
        white = soft(drawn(n, {f"riders/{g}": CHALK for g in groups})[0]) / 0.5
        gloss = soft(
            drawn(
                n,
                {
                    f"riders/{g}": replace(PAINTS[g].material(), base_color=[0.0] * 3, metallic=0.0, through=0.0)
                    for g in groups
                },
            )[0]
        )
        shown = p.to_linear(film[n].astype(np.float32) / 255) / (np.float32(p.gain_t[n]) if p.gain_t else 1)
        x0, y0, x1, y1 = window(n)
        inside = np.zeros(which.shape, bool)
        inside[y0:y1, x0:x1] = True
        for k, name in enumerate(groups):
            its = inside & (which == k)
            if its.sum() >= FEW and PAINTS[name].metal == 0:
                color = np.median((shown[its] - gloss[its]) / np.maximum(white[its], 0.02), 0)
                found.setdefault(name, []).append({"picture": n, "pixels": int(its.sum()), "albedo": color.round(4).tolist(),
                    "film": shown[its].mean(0).round(4).tolist(), "white": white[its].mean(0).round(4).tolist(), "gloss": gloss[its].mean(0).round(4).tolist()})  # fmt: skip
    colors = {
        name: np.average([q["albedo"] for q in rows], 0, [q["pixels"] for q in rows]) for name, rows in found.items()
    }
    screen = {
        name: np.clip(geom.linear_to_srgb(np.clip(c, 0.003, 0.9)), 0, 1).round(3).tolist() for name, c in colors.items()
    }
    (out / "colors.json").write_text(json.dumps({"colors": screen, "measured": found}, indent=1))
    print(json.dumps(screen, indent=1))
    for n in SHOWN:
        told = json.loads((Path("work") / "riders.json").read_text())["film"]
        now, changed = drawn(n, {f"riders/{g}": PAINTS[g].material(told.get(g)) for g in groups}, 48)
        x0, y0, x1, y1 = window(n)
        picture = (finish(now, changed, n, frame=n) * 255).round().astype(np.uint8)
        cv2.imwrite(
            str(out / f"window-{n}.png"), np.concatenate([film[n][y0:y1, x0:x1], picture[y0:y1, x0:x1]], 1)[..., ::-1]
        )


def frames(name: str, count: int) -> list[np.ndarray]:
    file = next(f for f in clips.files("nhtsa-yaris-5677") if f.name == name)
    clips.fetch([file])
    film = cv2.VideoCapture(str(file.path))
    return [film.read()[1][..., ::-1] for _ in range(count)]


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
