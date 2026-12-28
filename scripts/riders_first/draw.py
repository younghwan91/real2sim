"""python draw.py WORK OUT EVERY_MS: the riders in their cabin from both sides, doors and windscreen left out, a picture every so many ms into OUT/film."""

import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from see import View

from real2sim.contract import Course, Structure
from real2sim.riders.paint import PAINTS

SHINE = {"vinyl": 0.35, "rubber": 0.15, "bare": 0.8, "cloth": 0.02, "belt": 0.1, "bag": 0.05}
INSIDE = [
    (r"seat_cover.*", (0.55, 0.50, 0.43)), (r"dash.*", (0.10, 0.105, 0.11)), (r"steeringcolm(wheel|airbagcover)", (0.05, 0.05, 0.055)),
    (r"[ab]pillar(upper)?trim.*", (0.55, 0.53, 0.50)), (r"floor.*|firewall|centerconsol.*", (0.08, 0.08, 0.08)), (r"roof", (0.45, 0.03, 0.05)),
]  # fmt: skip
work, out, every = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
given = Path(sys.argv[4]) if len(sys.argv) > 4 else work / "mock/course"
its = given.parent / "structure"
car, cabin = Structure.load(its if its.exists() else work / "car/structure"), Course.load(given)
riders, ride = Structure.load(out / "build/riders"), Course.load(out / "run/course")
colors = {name: PAINTS[paint].color for name, paint in riders.source["paint"].items()}


def inside(side: int) -> list:
    made = []
    for word, color in INSIDE:
        its = car.shells[np.array([bool(re.fullmatch(word, p.name)) for p in car.parts])[car.shell_part]]
        y = car.nodes[its][:, :, 1].mean(1)
        if word.startswith("[ab]"):
            its = its[y * side < 0]
        if word == "roof":
            its = its[y * side < 0.1]
        made.append((its, color))
    return made


FLOOR = car.nodes_of(car.rows("floorleft1", "floorRight"))
MIDDLE = car.nodes[FLOOR].mean(0)


def picture(ms: float) -> str:
    t = ms / 1e3
    x, y = cabin.nodes(t).astype(float), ride.nodes(t).astype(float)
    middle = np.array([x[FLOOR, 0].mean() - MIDDLE[0] - 1.65, x[FLOOR, 1].mean(), 0.0])
    whole = Image.new("RGB", (1284, 540), "white")
    for column, side in enumerate((1, -1)):
        v = View(
            [middle[0] + 0.25, middle[1] + side * 3.6, 1.30],
            [middle[0] - 0.05, middle[1], 0.93],
            fov=19,
            size=(640, 540),
            over=2,
        )
        for its, color in inside(side):
            v.add(x, its, color, 0.05)
        for k, part in enumerate(riders.parts):
            its = riders.shells[(riders.shell_part == k) & (ride.gone > t)]
            if len(its):
                v.add(y, its, np.array(colors[part.name]) ** 1.25, SHINE[part.look])
        whole.paste(v.image(), (644 * column, 0))
    ImageDraw.Draw(whole).text((8, 6), f"{ms:.0f} ms", fill=(0, 0, 0))
    whole.save(out / f"film/{round(ms):03d}.jpg", quality=90)
    return f"{ms:.0f}"


if __name__ == "__main__":
    (out / "film").mkdir(exist_ok=True)
    last = 1e3 * float(ride.t[-1])
    with Pool(4) as pool:
        print("drawn", *pool.imap(picture, np.arange(0.0, last + 0.5, every)))
