"""The riders' two modules in the cabin of a crash, in the engine's image.

python run.py OUT END_S FOLDING [COURSE]     FOLDING: usual, other; COURSE: folder of a computed course, else one by a formula
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from real2sim.car.modules import read
from real2sim.contract import Archive, Course, Impact, Quantity, Structure, call
from real2sim.contract.crash import Obstacle
from real2sim.crash.modules import mock
from real2sim.riders.modules import build, run, skin

SEATED = {
    "driver": {"hip": (-1.930, 0.330, 0.529), "pelvis": 24.0, "chest": -12.3, "neck": -4.0, "thigh": 20.1, "shin": 48.5, "knees": 0.320, "ankles": 0.320, "foot": 30.0,
               "cell": 0.185, "axis": (0.72, 0.28, -0.64), "roof": (-2.145, 0.47, 1.37)},
    "passenger": {"hip": (-1.954, -0.330, 0.546), "pelvis": 20.7, "chest": -8.3, "neck": -4.0, "thigh": 21.0, "shin": 50.4, "knees": 0.274, "ankles": 0.217, "foot": 30.0,
                  "cell": 0.185, "axis": (0.72, -0.62, -0.32), "roof": (-2.145, -0.47, 1.37)},
}  # fmt: skip
FOLDING = {"usual": [0.0, 0.0, 0.15], "other": [0.0, 0.25, 0.0]}


def made_up(folder: Path, end: float) -> None:
    T, wall = np.eye(4), np.eye(4)
    T[:3, :3], T[:3, 3] = [[0.999946, 0, -0.0104], [0, 1, 0], [0.0104, 0, 0.999946]], [1.564343, 6.044787, -0.016263]
    wall[:3, 3] = [1.5986, 6.044787, 0]
    speed = Quantity(15.63, "m/s", 0.02, 10, 20, "measured", "crash.camera.solve")
    Impact(speed, T, Obstacle("wall", wall.tolist(), [0.5, 2.143, 1.378], 0.6), end_s=end).save(folder / "impact")
    call(mock, {"structure": folder / "car/structure", "impact": folder / "impact"}, folder / "mock")


def main() -> None:
    out, end, folding = Path(sys.argv[1]), float(sys.argv[2]), FOLDING[sys.argv[3]]
    work = Path("work")
    work.mkdir(exist_ok=True)
    Archive(file=Path("car.zip")).save(work / "deck")
    call(read, {"deck": work / "deck"}, work / "car")
    structure, course = work / "car/structure", Path(sys.argv[4]) if len(sys.argv) > 4 else work / "mock/course"
    if len(sys.argv) > 4:
        told, given = Course.load(course), course.parent / "impact"
        near = [its for its in (course.parent / "structure", structure) if its.exists()]
        structure = next((its for its in near if Structure.load(its).digest() == told.car), near[0])
        print(
            "the car from",
            structure,
            "the same as the course's:",
            Structure.load(structure).digest() == told.car,
            flush=True,
        )
        assert len(told.x0) == len(Structure.load(structure).nodes), "another mesh"
        if told.t[0] > 1e-3 or told.check():
            sys.exit(f"the course begins at {1e3 * told.t[0]:.1f} ms, or is not sound: {told.check()}")
        if not told.told:  # one that is older than this field
            told.told, told.car = Impact.load(given).plain(), Structure.load(structure).digest()
        if told.t[0] > -0.02:  # and begins at the touch; a film begins earlier
            told = told.with_run_up(Structure.load(structure), told.impact, np.arange(-0.03, told.t[0] - 5e-4, 1e-3))
        course = work / "told/course"
        told.save(course)
        print("the cabin of", told.engine, told.settings, "until", told.t[-1], flush=True)
    else:
        made_up(work, end)
    seated = call(build, {"structure": structure}, out / "build", {"seated": SEATED, "late": folding})
    print("build", json.dumps(seated.notes), flush=True)
    given = {"structure": structure, "course": course} | seated.outputs
    first = call(run, given, out / "short", {"ranks": 4, "hours": 1.0, "end_s": 0.024})
    print("short", json.dumps(first.notes), flush=True)
    (out / "short.out").write_bytes((out / "short/_scratch/run_0001.out").read_bytes())
    if first.notes["added_mass"] > 0.01:
        sys.exit("the engine makes things heavier than they are")
    try:
        ran = call(run, given, out / "run", {"ranks": 4, "hours": 5.0, "end_s": end})
        print("run", json.dumps(ran.notes), flush=True)
        shutil.copytree(ran.outputs["course"], out / "ride")
        seen = call(skin, {"riders": seated.outputs["riders"], "course": ran.outputs["course"]}, work / "skinned")
        shutil.copytree(seen.outputs["skin"], out / "skin")
    finally:
        for name in ("run_0000.out", "run_0001.out", "engine-1.log", "runT01"):
            if (its := out / "run/_scratch" / name).exists():
                (out / name).write_bytes(its.read_bytes())


if __name__ == "__main__":
    main()
