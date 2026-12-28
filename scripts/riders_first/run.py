"""The riders in the made-up cabin, from end to end: folds both bags, composes the deck, lets the engine go and keeps where everything went.

python run.py CAR_ZIP WORK OUT END_S THREADS     (CAR_ZIP may be a folder with structure, impact and a course; THREADS 0: only the deck)
"""

import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from real2sim.contract import Course, Impact, Quantity, Structure
from real2sim.contract.crash import Obstacle
from real2sim.riders import press
from real2sim.riders.compose import compose
from real2sim.riders.crew import crew, steering_wheel
from real2sim.riders.numbers import Numbers

IMAGE = "ghcr.io/opencourant/opencourant@sha256:31f53aab37da92e77831e6d276280cac34dfa9b415d3e3f7d495c3b07b2b8093"
SEATED = {
    "driver": {"hip": (-1.930, 0.330, 0.529), "pelvis": 24.0, "chest": -12.3, "neck": -4.0, "thigh": 20.1, "shin": 48.5, "knees": 0.320, "ankles": 0.320, "foot": 30.0, "cell": 0.185, "axis": (0.72, 0.28, -0.64), "roof": (-2.145, 0.47, 1.37)},
    "passenger": {"hip": (-1.954, -0.330, 0.546), "pelvis": 20.7, "chest": -8.3, "neck": -4.0, "thigh": 21.0, "shin": 50.4, "knees": 0.274, "ankles": 0.217, "foot": 30.0, "cell": 0.185, "axis": (0.72, -0.62, -0.32), "roof": (-2.145, -0.47, 1.37)},
}  # fmt: skip


def engine(folder: Path, deck: str, orders: str, threads: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_0000.rad").write_text(deck)
    (folder / "run_0001.rad").write_text(orders)
    line = f"ulimit -s unlimited; export OMP_STACKSIZE=400m OMP_NUM_THREADS={threads}; starter_sp -i run_0000.rad -nt {threads}"
    line += f" > starter.log 2>&1 && engine_sp -i run_0001.rad -nt {threads} > engine.log 2>&1"
    who, where = f"{os.getuid()}:{os.getgid()}", f"{folder.resolve()}:/w"
    subprocess.run(
        ["docker", "run", "--rm", "-u", who, "--shm-size=2g", "-v", where, "-w", "/w", IMAGE, "bash", "-c", line],
        check=False,
    )
    log = folder / "engine.log" if (folder / "engine.log").exists() else folder / "starter.log"
    print(folder.name, "|".join(log.read_text()[-1500:].split("\n")[-6:]), flush=True)


def corners(picture, count: int) -> np.ndarray:
    row = np.full(picture.node_id.max() + 1, -1)
    good = picture.node_id > 0
    row[picture.node_id[good]] = np.flatnonzero(good)
    return picture.x[row[1 : count + 1]]


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from files import read_picture

    source, work, out, end = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    out.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        car, impact, course = (
            Structure.load(source / "structure"),
            Impact.load(source / "impact"),
            Course.load(source / "mock-course"),
        )
    else:
        from real2sim.car import build, names
        from real2sim.car import deck as model
        from real2sim.crash.mock import course as made_up

        car = build.structure(model.read(source))
        names.describe(car)
        T, wall = np.eye(4), np.eye(4)
        T[:3, :3], T[:3, 3] = (
            [[0.999946, 0, -0.0104], [0, 1, 0], [0.0104, 0, 0.999946]],
            [1.564343, 6.044787, -0.016263],
        )
        wall[:3, 3] = [1.5986, 6.044787, 0]
        impact = Impact(
            speed=Quantity(15.62, "m/s", 0.08, 10, 20, "measured", "first numbers of crash-camera"),
            T_world_car=T,
            obstacle=Obstacle("wall", wall.tolist(), [0.5, 2.143, 1.378], 0.6),
            end_s=0.322,
        )
        course = made_up(car, impact, np.round(np.arange(-0.02, 0.3225, 0.001), 9), np.arange(0, 0.33, 0.01))
    numbers, began = Numbers(), time.monotonic()
    members = crew(car, SEATED, numbers)
    print("crew", round(time.monotonic() - began), "s", flush=True)
    folded = {}
    for m in members:
        folder = work / f"press-{m.name}"
        if not list(folder.glob("runA00[2-9]")):
            engine(folder, press.deck(m.bag, numbers), press.orders(), threads)
        folded[m.name] = corners(read_picture(max(folder.glob("runA[0-9][0-9][0-9]"))), len(m.bag.x)).astype(float)
        print(m.name, "folded into", np.ptp(folded[m.name], axis=0).round(3), flush=True)
    impact.end_s = end
    made = compose(members, folded, car, course, impact, numbers)
    print(
        "fires at",
        round(1e3 * made.fire, 2),
        "ms; cabin off by mm",
        {k: round(1e3 * v, 1) for k, v in made.off.items()},
        round(time.monotonic() - began),
        "s",
        flush=True,
    )
    text, made.text = made.text, ""  # it is long, and the engine has it
    kept = {"members": members, "wheel": steering_wheel(car), "made": made, "impact": impact, "folded": folded}
    (out / "made.pkl").write_bytes(pickle.dumps(kept))
    if not threads:
        (out / "run_0000.rad").write_text(text)
        return
    orders = [
        "/RUN/run/1",
        f"{end:.6g}",
        "/DT/NODA/CST/0",
        "0.8 3e-6",
        "/ANIM/DT",
        "0 0.001",
        "/ANIM/ELEM/EPSP",
        "/TFILE/4",
        "1e-4",
        "/PRINT/-1000",
        "/PARITH/OFF",
    ]
    engine(work / "main", text, "\n".join(orders) + "\n", threads)
    pictures = [read_picture(p) for p in sorted((work / "main").glob("runA[0-9][0-9][0-9]"))]
    last = max(int(v.max()) for v in [*made.handles.cloth.values(), np.array(list(made.handles.pieces.values()))])
    last = max(last, *(int(v.max()) for r in made.handles.axes.values() for v in r.values()))
    np.savez_compressed(
        out / "went.npz",
        t=[p.time for p in pictures],
        x=np.stack([corners(p, last) for p in pictures]).astype(np.float32),
    )
    for name in ("runT01", "starter.log", "engine.log", "run_0000.out", "run_0001.out"):
        if (work / "main" / name).exists():
            (out / name).write_bytes((work / "main" / name).read_bytes())
    print("done", round(time.monotonic() - began), "s,", len(pictures), "pictures")
    if pictures[-1].time < end - 0.0015:
        sys.exit(f"the engine stopped at {1e3 * pictures[-1].time:.1f} of {1e3 * end:.0f} ms")


if __name__ == "__main__":
    main()
