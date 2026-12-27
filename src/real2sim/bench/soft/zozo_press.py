"""A weight pressed into a pillow whose cover and filling are two bodies that only touch, in ZOZO's contact solver.

    /opt/ppf/python/bin/python3 zozo_press.py '[{"name": "film", "input": "pillow", "way": "way", "last": 239}]'

Runs inside the solver's release (Apache-2.0, st-tech/ppf-contact-solver 2026-12-27-20-59) with the Python that lies in it, so nothing of this
project is imported here; `on_zozo` starts it. It reads /work/<input>.npz (made by `sewn`) and writes /opt/ppf/out/<name>.npz. z is up, the
table's top is z = 0, lengths are m, time is counted in frames of a film with 30 per second.

The cover hardly gives along its two yarns and easily in shear; its shape without load is its flat cut. The weight goes a given way. The solver
stops at the first crossing it finds; then the scene is built again from the last good frame and goes on with half the step. What is lost with
that is the speed of cloth and filling, which matters to neither here.
"""

import glob
import json
import os
import sys
import time

import numpy as np

HOME, WORK, OUT = "/opt/ppf", "/work", "/opt/ppf/out"
GRAVITY, FILM = 9.81, 30.0
BEND = 1.28e-5  # the solver's unit of bending: energy of a hinge = BEND * bend * area density * edge^2 / (both areas) * angle^2 / 2
SETTINGS = {
    "name": "run",
    "input": "pillow",
    "way": "",  # a file with t (s of the clip), pos, quat; without it the weight goes the way that lies in the input
    "first": 76,  # the cloth takes 12 frames to find its rest before the weight comes
    "last": 130,
    "fps": 30.0,
    # filling: "log" needs the kernels with this project's law (`on_zozo.build_kernels`)
    "law": "log",
    "young": 1200.0,  # Pa
    "poisson": 0.05,  # must be above 0
    "loose": 0.1,  # stiffness of its upper layer as a share of the rest
    "density": 20.0,  # kg/m3
    "damping": 0.01,  # s
    # cover
    "warp": 3000.0,  # N/m along each yarn; 0 with `stretch` above 0: the same in all directions
    "shear": 45.0,  # N/m
    "stretch": 0.0,  # N/m
    "bending": 2e-5,  # N m
    "area": 0.135,  # kg/m2
    # between them
    "rub": 0.5,  # cover on filling and on itself
    "beside": 0.5,  # cover on the neighbour
    "iron": 0.28,
    "table": 0.4,
    "gap": 0.001,  # cover to filling
    "thin": 0.0005,  # cover to itself
    # solver
    "step": 1 / 60,
    "newton": 2,
    "tolerance": 1e-3,
    "gentle": 1 / 240,  # the step of the first `gentle_s`, in which the cloth grows from its start into its cut
    "gentle_s": 0.15,
    "grow_s": 0.25,
    "tries": 5,
    "seconds": 300.0,
}
STARTED = time.time()


def say(*words):
    print(f"[{time.time() - STARTED:6.1f} s]", *words, flush=True)


def outside(cells):
    """The faces of the cells that have no neighbour, seen from outside."""
    faces = np.concatenate([cells[:, list(k)] for k in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))])
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]].astype(np.int32)


def turned(quat):
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def between(t, times, values):
    """Straight between samples, at their ends as there."""
    t = np.clip(t, times[0], times[-1])
    i = np.clip(np.searchsorted(times, t), 1, len(times) - 1)
    u = ((t - times[i - 1]) / (times[i] - times[i - 1]))[:, None]
    return values[i - 1] * (1 - u) + values[i] * u


def smooth(t, first, values):
    """The natural cubic curve through `values` at the whole numbers from `first` on."""
    n = len(values)
    matrix, right = np.eye(n), np.zeros_like(values)
    for i in range(1, n - 1):
        matrix[i, i - 1 : i + 2] = (1, 4, 1)
        right[i] = 6 * (values[i + 1] - 2 * values[i] + values[i - 1])
    second = np.linalg.solve(matrix, right)
    i = np.clip(np.floor(t - first).astype(int), 0, n - 2)
    u = (t - first - i)[:, None]
    v = 1 - u
    return v * values[i] + u * values[i + 1] + ((v**3 - v) * second[i] + (u**3 - u) * second[i + 1]) / 6


def same_side(quats):
    """The same turns with signs that do not jump."""
    signs = np.cumprod(np.concatenate([[1.0], np.where((quats[1:] * quats[:-1]).sum(1) < 0, -1.0, 1.0)]))
    return quats * signs[:, None]


def way_of(o, d, first):
    """Frames, places and turns of the weight, two per frame."""
    frames = np.arange(first, o["last"] + 1.51, 0.5)
    if o["way"]:
        w = np.load(f"{WORK}/{o['way']}.npz")
        pos = between(frames / FILM, w["t"], w["pos"])
        quat = between(frames / FILM, w["t"], same_side(w["quat"]))
    else:
        k = np.arange(int(first) - 1, min(len(d["path"]), o["last"] + 8))
        pos, quat = smooth(frames, k[0], d["path"][k]), smooth(frames, k[0], same_side(d["turn"][k]))
    return frames, pos, quat / np.linalg.norm(quat, axis=1, keepdims=True)


def yarn_frames(flat, faces):
    """The place of every face on the panels as the solver wants it. The lower sheet is seen from its other side."""
    uv = flat[faces].copy()
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    uv[a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0, :, 0] *= -1
    return [face.astype(np.float32) for face in uv]


def build(app_class, o, d, first, now, name):
    """The scene from frame `first` on, with cover and filling where `now` has them."""
    app = app_class.create(name)
    cover_now, filling_now = now or (d["cover"], d["filling"])
    frames, pos, quat = way_of(o, d, first)
    faces, cells = d["faces"].astype(np.int32), d["cells"].astype(np.int32)
    app.asset.add.tri("cover", cover_now, faces)
    app.asset.add.tet("filling", filling_now, outside(cells), cells)
    app.asset.add.tri("weight", d["weight"] @ turned(quat[0]).T + pos[0], d["weight_faces"].astype(np.int32))
    app.asset.add.tri("neighbour", d["neighbour"], d["neighbour_faces"].astype(np.int32))
    scene = app.scene.create()
    scene.add.invisible.wall([0, 0, -0.0009], [0, 0, 1]).param.set(
        "friction", o["table"]
    )  # its force begins 1 mm above

    cover, area = scene.add("cover"), o["area"]
    values = {"density": area, "bend": 3 * o["bending"] / area / BEND, "strain-limit": 0.0, "friction": o["rub"]}
    values |= {"contact-gap": o["thin"], "deformation-damping": o["damping"]}
    if o["warp"]:  # the solver's stretch hangs on mu, its shear on lambda
        ratio = o["shear"] / o["warp"]
        poisson = ratio / (2 * (1 + ratio))
        young = 2 * (1 + poisson) * o["warp"]
        values |= {"model": "baraff-witkin", "poiss-rat": poisson, "young-mod": young / area}
        cover.set_uv(yarn_frames(d["flat"], faces))
    else:
        values |= {"model": "arap", "poiss-rat": 0.3, "young-mod": o["stretch"] / area}
    for key, value in values.items():
        cover.param.set(key, value)
    if now is None:  # it grows into its cut instead of springing open
        cover.set_rest_vert_anim([0.0, o["grow_s"]], np.stack([d["cover"], d["cut"]]))
    else:
        cover.set_rest_vert_anim([0.0], d["cut"][None])

    filling = scene.add("filling")
    values = {"model": "snhk" if o["law"] == "log" else o["law"], "density": o["density"], "poiss-rat": o["poisson"]}
    values |= {"young-mod": o["young"] / o["density"], "friction": o["rub"], "contact-gap": 2 * o["gap"] - o["thin"]}
    values |= {"deformation-damping": o["damping"]}
    for key, value in values.items():
        filling.param.set(key, value)
    sag = d["sag"]
    if o["loose"] < 1:
        filling.set_param_spatial("young-mod", np.clip(d["loose"], 0, 1), o["loose"] * o["young"] / o["density"])
        sag = d["sag_loose"]
    # the shape of frame 0 already bears its own weight: without load it is a little higher
    filling.set_rest_vert_anim([0.0], (d["filling"] - sag * o["density"] * GRAVITY / o["young"])[None])

    weight = scene.add("weight")
    weight.param.set("friction", o["iron"]).set("contact-gap", o["gap"])
    weight.pin().transform_keyframes(
        d["weight"],
        list((frames - first) / FILM),
        [list(map(float, p)) for p in pos],
        [list(map(float, q)) for q in quat],
        [[1.0, 1.0, 1.0]] * len(frames),
        [{"interpolation": "LINEAR"}] * (len(frames) - 1),
        np.zeros(3),
    )
    neighbour = scene.add("neighbour")
    neighbour.param.set("friction", o["beside"]).set("contact-gap", 0.0002)
    neighbour.pin()
    return app, (cover_now, filling_now), scene.build().report(), (frames, pos, quat)


def find(points, cloud, cell=1e-4):
    """Where each point lies in the solver's list: it keeps the places at the start but not their order."""
    book = {}
    for i, key in enumerate(map(tuple, np.floor(cloud / cell).astype(int).tolist())):
        book.setdefault(key, []).append(i)
    around = [(a, b, c) for a in (0, -1, 1) for b in (0, -1, 1) for c in (0, -1, 1)]
    index, best = np.zeros(len(points), int), np.full(len(points), np.inf)
    for i, (key, p) in enumerate(zip(map(tuple, np.floor(points / cell).astype(int).tolist()), points)):
        for a in around:
            for j in book.get((key[0] + a[0], key[1] + a[1], key[2] + a[2]), ()):
                far = float(((cloud[j] - p) ** 2).sum())
                if far < best[i]:
                    index[i], best[i] = j, far
            if best[i] < 1e-12:
                break
    if best.max() > 1e-8:
        raise RuntimeError(f"a node lies {np.sqrt(best.max())} m beside every point of the solver")
    return index


def crossing(session):
    """What the solver wrote down about the crossing that stopped it."""
    files = sorted(glob.glob(f"{session.info.path}/output/intersection_records.json"))
    if not files:
        return "no record of a crossing"
    with open(files[-1]) as file:
        record = json.load(file)["records"][0]
    return f"{record['type']} at {np.mean(record['positions1'], 0).round(3).tolist()}"


def run(app_class, o, number):
    begun, kept, notes, ways = time.time(), [], [], []
    now, first, step, per_frame = None, o["first"], o["step"], o["fps"] / FILM
    for attempt in range(o["tries"]):
        app, start, fixed, way = build(app_class, o, np_load(o["input"]), first, now, f"press{number}x{attempt}")
        ways.append(way)
        samples = round((o["last"] - first) * per_frame)
        session = app.session.create(fixed)
        settings = {"gravity": [0, 0, -GRAVITY], "dt": o["gentle"], "frames": samples, "fps": o["fps"]}
        settings |= {"min-newton-steps": o["newton"], "friction-mode": "min", "cg-tol": o["tolerance"]}
        for key, value in settings.items():
            session.param.set(key, value)
        session.param.dyn("dt").time(o["gentle_s"]).hold().change(step)
        session = session.build()
        session.run_until_frame(0, poll=0.004)
        cloud = np.asarray(session.get.vertex(0)[0], float)
        cover, filling = find(start[0], cloud), find(start[1], cloud)
        kept = kept or [(first, cloud[cover], cloud[filling])]
        note = "ran to its end"
        say(o["name"], "from frame", first, "with steps of", round(step, 4), "s")
        for k in range(1, samples + 1):
            frame = first + k / per_frame
            try:
                session.run_until_frame(k, poll=0.004)
            except Exception as error:  # noqa: BLE001 the solver has no kinder way to say that it gave up
                last = [line for line in str(error).splitlines() if "###" in line or "panicked" in line][-1:]
                note = f"stopped before frame {frame:g}: {' '.join(last)[:200]}; {crossing(session)}"
                break
            cloud = np.asarray(session.get.vertex(k)[0], float)
            if not np.isfinite(cloud[cover]).all():
                note = f"stopped before frame {frame:g}: not a number"
                break
            kept.append((frame, cloud[cover], cloud[filling]))
            if time.time() - begun > o["seconds"]:
                note = f"out of time in frame {frame:g}"
                break
        notes.append(note)
        say(o["name"], note, "| samples", len(kept), "| s", round(time.time() - begun, 1))
        for key in ("time-per-step", "pcg-linsolve", "pcg-iter", "newton-steps", "num-contact"):
            values = [value for _, value in session.get.log.numbers(key)]
            print(f"   {key}: mean {np.mean(values or [0]):.1f}, sum {np.sum(values):.0f}, of {len(values)}")
        session.release(blocking=False)
        if not note.startswith("stopped"):
            break
        del kept[max(1, len(kept) - 1) :]  # the last sample may already be bent by what went wrong
        first, now, step = kept[-1][0], (kept[-1][1], kept[-1][2]), step / 2
    save(o, kept, notes, ways, time.time() - begun)


def np_load(name):
    return np.load(f"{WORK}/{name}.npz")


def save(o, kept, notes, ways, seconds):
    ends = [way[0][0] for way in ways[1:]] + [np.inf]
    way = [np.concatenate([w[i][w[0] < end] for w, end in zip(ways, ends)]) for i in range(3)]
    np.savez_compressed(
        f"{OUT}/{o['name']}.npz",
        frame=[k[0] for k in kept],
        cover=np.stack([k[1] for k in kept]).astype(np.float32),
        filling=np.stack([k[2] for k in kept]).astype(np.float32),
        way_frame=way[0],
        way_pos=way[1],
        way_quat=way[2],
        settings=json.dumps(o),
        note=" / ".join(notes),
        seconds=seconds,
    )


if __name__ == "__main__":
    os.chdir(HOME)
    sys.path.insert(0, HOME)
    os.makedirs(OUT, exist_ok=True)
    from frontend import App

    for number, job in enumerate(json.loads(sys.argv[1])):
        if unknown := set(job) - set(SETTINGS):
            raise SystemExit(f"no such settings: {sorted(unknown)}")
        run(App, SETTINGS | job, number)
