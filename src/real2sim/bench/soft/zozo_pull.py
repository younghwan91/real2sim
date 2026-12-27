"""Two strips cut from a pillow's own cover, one along a yarn and one along the bias, pulled with a known force: do both stiffnesses of the woven
cover come out as meant? A mesh whose triangles do not lie along the yarns can lock in shear, so the strips come from the mesh in use.

    /opt/ppf/python/bin/python3 zozo_pull.py '{"input": "pillow", "warp": 3000, "shear": 45}'

Runs in the solver's own Python like `zozo_press`. Known answers for small strains: K along a yarn, 4 G / (1 + 2 G / K) along the bias of a strip
that is free to get narrower. The loads are small on purpose: once the pulled end moves by half an edge, another row of nodes gets the force too.
"""

import json
import os
import sys

import numpy as np

LONG, WIDE, MIDDLE = 0.15, 0.05, (0.0, 0.16)  # m, on the panel: where the edges are fine
AREA = 0.135  # kg/m2
LOADS = {"yarn": (0.0, 6.0), "bias": (45.0, 0.5)}  # degrees, N/m


def strip(d, degrees):
    """Places along and across the strip, its triangles, and where they lie on the panel."""
    flat, faces, side = d["flat"], d["faces"], d["side"]
    angle = np.radians(degrees)
    along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    middle = flat[faces].mean(1) - MIDDLE
    keep = (side[faces].max(1) == 1) & (np.abs(middle @ along) < LONG / 2) & (np.abs(middle @ across) < WIDE / 2)
    used, own = np.unique(faces[keep], return_inverse=True)
    place = flat[used] - MIDDLE
    return place @ along, place @ across, own.reshape(-1, 3), flat[used]


def main(app_class, o):
    d = np.load(f"/work/{o['input']}.npz")
    warp, shear = o["warp"], o["shear"]
    ratio = shear / warp
    poisson = ratio / (2 * (1 + ratio))
    young = 2 * (1 + poisson) * warp
    app = app_class.create("strips")
    scene, strips = app.scene.create(), []
    for number, (name, (degrees, load)) in enumerate(LOADS.items()):
        along, across, faces, flat = strip(d, degrees)
        x = np.stack([along + 0.3 * number, across, np.full(len(along), 0.5)], 1)
        app.asset.add.tri(name, x, faces.astype(np.int32))
        cloth = scene.add(name).group(name)
        values = {"model": "baraff-witkin", "density": AREA, "young-mod": young / AREA, "poiss-rat": poisson}
        values |= {"bend": 1.0, "strain-limit": 0.0, "deformation-damping": 0.05, "contact-gap": 0.0005}
        for key, value in values.items():
            cloth.param.set(key, value)
        cloth.set_uv([place.astype(np.float32) for place in flat[faces]])
        cloth.pin(np.flatnonzero(along < -LONG / 2 + 0.006).tolist())
        a, b = x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]]
        size = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
        mass = np.bincount(faces.ravel(), np.repeat(size / 3, 3), len(x)) * AREA
        width, line = size.sum() / LONG, LONG / 2 - 0.0075
        push = float(load * width / mass[along > line].sum())
        end = float(0.3 * number + line)
        script = f"def eval(x, y, z, t):\n    if x > {end!r}:\n        return ({push!r}, 0.0, 0.0)\n"
        scene.force_field.script(script + "    return (0.0, 0.0, 0.0)\n", groups=[name])
        strips.append((name, load, x, along))
    session = app.session.create(scene.build())
    for key, value in {"gravity": [0, 0, 0], "dt": 1 / 60, "frames": 90, "fps": 60.0, "min-newton-steps": 4}.items():
        session.param.set(key, value)
    session = session.build()
    session.run_until_frame(0, poll=0.004)
    start = np.asarray(session.get.vertex(0)[0], float)
    session.run_until_frame(90, poll=0.004)
    now = np.asarray(session.get.vertex(90)[0], float)
    for name, load, x, along in strips:
        index = np.array([((start - p) ** 2).sum(1).argmin() for p in x])
        inner = np.abs(along) < 0.03
        stretch = np.polyfit(along[inner], (now - start)[index, 0][inner], 1)[0]
        meant = warp if name == "yarn" else 4 * shear / (1 + 2 * shear / warp)
        print(f"{name}: {load / stretch:.0f} N/m, meant {meant:.0f}", flush=True)


if __name__ == "__main__":
    os.chdir("/opt/ppf")
    sys.path.insert(0, "/opt/ppf")
    from frontend import App

    main(App, {"input": "pillow", "warp": 3000.0, "shear": 45.0} | json.loads(sys.argv[1]))
