"""The scenes of the race, and what is read from a run of each. `make(name, **choices)` builds, `measure(scene, run)` reads."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import foam, truth
from .scene import Array, Law, Rigid, Run, Scene, Soft, lumped, outward, surface, tet_grid, volume

PILLOW = (0.30, 0.20, 0.11)  # m, half sizes
WEIGHT = 13.6  # kg

# Four real pillows, 60 x 60 cm with 600 g of filling, on a table. A flat round plate of 201.85 mm goes down on the middle at
# 100 mm/min; height under it in mm at these forces, second cycle. US patent 7,682,693 B2, Table 1 and "Compression Test Procedure".
PLATE_N = (0.38, 1.98, 4.99, 10.02, 30.02, 60.0, 100.0)
HEIGHT_MM = {
    "polyester_opened": (205.6, 202.4, 196.6, 185.8, 144.6, 102.6, 69.3),
    "polyester_balls": (195.8, 192.3, 185.9, 175.6, 144.5, 114.6, 88.0),
    "down30_feather70": (174.4, 168.6, 158.8, 143.1, 94.9, 60.3, 40.6),
    "down90_feather10": (207.9, 203.1, 195.3, 181.7, 137.3, 94.1, 64.0),
}


def cube(law: Law = "snh", poisson: float = 0.3, n: int = 4, goal: float = 0.6, young: float = 1e4) -> Scene:
    """A 10 cm cube squeezed between two frictionless plates to `goal` in 2 s. Truth: `truth.squeezed`."""
    side, radius = 0.10, 0.001
    grid = np.linspace(-side / 2, side / 2, n + 1)
    x, cells = tet_grid(grid, grid, grid + side / 2)
    soft = Soft(x, cells, lumped(x, cells, 100.0), np.zeros(len(x), bool), young, poisson, 0.002, law, radius=radius)
    plates = (
        Rigid("low", "box", (0, 0, -0.02 - radius), (0.2, 0.2, 0.02)),
        Rigid("top", "box", (0, 0, side + 0.02 + radius), (0.2, 0.2, 0.02), move="path", speed=-goal * side / 2.0),
    )
    return Scene("cube", soft, plates, gravity=0.0, duration=2.0, frames=1000, note={"side": side})


def beam(cells: tuple[int, int, int] = (20, 4, 4), law: Law = "snh") -> Scene:
    """A foam beam, 30 x 6 x 6 cm, clamped at one end, sinks under its own weight. Truth: `truth.beam_sag`, 3.4 mm."""
    length, side, young, poisson, density = 0.30, 0.06, 5e5, 0.3, 50.0
    across = [np.linspace(-side / 2, side / 2, n + 1) for n in cells[1:]]
    x, tets = tet_grid(np.linspace(0, length, cells[0] + 1), *across)
    soft = Soft(x, tets, lumped(x, tets, density), x[:, 0] < 1e-9, young, poisson, 0.05, law, radius=0.0005)
    sag = truth.beam_sag(length, side, young, poisson, density)
    return Scene("beam", soft, duration=3.0, stop_when_still=True, note={"length": length, "sag": sag})


def sheet(n: int = 24) -> Scene:
    """A sheet of office paper, 18 cm long, 15 cm wide, 0.1 mm thick, 3 GPa, 80 g/m2, held level at one end. Truth: the elastica.

    The clamp lies in the middle of the first row of triangles, whose nodes are all held: that is where a hinge between two rows
    begins to bend.
    """
    length, wide, thick, young, area = 0.18, 0.15, 1e-4, 3e9, 0.080
    step = length / (n - 0.5)
    xs, ys = (
        length - step * np.arange(n + 1)[::-1],
        np.linspace(-wide / 2, wide / 2, max(2, round(n * wide / length)) + 1),
    )
    x = np.stack(np.meshgrid(xs, ys, [0.0], indexing="ij"), -1).reshape(-1, 3)
    index, cells = np.arange(len(x)).reshape(len(xs), len(ys)), []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            a, b, c, d = index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]
            cells += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    cells = np.array(cells)
    soft = Soft(x, cells, lumped(x, cells, area), x[:, 0] < step, young, 0.0, 5e-4, "svk", thickness=thick, radius=5e-4)
    note = {"tip": truth.hanging_strip(length, area * truth.G, young * thick**3 / 12), "length": length}
    return Scene("sheet", soft, duration=6.0, stop_when_still=True, air=6.0, note=note)


def strand(n: int = 24) -> Scene:
    """A rope of 8 mm, 30 cm long, 50 g/m, as limp as the sheet for its weight, held level at one end. Truth: the elastica."""
    length, thick, line, young = 0.30, 0.008, 0.050, 3.66e6
    step = length / (n - 0.5)
    x = np.column_stack([length - step * np.arange(n + 1)[::-1], np.zeros((n + 1, 2))])
    cells = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    soft = Soft(
        x, cells, lumped(x, cells, line), x[:, 0] < step, young, 0.0, 5e-4, "svk", thickness=thick, radius=thick / 2
    )
    note = {"tip": truth.hanging_strip(length, line * truth.G, young * np.pi * thick**4 / 64), "length": length}
    return Scene("strand", soft, duration=6.0, stop_when_still=True, air=6.0, note=note)


def _axes(n: tuple[int, int, int], gather: float = 0.0) -> list[Array]:
    """Grid lines on [-1, 1], a little closer at the ends; with `gather` closer in the middle along x and y, where the weight is."""
    lines = [np.linspace(-1, 1, k) for k in n]
    if gather:
        return [(1 - gather) * u + gather * u**3 for u in lines[:2]] + [
            np.sin(lines[2] * np.pi / 2) * 0.35 + lines[2] * 0.65
        ]
    return [np.sin(u * np.pi / 2) * 0.35 + u * 0.65 for u in lines]


def _press(u: Array, p: float, q: float) -> Array:
    """The cube [-1, 1]^3 pressed along its rays into |x|^p + |y|^p + |z|^q <= 1."""
    far = np.abs(u).max(1)
    out, inner = np.zeros_like(u), far > 1e-9
    way = u[inner] / far[inner, None]
    low, high = np.zeros(inner.sum()), np.ones(inner.sum())
    for _ in range(50):
        half = (low + high) / 2
        at = np.abs(half[:, None] * way)
        outside = at[:, 0] ** p + at[:, 1] ** p + at[:, 2] ** q > 1
        high, low = np.where(outside, half, high), np.where(outside, low, half)
    out[inner] = way * (half * far[inner])[:, None]
    return out


def pillow_mesh(
    n: tuple[int, int, int],
    size: tuple[float, float, float] = PILLOW,
    p: float = 3.0,
    q: float = 2.2,
    gather: float = 0.0,
) -> tuple[Array, Array]:
    """Tetrahedra in the shape of a pillow of these half sizes. Lowest nodes at z = 0."""
    u, cells = tet_grid(*_axes(n, gather))
    x = _press(u, p, q) * size
    x[:, 2] -= x[:, 2].min()
    return x, outward(x, cells)


def pillow_skin(
    n: tuple[int, int, int], size: tuple[float, float, float] = PILLOW, p: float = 3.0, q: float = 2.2, off: float = 0.0
) -> tuple[Array, Array]:
    """Outward triangles on the surface of `pillow_mesh` of the same size, `off` metres outside of it."""
    axes, at, quads = _axes(n), {}, []
    for axis in range(3):
        i, j = [k for k in range(3) if k != axis]
        for end in (0, n[axis] - 1):
            for a in range(n[i] - 1):
                for b in range(n[j] - 1):
                    quad = []
                    for c, d in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)):
                        place = [0, 0, 0]
                        place[axis], place[i], place[j] = end, c, d
                        quad.append(at.setdefault(tuple(place), len(at)))
                    quads.append(quad if (a + b) % 2 else quad[1:] + quad[:1])
    u = np.array([[axes[k][place[k]] for k in range(3)] for place in at])
    q4 = np.array(quads)
    faces = np.concatenate([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]])
    x = _press(u, p, q) * size
    normal = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    inward = (normal * x[faces].mean(1)).sum(1) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    normal[inward] *= -1
    out = np.zeros_like(x)
    for k in range(3):
        np.add.at(out, faces[:, k], normal)
    low = -size[2]
    return x + off * out / np.linalg.norm(out, axis=1, keepdims=True) - [0, 0, low], faces


def kettlebell(seg: int = 20) -> tuple[Array, Array]:
    """Convex body of revolution: base 13 cm, belly 17 cm, 13 cm high. The handle has weight but no shape. Base at z = 0."""
    profile = [(0.060, 0.0), (0.066, 0.004), (0.082, 0.035), (0.085, 0.060), (0.078, 0.095), (0.050, 0.130)]
    turn = np.arange(seg) * 2 * np.pi / seg
    rings = [np.stack([r * np.cos(turn), r * np.sin(turn), np.full(seg, z)], -1) for r, z in profile]
    verts = np.concatenate([*rings, [[0, 0, 0], [0, 0, profile[-1][1]]]])
    faces, low, high, last = [], len(verts) - 2, len(verts) - 1, (len(profile) - 1) * seg
    for i in range(seg):
        j = (i + 1) % seg
        for a in range(0, last, seg):
            faces += [(a + i, a + j, a + seg + j), (a + i, a + seg + j, a + seg + i)]
        faces += [(low, j, i), (high, last + i, last + j)]
    return verts, np.array(faces)


def pillow(
    n: tuple[int, int, int] = (8, 6, 4),
    law: Law = "log",
    poisson: float = 0.0,
    young: float = 3500.0,
    friction: float = 0.5,
    speed: float = 0.15,
    duration: float = 1.8,
    free: bool = False,
    gather: float = 0.0,
) -> Scene:
    """13.6 kg let down on a mock pillow, 60 x 40 x 22 cm, that lies on a table. Truth: where two engines agree.

    A tray under the weight goes down at constant speed and touches nothing else: like a strap it holds the weight up and never
    pushes it down, and it lets go upright. Then a guide lets the weight move along z only, or, when `free`, nothing does.
    """
    x, cells = pillow_mesh(n, gather=gather)
    x[:, 2] += 0.002
    faces, top = surface(cells), x[:, 2].max()
    mass = lumped(x, cells, 30.0)
    np.add.at(mass, faces.ravel(), 0.15 / faces.size)  # the cover weighs 150 g
    verts, tris = kettlebell()
    rigid = (
        Rigid("table", "plane", (0, 0, 0)),
        Rigid(
            "weight",
            "hull",
            (0, 0, top + 0.005),
            verts=verts,
            faces=tris,
            mass=WEIGHT,
            move="free" if free else "slide",
            centre=(0, 0, 0.09),  # with the handle
            inertia=(0.075, 0.075, 0.045),
        ),
        Rigid("tray", "box", (0, 0, top + 0.005 - 0.02), (0.05, 0.05, 0.02), move="path", speed=-speed, only="weight"),
    )
    soft = Soft(x, cells, mass, np.zeros(len(x), bool), young, poisson, 0.02, law, radius=0.002)
    return Scene("pillow", soft, rigid, friction=friction, duration=duration, note={"top": top})


def disc(radius: float, thick: float, seg: int = 48) -> tuple[Array, Array]:
    """A flat round plate as a convex hull, its lower face at z = 0."""
    turn = np.arange(seg) * 2 * np.pi / seg
    ring = np.stack([radius * np.cos(turn), radius * np.sin(turn), 0 * turn], -1)
    verts = np.concatenate([ring, ring + [0, 0, thick], [[0, 0, 0], [0, 0, thick]]])
    faces = []
    for i in range(seg):
        j = (i + 1) % seg
        faces += [(i, j, seg + j), (i, seg + j, seg + i), (2 * seg, j, i), (2 * seg + 1, seg + i, seg + j)]
    return verts, np.array(faces)


def plate(
    filling: str = "polyester_balls",
    n: tuple[int, int, int] = (13, 13, 7),
    law: Law = "log",
    poisson: float = 0.0,
    mu: float = 1000.0,
    deep: float = 0.72,
    duration: float = 3.0,
    friction: float = 0.4,
    loss: float = 0.002,
    gather: float = 0.0,
) -> Scene:
    """A measured pillow under its plate. Truth: `HEIGHT_MM`, made by no engine.

    The shape is a guess (only 60 x 60 cm and the height under the plate are known), so is the missing cover. The plate goes
    down by `deep` times the height, a thousand times faster than in the test and still slow for the filling: the force is
    that of the filling at rest, plus `loss`. Forces grow in proportion to `mu`; `measure` finds the `mu` of a run's best fit.
    """
    height = HEIGHT_MM[filling][0] / 1e3
    x, cells = pillow_mesh(n, (0.30, 0.30, height / 2), gather=gather)
    radius = 0.001
    x[:, 2] += radius
    density = 0.6 / np.abs(volume(x, cells)).sum()
    verts, tris = disc(0.20185 / 2, 0.2)  # thick, so that nothing can leave it on the other side
    rigid = (
        Rigid("table", "plane", (0, 0, 0)),
        Rigid(
            "plate",
            "hull",
            (0, 0, height + 2 * radius),
            verts=verts,
            faces=tris,
            move="path",
            speed=-deep * height / duration,
        ),
    )
    young = 2 * mu * (1 + poisson)
    soft = Soft(x, cells, lumped(x, cells, density), np.zeros(len(x), bool), young, poisson, loss, law, radius=radius)
    return Scene(
        "plate", soft, rigid, friction=friction, duration=duration, frames=300, note={"filling": filling, "mu": mu}
    )


SCENES: dict[str, Callable[..., Scene]] = {
    "cube": cube,
    "beam": beam,
    "pillow": pillow,
    "plate": plate,
    "foam": foam.scene,
    "sheet": sheet,
    "strand": strand,
}


def make(name: str, **choices) -> Scene:
    return SCENES[name](**{k: tuple(v) if isinstance(v, list) else v for k, v in choices.items()})


def measure(scene: Scene, run: Run) -> dict:
    """The numbers a scene is judged by. Lengths in mm, forces in N, errors in %."""
    reads = {"cube": _cube, "beam": _beam, "pillow": _pillow, "plate": _plate, "foam": foam.measure}
    return (reads | {"sheet": _tip, "strand": _tip})[scene.name](scene, run)


def _squeeze(scene: Scene, x: Array) -> Array:
    return volume(x, scene.soft.cells) / volume(scene.soft.x, scene.soft.cells)


def _from_above(soft: Soft, x: Array) -> Array:
    """(S, 2, 2) the mean stretch and turn of the body, seen from above: row vectors at rest times this are those of now."""
    middled = lambda at: at[..., :2] - at[..., :2].mean(-2, keepdims=True)
    return np.linalg.pinv(middled(soft.x)) @ middled(x)


def _cube(scene: Scene, run: Run, marks: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6)) -> dict:
    s, side = scene.soft, scene.note["side"]
    low, top = s.x[:, 2] < 1e-9, s.x[:, 2] > side - 1e-9
    squeezed = 1 - (run.x[:, top, 2].mean(1) - run.x[:, low, 2].mean(1)) / side
    flat, rows = _from_above(s, run.x), []
    for mark in marks:
        near = np.abs(squeezed - mark) < 0.012
        if near.sum() < 3:
            continue
        # contact forces flicker from step to step: a straight line through the neighbourhood, read at the mark
        force = np.polyval(np.polyfit(squeezed[near] - mark, run.force[near, 1], 1), 0.0)
        wide = np.sqrt(np.median(np.linalg.det(flat[near])))  # the plates do not hold the cube: it may turn
        stress, lateral = truth.squeezed(s.young, s.poisson, s.law, 1 - mark)
        rows.append(
            {
                "squeeze": mark,
                "force": float(force),
                "true": -stress * side**2,
                "error_%": 100 * (force / (-stress * side**2) - 1),
                "wide": float(wide),
                "true_wide": lateral,
            }
        )
    smallest = [float(_squeeze(scene, x).min()) for x in run.x[:: max(1, len(run.x) // 60)]]
    last = flat[-1]
    turned = np.degrees(np.arctan2(last[0, 1] - last[1, 0], np.trace(last)))
    return {"rows": rows, "smallest_cell": min(smallest), "reached": float(squeezed.max()), "turned_deg": float(turned)}


def _beam(scene: Scene, run: Run) -> dict:
    end = scene.soft.x[:, 0] > scene.note["length"] - 1e-9
    sag = scene.soft.x[end, 2].mean() - run.x[-1][end, 2].mean()
    before = scene.soft.x[end, 2].mean() - run.x[-2][end, 2].mean()
    true = scene.note["sag"]
    return {
        "sag_mm": 1e3 * sag,
        "true_mm": 1e3 * true,
        "error_%": 100 * (sag / true - 1),
        "drift_mm": 1e3 * (sag - before),
    }


def inside_hull(points: Array, verts: Array, faces: Array) -> Array:
    """How deep points lie inside a convex hull, m; negative outside."""
    normal = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return ((normal * verts[faces[:, 0]]).sum(1) - points @ normal.T).min(1)


def _pillow(scene: Scene, run: Run) -> dict:
    s, weight = scene.soft, scene.rigid[1]
    faces = surface(s.cells)
    w = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6
    deep = [0.0]
    for x, z, up in zip(run.x[-10:], run.z[-10:, 1], run.up[-10:, 1], strict=True):
        if up < 0.9999:
            continue  # the pose of a tipped weight is not kept, only its height and tilt
        near = faces[np.hypot(*x[faces].mean(1)[:, :2].T) < 0.2]
        points = np.einsum("bk,tkd->tbd", w, x[near]).reshape(-1, 3) - [0, 0, z]
        deep.append(inside_hull(points, weight.verts, weight.faces).max())
    squeeze = _squeeze(scene, run.x[-1])
    late = run.t > run.t[-1] - 0.3
    tipped = np.degrees(np.arccos(np.clip(run.up[:, 1], -1, 1)))
    sink = scene.note["top"] - run.z[late, 1]
    return {
        "sink_mm": 1e3 * float(sink.mean()),
        "still_moves_mm": 1e3 * float(np.ptp(sink)),
        "overlap_mm": 1e3 * float(max(deep)),
        "smallest_cell": float(squeeze.min()),
        "inside_out": int((squeeze <= 0).sum()),
        "tipped_deg": float(tipped[-1]),
        "most_tipped_deg": float(tipped.max()),
    }


def _plate(scene: Scene, run: Run) -> dict:
    """The stiffness with which this engine meets the measured heights best, and by how much it misses them then."""
    goal = np.array(HEIGHT_MM[scene.note["filling"]])
    goal = goal[0] - goal
    sinks = 1e3 * (run.z[0, 1] - run.z[:, 1])
    force = np.maximum.accumulate(np.convolve(np.pad(run.force[:, 1], 2, "edge"), np.ones(5) / 5, "valid"))
    force += 1e-9 * np.arange(len(force))

    def depths(scale: float) -> Array:
        at = np.interp(np.array(PLATE_N) / scale, force, sinks, right=np.nan)
        return at - at[0]

    def misses(scale: float) -> float:
        off = depths(scale) - goal
        return float(np.sqrt(np.mean(off[1:] ** 2))) if np.isfinite(off).all() else 1e3

    scales = np.geomspace(0.3, 4, 400)
    best = scales[np.argmin([misses(k) for k in scales])]
    return {
        "mu_best": float(best * scene.note["mu"]),
        "misses_mm": misses(best),
        "depths_mm": [round(float(d), 1) for d in depths(best)],
        "measured_mm": [round(float(d), 1) for d in goal],
        "smallest_cell": min(float(_squeeze(scene, x).min()) for x in run.x[-60::10]),
        "most_N": float(force[-1]),
    }


def _tip(scene: Scene, run: Run) -> dict:
    """Where the free end hangs, against the elastica."""
    end = scene.soft.x[:, 0] > scene.note["length"] - 1e-9
    reach, drop = run.x[-1][end, 0].mean(), -run.x[-1][end, 2].mean()
    true_reach, true_drop = scene.note["tip"]
    return {
        "drop_mm": 1e3 * drop,
        "true_drop_mm": 1e3 * true_drop,
        "drop_error_%": 100 * (drop / true_drop - 1),
        "reach_error_%": 100 * (reach / true_reach - 1),
        "off_mm": 1e3 * float(np.hypot(reach - true_reach, drop - true_drop)),
        "drift_mm": 1e3 * float(np.abs(run.x[-1] - run.x[-2]).max()),
    }
