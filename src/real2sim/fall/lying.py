"""Two pillows that lie side by side, seen from above their middle, and the camera that sees them. No table is in the picture.

What such a view shows is the line of their crests against the wall and the two seams that run along the gap, away from the camera. A
pillow of known cut and filling looks like that from one height and at one tilt only: camera and pillows are found together, the pillows
first as they are sewn, then bent until crest and seams are the picture's. The cut is not asked of the picture: a flatter pillow and a
wider one look alike in it. Of the filling it says a little (`filling`). The shapes are those of `softshape`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from ..contract import Camera, Refused
from ..softshape import bend, pillow, raster
from ..softshape.sewn import Cushion, Sewn

COLUMN = 14  # px between two columns in which the crest is read
CREST, SEAM = 5.0, 3.0  # px, by which a sewn pillow that nobody has bent misses a real one
BESIDE = 20  # px on either side of the gap in which two crests cannot be told apart
YAW = 0.1  # rad, by which the pillows lie askew
UNSURE = 1.5  # px: what the shape of a sewn pillow, right in everything else, misses the crests by; less would be claiming too much


@dataclass
class Seen:
    """What one picture shows of the two: `left` lies to the left of the gap."""

    size: tuple[int, int]
    masks: dict[str, np.ndarray]  # (H, W) bool, the left one first
    seams: dict[str, np.ndarray]  # (N, 2) px, each pillow's seam at the gap, from far to near

    def __post_init__(self) -> None:
        both = np.any([*self.masks.values()], 0)
        gap = np.median(np.concatenate([*self.seams.values()])[:, 0])
        columns = np.arange(COLUMN // 2, self.size[0], COLUMN)
        self.columns = columns[(np.abs(columns - gap) > BESIDE) & both[:, columns].any(0)]
        self.crest = both[:, self.columns].argmax(0).astype(float)
        self.rows = {i: np.arange(s[0, 1] + 4, s[-1, 1] - 3, 10.0) for i, s in self.seams.items()}
        self.beside = {i: np.interp(self.rows[i], s[:, 1], s[:, 0]) for i, s in self.seams.items()}

    def evidence(self, name: str) -> bend.Evidence:
        others = np.any([m for i, m in self.masks.items() if i != name], 0)
        return bend.Evidence(pillow.outline(self.masks[name], others)[::2], self.seams[name][::2])


@dataclass
class View:
    """The camera as it is searched for; angles in rad, `down` > 0 looks down."""

    down: float
    roll: float
    height: float  # m above the table
    focal: float

    def camera(self, size: tuple[int, int], t: np.ndarray, sigma: float) -> Camera:
        c, s = np.cos(self.down), np.sin(self.down)
        up = -np.array([np.sin(self.roll) * c, np.cos(self.roll) * c, s])
        ahead = np.array([0, 0, 1.0]) - up * up[2]
        ahead /= np.linalg.norm(ahead)
        T = np.eye(4)
        T[:3, :3], T[2, 3] = np.stack([np.cross(ahead, up), ahead, up]), self.height
        K = np.array([[self.focal, 0, size[0] / 2], [0, self.focal, size[1] / 2], [0, 0, 1.0]])
        return Camera(size, K, T, t, metric=True, scale_anchor="known_size", scale_sigma=sigma)


def _laid(shape: Sewn, side: int, x: float, y: float, yaw: float) -> Sewn:
    """With the middle of its seam at the gap over (x, y) m; `side` 1: the gap is to its right."""
    c, s = np.cos(side * np.pi / 2 + yaw), np.sin(side * np.pi / 2 + yaw)
    v = shape.vertices @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    middle = v[shape.front[len(shape.front) // 2]]
    return shape.at(v + [x - middle[0], y - middle[1], 0])


def crest(camera: Camera, shapes: dict[str, Sewn], columns: np.ndarray) -> np.ndarray:
    """(C,) px: the highest row in which any pillow is drawn, per column."""
    top = np.full(len(columns), camera.size[1] * 1.05)
    for s in shapes.values():
        on = raster.look(s.vertices, s.faces, camera).face[:, columns] >= 0
        top = np.minimum(top, np.where(on.any(0), on.argmax(0), top))
    return top


@dataclass
class Lying:
    camera: Camera
    shapes: dict[str, Sewn]
    litres: float  # stuffed into each
    down: float
    roll: float
    off_px: tuple[float, float]  # rms of crest and seams while the pillows are not bent
    found: np.ndarray  # what the search ended with, for one that starts there


def lie(
    seen: Seen, cut: tuple[float, float], gathered: float, litres: float, focal: float, t: np.ndarray, sigma: float, tilt: tuple[float, float],
    roll: tuple[float, float],
    near: np.ndarray | None = None,
) -> Lying:  # fmt: skip
    """`cut` m, the side at the gap first. `tilt` and `roll`: value and sigma, rad, of what falls says about them."""
    names, shape = list(seen.masks), pillow._sewn(cut, litres, gathered)

    def scene(q: np.ndarray) -> tuple[Camera, dict[str, Sewn]]:
        camera = View(q[0], q[1], q[2], focal).camera(seen.size, t, sigma)
        return camera, {
            i: _laid(shape, side, *q[3 + 3 * k : 6 + 3 * k]) for k, (i, side) in enumerate(zip(names, (1, -1)))
        }

    def off(q: np.ndarray) -> np.ndarray:
        camera, shapes = scene(q)
        high = np.clip(crest(camera, shapes, seen.columns) - seen.crest, -120, 120) / CREST
        beside = []
        for i, s in shapes.items():
            uv = camera.project(s.vertices[s.front])[0]
            uv = uv[np.argsort(uv[:, 1])]
            beside.append((np.interp(seen.rows[i], uv[:, 1], uv[:, 0]) - seen.beside[i]) / SEAM)
        known = [
            (q[0] - tilt[0]) / tilt[1],
            (q[1] - roll[0]) / roll[1],
            q[5] / YAW,
            q[8] / YAW,
        ]
        return np.concatenate([high, *beside, 2 * np.array(known)])  # 2: neighbouring columns are wrong together

    step = np.array([0.0026, 0.0035, 0.004, 0.002, 0.006, 0.01, 0.002, 0.006, 0.01])

    def slope(q: np.ndarray) -> np.ndarray:
        return np.stack([(off(q + h) - off(q - h)) / (2 * h.max()) for h in np.diag(step)], 1)

    gap = np.array([s[-1, 0] for s in seen.seams.values()])
    ahead, height = 1.2 * cut[0], 0.4
    x = (gap - seen.size[0] / 2) / focal * ahead
    start = np.array([tilt[0], roll[0], height, x[0], ahead, 0, x[1], ahead, 0])
    if near is not None:
        start = near
    s = least_squares(off, start, jac=slope, x_scale=5 * step, loss="soft_l1", max_nfev=20 if near is None else 8)
    camera, shapes = scene(s.x)
    left = off(s.x)
    count = len(seen.columns)
    rms = float(np.sqrt(np.mean(left[:count] ** 2)) * CREST), float(np.sqrt(np.mean(left[count:-4] ** 2)) * SEAM)
    if rms[0] > 3 * CREST:
        raise Refused("pillows_not_found", f"two sewn pillows miss the line of the crests by {rms[0]:.0f} px")
    return Lying(camera, shapes, litres, float(s.x[0]), float(s.x[1]), rms, s.x)


def filling(fits: Sequence[Lying], prior: tuple[float, float]) -> tuple[float, float]:
    """Litres in each pillow and their sigma: what is known of them beforehand, times how well the crests fit at several fillings."""
    litres = np.linspace(prior[0] - 4 * prior[1], prior[0] + 4 * prior[1], 801)
    off = np.polyval(np.polyfit([f.litres for f in fits], [f.off_px[0] for f in fits], 2), litres)
    weight = np.exp(-0.5 * ((litres - prior[0]) / prior[1]) ** 2 - 0.5 * (off / UNSURE) ** 2)
    weight /= weight.sum()
    middle = float(weight @ litres)
    return middle, float(np.sqrt(weight @ (litres - middle) ** 2))


def bent(lying: Lying, seen: Seen) -> dict[str, pillow.Bent]:
    """Both together, bent until they fit the picture. The steps are those of `softshape.pillow.close`, but the
    filling stays as told."""
    see = {i: seen.evidence(i) for i in seen.masks}
    cushions = {i: Cushion(s, lying.litres / 1e3) for i, s in lying.shapes.items()}
    planes: dict[tuple[str, str], np.ndarray] = {}
    for pull, turns in pillow.COARSE:
        bend.settle(cushions, see, lying.camera, pull, turns, 100, planes)
    for i, c in cushions.items():
        fine = bend.regrid(c.shape, bend.halved(c.shape.a), bend.halved(c.shape.b))
        cushions[i] = Cushion(fine, c.volume, 3 * c.stiff)
    for pull, turns in pillow.FINE:
        bend.settle(cushions, see, lying.camera, pull, turns, 150, planes)
    found = {i: pillow.Bent(c.shape, c.volume, see[i]) for i, c in cushions.items()}
    for (one, other), (point, normal) in bend.upright(cushions, planes).items():
        found[one].planes.append((point, normal))
        found[other].planes.append((point, -normal))
    return found


def apart(found: dict[str, pillow.Bent], air: float = 5e-4) -> dict[str, pillow.Bent]:
    """The same with `air` m between them: they start touching without force."""
    (one, a), (other, b) = found.items()
    point, way = a.planes[0]
    out = {}
    for name, p, sign in ((one, a, 1.0), (other, b, -1.0)):
        v = p.shape.vertices.copy()
        deep = (v - point) @ way * sign + air / 2
        v -= np.maximum(deep, 0)[:, None] * way * sign
        out[name] = replace(p, shape=p.shape.at(v))
    return out
