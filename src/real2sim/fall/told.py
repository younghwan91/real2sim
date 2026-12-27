"""What a run did, in numbers that can be read off a film, how they spread over many runs, and where that spread comes from.

A frame is a number with a fraction: frame 100 is the moment at which that thing is exposed in frame 100, wherever in the picture it is, for
the camera reads its rows one after the other. Heights are those of the middle of a thing.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

from ..contract import Camera, Rollout, Scene, geom
from .steps import REST

BOUNCE = 0.003  # m: a smaller hop is none
SOON = 0.25  # s after the first touch in which the deepest point is looked for
ENDS, STEEP = 5, 0.5  # columns at each end of a pillow whose line is not told, and a slope of it that is too steep
NUMBERS = {  # {name: (unit, what it is)}
    "fell_m": ("m", "how far its middle has fallen until then, from where it hung"),
    "touch_frame": ("frame", "it first presses on a pillow, with more than 0.02 N"),
    "touch_speed": ("m/s", "its speed just before"),
    "touch_px_y": ("px", "row of its middle at that moment"),
    "deepest_frame": ("frame", "its middle is lowest: before it first rises by 3 mm, at most 0.25 s after the touch"),
    "deepest_m": ("m", "how far its middle has come down since the first touch"),
    "deepest_px_y": ("px", "row of its middle at that moment"),
    "rebounds": ("share of the runs", "it rises by more than 3 mm afterwards"),
    "rebound_frame": ("frame", "top of the first rebound"),
    "rebound_m": ("m", "from the deepest point up to that top"),
    "rebound_over_touch_m": ("m", "that top over the height at the first touch; below 0: it does not come up to there again"),
    "rebound_px_y": ("px", "row of its middle at that top"),
    "hops": ("", "how many times it rises by more than 3 mm"),
    "fallen_off": ("share of the runs", "it has left the pillows. Where it ends then is not told: the wall behind them is not in the scene"),
    "leaves_frame": ("frame", "a pillow carries it for the last time. Only of runs in which it falls off"),
    "rests": ("share of the runs", "it has come to rest on a pillow before the last frame"),
    "rest_frame": ("frame", "from here on it is slower than 1 cm/s, half a pixel in a frame, and 0.5 rad/s. Only of runs in which it rests"),
    "rest_px_x": ("px", "column of its middle at the end. This and all that follows only of runs in which a pillow carries it then"),
    "rest_px_y": ("px", "row of its middle at the end"),
    "rest_x": ("m", "to the right, from the middle of the scene"),
    "rest_y": ("m", "away from the camera"),
    "rest_z": ("m", "over the table"),
    "moves_x": ("m", "to the right, from the first touch to the end"),
    "moves_y": ("m", "away from the camera, from the first touch to the end"),
    "on_left": ("share of the runs", "the left pillow carries it at the end"),
    "on_right": ("share of the runs", "the right pillow carries it at the end"),
    "in_the_gap": ("share of the runs", "both pillows hold it at the end"),
    "lies_flat": ("share of the runs", "at the end one of its two largest faces looks up"),
    "lies_on_its_edge": ("share of the runs", "at the end one of its two long narrow faces looks up"),
    "stands": ("share of the runs", "at the end one of its two smallest faces looks up"),
    "rest_lean_deg": ("deg", "how far that face is from level"),
    "crest_moves_before_px": ("px", "how far the line in which the pillow ends against the wall has moved when something first touches it. It should not"),
    "crest_down_px": ("px", "how far the line in which the pillow ends against the wall goes down at most, in the column where it goes down most"),
    "crest_down_frame": ("frame", "when that is"),
    "crest_down_px_x": ("px", "and in which column"),
    "crest_down_at_the_end_px": ("px", "the same in the last frame"),
    "shift_x_m": ("m", "how far the cover as a whole has gone to the right at the end"),
    "shift_y_m": ("m", "how far it has gone away from the camera at the end"),
    "largest_shift_m": ("m", "how far it goes at most, sideways"),
}  # fmt: skip
OF_A_FALL = [name for name in NUMBERS if not name.startswith(("crest", "shift", "largest"))]
SHARES = tuple(name for name, (unit, _) in NUMBERS.items() if unit.startswith("share"))
BANDS = {"median": (0.5,), "68": (0.16, 0.84), "95": (0.025, 0.975)}


def tell(
    scene: Scene, roll: Rollout, moved: Mapping[str, np.ndarray], went: Mapping[str, Any], camera: Camera, readout: float, frames: Sequence[int]
) -> dict[str, Any]:  # fmt: skip
    """`numbers` {"thing:name": value} as in `NUMBERS`, NaN where it did not happen; `outlines` {thing: {frame: [[x, y], ...]}} px on the
    working grid, as if nothing hid it; `crests` {pillow: {frame: rows}} at `columns`. `moved` and `went` are those of `steps.run`."""
    out, sizes, last, pillows = {}, _sizes(scene), float(roll.t[-1]), _left_first(scene)
    for i in scene.pos0:
        held = [j for j in pillows if j in went["carried_by"][i]]
        until = went["last_touch_s"].get(i, last) if went["left"][i] else last
        found = _falls(roll, i, camera, readout, sizes[i], float(scene.linvel0[i][2]), until, bool(held))
        found |= {"on_left": float(held == pillows[:1]), "on_right": float(held == pillows[-1:] and len(pillows) > 1)}
        found |= {"in_the_gap": float(len(held) > 1), "fallen_off": float(went["left"][i])}
        out |= {f"{i}:{k}": v for k, v in found.items()}
    crests = {}
    for i, start in scene.cover0.items():
        touch = min((c["t"] for c in roll.contacts if i in (c["a"], c["b"])), default=last)
        found, crests[i] = _pillow(start, scene.cover_faces[i], moved[i], roll.soft_t, camera, readout, frames, touch)
        out |= {f"{i}:{k}": v for k, v in found.items()}
    shown = {}
    for i in scene.pos0:
        at = lambda t, i=i: roll.at(i, np.minimum(t, last))
        shown[i] = {str(f): outline(camera, sizes[i], at, float(camera.t[f]), readout) for f in frames}
    return {"numbers": out, "outlines": shown, "crests": crests}


def sinks(
    scene: Scene, roll: Rollout, moved: Mapping[str, np.ndarray], camera: Camera, frames: Sequence[int]
) -> dict[str, dict[str, float]]:
    """{pillow: {frame: px by which its line against the wall has gone down, where it goes down most}}."""
    out = {}
    for i, start in scene.cover0.items():
        film, lines = _through(start, scene.cover_faces[i], moved[i], roll.soft_t, camera)
        down = lowered(lines).max(1)
        out[i] = {
            str(f): round(float(np.interp(camera.t[f], film, down)), 2)
            for f in frames
            if camera.t[f] <= film[-1] + 1e-6
        }
    return out


def columns(camera: Camera) -> np.ndarray:
    return np.arange(5, camera.size[0], 10)


def _left_first(scene: Scene) -> list[str]:
    return sorted(scene.soft0, key=lambda i: scene.soft0[i][:, 0].mean())


def _frame(camera: Camera, t: float, row: float, readout: float) -> float:
    """The frame, with a fraction, in which `row` is exposed at time t."""
    fps = 1 / float(np.diff(camera.t).mean())
    return (t - float(camera.t[0]) - (np.clip(row / camera.size[1], 0, 1) - 0.5) * readout) * fps


def _falls(
    roll: Rollout, name: str, camera: Camera, readout: float, size: np.ndarray, down: float, until: float, held: bool
) -> dict[str, float]:  # fmt: skip
    """`down`: m/s, how fast it goes up at the start of the run. `until`: s, when a pillow carries it for the last time, if it leaves
    them; `held`: at the end one carries it, and only then its last place is told."""
    pos, quat, t = roll.pos[name], roll.quat[name], roll.t
    rate, uv = 1 / float(t[1] - t[0]), camera.project(pos)[0]
    speed = np.linalg.norm(np.gradient(pos, axis=0), axis=1) * rate
    turning = np.append(geom.quat_angle(quat[1:], quat[:-1]), 0) * rate
    when = lambda k: _frame(camera, float(t[k]), float(uv[k, 1]), readout)
    out = dict.fromkeys(OF_A_FALL[: None if len(size) == 3 else -4], np.nan) | {"rests": 0.0}
    touched = [c["t"] for c in roll.contacts if name in (c["a"], c["b"])]
    if touched:
        k, stop = (min(int(np.searchsorted(t, x)), len(t) - 1) for x in (min(touched), until))
        z = pos[k : stop + 1, 2]
        low = _lowest(z[: int(SOON * rate)])
        tops = _tops(z[low:])
        marks = {"touch": k, "deepest": k + low} | ({"rebound": k + low + tops[0]} if tops else {})
        for what, n in marks.items():
            out[f"{what}_frame"], out[f"{what}_px_y"] = when(n), float(uv[n, 1])
        hung = pos[0, 2] + down**2 / (2 * geom.GRAVITY)
        out |= {
            "fell_m": float(hung - z[0]), "touch_speed": float(speed[max(k - 2, 0)]), "deepest_m": float(z[0] - z[low]),
            "rebounds": float(bool(tops)), "hops": float(len(tops)),
        }  # fmt: skip
        if tops:
            top = float(z[low + tops[0]])
            out |= {"rebound_m": top - float(z[low]), "rebound_over_touch_m": top - float(z[0])}
        if stop < len(t) - 1:
            out["leaves_frame"] = when(stop)
    if not held:
        return out
    out |= {"moves_x": float(pos[-1, 0] - pos[k, 0]), "moves_y": float(pos[-1, 1] - pos[k, 1])}
    out |= {"rest_px_x": float(uv[-1, 0]), "rest_px_y": float(uv[-1, 1])}
    out |= {f"rest_{a}": float(v) for a, v in zip("xyz", pos[-1])}
    moving = np.flatnonzero((speed > REST[0]) | (turning > REST[1]))
    still = int(moving[-1]) + 1 if len(moving) else 0
    if still < len(t) - 0.1 * rate:
        out |= {"rests": 1.0, "rest_frame": when(still)}
    if len(size) == 3:
        up = np.abs(geom.quat_to_mat(quat[-1])[2])
        axis = int(up.argmax())
        out["rest_lean_deg"] = float(np.degrees(np.arccos(np.clip(up[axis], 0, 1))))
        for n, side in enumerate(("lies_flat", "lies_on_its_edge", "stands")):
            out[side] = float(np.argsort(size)[n] == axis)
    return out


def _lowest(z: np.ndarray) -> int:
    """The lowest sample before z first rises by more than a hop."""
    low = 0
    for k in range(1, len(z)):
        if z[k] < z[low]:
            low = k
        elif z[k] - z[low] > BOUNCE:
            break
    return low


def _tops(z: np.ndarray) -> list[int]:
    """The highest sample of every hop."""
    found, low, high = [], 0, 0
    for k in range(1, len(z)):
        if z[k] > z[high]:
            high = k
        elif z[high] - z[k] > BOUNCE / 2:
            if z[high] - z[low] > BOUNCE:
                found.append(high)
            low = high = k
        if z[k] < z[low]:
            low = high = k
    return found if z[high] - z[low] <= BOUNCE else [*found, high]


def _sizes(scene: Scene) -> dict[str, np.ndarray]:
    """m: the diameter of a ball, the edges of a box."""
    import mujoco

    model, out = mujoco.MjModel.from_xml_path(str(scene.xml)), {}
    for i in scene.pos0:
        g = int(np.flatnonzero(model.geom_bodyid == model.body(i).id)[0])
        ball = model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        out[i] = 2 * np.array(model.geom_size[g][: 1 if ball else 3])
    return out


def outline(
    camera: Camera, size: np.ndarray, at: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], t: float, readout: float, count: int = 32
) -> list[list[float]]:  # fmt: skip
    """Px, once around: the rim of a ball, or a box with sharp edges, in the frame at time t. Every point stands where the thing is when
    its own row is exposed. `at(t (N,))`: places (N, 3) and quaternions (N, 4)."""
    box = len(size) == 3
    corners = size * np.array(list(itertools.product((-0.5, 0.5), repeat=3))) if box else None
    when = np.full(len(corners) if box else count, t)
    for _ in range(4):
        pos, quat = at(when)
        points = (
            np.einsum("nij,nj->ni", geom.quat_to_mat(quat), corners) + pos
            if box
            else _rim(camera.T()[:3, 3], pos, size[0] / 2)
        )
        uv = camera.project(points)[0]
        when = t + (np.clip(uv[:, 1] / camera.size[1], 0, 1) - 0.5) * readout
    return np.round(uv[ConvexHull(uv).vertices] if box else uv, 1).tolist()


def _rim(eye: np.ndarray, pos: np.ndarray, r: float) -> np.ndarray:
    """(N, 3): point k of N around the circle in which the lines of sight touch a ball that then is at pos[k]."""
    way = pos - eye
    far = np.linalg.norm(way, axis=1, keepdims=True)
    side = np.cross(way, [0, 0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up, angle = np.cross(side, way / far), (np.arange(len(pos)) * 2 * np.pi / len(pos))[:, None]
    return pos - way * (r / far) ** 2 + r * np.sqrt(1 - (r / far) ** 2) * (np.cos(angle) * side + np.sin(angle) * up)


def _pillow(
    start: np.ndarray, faces: np.ndarray, moved: np.ndarray, clock: np.ndarray, camera: Camera, readout: float, frames: Sequence[int],
    touch: float,
) -> tuple[dict[str, float], dict[str, list]]:  # fmt: skip
    """Of one pillow, which something touches at `touch` s for the first time: how far the line in which it ends against the wall goes down, and
    whether it slides; and that line at `frames`."""
    film, lines = _through(start, faces, moved, clock, camera)
    down = lowered(lines)
    n = int(down.max(1).argmax())
    c, shift = int(down[n].argmax()), moved.mean(1)
    before = np.abs(np.where(np.isfinite(down), down, 0)).max(1)
    found = {
        "crest_moves_before_px": float(np.interp(touch, film, before)), "crest_down_px": float(down[n, c]), "crest_down_frame": _frame(camera, float(film[n]), float(lines[n, c]), readout),
        "crest_down_px_x": float(columns(camera)[c]), "crest_down_at_the_end_px": float(down[-1].max()),
        "shift_x_m": float(shift[-1, 0]), "shift_y_m": float(shift[-1, 1]),
        "largest_shift_m": float(np.linalg.norm(shift[:, :2], axis=1).max()),
    }  # fmt: skip
    pick = {str(f): lines[int(np.clip(np.searchsorted(film, camera.t[f] - 1e-6), 0, len(film) - 1))] for f in frames}
    return found, {f: [round(float(v), 1) if np.isfinite(v) else None for v in x] for f, x in pick.items()}


def _through(
    start: np.ndarray, faces: np.ndarray, moved: np.ndarray, clock: np.ndarray, camera: Camera
) -> tuple[np.ndarray, np.ndarray]:
    """The times (F,) of the frames in a run, and in each of them the line (F, C) in which a pillow ends against the wall, px."""
    film = camera.t[(camera.t >= clock[0] - 1e-6) & (camera.t <= clock[-1] + 1e-6)]
    rows = [min(int(np.searchsorted(clock, t - 1e-6)), len(clock) - 1) for t in film]
    return film, np.array([line(start + moved[k], faces, camera) for k in rows])


def line(places: np.ndarray, faces: np.ndarray, camera: Camera) -> np.ndarray:
    """(C,) px at `columns`: where a pillow, the nodes of its cover at `places`, ends against the wall; NaN beside it."""
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    return crest(camera.project(places)[0], edges, columns(camera))


def lowered(lines: np.ndarray) -> np.ndarray:
    """(F, C) px by which the line has gone down since the first frame, the middle of five columns; -inf where that says nothing: near the ends of
    the pillow, and wherever the line is steep, so that a millimetre to the side looks like a fall."""
    seen = np.flatnonzero(np.isfinite(lines).all(0))
    inside = np.zeros(lines.shape[1], bool)
    if len(seen) > 2 * ENDS:
        inside[seen[ENDS] : seen[-ENDS]] = True
        inside[np.abs(np.gradient(lines[0], 10.0)) > STEEP] = False
    five = np.median(np.stack([np.roll(lines - lines[0], k, axis=1) for k in range(-2, 3)]), axis=0)
    return np.where(inside & np.isfinite(five).all(0), five, -np.inf)


def crest(uv: np.ndarray, edges: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """(C,) the highest row in which any edge between the places uv (N, 2) px crosses each column; NaN where none does."""
    a, b = uv[edges[:, 0]], uv[edges[:, 1]]
    long, out = b[:, 0] - a[:, 0], np.full(len(columns), np.nan)
    for n, c in enumerate(columns):
        k = ((a[:, 0] - c) * (b[:, 0] - c) <= 0) & (np.abs(long) > 1e-9)
        if k.any():
            out[n] = (a[k, 1] + (c - a[k, 0]) / long[k] * (b[k, 1] - a[k, 1])).min()
    return out


# --- many runs -------------------------------------------------------------------------------------


def spread(numbers: Sequence[Mapping[str, float]], sets: Sequence[str]) -> dict[str, dict[str, Any]]:
    """{"thing:name": {"best", "all", and every set}}. `best` is the first run; the others are told together and set by set: the median, the
    middle 68 and 95 %, and of how many runs. Of what is true or not: the share of the runs. A run without the number does not count."""
    kinds = {"all": [True] * (len(sets) - 1)} | {s: [s == t for t in sets[1:]] for s in dict.fromkeys(sets[1:])}
    out: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(k for r in numbers for k in r):
        x = np.array([r.get(name, np.nan) for r in numbers], float)
        out[name] = {"best": _tidy(x[0])}
        for label, member in kinds.items():
            here = x[1:][np.array(member, bool)]
            here = here[np.isfinite(here)]
            if not len(here):
                out[name][label] = {"runs": 0}
            elif name.partition(":")[2] in SHARES:
                out[name][label] = {"share": _tidy(here.mean()), "runs": len(here)}
            else:
                bands = {k: [_tidy(v) for v in np.quantile(here, q)] for k, q in BANDS.items()}
                out[name][label] = bands | {"median": bands["median"][0], "runs": len(here)}
    return out


def plain(x: Any) -> Any:
    """The same for a JSON file: numbers of Python's own, and None for what is not a number."""
    if isinstance(x, Mapping):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def _tidy(x: float) -> float | None:
    return round(float(x), 4) if np.isfinite(x) else None


def shares(y: np.ndarray, causes: Mapping[str, np.ndarray]) -> dict[str, float] | None:
    """Where the spread of y (R,) comes from. `causes` {name: (R, K) numbers that were drawn}. A straight line through all runs explains y by
    them; each cause gets what it adds to R^2, the mean over all orders in which they can be taken in. `left` is what no line explains. R^2 is
    corrected for the number of causes, but with 40 runs a share is only good to some 0.1. None: too few runs, or no spread."""
    ok, names = np.isfinite(y), sorted(causes)
    many, wide = int(ok.sum()), sum(x.shape[1] for x in causes.values())
    if many < wide + 5 or np.ptp(y[ok]) < 1e-9:
        return None
    y = y[ok] - y[ok].mean()
    explained = {(): 0.0}
    for some in (c for n in range(1, len(names) + 1) for c in itertools.combinations(names, n)):
        A = np.concatenate([np.ones((many, 1)), *(causes[k][ok] for k in some)], 1)
        left = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        explained[some] = max(1 - (left @ left) / (many - np.linalg.matrix_rank(A)) / (y @ y) * (many - 1), 0.0)
    out, orders = dict.fromkeys(names, 0.0), list(itertools.permutations(names))
    for order in orders:
        for k, name in enumerate(order):
            out[name] += (explained[tuple(sorted(order[: k + 1]))] - explained[tuple(sorted(order[:k]))]) / len(orders)
    return {k: round(v, 2) for k, v in out.items()} | {"left": round(1 - explained[tuple(names)], 2)}
