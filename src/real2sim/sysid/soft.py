"""`sysid.soft`: the numbers of a soft thing into which a weight sinks, each with the doubt that is left.

    lead        the weight follows its measured way, so neither the hand nor the strap enters: compared is what the soft thing
                does with it
    runs        a few hundred of them with random numbers, side by side; the last third where the first two thirds point to. What
                is lost there is missing where it counts, so the fit refuses when that is more than a few
    foretell    what a run with any other numbers would show (`emulator`), with its error measured by leaving runs out
    draw        numbers in proportion to first guess times agreement with the video (`temper`)

Compared are, up to the frame `last` and no further: the force on the weight, when something in the video is a scale; the rim
of cloth before the weight; and places followed on the cloth. Each of them has an error that lasts, alike at neighbouring
depths and places, so a hundred frames are not a hundred witnesses. What all readings share is an unknown of its own: a factor
and a shift of the scale, what the scale keeps to itself because a band pulls less on its way back, and one factor on the size
of every movement of the cloth, which no engine gets right before its cloth is cut very fine. As noise around what was
measured such a factor would pull the answer. The way of the weight is known least along the line of sight. It is moved along
it as a whole, for a weight that comes down a centimetre farther back lifts the front edge as another pillow would.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr, ndtri
from scipy.stats.qmc import LatinHypercube

from ..contract import Assets, Camera, Masks, Params, Poses, Refused, Rollout, Scene, Tracks, geom, load_engine, mesh
from .emulator import Emulator
from .search import BOTH, IDENTIFIED, PRIOR, Unknown, guessed
from .temper import tempered

EVERY = 4  # frames between two that are compared
SQUARE = 40  # px: places closer than this are one witness
HELD = 1.0  # px: a place whose sigma grows beyond this is not used
ALONG, ACROSS = 0.03, 150.0  # m of depth and px within which errors of the model are alike
FACTOR, SHIFT = 0.22, 1.5  # sigma of the scale's factor (of its logarithm) and of its shift, N
SIZE = (0.0, 0.8)  # ln of the factor on the movements of the cloth, and its sigma: as good as free
FORCE_OFF, RIM_OFF = 0.08, 1.5  # what stays open with every number right: share of the force, px
PLACE_OFF, PLACE_SHARE = 1.2, 0.12  # and for the places: px, share of their movement
EARLY = 5.0  # N of force within which a scale comes to keep `lag` to itself
SMALL = 0.5  # N: forces are foretold as ln(force + SMALL)
DRAWS = 30  # joint draws that go into `Params.fit`, for whoever predicts something with them
REACH = 2.0  # sigmas of a first guess, to either side, that the runs cover
BEFORE = 4  # frames from the start of a run to the touch: nothing moves there, and the places are counted from two frames before it
EACH = 4  # runs at least, among those that are spread evenly, for each number that is looked for
BLIND = 0.25  # share of the runs where the video points to that may be lost
AWAY = "away"  # m, how far the whole way of the weight is moved along the line of sight


@dataclasses.dataclass(frozen=True)
class Seen:
    """What the video shows, or what a run shows in its place; `frames` are those of rim and places."""

    force: np.ndarray  # (R,) N, mean over the frames of each row of the scale
    rim: np.ndarray  # (F,) px, lowest row in which the weight shows
    places: np.ndarray  # (F, S, 2) px moved since the first frame, mean over the places in a square


@dataclasses.dataclass(frozen=True)
class Lost:
    """Of a run that did not come to its end."""

    why: str


@dataclasses.dataclass(frozen=True)
class Look:
    """Where and when to look, the same for the video and for every run."""

    frames: np.ndarray  # (F,)
    t: np.ndarray  # (F,) s
    depth: np.ndarray  # (F,) m, how far the weight has sunk
    rows: np.ndarray  # (R, 2) first and last frame of each reading of the scale
    row_t: np.ndarray  # (R, 2) s
    row_depth: np.ndarray  # (R,) m
    row_sigma: np.ndarray  # (R,) N
    columns: np.ndarray  # (C,) px
    ties: tuple[np.ndarray, np.ndarray]  # nodes and weights of the followed places
    square: np.ndarray  # (N,) the square of each place
    middle: np.ndarray  # (S, 2) px


def fit(
    scene: Scene, params: Params, poses: Poses, tracks: Tracks, masks: Masks, camera: Camera, assets: Assets, *,
    engine: str, settings: Mapping[str, object], scale: Sequence[Sequence[float]], lag: float, touch: float, last: int,
    held: Sequence[str], way_sigma_m: float, runs: int, cores: int, patience_s: float, seed: int,
) -> Params:  # fmt: skip
    """`scale`: rows of first frame, last frame, N, sigma, what a scale in the video reads as force on the weight. `lag`: N, the
    most that this scale keeps to itself. `touch`: the frame of the first contact. `held`: ends of names that are not looked
    for. Without a scale nothing says how stiff the thing is, only how its parts compare. The logarithm of the evidence in the
    report lets two bodies, or two sets of names, be compared by the same video, but only when both were compared with it at the
    same number of `squares`: every reading more changes the evidence by itself."""
    if len(scene.soft) != 1 or len({r.body for r in scene.ropes}) != 1:
        raise Refused("not_this_scene", "this fit is for one weight on a rope that sinks into one soft thing")
    (thing,), weight = scene.soft, scene.ropes[0].body
    if not (scene.metric and camera.metric and assets.metric and poses.metric):
        raise Refused("not_metric", "without a known length a force gives no stiffness")
    if camera.T_world_cam.ndim > 2:
        raise Refused("moving_camera", "the runs are looked at from one place")
    look, video = watched(poses, tracks, masks, camera, assets, weight, thing, scale, touch, last)
    unknowns = doubted(params, scene, thing, held, way_sigma_m)
    rng, n, few = np.random.default_rng(seed), len(unknowns), runs // 3
    if runs - few < EACH * n:
        raise Refused("too_few_runs", f"{runs} runs for {n} unknowns, and it takes at least {(3 * EACH * n - 1) // 2}")
    lead, still = led(scene, poses, weight, int(touch) - BEFORE, last), _without_ropes(params)
    press = Press(engine, settings, lead, still, look, weight, thing, camera, assets)

    def run(x: np.ndarray, needed: float, where: str = "") -> tuple[np.ndarray, list[Seen | Lost]]:
        rows = [{u.name: u.value(v) for u, v in zip(unknowns, row)} for row in x]
        made = many(press, rows, cores, patience_s * len(rows) / runs)
        why = Counter(m.why for m in made if isinstance(m, Lost))
        if len(made) - why.total() < needed:
            raise Refused("blew_up", f"{why.total()} of {len(made)} runs{where} did not come to an end: {dict(why)}")
        return x, made

    def shown(*parts: tuple[np.ndarray, list[Seen | Lost]]) -> tuple[np.ndarray, list[Seen]]:
        pairs = [(row, m) for part in parts for row, m in zip(*part) if isinstance(m, Seen)]
        return np.array([row for row, _ in pairs]), [m for _, m in pairs]

    even = run(evenly(rng, unknowns, runs - few), max(EACH * n, (runs - few) / 2))
    draws, _ = posterior(rng, unknowns, Comparison(video, look, learnt(*shown(even))), lag)
    pointed = run(
        draws[rng.choice(len(draws), few, replace=False), :n], (1 - BLIND) * few, " where the video points to"
    )
    x, seen = shown(even, pointed)
    says = Comparison(video, look, learnt(x, seen))
    draws, evidence = posterior(rng, unknowns, says, lag)
    factor, shift, size, kept = np.median(draws[:, n:], 0)
    report = {
        "status": "fitted", "engine": engine, "settings": dict(settings), "last_frame": last, "rollouts": len(x), "lost": lost(unknowns, even, pointed),
        "evidence": round(evidence, 1), "squares": len(look.middle), "misses": says.misses(draws), "scale_factor": round(float(np.exp(factor)), 3),
        "scale_shift_N": round(float(shift), 2), "scale_lag_N": round(float(kept), 1),
        "size_factor": round(float(np.exp(size)), 3),
        "bodies": {thing: mesh.digest(scene.cells[thing])},
    }  # fmt: skip
    if way_sigma_m:
        report["way_moved_mm"] = [round(float(1e3 * v), 1) for v in (draws[:, n - 1].mean(), draws[:, n - 1].std())]
    source = f"sysid.soft: {len(x)} runs of {engine} against the clip to frame {last}"
    return written(params, unknowns, draws, engine, source, report)


def doubted(params: Params, scene: Scene, thing: str, held: Sequence[str], way_sigma_m: float) -> list[Unknown]:
    """What is looked for, last the way of the weight when it is in doubt."""
    found = [u for u in guessed(params.values) if _of(u.name, scene, thing) and not u.name.endswith(tuple(held))]
    return near([*found, *([Unknown(AWAY, 0.0, -np.inf, np.inf, way_sigma_m)] if way_sigma_m else [])])


def near(unknowns: Sequence[Unknown]) -> list[Unknown]:
    """Each within REACH sigmas of its first guess."""
    low, high = (lambda u: max(u.low, u.guess - REACH * u.sigma)), (lambda u: min(u.high, u.guess + REACH * u.sigma))
    return [dataclasses.replace(u, low=low(u), high=high(u)) for u in unknowns]


def evenly(rng: np.random.Generator, unknowns: Sequence[Unknown], count: int) -> np.ndarray:
    """(count, numbers) spread evenly over all ranges at once."""
    low, high = np.array([[u.low, u.high] for u in unknowns]).T
    return low + (high - low) * LatinHypercube(len(unknowns), rng=rng).random(count)


def lost(unknowns: Sequence[Unknown], even: tuple, pointed: tuple) -> dict:
    """How many runs gave nothing, those spread evenly and those where the video points to; why; and the lowest, the middle and the
    highest value that each number had in them."""
    rows = [(row, m.why) for x, made in (even, pointed) for row, m in zip(x, made) if isinstance(m, Lost)]
    count = lambda made: sum(isinstance(m, Lost) for m in made)
    told = {"first": count(even[1]), "where_the_video_points": count(pointed[1])}
    if not rows:
        return told
    columns = np.quantile([row for row, _ in rows], [0, 0.5, 1], axis=0).T
    where = {u.name: [float(f"{u.value(v):.4g}") for v in column] for u, column in zip(unknowns, columns)}
    return told | {"why": dict(Counter(why for _, why in rows)), "where": where}


def _of(name: str, scene: Scene, thing: str) -> bool:
    """Whether a number belongs to the soft thing or to what it touches. How heavy it is shows in no slow push."""
    about, what = name.rsplit("/", 1)[1].split(":")
    if name.startswith("/objects/"):
        return about == thing and what.startswith("fluffed")
    return name.startswith("/materials/") or (what == "friction" and scene.surfaces[thing] in about.split("__"))


def _without_ropes(params: Params) -> Params:
    return Params({k: q for k, q in params.values.items() if not k.startswith("/ropes/")})


def compared(touch: float, last: int) -> np.ndarray:
    """The frames of rim and places: one before the contact, then from where the cloth has begun to move."""
    return np.r_[int(touch) - 2, np.arange(int(touch) + 8, last + 1, EVERY)]


def watched(
    poses: Poses, tracks: Tracks, masks: Masks, camera: Camera, assets: Assets, weight: str, thing: str,
    scale: Sequence[Sequence[float]], touch: float, last: int,
) -> tuple[Look, Seen]:  # fmt: skip
    """Where to look, and what the video shows there."""
    frames = compared(touch, last)
    row = {int(f): k for k, f in enumerate(tracks.frames)}
    if missing := [int(f) for f in frames if int(f) not in row]:
        raise Refused("not_followed", f"the tracks have no frames {missing}")
    at = [row[int(f)] for f in frames]
    columns, nodes, weights = tracks.ties(thing, assets.outside(thing)[1])
    uv, sigma = tracks.uv[at][:, columns], tracks.sigma[at][:, columns]
    good = np.isfinite(uv).all((0, 2)) & (sigma <= HELD).all(0)
    if good.sum() < 20:
        raise Refused("not_followed", f"only {good.sum()} places on {thing} are followed to frame {last}")
    uv = uv[:, good]
    _, square = np.unique(np.floor(uv[0] / SQUARE).astype(int) @ [10000, 1], return_inverse=True)
    middle = np.stack([uv[0, square == k].mean(0) for k in range(square.max() + 1)])
    mask = masks.mask(weight)[[int(np.flatnonzero(masks.frames == f)[0]) for f in frames]]
    wide = np.flatnonzero(mask[-1].any(0))
    across = np.linspace(*np.quantile(wide, [0.25, 0.75]), 5).round()
    rim = [np.mean([np.flatnonzero(m[:, int(c) - 2 : int(c) + 3].any(1)).max() for c in across]) for m in mask]
    z = np.interp([touch, *frames], poses.frames, poses.pos[weight][:, 2])
    ends = np.array([[a, b] for a, b, *_ in scale], int).reshape(-1, 2)
    reading = np.array([[n, s] for _, _, n, s in scale], float).reshape(-1, 2)
    if ends.max(initial=0) > last:
        raise Refused("held_back", f"the scale's rows go beyond frame {last}")
    clock = lambda f: np.interp(f, poses.frames, poses.t)
    middles = z[0] - np.interp(ends.mean(1), poses.frames, poses.pos[weight][:, 2])
    look = Look(
        frames, clock(frames), z[0] - z[1:], ends, clock(ends), middles, reading[:, 1], across,
        (nodes[good], weights[good]), square, middle,
    )  # fmt: skip
    return look, Seen(reading[:, 0], np.array(rim), gathered(uv, square))


def led(scene: Scene, poses: Poses, weight: str, first: int, last: int) -> Scene:
    """The scene from `first` to `last` with the weight as a driver on its measured way, nothing that holds it, and one shape of the soft
    thing for each frame: no more are looked at, and an engine takes its steps by them."""
    rows = np.flatnonzero((poses.frames >= first - 2) & (poses.frames <= last + 2))
    pos, quat = poses.pos[weight][rows], poses.quat[weight][rows]
    if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
        raise Refused("way_not_measured", f"{weight} has no pose in some of the frames {first} to {last}")
    without = {
        k: {i: v for i, v in getattr(scene, k).items() if i != weight} for k in ("pos0", "quat0", "linvel0", "angvel0")
    }
    t = {int(f): float(s) for f, s in zip(poses.frames, poses.t)}
    fps = (last - first) / (t[last] - t[first])
    return dataclasses.replace(
        scene, roles=scene.roles | {weight: "driver"}, ropes=[r for r in scene.ropes if r.body != weight],
        driver_t=scene.driver_t | {weight: poses.t[rows]}, driver_pos=scene.driver_pos | {weight: pos},
        driver_quat=scene.driver_quat | {weight: quat}, t0=t[first], duration=t[last] - t[first],
        soft_hz=fps, record_hz=16 * fps, **without,
    )  # fmt: skip


def shows(run: Rollout, look: Look, weight: str, thing: str, camera: Camera, assets: Assets) -> Seen:
    """What the camera and the scale would see of a run."""
    up, force = run.driver_force[weight][:, 2], []
    for a, b in look.row_t:
        there = (run.t >= a - 1e-6) & (run.t <= b + 1e-6)
        force.append(up[there].mean())
    faces = mesh.read_obj(assets.visual_path(thing)).faces
    own, rim = mesh.read_obj(assets.visual_path(weight)).vertices, []
    for t in look.t:
        pos, quat = run.at(weight, float(t))
        px, depth = camera.project(own @ geom.quat_to_mat(quat).T + pos)
        cloth, behind = camera.project(run.surface(assets, thing, float(t)))
        rim.append(rim_row(px, cloth, behind, faces, float(np.median(depth)), look.columns))
    at = camera.project(mesh.carry(run.outside(thing, look.t), *look.ties).reshape(-1, 3))[0]
    return Seen(np.array(force), np.array(rim), gathered(at.reshape(len(look.t), -1, 2), look.square))


def rim_row(
    px: np.ndarray, cloth: np.ndarray, depth: np.ndarray, faces: np.ndarray, weight: float, columns: np.ndarray
) -> float:
    """Lowest row in which the weight shows, mean over the columns: its own lower edge, or the cloth that stands before it."""
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    a, b = cloth[edges[:, 0]], cloth[edges[:, 1]]
    before = (depth[edges].max(1) < weight) & (np.abs(a[:, 0] - b[:, 0]) > 1e-9)
    rows = []
    for c in columns:
        k = before & ((a[:, 0] - c) * (b[:, 0] - c) <= 0)
        share = (c - a[k, 0]) / (b[k, 0] - a[k, 0])
        near = np.abs(px[:, 0] - c) < 4
        rows.append(min((a[k, 1] + share * (b[k, 1] - a[k, 1])).min(initial=np.inf), px[near, 1].max(initial=-np.inf)))
    return float(np.mean(rows))


def gathered(uv: np.ndarray, square: np.ndarray) -> np.ndarray:
    """(F, S, 2) px: movement since the first row, mean over the places of a square."""
    moved = uv - uv[:1]
    return np.stack([moved[:, square == k].mean(1) for k in range(square.max() + 1)], 1)


# --- the comparison -------------------------------------------------------------------------------------


def learnt(x: np.ndarray, runs: Sequence[Seen]) -> dict[str, Emulator]:
    """What runs with other numbers would show, from these runs. Without a scale there is no force."""
    outputs = {
        "force": np.log(np.maximum([r.force for r in runs], 0) + SMALL),
        "rim": np.array([r.rim for r in runs]),
        "places": np.array([r.places[1:].reshape(-1) for r in runs]),
    }
    return {k: Emulator(x, y) for k, y in outputs.items() if y.size}


class Comparison:
    """The video against foretold runs. A row of numbers ends with four that belong to the measurement: ln of the scale's
    factor, its shift in N, ln of the factor on every movement of the cloth, and what the scale keeps to itself in N."""

    def __init__(self, video: Seen, look: Look, foretell: Mapping[str, Emulator]) -> None:
        self.foretell, self.count = foretell, foretell["rim"].x.shape[1]
        self.measured = {"force": video.force, "rim": video.rim, "places": video.places[1:].reshape(-1)}
        self.roots = {k: np.linalg.cholesky(self._open(k, look) + self._foretold_wrong(k)) for k in foretell}
        # A thousand numbers of the places follow from a dozen amounts, so their misfit is a small square form.
        e, root = self.foretell["places"], self.roots["places"]
        whole = solve_triangular(root, np.c_[e.mean, e.parts.T * e.scale, self.measured["places"]], lower=True)
        self.square, self.norm = whole.T @ whole, _norm(root)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Logarithm of how likely the video is with each row of numbers."""
        size = np.exp(x[:, [self.count + 2]])
        amounts = np.c_[size, size * self.foretell["places"].amounts_at(x[:, : self.count]), -np.ones(len(x))]
        total = self.norm - 0.5 * np.einsum("ni,ij,nj->n", amounts, self.square, amounts)
        for k, shown in self.shown(x, [k for k in self.foretell if k != "places"]).items():
            total += _likely(shown - self.measured[k], self.roots[k])
        return total

    def shown(self, x: np.ndarray, what: Sequence[str] = ()) -> dict[str, np.ndarray]:
        """What the video would show with each row of numbers."""
        numbers, (factor, shift, size, kept) = x[:, : self.count], x[:, self.count :].T[..., None]
        found = {k: self.foretell[k](numbers) for k in what or self.foretell}
        if "force" in found:
            force = np.maximum(np.exp(found["force"]) - SMALL, 0)
            found["force"] = np.exp(factor) * (force - kept * (1 - np.exp(-force / EARLY))) + shift
        if "places" in found:
            found["places"] = np.exp(size) * found["places"]
        return found

    def misses(self, x: np.ndarray) -> dict[str, float]:
        """Rms of film against the middle of these draws: N, px, px."""
        return {
            k: round(float(np.sqrt(((np.median(y, 0) - self.measured[k]) ** 2).mean())), 2)
            for k, y in self.shown(x).items()
        }

    def _open(self, what: str, look: Look) -> np.ndarray:
        """Covariance of what stays open between video and model though every number is right."""
        size = np.abs(self.measured[what])
        if what == "force":
            return np.diag(look.row_sigma**2) + FORCE_OFF**2 * np.outer(size, size) * _near(look.row_depth, ALONG)
        if what == "rim":
            return 0.25 * np.eye(len(size)) + RIM_OFF**2 * _near(look.depth, ALONG)
        frames, squares = len(look.depth) - 1, len(look.middle)
        depth, at = np.repeat(look.depth[1:], 2 * squares), np.tile(np.repeat(look.middle, 2, 0), (frames, 1))
        axis = np.tile([0, 1], frames * squares)
        apart = np.linalg.norm(at[:, None] - at[None], axis=-1)
        alike = _near(depth, ALONG) * np.exp(-apart / ACROSS) * (axis[:, None] == axis)
        return 0.04 * np.eye(len(size)) + (PLACE_OFF**2 + PLACE_SHARE**2 * np.outer(size, size)) * alike

    def _foretold_wrong(self, what: str) -> np.ndarray:
        error = self.foretell[what].error
        if what == "force":  # of the logarithm
            error = error * np.outer(self.measured[what].clip(0) + SMALL, self.measured[what].clip(0) + SMALL)
        return error


def _near(at: np.ndarray, reach: float) -> np.ndarray:
    return np.exp(-np.abs(at[:, None] - at[None]) / reach)


def _likely(off: np.ndarray, root: np.ndarray) -> np.ndarray:
    return _norm(root) - 0.5 * (solve_triangular(root, off.T, lower=True) ** 2).sum(0)


def _norm(root: np.ndarray) -> float:
    return -np.log(np.diag(root)).sum() - 0.5 * len(root) * np.log(2 * np.pi)


def posterior(
    rng: np.random.Generator, unknowns: Sequence[Unknown], says: Callable, lag: float = 0.0, count: int = 1500
) -> tuple[np.ndarray, float]:
    """(draws of the unknowns and of the four numbers of the measurement, logarithm of the evidence)."""
    low, high = np.array([u.low for u in unknowns]), np.array([u.high for u in unknowns])
    middle, sigma = np.array([u.guess for u in unknowns]), np.array([u.sigma for u in unknowns])
    own, wide, most = np.array([0.0, 0.0, SIZE[0]]), np.array([FACTOR, SHIFT, SIZE[1]]), max(lag, 1e-3)

    def draw(n: int) -> np.ndarray:
        x = middle + sigma * ndtri(
            rng.uniform(ndtr((low - middle) / sigma), ndtr((high - middle) / sigma), (n, len(low)))
        )
        x = np.clip(x, low, high)
        return np.c_[x, own + wide * rng.standard_normal((n, 3)), rng.uniform(0, most, n)]

    def before(x: np.ndarray) -> np.ndarray:
        numbers, kept = x[:, : len(low)], x[:, -1]
        there = ((numbers >= low) & (numbers <= high)).all(1) & (kept >= 0) & (kept <= most)
        off = ((numbers - middle) / sigma) ** 2, ((x[:, len(low) : -1] - own) / wide) ** 2
        return np.where(there, -0.5 * (off[0].sum(1) + off[1].sum(1)), -np.inf)

    return tempered(rng, draw, before, says, count)


def written(
    params: Params, unknowns: Sequence[Unknown], x: np.ndarray, engine: str, source: str, report: dict
) -> Params:
    """The draws as numbers. A number is identified when it is known twice as well as before and not at the end of its range;
    one that is hardly narrower than before stays its prior."""
    values = dict(params.values)
    told = {}
    columns = {u: column for u, column in zip(unknowns, x.T) if u.name in values}
    for u, column in columns.items():
        a, middle, b = np.quantile(column, [0.16, 0.5, 0.84])
        sigma, width = float(b - a) / 2, 0.03 * (u.high - u.low)
        free = min(middle - u.low, u.high - middle) > max(sigma, width)
        word = IDENTIFIED if sigma < u.sigma / 2 and free else PRIOR if sigma > 0.8 * u.sigma else BOTH
        told[u.name], was = word, values[u.name]
        if word == PRIOR:
            values[u.name] = dataclasses.replace(
                was, source=f"{was.source}; {PRIOR}: the clip cannot tell", identifiable=False
            )
            continue
        known = word == IDENTIFIED
        values[u.name] = dataclasses.replace(
            was, value=u.value(float(middle)), sigma=sigma, provenance="identified" if known else "estimated",
            source=source if known else f"{source}, {word}", identifiable=known,
            engine=engine if u.name.startswith("/materials/") else None,
        )  # fmt: skip
    few = np.linspace(0, len(x) - 1, DRAWS).astype(int)
    draws = {
        "names": [u.name for u in columns],
        "rows": [[float(f"{u.value(column[k]):.4g}") for u, column in columns.items()] for k in few],
    }
    return Params(values, {**report, "told": told, "draws": draws})


# --- runs side by side ------------------------------------------------------------------------------------


def many(
    job: Callable[[Mapping[str, float]], Seen | Lost], rows: Sequence[Mapping[str, float]], cores: int, seconds: float
) -> list[Seen | Lost]:
    """In processes of their own: engines keep threads and memory. What is not done after `seconds` is lost, so that one run that hangs
    does not cost all the others."""
    end, out = time.monotonic() + seconds, []
    with multiprocessing.get_context("spawn").Pool(cores, maxtasksperchild=1) as pool:
        for waiting in [pool.apply_async(job, (row,)) for row in rows]:
            try:
                out.append(waiting.get(max(end - time.monotonic(), 0)))
            except multiprocessing.TimeoutError:
                out.append(Lost("not done in time"))
    return out


@dataclasses.dataclass(frozen=True)
class Press:
    """One run and what is seen of it, for another process."""

    engine: str
    settings: Mapping[str, object]
    scene: Scene
    params: Params
    look: Look
    weight: str
    thing: str
    camera: Camera
    assets: Assets

    def __call__(self, numbers: Mapping[str, float]) -> Seen | Lost:
        numbers = dict(numbers)
        way = self.scene.driver_pos[self.weight]
        ahead = way.mean(0) - self.camera.T()[:3, 3]
        moved = way + numbers.pop(AWAY, 0.0) * ahead / np.linalg.norm(ahead)
        scene = dataclasses.replace(self.scene, driver_pos=self.scene.driver_pos | {self.weight: moved})
        with warnings.catch_warnings(record=True) as told:  # an engine warns of the run that it gives up
            run = load_engine(self.engine, scene, self.params, **self.settings).run([numbers])[0]
        if run is None:
            return Lost(str(told[-1].message) if told else "the engine does not say why")
        return shows(run, self.look, self.weight, self.thing, self.camera, self.assets)
