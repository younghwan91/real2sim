"""A sealed prediction against the film, for whoever may see the film: the masks go on where the prediction began.

Everything is measured in the picture, from the masks alone, with the words of `told.NUMBERS`: `track` follows the middle of each thing,
`events` finds what it does, `compare` holds that against the drawn runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

SEEN = 60  # px of a mask; with less a thing is hidden
LAG = 3.0  # px behind the undisturbed fall: it has touched
TURN = 4.0  # px: a smaller rise or fall is none
STAYS = 2.0  # px around its last place: it rests
WORDS = (
    "touch_frame",
    "deepest_frame",
    "deepest_px_y",
    "rebounds",
    "rebound_frame",
    "rebound_px_y",
    "rests",
    "rest_frame",
    "rest_px_x",
    "rest_px_y",
)


def track(shown: np.ndarray, radius: float | None, lens: Sequence[float]) -> np.ndarray:
    """(F, 2) px, the middle of a thing in every frame of its masks (F, H, W); NaN where it is hidden. A ball, about `radius` px, may be hidden
    in part. Of anything else it is the middle of what is seen. `lens`: focal length and middle of the picture, px."""
    out = np.full((len(shown), 2), np.nan)
    for k, mask in enumerate(shown):
        if mask.sum() >= SEEN:
            y, x = np.nonzero(mask)
            out[k] = (x.mean() + 0.5, y.mean() + 0.5) if radius is None else ball(mask, radius, lens)
    return out


def ball(mask: np.ndarray, radius: float, lens: Sequence[float], tries: int = 400) -> tuple[float, float]:
    """The middle of the ball on whose rim the most points of the mask's edge lie. Beside the middle of a picture a ball is no circle, but
    all lines of sight to its rim make one angle with the one to its middle: d n = 1 with n along that one."""
    focal, x0, y0 = lens
    padded = np.pad(mask, 1)
    inner = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    y, x = np.nonzero(mask & ~inner)
    d = np.stack([(x + 0.5 - x0) / focal, (y + 0.5 - y0) / focal, np.ones(len(x))], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    picks = d[np.random.default_rng(0).integers(len(d), size=(tries, 3))]
    picks = picks[np.abs(np.linalg.det(picks)) > 1e-9]
    n = np.linalg.solve(picks, np.ones((len(picks), 3, 1)))[..., 0]
    wide = np.arccos(np.clip(1 / np.linalg.norm(n, axis=1), -1, 1)) * focal  # px at the middle of the picture
    n = n[np.abs(wide / radius - 1) < 0.2]
    if not len(n):
        return float(x.mean() + 0.5), float(y.mean() + 0.5)
    off = lambda n: (
        np.abs(
            np.arccos(np.clip(d @ n.T / np.linalg.norm(n, axis=1), -1, 1)) - np.arccos(1 / np.linalg.norm(n, axis=1))
        )
        * focal
    )
    on = off(n) < 1.0
    near = d[on[:, on.sum(0).argmax()]]
    best = np.linalg.lstsq(near, np.ones(len(near)), rcond=None)[0]
    return float(x0 + focal * best[0] / best[2]), float(y0 + focal * best[1] / best[2])


def events(frames: np.ndarray, way: np.ndarray, free: Mapping[str, Sequence[float]], fps: float) -> dict[str, float]:
    """What the middle does, `way` (F, 2) px in `frames`. `free`: {frame: [x, y]} where it would be without a pillow; the first two of them are
    from before the touch and say by how much this way of measuring is off."""
    out = dict.fromkeys(WORDS, np.nan)
    row = {int(f): float(y) for f, y in zip(frames, way[:, 1]) if np.isfinite(y)}
    known = [int(f) for f in free if int(f) in row]
    if len(known) < 4:
        return out
    off = np.mean([row[f] - free[str(f)][1] for f in known[:2]])
    behind = {f: free[str(f)][1] + off - row[f] for f in known}
    late = [f for f in known if behind[f] > LAG and f + 1 in behind]
    if not late:
        return out
    # it is slowed down evenly at first, so the root of the way it lags behind grows evenly from the touch on
    one, two = np.sqrt(behind[late[0]]), np.sqrt(max(behind[late[0] + 1], behind[late[0]] + 1e-6))
    out["touch_frame"] = float(late[0] - min(one / (two - one), 1.5))
    f, y = np.array(sorted(row)), np.array([row[k] for k in sorted(row)])
    after = np.flatnonzero(f > out["touch_frame"])
    low = _turn(y[after], 0.25 * fps)
    out["deepest_frame"], out["deepest_px_y"] = _peak(f[after], y[after], low)
    rest = y[after][low:]
    top = _turn(-rest, len(rest))
    out["rebounds"] = float(rest[0] - rest[top] > TURN)
    if out["rebounds"]:
        out["rebound_frame"], out["rebound_px_y"] = _peak(f[after][low:], rest, top)
    ends = np.nanmedian(way[-5:], axis=0)
    apart = np.linalg.norm(way - ends, axis=1)
    moving = np.flatnonzero(~(apart <= STAYS))
    still = int(moving[-1]) + 1 if len(moving) else 0
    out |= {"rests": float(still < len(way) - 0.1 * fps), "rest_px_x": float(ends[0]), "rest_px_y": float(ends[1])}
    if out["rests"]:
        out["rest_frame"] = float(frames[still])
    return out


def _turn(y: np.ndarray, most: float) -> int:
    """The largest of y before it first falls by more than a turn, among the first `most`."""
    high = 0
    for k in range(1, len(y)):
        if y[k] > y[high] and k <= most:
            high = k
        elif y[high] - y[k] > TURN:
            break
    return high


def _peak(f: np.ndarray, y: np.ndarray, k: int) -> tuple[float, float]:
    """(frame, row) of the turning point at sample k, between the frames: a parabola through its neighbours."""
    if not 0 < k < len(y) - 1:
        return float(f[k]), float(y[k])
    a, b = (y[k + 1] + y[k - 1]) / 2 - y[k], (y[k + 1] - y[k - 1]) / 2
    s = float(np.clip(-b / (2 * a), -1, 1)) if abs(a) > 1e-9 else 0.0
    return float(f[k] + s), float(y[k] + b * s + a * s**2)


def overlap(mask: np.ndarray, outline: Sequence[Sequence[float]]) -> float:
    """Common area over whole area of a mask and of what an outline (px) encloses."""
    from PIL import Image, ImageDraw

    drawn = Image.new("1", mask.shape[::-1])
    ImageDraw.Draw(drawn).polygon([(x - 0.5, y - 0.5) for x, y in outline], fill=1)
    inside = np.asarray(drawn)
    return float((inside & mask).sum() / max((inside | mask).sum(), 1))


def compare(said: Mapping[str, Any], film: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, Any]]:
    """{"thing:name": {"film", "median", "in_68", "in_95", "lower"}}: `lower` is the share of the drawn runs with a smaller number. What is true
    or not has the share of the runs that say what the film says as `agree`."""
    out = {}
    runs = [r["did"] for r in said["runs"][1:] if r["did"]]
    for thing, numbers in film.items():
        for what, x in numbers.items():
            answer = said["answers"][thing][what]["all"]
            row: dict[str, Any] = {"film": x if np.isfinite(x) else None}
            if "share" in answer:
                row["agree"] = None if row["film"] is None else round(answer["share"] if x else 1 - answer["share"], 3)
            elif row["film"] is not None and "median" in answer:
                drawn = np.array([r[f"{thing}:{what}"] for r in runs if r[f"{thing}:{what}"] is not None])
                within = lambda band, x=x, answer=answer: bool(answer[band][0] <= x <= answer[band][1])
                row |= {
                    "median": answer["median"],
                    "in_68": within("68"),
                    "in_95": within("95"),
                    "lower": round(float((drawn < x).mean()), 3),
                }
            out[f"{thing}:{what}"] = row
    return out
