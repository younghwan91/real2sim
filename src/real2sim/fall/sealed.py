"""A prediction as one file: what is said about every frame after the last one that was seen, and what that rests on.

`prediction` puts it together, `page` and `picture` show it. Whoever scores it needs nothing but that file and the film.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Camera, Scene, geom
from . import told

HOW = {
    "frame": "Frames count from 0. A frame is a number with a fraction: the moment at which that thing is exposed in the film, whose rows are "
    "read one after the other from top to bottom.",
    "px": "Pixels on a picture of 1280 x 720, x to the right and y down, the middle of a thing as if nothing hid it.",
    "bands": "Of the drawn runs: the median, the middle 68 and the middle 95 of 100. With 40 runs the 95 are nearly the outermost runs. Of what "
    "is true or not: the share of the runs.",
    "best": "One run with every number at its middle. It is no median: hops and falls are not linear.",
    "outlines": "Of every run in every named frame, once around: a ball by 32 points, a block by the corners of its outline with sharp edges. "
    "Run 0 is the best one, the others are in the order of `runs`. A run in which the thing has left the pillows before that frame is not there.",
    "way": "For every frame after the last one seen, of the drawn runs in which the thing has not left the pillows by then (`runs`): x and y of "
    "its middle, px; 2.5, 16, 50, 84 and 97.5 of 100 lie below.",
    "free_fall": "Where the best start would take each middle if there were no pillows, x and y in px: where the film leaves this, it has touched.",
    "crests_down": "How far the line in which a pillow ends against the wall has gone down since frame 90, px, where it goes down most (`x`: the column); "
    "the middle of five columns, 10 px apart. Left out are the five columns at each end of what is seen of a pillow, and all in which the line of frame "
    "90 is steeper than 0.5 px per px: there a millimetre to the side looks like a fall.",
    "shares": "Where the spread of a number comes from, by a straight line through all runs, good to about 0.1; `left` is what no line explains.",
}
OF = {
    "touch_frame": 1,
    "deepest_m": 1,
    "rebound_m": 1,
    "rebound_frame": 1,
    "rest_frame": 1,
    "rest_px_x": 1,
    "rest_px_y": 1,
}


def prediction(
    kept: Mapping[str, Any], ways: Mapping[str, np.ndarray], scene: Scene, by_litre: Mapping[str, np.ndarray], camera: Camera, readout: float,
    last_seen: int, pairs: Mapping[str, str],
) -> dict[str, Any]:  # fmt: skip
    """`kept`, `ways`: `runs.json` and `ways.npz` of `fall.predict`; `by_litre`: how the first state changes with the litres. `pairs` {thing: the name of its friction on a pillow}."""
    runs = kept["runs"]
    done = [n for n, r in enumerate(runs) if "told" in r]
    things = list(runs[0]["told"]["outlines"])
    frames = list(runs[0]["told"]["outlines"][things[0]])
    numbers = [r["told"]["numbers"] if "told" in r else {} for r in runs]
    table = told.spread(numbers, [r["draw"]["set"] for r in runs])
    left = {
        i: {n: numbers[n][f"{i}:leaves_frame"] for n in done if numbers[n].get(f"{i}:leaves_frame") is not None}
        for i in things
    }
    there = lambda i, f: [n for n in done if float(f) <= left[i].get(n, np.inf)]
    answers: dict[str, dict[str, Any]] = {}
    for name, x in table.items():
        thing, _, what = name.partition(":")
        if not what.startswith("crest"):  # these are told frame by frame
            answers.setdefault(thing, {})[what] = x
    return told.plain({
        "last_frame_seen": last_seen,
        "lens_px": [camera.K[0, 0], camera.K[0, 2], camera.K[1, 2]],
        "frames_per_second": round(1 / float(np.diff(camera.t).mean()), 4),
        "radius_px": {i: _radius(runs[0]["told"]["outlines"][i]) for i in things}, "how_to_read": HOW,
        "numbers": {k: {"unit": unit, "is": text} for k, (unit, text) in told.NUMBERS.items()},
        "answers": answers,
        "shares": {i: _shares(runs, numbers, i, pairs[i]) for i in things},
        "way": {i: _way(ways, done[1:], left[i], i, camera, readout, last_seen) for i in things},
        "free_fall": {i: _free(scene, i, camera, readout, last_seen) for i in things},
        "outlines": {i: {f: {str(n): runs[n]["told"]["outlines"][i][f] for n in there(i, f)} for f in frames} for i in things},
        "crests": {i: {"columns": told.columns(camera), "best": x} for i, x in runs[0]["told"]["crests"].items()},
        "crests_down": _crests(runs, scene, by_litre, camera),
        "runs": [
            {"set": r["draw"]["set"], "litres": kept["litres"][0] + r["draw"]["litres_more"], "values": r["draw"]["values"],
             "start_moved_by": r["draw"]["start"], "did": r["told"]["numbers"] if "told" in r else None, "gave_up": r.get("gave_up"),
             "solver": r.get("solver"), "again": r.get("care")}
            for r in runs
        ],
        "half_the_steps": _halved(runs[0]),
        "pillows_alone_down_px": runs[0].get("alone"),
    })  # fmt: skip


def _shares(runs: Sequence[dict], numbers: Sequence[dict], thing: str, pair: str) -> dict[str, Any]:
    rows = [r["draw"] for r in runs[1:]]
    of = lambda name, absent=0.0: np.array([d["values"].get(name, absent) for d in rows], float)
    find = lambda what: next((n for n in rows[0]["values"] if n.endswith(f":{what}")), what)
    log = lambda name: np.log(np.maximum(of(name, 1.0), 1e-9))
    first = [d["start"][thing] for d in rows]
    causes = {
        "loose layer": [of(find("fluffed")) * (1 - of(find("fluffed_share"), 1.0)), np.array([d["set"] == "even" for d in rows], float)],
        "litres": [np.array([d["litres_more"] for d in rows])],
        "material": [log(find("young")), log(find("cover")), of(find("exponent"))],
        "friction and mass": [log(pair), log(f"/objects/{thing}:density")],
        "start": [np.array([s.get(what, [0.0] * 3)[k] for s in first]) for what, k in (("place", 0), ("place", 1), ("place", 2), ("speed", 0), ("speed", 1))],
    }  # fmt: skip
    used = {k: [(c - c.mean()) / c.std() for c in x if c.std() > 1e-12] for k, x in causes.items()}
    table = {k: np.stack(x, 1) for k, x in used.items() if x}
    column = lambda what: np.array([r.get(f"{thing}:{what}", np.nan) for r in numbers[1:]], float)
    return {what: told.shares(column(what), table) for what in OF}


def _crests(
    runs: Sequence[dict], scene: Scene, by_litre: Mapping[str, np.ndarray], camera: Camera
) -> dict[str, dict[str, Any]]:
    """{pillow: {frame: {"best", "all", every set, "x"}}} px."""
    from . import predict

    found: list[dict[str, float]] = []
    for r in runs:
        row = {}
        if "told" in r:
            first = predict.begin(scene, r["draw"], by_litre)
            for i, lines in r["told"]["crests"].items():
                start = told.line(first.cover0[i], scene.cover_faces[i], camera)
                down = told.lowered(np.array([start, *lines.values()], float))[1:]
                for f, x in zip(lines, down):
                    if np.isfinite(x.max()):
                        row |= {f"{i}:{f}": float(x.max()), f"{i}:{f}:x": float(told.columns(camera)[x.argmax()])}
        found.append(row)
    table, out = told.spread(found, [r["draw"]["set"] for r in runs]), {}
    for name, x in table.items():
        i, f, *column = name.split(":")
        place = out.setdefault(i, {}).setdefault(f, {})
        if column:
            place["x"] = x["all"].get("median")
        else:
            place |= x
    return out


def _way(
    ways: Mapping[str, np.ndarray], runs: Sequence[int], left: Mapping[int, float], thing: str, camera: Camera, readout: float, last_seen: int
) -> dict[str, dict]:  # fmt: skip
    """{frame: {"runs", "x" and "y": [2.5, 16, 50, 84, 97.5 %]}} px. `left` {run: the frame in which it has left the pillows}."""
    film, frames, places = camera.t[last_seen + 1 :], np.arange(last_seen + 1, len(camera.t)), []
    for n in runs:
        t, pos = ways[f"{n}/t"], ways[f"{n}/pos/{thing}"]
        uv = _seen(
            camera,
            film,
            lambda when, t=t, pos=pos: np.stack([np.interp(when, t, pos[:, k]) for k in range(3)], 1),
            readout,
        )
        uv[frames > left.get(n, np.inf)] = np.nan
        places.append(uv)
    out = {}
    for k, f in enumerate(frames):
        here = np.array([uv[k] for uv in places if np.isfinite(uv[k, 0])])
        out[str(f)] = {"runs": len(here)}
        if len(here):
            bands = np.quantile(here, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0).round(1)
            out[str(f)] |= {"x": bands[:, 0], "y": bands[:, 1]}
    return out


def _radius(outlines: Mapping[str, Sequence[Sequence[float]]]) -> float | None:
    """Px, about: of a ball in the first of these frames; None for a thing with corners."""
    ring = np.array(next(iter(outlines.values())), float)
    return round(float(np.linalg.norm(ring - ring.mean(0), axis=1).mean()), 1) if len(ring) > 12 else None


def _free(
    scene: Scene, thing: str, camera: Camera, readout: float, last_seen: int, frames: int = 8
) -> dict[str, list[float]]:
    """{frame: [x, y]} px."""
    pos, vel, down = scene.pos0[thing], scene.linvel0[thing], np.array([0, 0, geom.GRAVITY / 2])
    at = lambda when: pos + np.outer(when - scene.t0, vel) - np.outer((when - scene.t0) ** 2, down)
    uv = _seen(camera, camera.t[last_seen - 1 : last_seen + frames], at, readout).round(1)
    return {str(last_seen - 1 + k): row for k, row in enumerate(uv)}


def _seen(camera: Camera, film: np.ndarray, at: Callable[[np.ndarray], np.ndarray], readout: float) -> np.ndarray:
    """(F, 2) px: where a middle is seen in the frames at the times `film`, when its own row is exposed. `at` gives its places, m."""
    when = film
    for _ in range(4):
        uv = camera.project(at(when))[0]
        when = film + (np.clip(uv[:, 1] / camera.size[1], 0, 1) - 0.5) * readout
    return uv


def _halved(run: Mapping[str, Any]) -> dict[str, Any] | None:
    """What the best run says with its own steps and with steps half as long, up to the first rebound."""
    if "halved" not in run:
        return None
    early = [k for k in run["halved"] if k.partition(":")[2].startswith(("touch_", "deepest_", "rebound_"))]
    return {k: [run["told"]["numbers"][k], run["halved"][k]] for k in early}


def fingerprints(folders: Mapping[str, Path]) -> dict[str, str]:
    """{name: sha256 over the names and the bytes of all files in that folder, in the order of their names}."""
    out = {}
    for name, folder in folders.items():
        whole = hashlib.sha256()
        for file in sorted(f for f in Path(folder).rglob("*") if f.is_file() and "__pycache__" not in f.parts):
            whole.update(str(file.relative_to(folder)).encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
        out[name] = whole.hexdigest()
    return out


# --- for reading -----------------------------------------------------------------------------------

UNITS = {
    "m": ("cm", 100, 1),
    "frame": ("", 1, 1),
    "px": ("px", 1, 0),
    "m/s": ("m/s", 1, 2),
    "deg": ("deg", 1, 0),
    "": ("", 1, 0),
}


def page(said: Mapping[str, Any], title: str) -> str:
    """The same as a page of Markdown."""
    lines = [f"# {title}", "", *(x for text in said.get("what", []) for x in (text, ""))]
    for thing, numbers in said["answers"].items():
        sets = [k for k in next(iter(numbers.values())) if k not in ("best", "all")]
        lines += [
            f"## {thing.replace('_', ' ')}",
            "",
            _row(["", "median", "68 of 100", "95 of 100", *(f"{s}: median (68)" for s in sets), "best run"]),
        ]
        lines += [_row(["---"] * (5 + len(sets)))]
        for what, x in numbers.items():
            unit, text = told.NUMBERS[what]
            if unit.startswith("share"):
                row = [
                    f"**{_share(x['all'])}**",
                    "",
                    "",
                    *(_share(x[s]) for s in sets),
                    "" if x["best"] is None else ("yes" if x["best"] else "no"),
                ]
            else:
                row = [
                    f"**{_value(x['all'].get('median'), unit)}**",
                    _band(x["all"].get("68"), unit),
                    _band(x["all"].get("95"), unit),
                ]
                row += [f"{_value(x[s].get('median'), unit)} ({_band(x[s].get('68'), unit)})" for s in sets] + [
                    _value(x["best"], unit)
                ]
            lines += [_row([f"{what.replace('_', ' ')}: {text}", *row])]
        lines += [""]
    lines += ["## How far the pillows' line against the wall goes down, px", ""]
    for i, frames in said["crests_down"].items():
        sets = [k for k in next(iter(frames.values())) if k not in ("best", "all", "x")]
        lines += [
            _row(
                [
                    i.replace("_", " "),
                    "median",
                    "68 of 100",
                    "95 of 100",
                    *(f"{s}: median (68)" for s in sets),
                    "best run",
                    "in column",
                ]
            ),
            _row(["---"] * (6 + len(sets))),
        ]
        for f, x in frames.items():
            row = [f"**{_px(x['all'].get('median'))}**", _px(x["all"].get("68")), _px(x["all"].get("95"))]
            row += [f"{_px(x[s].get('median'))} ({_px(x[s].get('68'))})" for s in sets] + [
                _px(x["best"]),
                f"{x['x']:.0f}" if x.get("x") else "-",
            ]
            lines += [_row([f"frame {f}", *row])]
        lines += [""]
    lines += ["## Where the spread comes from", "", *_shares_table(said["shares"]), ""]
    if said["half_the_steps"]:
        lines += ["## The best run with steps half as long", "", _row(["", "steps as used", "half"]), _row(["---"] * 3)]
        for name, pair in said["half_the_steps"].items():
            thing, _, what = name.partition(":")
            lines += [
                _row([f"{thing}, {what.replace('_', ' ')}", *(_value(v, told.NUMBERS[what][0], 1) for v in pair)])
            ]
        lines += [""]
    if said["pillows_alone_down_px"]:
        frames = [*next(iter(said["pillows_alone_down_px"].values()))]
        lines += [
            "## How far the pillows sink by themselves",
            "",
            "In the engine a loose filling creeps even when nothing falls on it. These px are in the numbers above.",
            "",
        ]
        lines += [_row(["frame", *frames]), _row(["---"] * (1 + len(frames)))]
        lines += [_row([i, *(f"{x[f]:.1f}" for f in frames)]) for i, x in said["pillows_alone_down_px"].items()] + [""]
    for heading, key in (("Known to the one who set up the scene, and not used", "known_and_not_used"), ("What it rests on", "assumes"),
                         ("What may go wrong", "may_go_wrong")):  # fmt: skip
        lines += [f"## {heading}", "", *(f"- {x}" for x in said.get(key, [])), ""]
    lines += ["## How to read it", "", *(f"- **{k}**: {v}" for k, v in said["how_to_read"].items()), ""]
    lines += ["## Made of", "", *(f"- {k}: `{v}`" for k, v in said.get("made_of", {}).items()), ""]
    return "\n".join(lines)


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _value(x: float | None, unit: str, finer: int = 0) -> str:
    if x is None:
        return "-"
    name, by, places = UNITS[unit]
    return f"{round(x * by, places + finer) + 0.0:.{places + finer}f}" + (f" {name}" if name else "")


def _px(x: float | Sequence[float] | None) -> str:
    """A number, or from where to where."""
    if x is None:
        return "-"
    return " to ".join(map(_px, x)) if isinstance(x, Sequence) else f"{round(x, 1) + 0.0:.1f}"


def _band(x: Sequence[float] | None, unit: str) -> str:
    return "-" if x is None else f"{_value(x[0], unit).split(' ')[0]} to {_value(x[1], unit)}"


def _share(x: Mapping[str, Any]) -> str:
    return "-" if x.get("share") is None else f"{100 * x['share']:.0f} of 100"


def _shares_table(shares: Mapping[str, Mapping[str, Any]]) -> list[str]:
    causes = next((list(x) for i in shares.values() for x in i.values() if x), [])
    lines = [_row(["", *causes]), _row(["---"] * (1 + len(causes)))]
    for thing, table in shares.items():
        for what, x in table.items():
            lines += [
                _row(
                    [
                        f"{thing}, {what.replace('_', ' ')}",
                        *([f"{x[c]:.2f}" for c in causes] if x else ["-"] * len(causes)),
                    ]
                )
            ]
    return lines


INK, SOFT, GRID, PAPER = (25, 25, 25), (102, 102, 102), (225, 225, 225), (255, 255, 255)
HUES = ((37, 125, 224), (244, 114, 48), (0, 184, 148))  # one for each thing, in their order


def picture(said: Mapping[str, Any], seen: np.ndarray, title: str) -> np.ndarray:
    """(H, W, 3): the outlines of all runs in the named frames over the last picture that was seen, and the way of each middle."""
    from PIL import Image, ImageDraw, ImageFont

    big = 2  # drawn at twice the size
    font = lambda size: ImageFont.load_default(size * big)
    wide, gap = 1600, 16
    things = list(said["outlines"])
    frames = list(said["outlines"][things[0]])
    across = 4
    panel = (wide - gap * (across + 1)) // across
    scale = panel / seen.shape[1]
    tall = round(seen.shape[0] * scale)
    down = -(-(len(frames) + 1) // across)
    head, chart = 64, 300
    high = head + down * (tall + 28 + gap) + (chart + 70) * len(things)
    sheet = Image.new("RGB", (wide * big, high * big), PAPER)
    draw = ImageDraw.Draw(sheet, "RGBA")
    write = lambda x, y, text, size=15, ink=INK, anchor="la": draw.text(
        (x * big, y * big), text, ink, font(size), anchor
    )
    write(gap, 14, title, 22)
    under = Image.fromarray((255 - (255 - seen.astype(float)) * 0.45).astype(np.uint8)).resize(
        (panel * big, tall * big)
    )
    for n in range(len(frames) + 1):
        x, y = gap + (n % across) * (panel + gap), head + (n // across) * (tall + 28 + gap)
        if n == len(frames):  # the legend
            for k, i in enumerate(things):
                write(x + 40, y + 14 + 58 * k, i, 17)
                draw.line(
                    [(x * big, (y + 24 + 58 * k) * big), ((x + 30) * big, (y + 24 + 58 * k) * big)], HUES[k], 3 * big
                )
                write(x + 40, y + 36 + 58 * k, "thin: every run, thick: the best one", 13, SOFT)
            write(
                x,
                y + 24 + 58 * len(things),
                f"Behind them: frame {said['last_frame_seen']}, the last one seen.",
                13,
                SOFT,
            )
            continue
        write(x, y, f"frame {frames[n]}", 15)
        whole = sum(r["did"] is not None for r in said["runs"][1:])
        few = [
            f"{i} still there in {len([r for r in said['outlines'][i][frames[n]] if r != '0'])} of {whole}"
            for i in things
        ]
        write(
            x + panel,
            y + 2,
            ", ".join(t for i, t in zip(things, few) if said["answers"][i]["fallen_off"]["all"]["share"]),
            12,
            SOFT,
            "ra",
        )
        sheet.paste(under, (x * big, (y + 24) * big))
        lines = Image.new("RGBA", (panel * big, tall * big), (0, 0, 0, 0))
        pen = ImageDraw.Draw(lines)
        for k, i in enumerate(things):
            runs = said["outlines"][i][frames[n]]
            for run in [*(r for r in runs if r != "0"), *(["0"] if "0" in runs else [])]:
                ring = [(px * scale * big, py * scale * big) for px, py in runs[run]]
                pen.line(
                    [*ring, ring[0]], (*HUES[k], 255 if run == "0" else 110), (3 if run == "0" else 1) * big, "curve"
                )
        sheet.paste(lines, (x * big, (y + 24) * big), lines)
    top = head + down * (tall + 28 + gap)
    for k, i in enumerate(things):
        _fan(draw, big, write, (gap + 44, top + 30, wide - gap - 150, top + 30 + chart), said["way"][i], i, HUES[k])
        top += chart + 70
    return np.asarray(sheet.resize((wide, high), Image.Resampling.LANCZOS))


def _fan(
    draw: Any,
    big: int,
    write: Any,
    box: tuple[int, int, int, int],
    way: Mapping[str, Any],
    name: str,
    hue: tuple[int, ...],
) -> None:
    """Row of the middle against the frame: the median and the middle 68 and 95 of 100 runs. Down in the picture is down here."""
    x0, y0, x1, y1 = box
    way = {f: x for f, x in way.items() if x["runs"] > 1}
    frames = np.array([int(f) for f in way])
    rows = np.array([way[f]["y"] for f in way], float)  # (F, 5)
    low, high = 20 * np.floor(rows.min() / 20), 20 * np.ceil(rows.max() / 20)
    at = lambda f, v: (
        (x0 + (f - frames[0]) / np.ptp(frames) * (x1 - x0)) * big,
        (y0 + (v - low) / (high - low) * (y1 - y0)) * big,
    )
    many = {f: way[f]["runs"] for f in way}
    some = (
        ""
        if len(set(many.values())) == 1
        else f"; only runs in which it is still on a pillow, {many[str(frames[0])]} at first and {many[str(frames[-1])]} in frame {frames[-1]}"
    )
    write(x0, y0 - 24, f"{name}: row of its middle, px (down is down), against the frame{some}", 15)
    step = 20 if high - low <= 160 else 40
    for v in np.arange(low, high + 1, step):
        draw.line([at(frames[0], v), at(frames[-1], v)], GRID, big)
        write(x0 - 8, at(0, v)[1] / big, f"{v:.0f}", 13, SOFT, "rm")
    for f in range(100, int(frames[-1]) + 1, 20):
        write(at(f, low)[0] / big, y1 + 8, str(f), 13, SOFT, "ma")
    for a, b, strength in ((0, 4, 50), (1, 3, 80)):
        edge = [at(f, v) for f, v in zip(frames, rows[:, a])] + [at(f, v) for f, v in zip(frames[::-1], rows[::-1, b])]
        draw.polygon(edge, (*hue, strength))
    draw.line([at(f, v) for f, v in zip(frames, rows[:, 2])], hue, 2 * big, "curve")
    marks = sorted(
        ((rows[-1, 2], "median"), (rows[-1, 1], "68 of 100"), (rows[-1, 0], "95 of 100")), key=lambda m: -m[0]
    )
    y = np.inf
    for v, text in marks:  # upwards, each clear of the one below
        y = min(at(0, v)[1] / big, y - 17)
        write(x1 + 8, y, text, 13, SOFT, "lm")
