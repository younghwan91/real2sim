"""One picture for people: where the computed crash is good and where it is not."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...contract import Clip
from . import film, lab
from .outline import Edges
from .places import Seen
from .rules import beside_b
from .score import At, Given
from .verdict import Line, counted

BIG = 2  # drawn at twice the size, then halved
INK, SOFT, GRID, PAPER = (25, 25, 25), (102, 102, 102), (228, 228, 228), (255, 255, 255)
BLUE, ORANGE, AQUA = (37, 125, 224), (244, 114, 48), (0, 184, 148)
HUES = {"real": INK, "computed": BLUE, "makers": ORANGE, "second": AQUA, "guess": ORANGE, "other": AQUA}
NAMES = {
    "real": "real car",
    "computed": "computed",
    "makers": "the makers' LS-DYNA",
    "second": "a second real car",
    "guess": "the guess without computing",
    "other": "another real car, same pole",
}
WORDS = {
    "kept": ((10, 172, 35), "+"),
    "broken": ((220, 60, 61), "x"),
    "open": ((251, 179, 21), "?"),
    "not measured": ((160, 160, 160), "-"),
}
WIDE, GAP, ACROSS = 2000, 20, 4
MEANT = {  # the lines in the words of somebody who has not read them
    "film/cabin_rms_share": "where the cabin is, first 0.1 s",
    "film/crush_off_share": "how far the cabin goes",
    "film/stop_off_ms": "when it stops",
    "film/back_off_share": "how far it springs back",
    "film/rise_off_share": "how high the rear rises",
    "film/fender_rms_mm": "how the fender folds",
    "film/bonnet_rms_mm": "how the bonnet folds",
    "crash/six_rms_mm": "crush at six places across",
    "crash/most_off_mm": "crush in the middle",
    "lab/speed_left": "speed below the left rear seat",
    "lab/speed_right": "speed below the right rear seat",
    "lab/engine_top": "speed of the engine",
    "lab/force": "force on the wall over time",
    "lab/force_peak_off_share": "largest force on the wall",
    "lab/force_end_off_ms": "when the wall is free",
    "run/energy_off_share": "energy made or lost by the run",
    "run/hourglass_share": "energy that elements cannot feel",
    "run/added_mass_share": "mass added by the engine",
    "pole/ahead_share": "how it is slowed down",
    "pole/turn_share": "how it turns",
    "pole/aside_share": "how it is pushed aside",
    "pole/force_share": "force on the pole",
    "pole/engine_share": "speed of the engine",
    "pole/door_share": "how far the left door is pushed back",
}
PICTURES_S = (0.03, 0.06, 0.1, 0.29)  # s after the touch


def draw(
    given: Given,
    here: At,
    records: Mapping[str, lab.Record],
    edges: Edges,
    judged: Sequence[Line],
    clip: Clip,
    knew: Mapping[str, str],
    why_not: str = "",
) -> np.ndarray:
    """(H, W, 3): four pictures of the film with both cars' places on them, four curves, and every line beside its limit. `knew`: of a course with fitted
    steel, what the fit could know of each line. `why_not`: there is no verdict, and why."""
    panel = (WIDE - GAP * (ACROSS + 1)) // ACROSS
    tall = panel * clip.size[1] // clip.size[0]
    charts, row = 300, 26
    top = 116 if knew else 96  # with fitted steel there is one more line to say
    middle = top + tall + 56
    high = middle + charts + 70 + row * (len(judged) + 2)
    page = _Page(high)
    page.text(
        GAP,
        16,
        "A computed crash beside the real one" + (f" - NOT A RESULT: {why_not}" if why_not else ""),
        26,
    )
    page.text(
        GAP,
        54,
        f"{given.course.origin or given.course.engine}; touch {here.touch * 1e3:.1f} ms after the trigger; {'no verdict' if why_not else counted(judged)}",
        15,
        SOFT,
    )
    if knew:
        page.text(GAP, 74, f"fitted steel: {beside_b()}", 15, SOFT)
    page.legend(WIDE - GAP, 20, ["real", "computed", *records])
    for n, t in enumerate(PICTURES_S):
        if t <= here.seen.t[-1]:
            page.picture(GAP + n * (panel + GAP), top, panel, clip, here.seen, edges, t)
    for n, (title, curves) in enumerate(_curves(here, records).items()):
        page.chart(
            (GAP + 46 + n * (panel + GAP), middle, GAP + n * (panel + GAP) + panel, middle + charts), title, curves
        )
    page.lines(middle + charts + 60, judged, row, not why_not, knew)
    return page.done()


def draw_curves(
    title: str,
    below: str,
    curves: Mapping[str, Mapping],
    judged: Sequence[Line],
    guess: Mapping[str, str],
    other: Mapping[str, float | None],
    near: Sequence[Mapping[str, float | None]],
    until: float,
) -> np.ndarray:
    """(H, W, 3): a row of curves and every line beside its limit, for a test of which nobody looks at a film. `guess`: {line: how far off it is};
    `other`: what another car in the same set-up scores; `near`: what the same car scores when the obstacle stands a little to either side, a stroke for
    each. The curves are shown `until` that time, ms."""
    panel, charts, row, top = (WIDE - GAP * (len(curves) + 1)) // len(curves), 300, 26, 100
    page = _Page(top + charts + 70 + row * (len(judged) + 2))
    page.text(GAP, 16, title, 26)
    page.text(GAP, 54, below, 15, SOFT)
    page.legend(WIDE - GAP, 20, list(next(iter(curves.values()))))
    for n, (name, its) in enumerate(curves.items()):
        left = GAP + n * (panel + GAP)
        page.chart((left + 46, top, left + panel, top + charts), name, its, until)
    known = lambda name: {} if other.get(name) is None else {"other": other[name]}
    strokes = lambda name: {"near": [x for its in near if (x := its[name]) is not None]}
    judged = [replace(its, line=its.line | known(its.line["metric"]) | strokes(its.line["metric"])) for its in judged]
    page.lines(top + charts + 60, judged, row, True, {}, guess)
    return page.done()


def _curves(here: At, records: Mapping[str, lab.Record]) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """{title: {who: (ms after the touch, value)}}."""
    everybody = {who: r for who, r in (("real", here.real), ("computed", here.made), *records.items()) if r is not None}
    n = film.rearmost(here.seen)
    way = {
        who: (r.t, r.way * 1e3)
        for who, r in everybody.items()
        if who not in ("real", "computed") and set(lab.SEATS) <= set(r.speed)
    }
    curves = {
        "way of the cabin, mm": {"real": (here.way.t, here.way.real * 1e3), "computed": (here.way.t, here.way.made * 1e3)} | way,
        "speed below the left rear seat, km/h": {who: (r.t, r.speed[lab.SEATS[0]] * 3.6) for who, r in everybody.items() if lab.SEATS[0] in r.speed},
        "force on the wall, kN": {who: (r.t, r.force / 1e3) for who, r in everybody.items() if r.force is not None},
        "how high the rear rises, mm": {who: (here.seen.t, x[:, n, 1] * 1e3) for who, x in (("real", here.seen.real), ("computed", here.seen.made))},
    }  # fmt: skip
    return {title: {who: (t * 1e3, x) for who, (t, x) in its.items()} for title, its in curves.items()}


@dataclass
class _Page:
    high: int

    def __post_init__(self) -> None:
        self.image = Image.new("RGB", (WIDE * BIG, self.high * BIG), PAPER)
        self.pen = ImageDraw.Draw(self.image, "RGBA")

    def done(self) -> np.ndarray:
        return np.asarray(self.image.resize((WIDE, self.high), Image.Resampling.LANCZOS))

    def text(self, x: float, y: float, words: str, size: int = 14, ink: tuple = INK, anchor: str = "la") -> float:
        """Writes, and says how wide it came out."""
        font = ImageFont.load_default(size * BIG)
        self.pen.text((x * BIG, y * BIG), words, ink, font, anchor)
        return self.pen.textlength(words, font) / BIG

    def line(self, points: np.ndarray, ink: tuple, width: float = 2) -> None:
        if len(points) > 1:
            self.pen.line([tuple(p) for p in np.asarray(points, float) * BIG], ink, round(width * BIG), "curve")

    def dot(self, x: float, y: float, ink: tuple, r: float = 4) -> None:
        for radius, colour in ((r + 1.5, PAPER), (r, ink)):
            self.pen.ellipse([(x - radius) * BIG, (y - radius) * BIG, (x + radius) * BIG, (y + radius) * BIG], colour)

    def legend(self, right: float, y: float, who: Sequence[str]) -> None:
        for name in reversed(who):
            right -= self.text(right, y, NAMES[name], 15, INK, "ra") + 8
            self.line(np.array([[right - 26, y + 9], [right, y + 9]]), HUES[name], 3)
            right -= 26 + 24

    def picture(self, x: int, y: int, wide: int, clip: Clip, seen: Seen, edges: Edges, t: float) -> None:
        """The film at that moment. A ring is where the real target is, a dot where the computed car has it, a line how far they are apart."""
        k = int(np.argmin(np.abs(seen.t - t)))
        scale = wide / clip.size[0]
        shown = Image.fromarray(clip.read(k, k + 1)[0]).resize(
            (wide * BIG, round(clip.size[1] * scale) * BIG), Image.Resampling.LANCZOS
        )
        self.image.paste(shown, (x * BIG, y * BIG))
        place = lambda uv: (x + uv[0] * scale, y + uv[1] * scale)
        if k in edges.rows:
            for row, who in ((edges.real, "real"), (edges.made, "computed")):
                its = np.flatnonzero(np.isfinite(row[edges.rows.index(k)]))
                points = np.array([place((c + 0.5, row[edges.rows.index(k), c])) for c in its])
                self.line(points, PAPER, 4)
                self.line(points, HUES[who], 2)
        for real, made in zip(seen.real_px[k], seen.made_px[k]):
            if np.isfinite(real).all() and np.isfinite(made).all():
                a, b = place(real), place(made)
                self.line(np.array([a, b]), HUES["computed"], 2)
                self.pen.ellipse(
                    [(a[0] - 5) * BIG, (a[1] - 5) * BIG, (a[0] + 5) * BIG, (a[1] + 5) * BIG], None, PAPER, 2 * BIG
                )
                self.dot(*b, HUES["computed"], 2.5)
        self.text(x, y + round(clip.size[1] * scale) + 6, f"{seen.t[k] * 1e3:.0f} ms after the touch", 15)

    def chart(
        self,
        box: tuple[int, int, int, int],
        title: str,
        curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
        until: float = 150.0,
    ) -> None:
        x0, y0, x1, y1 = box
        self.text(x0 - 46, y0 - 2, title, 16)
        y0 += 30
        end = max(float(t[np.isfinite(x)][-1]) for who, (t, x) in curves.items() if who in ("real", "computed"))
        end = 320.0 if "rise" in title or "way" in title else min(end, until)
        shown = {who: (t[(t >= 0) & (t <= end)], x[(t >= 0) & (t <= end)]) for who, (t, x) in curves.items()}
        every = np.concatenate([x[np.isfinite(x)] for _, x in shown.values()])
        step = _round_step(np.ptp(every) / 4)
        low, high = step * np.floor(every.min() / step + 1e-9), step * np.ceil(every.max() / step - 1e-9)
        at = lambda t, x: np.stack([x0 + t / end * (x1 - x0), y1 - (x - low) / (high - low) * (y1 - y0)], -1)
        for v in np.arange(low, high + step / 2, step):
            self.line(at(np.array([0, end]), np.array([v, v])), SOFT if abs(v) < step / 1e3 else GRID, 1)
            self.text(x0 - 6, at(0.0, v)[1], f"{v:.0f}", 13, SOFT, "rm")
        for ms in np.arange(0, end + 1, 50 if end < 200 else 100):
            self.text(at(float(ms), low)[0], y1 + 6, f"{ms:.0f}" + (" ms" if ms == 0 else ""), 13, SOFT, "ma")
        for who in reversed(shown):
            t, x = shown[who]
            known = np.isfinite(x)
            self.line(at(t[known], x[known]), HUES[who], 2.4 if who in ("real", "computed") else 1.6)

    def lines(
        self, y: float, judged: Sequence[Line], row: int, verdict: bool, knew: Mapping[str, str],
        guess: Mapping[str, str] | None = None,
    ) -> None:  # fmt: skip
        """One row for a line. The bar is as long as the number is of its limit: what goes past the dashed stroke is broken."""
        value, bar, end = 440, 640, 1500
        limit = bar + (end - bar) / 2
        self.text(GAP, y, "how far off the computed crash is", 14, SOFT)
        self.text(bar, y, "not at all", 14, SOFT)
        self.text(limit, y, "limit", 14, SOFT, "ma")
        self.text(end, y, "twice the limit or more", 14, SOFT, "ra")
        self.text(end + 40, y, "what the fit could know" if knew else "said before the first run", 14, SOFT)
        if guess:
            self.text(WIDE - GAP, y, "so far off is the guess", 14, SOFT, "ra")
        at = lambda line, x: bar + _of_limit(line, x) * (limit - bar)
        for n, its in enumerate(judged, 1):
            line, middle = its.line, y + n * row + 10
            colour, sign = WORDS[its.word if verdict else "not measured"]
            self.pen.ellipse([GAP * BIG, (middle - 8) * BIG, (GAP + 16) * BIG, (middle + 8) * BIG], colour)
            self.text(GAP + 8, middle, sign, 13, PAPER, "mm")
            self.text(GAP + 24, middle, MEANT.get(line["metric"], line["metric"]), 15, INK, "lm")
            self.text(value, middle, _said(line, its.value, its.sigma), 15, INK, "rm")
            self.text(
                value + 16,
                middle,
                f"{'at least' if line['op'] == '>=' else 'at most'} {_said(line, line['limit'])}",
                14,
                SOFT,
                "lm",
            )
            if its.value is not None:
                self.pen.rounded_rectangle([bar * BIG, (middle - 6) * BIG, at(line, its.value) * BIG, (middle + 6) * BIG], 4 * BIG, HUES["computed"], corners=(False, True, True, False))  # fmt: skip
                if its.sigma:
                    self.line(np.array([[at(line, its.value + s * its.sigma), middle] for s in (-1, 1)]), INK, 1.5)
            for x in line.get("near", ()):
                self.line(np.array([[at(line, x), middle - 10], [at(line, x), middle + 10]]), HUES["computed"], 2)
            for who in ("second", "makers", "other"):
                if who in line:
                    self.dot(at(line, line[who]), middle, HUES[who])
            self.text(end + 40, middle, knew.get(line["metric"], line.get("expect", "")), 14, SOFT, "lm")
            self.text(WIDE - GAP, middle, (guess or {}).get(line["metric"], ""), 14, SOFT, "rm")
        for k in range(round(y + row), round(y + (len(judged) + 1) * row), 10):
            self.line(np.array([[limit, k], [limit, k + 6]]), SOFT, 1.5)


def _said(line: dict, value: float | None, sigma: float | None = None) -> str:
    """A number of this line with its unit."""
    if value is None:
        return "not measured"
    name = line["metric"]
    times, unit, places = (
        (100, " %", 1)
        if name.endswith("share")
        else (1, f" {name[-2:]}", 1)
        if name[-2:] in ("ms", "mm")
        else (1, "", 2)
    )
    return f"{value * times:.{places}f}" + (f" ± {sigma * times:.{places}f}" if sigma else "") + unit


def _of_limit(line: dict, value: float) -> float:
    """How much of what a line allows is used up, 1 at the limit and at most 2: of a rating, how far it is from 1."""
    share = (1 - value) / (1 - line["limit"]) if line["op"] == ">=" else value / line["limit"]
    return float(np.clip(share, 0.01, 2.0))


def _round_step(x: float) -> float:
    size = 10 ** np.floor(np.log10(x))
    return float(next(s for s in (1, 2, 2.5, 5, 10) if s * size >= x) * size)
