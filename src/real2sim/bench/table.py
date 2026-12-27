"""The numbers of `compare.py` as two tables in markdown, the first beside what the paper prints for three other simulators."""

from __future__ import annotations

import numpy as np

from .published import ENGINES, TABLE

Numbers = dict[str, dict[str, float | None]]  # event: {"<row>/<number>": value}


def markdown(numbers: Numbers, engine: str) -> str:
    return f"""# {engine} against GAUGE's motion capture

## 1. Measured mass, friction and restitution, nothing fitted, from the start the published simulators had

RMSE / DTW: distance of the simulated path from the mean of all recordings, over the distance of a single recording from it, which is
"spread". At 1 the simulation is as far off as a repetition of the experiment. Bold: the smallest RMSE of the four. In
slope_slider_1 the cube only has to stay where it is: its hundredths of a millimetre move the mean like centimetres elsewhere.

{beside(numbers, engine)}
## 2. The later recordings (from the 11th on), each from its own first samples

a: measured numbers. b: friction and restitution fitted on the first ten recordings. c: `sysid.priors`, which know the materials' names.
"mm" is the RMSE of a simulated path against the very recording it starts like, averaged over the recordings. "Moves" is
what the path of b does when friction changes by its scatter from recording to recording: nobody can be judged finer than that.

{_later(numbers)}"""


def beside(numbers: Numbers, engine: str, before: Numbers | None = None) -> str:
    """`before` is an earlier table of ours, for a column of its own."""
    rows, ours = [], []
    for name, got in numbers.items():
        said = TABLE[name]
        pairs = [(got["paper/rmse"], got["paper/dtw"]), *zip(said.rmse, said.dtw, strict=True)]
        best = int(np.argmin([np.inf if rmse is None else rmse for rmse, _ in pairs]))
        if before:
            pairs.append((before[name]["paper/rmse"], before[name]["paper/dtw"]))
        ours.append([np.inf if rmse is None else rmse for rmse, _ in pairs])
        cells = [f"{_two(rmse)} / {_two(dtw)}" for rmse, dtw in pairs]
        cells[best] = f"**{cells[best]}**"
        rows.append([name, f"{got['real/rmse_mm']:.1f} / {got['real/dtw_mm']:.1f}", *cells])
    each = np.array(ours)
    rows.append(["RMSE below 1", "", *(f"{n} of {len(each)}" for n in (each < 1).sum(0))])
    moving = np.array([not name.startswith("slope_slider_1_") for name in numbers])
    for what, some in (("RMSE, geometric mean", each), ("the same without slope_slider_1", each[moving])):
        rows.append([what, "", *(f"{x:.2f}" for x in np.exp(np.log(some).mean(0)))])
    return _table(["event", "spread, mm", engine, *ENGINES, *(["before"] if before else [])], rows)


def _later(numbers: Numbers) -> str:
    rows, three = [], ("measured", "fitted", "guess")
    for name, got in numbers.items():
        scatter = got["fitted/friction_sd"]
        moves = None if scatter is None else got["mm_per_percent"] * 100 * scatter / got["fitted/friction"]
        found = "–" if scatter is None else f"{got['fitted/friction']:.3f} ± {scatter:.3f}"
        rows.append(
            [
                name,
                f"{got['late/rmse_mm']:.1f}",
                *(f"{_two(got[f'{row}/rmse'])} / {_two(got[f'{row}/dtw'])}" for row in three),
                *(_two(got[f"{row}/single_mm"]) for row in three),
                f"{got['measured/friction']:.3f}, {found}, {got['guess/friction']:.2f}",
                f"{got['measured/restitution']:.2f}, {got['fitted/restitution']:.2f}, {got['guess/restitution']:.2f}",
                _two(moves),
            ]
        )
    means = [
        [got[f"{row}/{kind}"] or np.inf for got in numbers.values()] for kind in ("rmse", "single_mm") for row in three
    ]
    rows.append(["RMSE, geometric mean", "", *(_two(np.exp(np.log(column).mean())) for column in means), "", "", ""])
    head = [
        "event",
        "spread, mm",
        "a",
        "b",
        "c",
        "a, mm",
        "b, mm",
        "c, mm",
        "friction a, b, c",
        "restitution a, b, c",
        "moves, mm",
    ]
    return _table(head, rows)


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def _two(value: float | None) -> str:
    """Two digits that count, and no more behind the point than there are."""
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value:.0f}" if value >= 9.95 else f"{value:.1f}" if value >= 0.995 else f"{value:.2g}"
