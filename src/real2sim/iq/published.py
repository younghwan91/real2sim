"""What others reached on the scenes of our clips: the Physics-IQ Verified score of every view, copied number by number from
`results/physics-iq-verified/per_clip.csv` in github.com/InviscidAI/laplace at 5274da4 (MIT, 19 December 2026).

Laplace is an agent (Gemini 4 Neon) that rebuilds a clip, simulates it and draws it, without a video model; it ran four times. Beside it
stand two films that know nothing, see `films.baselines`. The films of Laplace are public (CC BY 4.0).
"""

from __future__ import annotations

from pathlib import Path

from . import benchmark

FILMS = "https://huggingface.co/datasets/ziming-qiu/laplace-physics-iq-verified/resolve/24e3dd7aeea2f24890858960ff90005e257a2234"
RUNS = ("laplace_1", "laplace_2", "laplace_3", "laplace_4")
KINDS = (*RUNS, "frozen", "looped")

# scene, view, KINDS
_TABLE = """
weight-on-pillow     left     0.70128  0.68484  0.81245  0.60360  0.09367  0.32702
weight-on-pillow     center   0.74076  0.79723  0.74800  0.77471  0.08961  0.33936
weight-on-pillow     right    0.82490  0.85667  0.87106  0.72943  0.10164  0.37695
ball-and-block-fall  left     0.90442  0.79217  0.93248  0.90708  0.33118  0.36477
ball-and-block-fall  center   0.99136  0.99501  0.99319  0.89225  0.32979  0.40274
ball-and-block-fall  right    0.92882  0.94385  0.86463  0.94459  0.34474  0.40774
block-domino         left     0.42349  0.43525  0.44904  0.43363  0.24559  0.03737
block-domino         center   0.39817  0.38128  0.42307  0.41706  0.26053  0.04269
block-domino         right    0.42810  0.42538  0.40114  0.40287  0.27139  0.05429
"""

Scores = dict[str, dict[str, dict[str, float]]]  # scene -> view -> kind -> score


def _read(table: str) -> Scores:
    found: Scores = {}
    for line in table.strip().splitlines():
        scene, view, *numbers = line.split()
        found.setdefault(scene, {})[view] = dict(zip(KINDS, map(float, numbers), strict=True))
    return found


SCORES = _read(_TABLE)

# The same films by `iq.published` on 28 December 2026, against the first release of two scenes that were cleaned for Verified since. In the
# cleaned domino the picture seems to stand still once the row lies: there a held picture gets 0.26, here 0.03.
PUBLIC = _read("""
ball-and-block-fall  center   0.99652  1.00000  0.98676  0.90970  0.34330  0.43919
block-domino         center   0.57462  0.60879  0.62771  0.56603  0.03184  0.04279
""")


def film(run: str, name: str, folder: Path) -> Path:
    """The film that one of Laplace's RUNS handed in; `name` as in `benchmark.Takes`."""
    number = run.removeprefix("laplace_")
    (folder / run).mkdir()
    return benchmark.download(f"{FILMS}/{'' if number == '1' else f'run{number}/'}videos/{name}", folder / run / name)
