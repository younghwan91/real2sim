"""What GAUGE's paper prints for the rigid tasks (arXiv 2608.05948, table 6), copied number by number.

`frames` samples at 30 per second are compared. The spread is the mean distance of one real trial to the mean of all, in
mm, and its standard deviation over the trials; the engines' distances are divided by it. The engines are Isaac Sim 6.0.0,
Genesis 1.2.0 and Newton 1.3.0 (MuJoCo's solver) at 180 steps per second, with the measured mass, friction and restitution.

The two rows of the slope contact carry each other's material in the paper: its "wood" row has the spread of the files in
`json/plastic` to the last digit, and the other way round. Here they are named after the files.
"""

from __future__ import annotations

from dataclasses import dataclass

ENGINES = ("Isaac Sim", "Genesis", "Newton")


@dataclass(frozen=True)
class Row:
    frames: int
    rmse_spread: float  # mm
    rmse_sd: float
    rmse: tuple[float, float, float]  # of ENGINES, over the spread
    dtw_spread: float
    dtw_sd: float
    dtw: tuple[float, float, float]


# event, frames | RMSE: spread, sd, Isaac Sim, Genesis, Newton | DTW: the same
_TABLE = """
slope_contact_plastic    10   9.25  5.17   3.38   2.98   2.66    6.27  2.48   2.94   3.05   2.66
slope_contact_wood       10  12.31  7.62   1.26   1.60   1.75    5.30  1.84   1.83   2.57   3.07
nonsmooth_contact_1_wood     11  12.51  6.77   3.51   3.42   3.61    6.38  1.78   3.59   3.29   3.30
nonsmooth_contact_1_plastic  11  12.94  5.91   3.42   3.43   3.01    6.48  1.76   3.75   3.73   2.93
nonsmooth_contact_2_wood      8  14.28 13.20   2.72   2.70   2.69    7.90  4.64   3.06   2.98   2.96
nonsmooth_contact_2_plastic   9  20.35  9.02   2.16   2.80   2.15   10.54  2.99   2.27   2.76   2.11
nonsmooth_contact_3_wood     13  16.98 10.77   2.20   5.84   2.23    8.68  2.25   2.44   8.21   3.11
nonsmooth_contact_3_plastic  20  17.67  6.19   1.53  10.04   6.05    8.92  2.44   1.90  14.37   8.01
slope_slider_1_wood       9   0.59  0.28  0.019  0.074  24.68    0.59  0.28  0.017  0.055  14.12
slope_slider_1_plastic    9   1.90  2.17  0.013  0.016   6.24    1.90  2.17  0.011  0.014   4.31
slope_slider_1_metal      9   0.86  0.69  0.078  0.062  15.08    0.86  0.69  0.067  0.052  10.63
slope_slider_2_wood      19  18.00 15.89   1.23   0.53   1.71    7.70  3.69   1.11   1.05   1.79
slope_slider_2_plastic   17  25.01 25.45   0.48   0.82   0.51    9.13  5.00   0.87   1.00   1.06
slope_slider_2_metal     19  32.06 21.93   1.00   0.83   1.15   10.87  4.04   0.45   0.54   0.90
slope_slider_3_wood      46  24.27 16.85   2.62   2.62   1.35    6.73  2.56   2.21   2.24   2.16
slope_slider_3_plastic   46  49.96 20.37   1.58   1.46   0.67   12.97  4.94   2.20   1.83   1.55
slope_slider_3_metal     60  38.01 28.53   0.61   0.58   1.95    9.54  8.52   0.71   0.69   2.93
turntable_1_wood         95   2.01  1.45   0.32   0.83  34.37    1.40  0.64   0.43   1.14  36.33
turntable_1_plastic      95   2.00  2.48   1.22   1.12  36.04    0.97  0.61   2.19   2.22  53.08
turntable_1_metal        95   3.17  1.74   0.42   0.51  17.19    1.53  0.50   0.82   0.99  28.43
turntable_2_wood         18   6.76  4.65   4.82   3.69   2.88    4.70  2.68   4.64   3.56   3.26
turntable_2_plastic      17   7.86  5.21   3.61   1.57   1.92    3.92  1.58   4.75   1.96   2.20
turntable_2_metal        17   5.76  4.17   5.70   3.09   1.97    3.60  1.66   6.06   3.16   2.84
turntable_3_wood         95  27.15 27.08   1.55   1.75   9.50   14.36 12.90   0.85   1.17  15.09
turntable_3_plastic      95  12.50  6.49   2.37   2.47  21.76    3.48  0.84   1.78   2.04  66.49
turntable_3_metal        95  13.26  7.43   0.17   0.57  20.04    3.33  0.81   0.61   2.01  66.72
bouncing_ball            18   5.29  3.60  15.63  22.50  22.71    4.23  2.87   5.58  14.58  14.89
"""


def _row(line: str) -> tuple[str, Row]:
    name, frames, *numbers = line.split()
    r, r_sd, *r_engines, d, d_sd, d1, d2, d3 = map(float, numbers)
    return name, Row(int(frames), r, r_sd, tuple(r_engines), d, d_sd, (d1, d2, d3))


TABLE: dict[str, Row] = dict(_row(line) for line in _TABLE.strip().splitlines())
