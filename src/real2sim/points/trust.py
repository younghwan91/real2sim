"""The best place out of two opinions, and its sigma.

One opinion is the tracker's, off by so many px in general. The other is where the window of the start picture fits, which is as
good as what is left there is small (`match.py`). They are weighed by their variances. The sigma then grows with what a place
does that its neighbours do not do, and with how much the window had to be bent.

The constants were fitted on synthetic films in which every true place is known, for CoWTracker2, RoboTracker and Lucas-Kanade
together, and then made a tenth larger, so that 95 % of the errors lie inside two sigma; only `own` differs between them. Going back from later frames to the start and measuring how far that ends beside the
place was tried as well: it added next to nothing to these signs and takes a network more time than the way there.
"""

from __future__ import annotations

import numpy as np

from .match import Around, sharpen

DOUBT = 0.19  # px of error for a px of doubt, see `match.sharpen`
NEIGHBOURS = 0.63  # for a px beside where the neighbours put a place
BEND = 0.17  # for a px by which the bend moved the middle of the window
ALONE = 3.0  # a tracker is so much further off where it does not see a place, or where that no longer looks as it did
FLOOR = 0.01  # px, the least sigma


def settle(
    grey: list[np.ndarray],
    mask: np.ndarray,
    uv: np.ndarray,
    start: int,
    path: np.ndarray,
    seen: np.ndarray,
    own: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(F, N, 2) px and (F, N) px, the places of one thing and their sigma, NaN where the tracker has lost them; and (F, N)
    whether they still look as they did. `path` and `seen` (F, N) are the tracker's, `own` px is how far it is off in
    general; the rest is as in `match.sharpen`."""
    best, doubt, bow = sharpen(grey, mask, uv, start, path, seen)
    alike = np.isfinite(doubt)
    theirs = np.where(alike, 1, ALONE**2) * own**2
    fit = np.minimum((DOUBT * doubt) ** 2 + FLOOR**2, 1e9)
    share = (theirs / (theirs + fit))[..., None]
    place = share * best + (1 - share) * path
    around, rest = Around(uv), np.empty(doubt.shape)
    for f, (at, known) in enumerate(zip(place, seen)):
        middle, _, speak = around.fit(np.where(known[:, None], at, 0), known)
        rest[f] = np.where(speak > 2, np.linalg.norm(at - middle, axis=1), ALONE * own)
    sigma = np.sqrt(theirs * fit / (theirs + fit) + (BEND * bow) ** 2 + (NEIGHBOURS * rest) ** 2)
    sigma[np.isnan(place[..., 0])] = np.nan
    place[start], sigma[start] = uv, FLOOR
    return place, sigma, alike
