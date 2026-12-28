"""ZOZO's contact solver (Apache-2.0), after the run of another engine: the cover of a pillow once more, as a cloth fine enough to fold.

`engines.zozo.folds` takes the way of the weight out of a finished run and lets it press two bodies that only touch, a woven cover with edges
of 3 mm and a filling. Of the run nothing is new but what is drawn of the pillow. What this area decides:

- **The cloth does not act back on the weight.** And the weight drags the cloth: the seam tells as much about its way as about the pillow.
- **Its numbers are its own** (`Numbers`) and were fitted to nothing: they do not travel between engines. Those of a fit with SuperDex lift the
  left end of the film's front seam by 28 px of 1280 in frame 129, these by 21, the film shows 18.
- **The cloth starts from the lengths in which it is seen**, not from its flat cut. That is 3 to 4 % longer than its seen place, and this
  solver's cloth pushes its rim outwards with the surplus: before the touch the seam sank by 15 to 35 px, now by 4 to 8.
- **Pillows that stand beside it are obstacles** and do not move. The cloth leans on them.
- **In front of the weight** only the broad part of the motion is drawn, and where the drawn cloth goes through itself the computed one takes
  over, see `drawn.py`.

It runs in the container of `image.py`, in earnest on a graphics card and for tests without one.
"""

from __future__ import annotations

from dataclasses import dataclass

RELEASE = "2026-12-27-20-59"


@dataclass(frozen=True)
class Numbers:
    """Names as in `contract.PARAMETERS`. Of two things that touch the smaller friction counts."""

    young: float = 1200.0  # Pa, of the filling below its loose top. Pillows pressed by a plate have about that
    poisson: float = 0.05  # above 0
    density: float = 20.0  # kg/m3, of the filling without its cover
    fluffed: float = 0.045  # m, so deep is the top loose
    fluffed_share: float = 0.1
    cover: float = 3000.0  # N/m along each of the two yarns, of cotton
    cover_shear: float = 45.0  # N/m between them
    bending: float = 2e-5  # N m: a fifth of it makes the folds narrower than the film's
    cover_kg_m2: float = 0.135
    rub: float = 0.5  # friction of the cover, on the filling and on itself too
    weight_friction: float = 0.28
    table_friction: float = 0.4
    beside_friction: float = 0.5
