"""What measurements say about a thing that bends before anybody has looked at its motion. So far one kind of thing: a
pillow, loose fibres in a cotton cover, pressed by a weight on a strap. None of these numbers comes from a video.

Filling, in the law of docs/contract.md with exponent 3. Read as a column under the plate that has no room to the sides,
pressure = mu (1/s - s) + la/3 (s^-3 - 1) at the share s of its height, measured pillows and cushions give

                                                              young   poisson   worst point off by   as a whole pillow
    60 x 60 cm, 600 g, opened polyester, 20 cm plate       2.58 kPa    0.00      20 %                 1.56 kPa, 0.03
    the same, polyester in balls                              2.74      0.09       4                   1.90, 0.11
    the same, 30 % down and 70 % feather                      1.47      0.00       4                   0.99, 0.11
    the same, 90 % down                                       2.16      0.00       6                   1.29, 0.08
    80 x 80 cm, 1 kg, two kinds of balls, 29 cm plate   0.73, 0.86      0.03      31
    cushions of 9 to 14 cm under a foot of 10 cm         0.9 to 1.2   0.32 to 0.39  7, two others fit nothing below 0.5

(US 7,682,693 B2, table 1; US 5,112,684, tables 1B, 2 and 3; second pressing, up to 3 kPa, cushions 15 kPa.) What lies
beside the plate and the cover carry a part that the column gives to the filling. The last column leaves it to them: the same
curves in a round pillow of finite strain with a cover. The guess follows that one.

- poisson: no measurement of loose fibres was found; the pillows say 0 to 0.1, small feet on cushions up to 0.4.
- exponent: 3 is a mass of fibres that touch each other (van Wyk 1946). The four pillows lean to it against 0 and 1, but do not
  decide. At a poisson near 0 it hardly acts.
- loss: the same eight things give back 48 to 62 % of the work of one slow push.
- cover: stretch stiffness 300 N/m in a simulated pillow (arXiv 2612.25751) and 2000 N/m fitted to the cloth of an umbrella
  sleeve (arXiv 2612.28265, S1.2). A cover with wrinkles gives way before it stretches, so it may well be less, and along
  the yarns of a woven one more.
- cover_shear, of a woven cover: 0.31 to 4.15 gf/(cm deg), 17 to 230 N/m, over fifteen plain weaves of cotton, of polyester
  and of both (Alam, Majumdar, Ghosh 2019, Indian Journal of Fibre & Textile Research 44, 9-15, table 2). The four of pure
  cotton have 25 to 149 N/m. The value below is their geometric mean, known to a factor of 2.2, by which the four are apart.
- fluffed: the first push on a pillow that was shaken up goes 20 to 36 mm deeper than the second (the same patents), and a
  loose top of 45 mm with a tenth of the stiffness brings that about in a simulated one.
- bending: 1.5e-6 to 4e-6 N m for soft woven cotton (US 5,427,156, 0.015 to 0.040 gf cm^2/cm), more for a stiff one.
- density: 600 g fill some 35 litres, 12 to 23 kg/m^3, and a cover of 135 g/m^2 on both sides adds about 3.
- let_go: how much a strap still carries when the hand stops belongs to the hand. A weight on a simulated pillow stays
  upright from 0.1 to 0.4 on; beyond that anything is possible, so a take in which it can be measured should measure it.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..contract import Asset, Quantity, Refused

TESTS = "measured pillows under a plate, US 7,682,693 B2 and 5,112,684"


def _factor(value: float, unit: str, sigma: float, source: str) -> Quantity:
    """A number that is known to a factor: `sigma` is that of its logarithm."""
    low, high = (float(value * np.exp(k * sigma)) for k in (-3, 3))
    return Quantity(value, unit, sigma, low, high, "estimated", f"sysid.priors: {source}", log=True)


def _share(value: float, sigma: float, low: float, high: float, source: str) -> Quantity:
    return Quantity(value, "1", sigma, low, high, "estimated", f"sysid.priors: {source}")


FILLING = {
    "pillow": {
        "young": _factor(1350.0, "Pa", 0.5, f"{TESTS}, read as whole pillows"),
        "poisson": _share(0.08, 0.1, 0.0, 0.4, f"{TESTS}: pillows 0 to 0.1, small feet on cushions up to 0.4"),
        "exponent": _share(3.0, 0.5, 1.0, 5.0, "a mass of fibres, van Wyk 1946"),
        "loss": _share(0.47, 0.05, 0.2, 0.8, f"work given back by the {TESTS}"),
    }
}
COVER = {
    "pillow": {
        "cover": _factor(800.0, "N/m", 1.0, "cotton cloth, between arXiv 2612.25751 and 2612.28265, S1.2"),
        "bending": _factor(4e-6, "N m", 0.7, "soft woven cotton, US 5,427,156, and room for a stiffer one"),
    }
}
LOOSE = {  # a cover of its own that only touches the filling
    "pillow": {
        "slack": _share(0.01, 0.015, -0.05, 0.05, "cut to fit, give or take the width of a seam"),
        "rub": _share(0.5, 0.25, 0.0, 1.5, "cotton on fibres, a guess"),
    }
}
WOVEN = {  # one whose yarns are known, from its flat cut
    "pillow": {
        "cover": _factor(3000.0, "N/m", 0.9, "along the yarns of a cotton cloth, a guess"),
        "cover_shear": _factor(57.0, "N/m", 0.79, "four plain cotton weaves, 25 to 149 N/m, Alam et al. 2019"),
    }
}
FLUFFED = {  # what was shaken up before the take
    "fluffed": dataclasses.replace(
        _share(0.045, 0.015, 0.0, 0.09, "the first push on measured pillows goes 20 to 36 mm deeper than the second"),
        unit="m",
    ),
    "fluffed_share": _factor(0.1, "1", 0.7, "one simulated pillow with a loose top"),
}
LET_GO = _share(0.4, 0.2, 0.0, 0.95, "a strap that keeps a weight upright on a simulated pillow, or carries more")


def soft(asset: Asset, made_of: str, woven: bool = False, fluffed: bool = False) -> dict[str, Quantity]:
    """The numbers of what a soft thing is made of. `woven`: the flat cut of its loose cover is known. `fluffed`: it was shaken
    up before the take."""
    if made_of not in FILLING or asset.soft.kind != "solid":
        raise Refused("unknown_material", f"{asset.id}: no numbers for a soft {asset.soft.kind} of {made_of!r}")
    name = asset.soft.material or asset.id
    numbers, loose = dict(FILLING[made_of]), asset.soft.cover == "loose"
    for table, there in ((COVER, asset.soft.thickness > 0), (LOOSE, loose), (WOVEN, loose and woven)):
        numbers |= table[made_of] if there else {}
    state = {f"/objects/{asset.id}:{what}": q for what, q in FLUFFED.items()} if fluffed else {}
    return {f"/materials/{name}:{what}": q for what, q in numbers.items()} | state
