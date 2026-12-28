"""What a door mirror weighs, how hard it folds and what holds its cap and its glass; how much smoke a bag gives and what that does to light. Written
down before anything was computed with it.

The film of the crash had been seen by then: its mirror folds ahead, and later a red cap flies through the picture; from 58 ms on a haze stands in the
front window, soon above the roof as well. None of these numbers was read off it or changed because of it, and what the run makes of them stays, whether
or not it looks the same.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

MPH = 0.44704  # m/s
PENDULUM = 6.8 * 9.81 * (0.9397 - 0.5)  # J, see `Mirror.folds`


@dataclass(frozen=True)
class Mirror:
    # Part 87910-52800, the right one of this car, as sellers of spare parts list it: 3.10 lb
    kg: float = 1.41
    foot: float = 0.33  # share of what is neither cap nor glass that stays at the door: a guess, by its size
    # The cap is a painted shell of ABS as thick as such shells are moulded; the glass is a pane on a plate of plastic
    cap_kg_m2: float = 0.0025 * 1050
    glass_kg_m2: float = 0.002 * 2500 + 0.002 * 1050

    # N m about the hinge, either way. From above: 2003/97/EC, annex II, lets a pendulum of 6.8 kg on an arm of 1 m fall on a mirror from 60 degrees,
    # from ahead and from behind, and wants it to swing on to at least 20. So folding takes 29.3 J at most, over the 65 degrees until the hammer
    # is past: 26 N m. From below: 200 km/h of wind must not fold it, 22 N at 0.17 m with half as much again: 5.5 N m. This is between the two, as
    # many times more than the one as less than the other
    folds: float = 12.0

    # Cap and glass sit on four clips each. Patents on clips for trim on cars ask for 50 lb (US 12257957) and for no less than 35 lb (US 7204000)
    # before one lets go: this is the middle, N. It gives way by so much until then
    clips: int = 4
    clip: float = 190.0
    clip_gives: float = 0.0015  # m
    clip_loss: float = 0.2  # of critical damping, as plastics have at best

    # Plastic against painted steel: N/m of each place that touches, share of the speed that comes back, friction
    hard: float = 1.0e5
    back: float = 0.4
    rub: float = 0.3
    air: float = 1.2  # drag of a bowl or a plate, over the area that it shows to its way

    def plain(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Smoke:
    # g in all the gas of a bag: US 6234521 washed them out of a tank into which such inflators had blown, 0.3 g with 1 mol of gas and 0.6 g with the
    # 4 mol of one for a passenger. In cars whose bags had both fired 150 to 220 mg/m3 were measured, which is as much in a cabin of 3 m3
    driver_g: float = 0.3
    passenger_g: float = 0.6
    # m2 of shadow of a gram. Such smoke is fine salt; the haze formula of the US national parks (IMPROVE, revised) has 1.7 for fine sea salt and
    # 2.2 for small sulphate. It takes no light away, it only turns it: on average by this cosine, as specks of half a micrometre do
    m2_g: float = 2.0
    ahead: float = 0.6
    thrown_back: float = 0.1  # of a lamp's light gets into its shadow by way of the walls of hall and cabin: a guess, added after a toy in a closed cabin

    # Where the driver's bag blows, which no picture of before the crash shows: two round holes in its back, as such bags have them, so far from the
    # middle as a share of its radius, and so many degrees from the top. The passenger's bag has its two holes in the sides, as photographed
    driver_out: float = 0.6
    driver_from_top: float = 45.0

    def plain(self) -> dict[str, float]:
        return asdict(self)
