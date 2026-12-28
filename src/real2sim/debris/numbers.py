"""What a door mirror weighs, how hard it folds and what holds its cap and its glass, written down before anything was computed with it.

The film of the crash had been seen by then: its mirror folds ahead, and later a red cap flies through the picture. None of these numbers was read off
it or changed because of it, and what the run makes of them stays, whether or not it looks the same.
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
