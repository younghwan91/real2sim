"""What was chosen for belts, bags and seats, and where each number comes from. Nothing of it comes from the film.

- NCAC: "Toyota Yaris Occupant Model", National Crash Analysis Center, George Washington University, December 2013, for FHWA and NHTSA (web archive
  of 26 September 2015, sha256 34ef349c...5e06). Only numbers of its hardware are used, not its dummy, which belongs to somebody else.
- NHTSA: "Air Bag Technology in Light Passenger Vehicles", Office of Research and Development, revision 2, 27 June 2001: means of nine makers.
- Report: NHTSA test 5677, data sheets 4 to 6, all measured before the test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

INCH = 0.0254


@dataclass(frozen=True)
class Numbers:
    # When the bags fire: when a thing that flies on freely has come 7 inches nearer to the dashboard, less 30 ms (NCAC's checklist for this car)
    fire_way: float = 7 * INCH
    fire_ahead: float = 0.030
    gas_after: float = 0.0036  # s from the signal to the first gas (NCAC's inflator)
    belt_before: float = 0.0015  # s, the belt's charge fires before the bags (NCAC)

    # Belts (NCAC)
    pull: float = 2000.0  # N of the charge at the reel, 2100 falling to 1800
    limit: float = 3500.0  # N at which the reel gives way
    bend: float = 0.10  # friction of the belt in the ring at the pillar
    wrap: float = 2.4  # rad by which it is bent there
    webbing: float = 1.25e5  # N, tension over stretch, up to 5 kN
    belt_rub: float = 0.4

    # Bags. The driver's inflator is NCAC's; the passenger's has the same gas in the shares of NHTSA's tank tests
    driver_litres: float = 56.0  # NHTSA
    passenger_width: float = 0.36  # m of the band, so that the bag holds NHTSA's 120 litres
    cloth_kg_m3: float = 638.0  # NCAC, as the four below
    cloth_thick: float = 0.00029
    cloth_young: float = 4.0e8  # Pa along the yarns
    cloth_shear: float = 8.0e6  # Pa between them
    cloth_pressed: float = 0.02  # share of the stiffness that is left when it is pressed: it folds
    driver_vent: float = 865e-6  # m^2, with the loss at the edge
    passenger_vent: float = 2 * 0.7 * 3.85e-3  # two holes of 70 mm, as the photographs show them, with a loss of 0.7
    bag_rub: float = 0.3
    # What car makers ask of cloth without a coat: no more than 10 l/(dm2 min) at 500 Pa (US 5693392, US 5508073). By the formula for the vents that is
    # what holes of so much of its surface would let out
    bag_leak: float = 5.8e-4
    # W/(m2 K) from the gas to the cloth. Nobody publishes a measured one; turbulent flow along a wall, Nu = 0.037 Re^0.8 Pr^(1/3), gives it for gas of
    # 700 K at 30 m/s over half a metre
    bag_heat: float = 60.0

    slack: float = 0.03  # share by which a belt is longer than its way (NCAC)

    # The paper tape that holds up the load cell of each shoulder belt, 12 mm wide: 3M's data sheets of its crepe tapes 201+ and 202 say 33 and
    # 52 N per cm of width, and that they tear at a tenth more than their length
    tape: float = 420.0  # N, tension over stretch
    tape_tears: float = 0.10
    tape_kg_per_m: float = 0.002

    # The tape around each of the driver's hands and the rim, two layers 2 cm wide of the same kind
    hand_tape: float = 140.0  # N at which it tears

    # The ribs of a Hybrid III: a plate on a spring and a damper before the spine. These pass the test that 49 CFR 572.34 asks of the chest
    ribs_kg: float = 1.6
    ribs_n_m: float = 6.0e4
    ribs_loss: float = 400.0  # N s/m
    ribs_deep: float = 0.075  # m, then they lie against the spine

    # What gives way under a load. Each is a layer so thick over something stiff; a corner of the surface pushes back with so many N/m at first
    # and harder as the layer closes
    jacket: float = 0.025  # m, of the chest's skin over its ribs, and of the flesh of belly and pelvis under a belt
    jacket_n_m: float = 4000.0
    # Of the seat. How hard it is follows from the weight that it carries, see `balance`, when he lies so deep in it. Nobody publishes that depth
    cushion: float = 0.060
    sunk: float = 0.010
    frame_n_m: float = 2.0e3  # and what lies behind the foam, where somebody is thrown back into it, or an arm meets it
    padding: float = 0.040  # of the dashboard where the knees reach it
    padding_n_m: float = 4.0e3

    def plain(self) -> dict[str, float]:
        return asdict(self)


FLOW = (  # ms after the first gas, kg/s, K: NCAC's driver inflator, 35 g in all
    (0.0, 0.0, 1298), (0.4, 0.84, 1298), (1.4, 1.035, 1155), (2.4, 1.113, 1030), (4.4, 1.125, 885), (6.4, 1.106, 830),
    (10.4, 1.032, 792), (16.4, 0.875, 772), (21.4, 0.74, 761), (28.4, 0.575, 743), (36.4, 0.424, 721),
    (46.4, 0.284, 693), (56.4, 0.103, 434), (66.4, 0.017, 339), (68.4, 0.0, 339),
)  # fmt: skip
# NHTSA's tank tests, per litre of bag: pressure 242 kPa for passengers, 186 for drivers; rise 6.1 and 6.4 kPa/ms
PASSENGER_GAS = 120 / 56 * 6.1 / 6.4  # times the flow
PASSENGER_TIME = 242 / 186 * 6.4 / 6.1  # times as long
GAS_KG_MOL, GAS_HEAT = 0.0247, 1530.0  # of 14 % CO2, 53 % steam and 32 % nitrogen; J/(kg K) at 800 K


def gas_kg(flow: float, time: float) -> float:
    """All the gas of a bag that gets `FLOW` times these."""
    ms, kg_s = np.array(FLOW)[:, :2].T
    return float(np.trapezoid(kg_s, ms)) / 1e3 * flow * time
