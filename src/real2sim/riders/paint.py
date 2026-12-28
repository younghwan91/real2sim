"""What the riders are made of to the eye. A colour is what a screen shows in white light, read off the photographs that the laboratory took of these
two dummies before the test and of their airbags after it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Material, geom

Color = tuple[float, float, float]


@dataclass(frozen=True)
class Paint:
    look: str  # one of `contract.LOOKS`
    color: Color
    rough: float
    metal: float = 0.0
    through: float = 0.0  # share of the scattered light that comes out on the far side of the sheet

    def material(self, color: Color | None = None) -> Material:
        linear = [float(c) for c in geom.srgb_to_linear(np.array(color or self.color, float))]
        return Material(base_color=linear, roughness=self.rough, metallic=self.metal, through=self.through)


PAINTS = {
    "vinyl": Paint("vinyl", (0.62, 0.31, 0.23), 0.45),
    "limbs_driver": Paint("vinyl", (0.60, 0.35, 0.27), 0.45),
    "limbs_passenger": Paint("vinyl", (0.72, 0.44, 0.28), 0.45),
    "chalk_blue": Paint("vinyl", (0.27, 0.45, 0.80), 0.90),
    "chalk_yellow": Paint("vinyl", (0.83, 0.60, 0.14), 0.90),
    "sticker_yellow": Paint("vinyl", (0.93, 0.80, 0.08), 0.35),
    "sticker_black": Paint("vinyl", (0.05, 0.05, 0.05), 0.35),
    "neck_rubber": Paint("rubber", (0.05, 0.05, 0.055), 0.60),
    "neck_plates": Paint("bare", (0.72, 0.73, 0.74), 0.30, 1.0),
    "neck_block": Paint("bare", (0.55, 0.55, 0.56), 0.35, 1.0),
    "shirt_yellow": Paint("cloth", (0.80, 0.55, 0.13), 0.95),
    "shirt_blue": Paint("cloth", (0.10, 0.27, 0.62), 0.95),
    "shorts": Paint("cloth", (0.90, 0.80, 0.79), 0.95),
    "shoe": Paint("rubber", (0.06, 0.06, 0.06), 0.60),
    "belt": Paint("belt", (0.45, 0.45, 0.43), 0.55),
    "load_cell": Paint("bare", (0.52, 0.50, 0.47), 0.35, 1.0),
    "paper_tape": Paint("cloth", (0.84, 0.82, 0.72), 0.80, through=0.2),
    "bag_white": Paint("bag", (0.86, 0.86, 0.84), 0.80, through=0.3),
    "bag_pink": Paint("bag", (0.87, 0.76, 0.74), 0.80, through=0.3),
    "bag_stitch": Paint("bag", (0.25, 0.45, 0.30), 0.80),
    "bag_seam": Paint("bag", (0.72, 0.12, 0.12), 0.80),
    "bag_vent": Paint("bag", (0.03, 0.03, 0.03), 1.0),
    "wheel_red": Paint("cloth", (0.72, 0.12, 0.12), 0.35),
    "wheel_yellow": Paint("cloth", (0.93, 0.80, 0.08), 0.35),
    "wheel_white": Paint("cloth", (0.88, 0.88, 0.85), 0.80),
}
