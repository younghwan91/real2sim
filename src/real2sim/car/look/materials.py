"""What a car is made of, for whatever nobody measured. `paint` puts numbers from the film in the place of some of these.

Colours are scene light over the light that falls on a white wall, as the camera of the film sees them: black rubber counts as 0.002, because
the camera drowns what is dark.
"""

from __future__ import annotations

from ...contract import Material

GREY = lambda x: [x, x, x]
STOCK = {
    # The colour of the base is that of the film; its own sheen lies below the clear coat and is not counted twice (ior 1)
    "paint": Material([0.102, 0.0042, 0.0145], roughness=0.48, ior=1.0, metallic=1.0, coat=1.0, coat_roughness=0.025,
                      worn="car/bare_metal", inner="car/paint_inner"),
    "paint_inner": Material([0.05, 0.003, 0.008], roughness=0.5, worn="car/bare_metal"),
    "bare_metal": Material(GREY(0.30), roughness=0.55, metallic=0.4),
    "steel": Material([0.05, 0.003, 0.008], roughness=0.6),
    "steel_bright": Material(GREY(0.18), roughness=0.45, metallic=0.7),
    "chrome": Material(GREY(0.8), roughness=0.1, metallic=1.0),
    "mirror": Material(GREY(0.85), roughness=0.02, metallic=1.0),
    "window": Material(clear=[0.60, 0.66, 0.64], roughness=0.0),
    "window_rear": Material(clear=[0.60, 0.66, 0.64], roughness=0.0),
    "window_front": Material(clear=[0.72, 0.78, 0.75], roughness=0.0, worn="car/cracked_glass"),
    "cracked_glass": Material([0.55, 0.60, 0.60], roughness=0.3),
    "frit": Material(GREY(0.003), roughness=0.5, coat=1.0, coat_roughness=0.0),
    "lamp_cover": Material(clear=GREY(0.92), roughness=0.0),
    "lamp_body": Material([0.52, 0.52, 0.53], roughness=0.35, metallic=0.25),
    "sticker_lamp": Material(GREY(0.6), roughness=0.5, ior=1.0, coat=0.3, coat_roughness=0.0),  # what a lens shows, as a picture on it
    "lamp_rear": Material([0.3, 0.02, 0.02], roughness=0.3, coat=1.0),
    "tyre": Material(GREY(0.002), roughness=0.9, ior=1.0),
    "rim": Material(GREY(0.004), roughness=0.6, ior=1.1, coat=0.35, coat_roughness=0.12),
    "brake": Material(GREY(0.019), roughness=0.45, metallic=0.8),
    "rubber": Material(GREY(0.006), roughness=0.7, ior=1.25),
    "black": Material(GREY(0.045), roughness=0.7, ior=1.33),
    # The film on the pillar between the windows. Before the touch the lamps glide over it, and this sheen explains three quarters of that
    "black_film": Material(GREY(0.003), roughness=0.19, ior=1.36),
    "black_plastic": Material(GREY(0.012), roughness=0.45, ior=1.5),
    "liner": Material(GREY(0.5), roughness=0.7),  # of a wheel house, white plastic
    "plate": Material([0.44, 0.46, 0.47], roughness=0.5),
    "cable": Material(GREY(0.5), roughness=0.5),
    "silver": Material(GREY(0.26), roughness=0.5, metallic=0.3),
    "engine": Material(GREY(0.12), roughness=0.5, metallic=0.6),
    "floor": Material(GREY(0.12), roughness=0.6),
    "suspension": Material(GREY(0.03), roughness=0.5),
    "subframe": Material(GREY(0.03), roughness=0.5),
    "seat": Material([0.20, 0.19, 0.17], roughness=0.9),
    "dash": Material(GREY(0.012), roughness=0.6),
    "trim_light": Material([0.22, 0.21, 0.18], roughness=0.7),
    "headliner": Material([0.22, 0.21, 0.18], roughness=0.9),
}  # fmt: skip
SPRAY = {"white": [0.55, 0.57, 0.60], "green": [0.006, 0.07, 0.045], "gold": [0.36, 0.20, 0.11], "yellow": [0.45, 0.30, 0.03],
         "orange": [0.42, 0.07, 0.013], "blue": [0.008, 0.028, 0.25], "red": [0.45, 0.008, 0.02]}  # fmt: skip


def stock(groups: list[str]) -> dict[str, Material]:
    """A material for each of these names of a skin, and for those that they name."""
    found = {}
    for group in groups:
        kind, _, color = group.partition("_")
        if group in STOCK:
            found[group] = STOCK[group]
        elif (
            kind == "spray" and color in SPRAY
        ):  # from outside; the inner side of the sheet keeps the colour of the car
            found[group] = Material(SPRAY[color], roughness=0.6, inner="car/paint_inner")
        else:  # stickers until they have a picture, and what a recipe names and nobody knows
            found[group] = Material([0.5, 0.5, 0.5], roughness=0.5, ior=1.25)
    for material in list(found.values()):
        for name in (material.worn, material.inner):
            if name:
                found[name.removeprefix("car/")] = STOCK[name.removeprefix("car/")]
    return {f"car/{name}": material for name, material in found.items()}
