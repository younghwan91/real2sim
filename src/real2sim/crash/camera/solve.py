"""From the pictures before the first touch to the camera, the car's way, its stance and the moment of the touch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...contract import Camera, Impact, Load, Obstacle, Quantity, Refused, Stance, geom
from . import ground, start
from .film import Film, Mean, hall_moves, marks, mean, seek
from .fit import Evidence, Fit, Known, solve, together
from .ground import Axle, Floor, Plate, Wall
from .outside import Body, lines
from .view import NAMES, View, looking

SETTLED = 0.1  # px, the car's median step from round to round
ROUNDS = 8
STILL = 0.3  # px, by how much the hall may move
AHEAD = 0.3  # m; how far before the wall a camera may stand from where it was measured, at least: its housing is long
AGAIN = 0.0005  # share of the speed by which it differs when one film is read again: with grain, a picture less, or from a copy of half the size
TOUCH = 0.0007  # s; the touch has to be known as well as this, `touch_sigma_s` of evaluate/gates-crash.toml


@dataclass(frozen=True)
class Stands:
    """Where the laboratory says that the camera stood. Measured with a tape, to a point of the housing that nobody noted."""

    from_wall: float  # m, before the wall
    beside: float  # m, to the car's right of its way; below 0: to its left
    above: float  # m, over the floor
    sigma: float  # m, of `beside` and `above`
    f_px: float  # focal length, good to a sixth
    askew: float = 0.0  # rad, by how much the car's way is turned to its left from where its nose points


@dataclass(frozen=True)
class Found:
    stands: Stands
    plate: Plate
    body: Body
    fit: Fit
    axles: list[Axle]
    floor: Floor
    wall: Wall
    wider_sigma: float  # of `Wall.wider`
    front: tuple[float, float]  # m, `ground.nose`
    after: float  # s from the last picture to the touch
    touch_sigma: dict[str, float]  # s, by what causes it
    hall_px: float

    @property
    def T_world_car(self) -> np.ndarray:
        """(4, 4) of the car's body in the last picture. The world begins on the floor below the camera, +X is the way of the car, and the wall
        says what is level across it."""
        axes, eye = self.floor.axes, self.fit.view.values[8:11]
        height = (eye - [0.0, 0.0, self.floor.at(0.0)]) @ axes[2]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = axes, -axes @ (eye - height * axes[2])
        return T


def known(stands: Stands, size: tuple[int, int], front: float, under: Floor | None) -> Known:
    """What is known before the pictures are looked at. A car that rolls goes where its wheels point; on its springs it turns slowly."""
    x = front - stands.from_wall
    centre = 0.016 * size[0]
    return {
        "f": (stands.f_px, stands.f_px / 6), "cx": (size[0] / 2, centre), "cy": (size[1] / 2, centre), "k1": (0, 0.3), "k2": (0, 0.15),
        "turn_x": (0, 1), "turn_y": (0, 1), "turn_z": (0, 1),
        "x": (x, max(AHEAD, stands.sigma)), "y": (-stands.beside, stands.sigma),
        "z": (stands.above + (under.at(x, -stands.beside) if under else 0.02), stands.sigma),
        "speed": (15, 15), "aside": (np.tan(stands.askew), 0.003), "down": (0, 0.03), "roll": (0, 0.02), "pitch": (0, 0.02), "yaw": (0, 0.02),
    }  # fmt: skip


def find(film: Film, body: Body, stands: Stands, wall: dict[str, float]) -> Found:
    size, plate = film.frames.shape[2:0:-1], Plate(**{k: v for k, v in wall.items() if k != "depth"})
    front = float(body.nodes[:, 0].max())
    before = known(stands, size, front, None)
    eye = np.array([before["x"][0], before["y"][0], before["z"][0]])
    aim = np.array([eye[0], 0.0, body.nodes[:, 2].mean()])
    view = start.first(film, body, looking(size, stands.f_px, eye, aim, body.places.mean(0), 0.0), before)
    fit, axles, floor = _settle(film, body, view, stands, front, 0.0)
    if (moves := stands_still(film, fit.view, body)) is None:
        raise Refused("no_hall", "beside the car nothing shows whether the camera stood still")
    # The lower edge of the sheet was measured over the floor and is as level as that: the wall shows which way the car leans
    level = float(ground.wall(film, body, fit.view, floor, plate).values[-1])
    fit, axles, floor = _settle(film, body, fit.view, stands, front, level)
    face = ground.wall(film, body, fit.view, floor, plate)
    front = ground.nose(mean(film, fit.view, body), body, fit.view)
    after, sigma, wider_sigma = ground.touch(fit, body, floor, plate, face, front)
    if after < 0:
        raise Refused(
            "touches", f"the car is already {-1000 * after:.1f} ms in the wall in the last picture that was called free"
        )
    return Found(stands, plate, body, fit, axles, floor, face, wider_sigma, front, after, sigma, moves)


def look(film: Film, body: Body, view: View, before: Known, reach: float) -> tuple[Fit, Mean]:
    """Looks at the car in its own view and solves once."""
    seen = mean(film, view, body)
    drawn = lines(body, view.camera())
    off = seek(seen.picture, seen.corner, drawn, body.gaps, reach)
    on = np.isfinite(off)
    found = Evidence(view, drawn[on], off[on], np.zeros(on.sum()), marks(seen, body, film.t), film.t)
    if found.marks is None:  # a car without stickers: its own lines say how far it went between single pictures
        others = [start.one(film, body, view, 5.0, number) for number in (0, len(film.t) // 2)]
        found = together(found, *others)
    return solve(found, before), seen


def _settle(
    film: Film, body: Body, view: View, stands: Stands, front: float, level: float
) -> tuple[Fit, list[Axle], Floor]:
    """Looks again and again until nothing moves any more."""
    floor = None
    for k in range(ROUNDS):
        fit, seen = look(film, body, view, known(stands, view.size, front, floor), 8.0 if k == 0 else 5.0)
        step, view = start.apart(body, view, fit.view), fit.view
        axles = [ground.axle(seen, body, view, number) for number in range(len(body.places))]
        floor = ground.floor(axles, body, fit, level)
        if step < SETTLED:
            break
    fits_well(fit)
    if fit.sigma("speed") > 0.02 * view["speed"]:
        raise Refused("loose", f"these pictures give the speed only to {fit.sigma('speed'):.2f} m/s")
    return fit, axles, floor


def stands_still(film: Film, view: View, body: Body) -> float | None:
    """px, by how much the hall moves in the pictures; None: they do not say."""
    moves = hall_moves(film, view, body)
    if moves is not None and moves > STILL:
        raise Refused("moving_camera", f"the hall beside the car shifts by {moves:.1f} px while the car rolls")
    return moves


def fits_well(fit: Fit) -> None:
    if fit.lines_px > 2.5 or (fit.marks_px or 0.0) > 0.4:
        raise Refused(
            "bad_fit", f"the car's lines are off by {fit.lines_px:.1f} px, its marks by {fit.marks_px or 0:.2f} px"
        )


def _speed_sigma(fit: Fit) -> float:
    """m/s. The fit knows of the model's errors, but not that the same film read again gives a slightly different answer."""
    return float(np.hypot(fit.sigma("speed"), AGAIN * fit.view["speed"]))


def camera(found: Found, t: np.ndarray) -> Camera:
    """In the world, for all pictures of the clip: it stands still."""
    fit, its = found.fit, found.fit.view.camera()
    return Camera(
        size=its.size, K=its.K, T_world_cam=found.T_world_car @ its.T(), t=t, dist=its.dist, metric=True, scale_anchor="model",
        scale_sigma=_speed_sigma(fit) / fit.view["speed"], residual_px=fit.lines_px,
    )  # fmt: skip


def impact(found: Found, t: np.ndarray, last: int, want: dict[str, Any]) -> Impact:
    """What an engine is told. `t` is the clock of the clip and `last` the last picture that was looked at; `want` holds what is handed on."""
    fit, view = found.fit, found.fit.view
    touch = float(t[last] + found.after)
    end_s = float(want["end_s"] or t[-1] - touch)
    if end_s <= 0:
        raise Refused("no_end", "the clip ends before the first touch: `end_s` has to say how long the engine goes on")

    def measured(value: float, unit: str, sigma: float, hi: float, how: str) -> Quantity:
        return Quantity(
            float(value), unit, float(sigma), -hi if unit == "m" else 0.0, hi, "measured", f"crash.camera.solve: {how}"
        )

    # The body stands so much lower over the middle of an axle; its tyre on the camera's side shows how flat it is
    ahead = [place[0] + a.ahead for place, a in zip(found.body.places, found.axles)]
    sink = [found.floor.at(x) for x in ahead]
    flat = [found.floor.at(x, found.floor.beside) - a.up for x, a in zip(ahead, found.axles)]
    return Impact(
        speed=measured(view["speed"], "m/s", _speed_sigma(fit), 100, "marks on the paint, the model of the car as the ruler"),
        T_world_car=found.T_world_car @ view.body(found.after),
        obstacle=Obstacle(
            "wall", _face(found).tolist(), [want["wall"]["depth"], found.plate.width, found.plate.above + found.plate.height],
            want["friction"],
        ),
        load=[Load(**one) for one in want["load"]],
        end_s=end_s, change=want["change"],
        stance=Stance(
            sink=[measured(x, "m", ground.FOOT_SIGMA, 0.3, "where the rubber of its tyre ends") for x in sink],
            flat=[measured(x, "m", ground.FOOT_SIGMA, 0.3, "the outline of its tyre") for x in flat],
        ),
        askew=found.stands.askew,
        touch_s=measured(
            touch, "s", np.linalg.norm(list(found.touch_sigma.values())), 1000, "the way to the wall's face, at its speed"
        ),
    )  # fmt: skip


def _face(found: Found) -> np.ndarray:
    """(4, 4) the wall's own frame in the world: on the floor in the middle of its face, +x into it, +z up along it. The face is moved towards
    the car by as much as the film has the car's front ahead of its model, so that the model meets it when the real car does."""
    ahead, left, *_ = found.wall.values
    side, up = found.plate.turned(found.floor, found.wall.values)
    u, _, v = np.linalg.svd(np.stack([np.cross(side, up), side, up], 1))
    T, to_world = np.eye(4), found.T_world_car
    T[:3, :3] = to_world[:3, :3] @ u @ v
    foot = np.array([ahead, left, found.floor.at(ahead, left)]) - found.front[0] * found.floor.way
    T[:3, 3] = geom.transform(to_world, foot)
    return T


def doubts(found: Found) -> list[str]:
    """What speaks against the result, from things that the fit did not use or that it had to bend. Empty: it hangs together."""
    fit, view, stands, said = found.fit, found.fit.view, found.stands, []
    before = known(stands, view.size, 0.0, found.floor)
    wide = found.wall.wider
    if abs(wide - 1) > 3 * max(found.wider_sigma, 0.01):
        said.append(f"the wall would have to be {100 * (wide - 1):+.0f} % wider than it was measured")
    if found.floor.off > 0.008:
        said.append(f"the tyres' feet and the car's way disagree by {1000 * found.floor.off:.0f} mm")
    if abs(raised := found.wall.values[4]) > 0.02:
        said.append(f"the wall's lower edge is {1000 * raised:+.0f} mm from where it was measured")
    if abs(found.floor.level) > 0.015:
        said.append(f"the car leans by {1000 * found.floor.level:+.0f} mrad")
    if abs(off := found.wall.values[0] - view["x"] - stands.from_wall) > max(AHEAD / 2, 3 * stands.sigma):
        said.append(f"the camera stands {off:+.2f} m farther from the wall than was measured")
    for name in ("cx", "cy", "y", "z", "aside", "roll", "pitch", "yaw"):
        value, usual = before[name]
        if abs(view[name] - value) > 3 * usual:
            said.append(f"{name} is {view[name]:.4g}, {abs(view[name] - value) / usual:.1f} sigma from what is usual")
    if fit.marks_px is None:
        said.append("nothing on the paint could be followed: the speed comes from the car's own lines alone")
    if fit.lines_px > 1.5:
        said.append(f"the car's lines are off by {fit.lines_px:.1f} px")
    if (sigma := float(np.linalg.norm(list(found.touch_sigma.values())))) > TOUCH:
        said.append(f"the touch is known to {1000 * sigma:.2f} ms only")
    return said


def numbers(found: Found) -> dict[str, float]:
    """Every unknown with its sigma, and what fits how well."""
    fit, view = found.fit, found.fit.view
    said = {}
    for name in NAMES:
        if not name.startswith("turn"):
            said[name], said[f"{name}_sigma"] = round(view[name], 6), round(fit.sigma(name), 6)
    left, lean, yaw, raised, _ = found.wall.values[1:]
    eye = geom.transform(found.T_world_car, view.values[8:11])
    return said | {
        "speed_sigma": round(_speed_sigma(fit), 6), "camera_above_floor_m": round(float(eye[2]), 4), "turn_sigma_mrad": round(1000 * max(fit.sigma(f"turn_{a}") for a in "xyz"), 2),
        "lines_px": round(fit.lines_px, 3), "marks_px": fit.marks_px and round(fit.marks_px, 3), "hall_moves_px": round(found.hall_px, 3),
        "wall_left_mm": round(1000 * left, 1), "wall_lean_mrad": round(1000 * lean, 1), "wall_yaw_mrad": round(1000 * yaw, 1),
        "wall_raised_mm": round(1000 * raised, 1), "car_leans_left_mrad": round(1000 * found.floor.level, 1), "wall_px": round(found.wall.rms_px, 2),
        "front_ahead_mm": round(1000 * found.front[0], 1), "wall_wider": round(found.wall.wider, 4), "wall_wider_sigma": round(found.wider_sigma, 4), "feet_disagree_mm": round(1000 * found.floor.off, 1),
        "after_last_picture_ms": round(1000 * found.after, 3),
        **{f"touch_sigma_{cause}_ms": round(1000 * s, 3) for cause, s in found.touch_sigma.items()},
    }  # fmt: skip
