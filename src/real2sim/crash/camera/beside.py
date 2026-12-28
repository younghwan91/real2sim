"""Another camera of the same crash. What the car does is known from the first one, so only the camera is sought: where it stands, its lens, and how
fast it sees the car go, which tests both cameras and their clocks."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...contract import Camera, Impact, Refused, Structure, geom
from . import start
from .film import Film, hall_moves
from .fit import Fit, Known
from .outside import Body
from .solve import ROUNDS, SETTLED, STILL, fits_well, look
from .view import NAMES, View, looking

WAY = ("speed", "aside", "down")
TURNING = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class Stands:
    """Where the laboratory says that the camera stood, and which point lies in the middle of its picture. Places are m before the wall, m to the
    car's right of its way, m above the floor."""

    place: tuple[float, float, float]
    at: tuple[float, float, float]
    sigma: float  # m, of the place
    f_px: float  # focal length, good to a sixth
    turn: float = 0.0  # degrees, clockwise, by which the picture is turned: a camera that looks straight up has no upright of its own


@dataclass(frozen=True)
class Found:
    fit: Fit
    T_world_car: np.ndarray  # (4, 4) in the last picture
    speed: tuple[float, float] | None  # m/s and its sigma, as this film has it; None: nothing on the car was followed


def find(film: Film, body: Body, car: Structure, impact: Impact, last_s: float, stands: Stands) -> Found:
    """`last_s`: the time of the last picture on the clock of the clip."""
    body = replace(body, nodes=impact.standing(car, [0.0] * len(car.axles)))
    T = np.array(impact.T_world_car, float)
    T[:3, 3] += impact.ahead() * impact.speed.value * float(impact.since(last_s))
    view = _guess(film, body, impact, T, stands)
    before = _known(view, stands)
    view = start.first(film, body, view, before)
    for k in range(ROUNDS):
        fit, _ = look(film, body, view, before, 8.0 if k == 0 else 5.0)
        step, view = start.apart(body, view, fit.view), fit.view
        if step < SETTLED:
            break
    fits_well(fit)
    if (moves := hall_moves(film, view, body)) > STILL:
        raise Refused("moving_camera", f"the hall beside the car shifts by {moves:.1f} px while the car rolls")
    speed = None
    if fit.marks_px is not None:
        alone, _ = look(film, body, view, before | {"speed": (view["speed"], 5.0), "aside": (view["aside"], 0.02)}, 5.0)
        speed = alone.view["speed"], float(np.hypot(alone.sigma("speed"), impact.speed.sigma))
    return Found(fit, T, speed)


def _guess(film: Film, body: Body, impact: Impact, T: np.ndarray, stands: Stands) -> View:
    face = np.array(impact.obstacle.T_world, float)
    upright = np.eye(4)
    upright[:3, 3] = face[:3, 3]  # the wall may lean, the laboratory's floor plan does not
    eye, aim = (
        geom.transform(geom.invert(T) @ upright, np.array([-ahead, -beside, above]))
        for ahead, beside, above in (stands.place, stands.at)
    )
    view = looking(film.frames.shape[2:0:-1], stands.f_px, eye, aim, body.places.mean(0), impact.speed.value)
    turn = geom.quat_to_mat(geom.rotvec_to_quat([0.0, 0.0, np.radians(stands.turn)]))
    way = T[:3, :3].T @ impact.ahead()
    return replace(view, facing=view.facing @ turn).but(aside=way[1] / way[0], down=way[2] / way[0])


def _known(view: View, stands: Stands) -> Known:
    centre = 0.01 * view.size[0]
    free = {
        "f": stands.f_px / 6, "cx": centre, "cy": centre, "k1": 0.3, "k2": 0.15, "turn_x": 0.5, "turn_y": 0.5, "turn_z": 0.5,
        "x": stands.sigma, "y": stands.sigma, "z": stands.sigma,
    }  # fmt: skip
    return {name: (view[name], free.get(name, 0.0)) for name in NAMES}


def camera(found: Found, t: np.ndarray) -> Camera:
    its = found.fit.view.camera()
    return Camera(
        size=its.size, K=its.K, T_world_cam=found.T_world_car @ its.T(), t=t, dist=its.dist, metric=True, scale_anchor="model",
        scale_sigma=0.002, residual_px=found.fit.lines_px,
    )  # fmt: skip


def doubts(found: Found, impact: Impact) -> list[str]:
    said, fit = [], found.fit
    if found.speed and abs(found.speed[0] - impact.speed.value) > 3 * found.speed[1]:
        said.append(
            f"this film has the car at {found.speed[0]:.2f} m/s and the first camera at {impact.speed.value:.2f}"
        )
    if found.speed is None:
        said.append("nothing on the car could be followed through the pictures")
    if fit.lines_px > 1.5:
        said.append(f"the car's lines are off by {fit.lines_px:.1f} px")
    return said


def numbers(found: Found) -> dict[str, float]:
    fit, view = found.fit, found.fit.view
    place = (found.T_world_car @ view.camera().T())[:3, 3]
    said = {name: round(view[name], 6) for name in NAMES if name not in WAY + TURNING and not name.startswith("turn")}
    said |= {f"{name}_sigma": round(fit.sigma(name), 6) for name in said}
    if found.speed:
        said |= {"speed": round(found.speed[0], 4), "speed_sigma": round(found.speed[1], 4)}
    return said | {
        "place_in_the_world": [round(float(x), 4) for x in place], "lines_px": round(fit.lines_px, 3),
        "marks_px": fit.marks_px and round(fit.marks_px, 3),
    }  # fmt: skip
