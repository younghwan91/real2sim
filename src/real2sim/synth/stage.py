"""What a synthetic scene is: bodies, what drives them, contacts, cameras and light, all with known values."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..contract import Camera, Light, Params, Quantity, Shape, geom
from ..contract.mesh import Mesh, join, principal, solid

Motion = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # clip times (N,) -> pos (N, 3), quat (N, 4)
Color = tuple[float, float, float]  # linear


@dataclass
class Body:
    """One object that physics or a driver moves. All geometry is in the asset frame: origin at the centre of mass."""

    id: str
    label: str
    role: str  # dynamic | driver | static
    surface: str
    mesh: Mesh  # visual
    shapes: list[Shape]  # collision
    hulls: dict[str, Mesh]  # OBJ name -> convex piece used by `shapes`
    volume: float
    inertia: np.ndarray  # (3,) principal moments / mass
    inertia_quat: np.ndarray
    color: Color
    texture: np.ndarray | None = None  # sRGB image on the mesh's charts, instead of the colour
    density: float = 1000.0
    symmetry: str = "none"
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))  # state at clip time 0
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    linvel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angvel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    motion: Motion | None = None  # drivers only
    soft: bool = False  # its shape changes: every picture gets the vertices of `mesh` anew, in the world


def body(
    id: str, label: str, role: str, parts: list[tuple[Mesh, Shape]], *, motion: Motion | None = None,
    skin: Mesh | None = None, **kw
) -> Body:  # fmt: skip
    """A body from (visual, collision) parts in any design frame; `pos`, `quat` and `motion` place that frame. `skin`: its surface in one
    piece, for a body whose parts are only there for the collisions."""
    skin = skin or join(*(mesh for mesh, _ in parts))
    volume, com, inertia = solid(skin)
    moments, axes = principal(inertia)
    shapes = [s if s.kind == "convex" else replace(s, pos=list(np.asarray(s.pos) - com)) for _, s in parts]
    hulls = {s.mesh: mesh.moved(-com) for mesh, s in parts if s.kind == "convex"}
    made = Body(id, label, role, mesh=skin.moved(-com), shapes=shapes, hulls=hulls, volume=volume, inertia=moments,
                inertia_quat=axes, **kw)  # fmt: skip
    if motion is None:
        made.pos = made.pos + geom.quat_to_mat(made.quat) @ com
        return made

    def of_com(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, quat = motion(t)
        return pos + geom.quat_to_mat(quat) @ com, quat

    pos, quat = of_com(np.zeros(1))
    return replace(made, motion=of_com, pos=pos[0], quat=quat[0])


@dataclass
class View:
    focal: float  # in image widths
    center: tuple[float, float]  # principal point minus image centre, in image widths
    T_world_cam: np.ndarray

    def camera(self, size: tuple[int, int], t: np.ndarray, dist: np.ndarray) -> Camera:
        width, height = size
        f, cx, cy = self.focal * width, width / 2 + self.center[0] * width, height / 2 + self.center[1] * width
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        return Camera(size, K, self.T_world_cam, t, np.asarray(dist, float), metric=True, scale_sigma=0.0,
                      scale_anchor="known_size", residual_px=0.0)  # fmt: skip


@dataclass
class Stage:
    name: str
    seconds: float  # until everything has come to rest
    bodies: list[Body]
    friction: dict[tuple[str, str], float]  # surfaces of a pair, sorted
    views: dict[str, View]  # `main` and the held-out views
    lights: list[Light]  # one `world` (reaches every point, casts no shadow) and one `sun`
    table: np.ndarray  # sRGB image of the table top
    background: dict[str, tuple[Mesh, Color]]  # what is seen but never touched, in the world
    restitution: dict[tuple[str, str], float] = field(default_factory=dict)  # pairs that bounce
    rolling: dict[tuple[str, str], float] = field(default_factory=dict)  # m, of pairs that slow down what rolls
    T_world_table: np.ndarray = field(default_factory=lambda: np.eye(4))
    reach: float = 0.3  # m around the middle of the table in which things throw shadows

    def params(self, source: str) -> Params:
        values = {}
        for b in self.bodies:
            if b.role == "dynamic":
                density = Quantity(float(b.density), "kg/m^3", 0.0, 20, 20000, "truth", source, True)
                values[f"/objects/{b.id}:density"] = density
        for (a, b), value in self.friction.items():
            values[f"/pairs/{a}__{b}:friction"] = Quantity(float(value), "1", 0.0, 0.02, 2, "truth", source, True)
        for (a, b), value in self.restitution.items():
            values[f"/pairs/{a}__{b}:restitution"] = Quantity(float(value), "1", 0.0, 0, 1, "truth", source)
        for (a, b), value in self.rolling.items():
            values[f"/pairs/{a}__{b}:rolling"] = Quantity(float(value), "m", 0.0, 0, 0.1, "truth", source)
        return Params(values)

    def in_world(self) -> Stage:
        """The same stage in the contract's world: origin below the main camera, +Y where the camera looks."""
        main = self.views["main"].T_world_cam
        turn = geom.rotvec_to_quat([0, 0, -np.arctan2(main[1, 0], main[0, 0])])
        R = geom.quat_to_mat(turn)
        shift = -R @ [main[0, 3], main[1, 3], 0]
        T = geom.pose_to_mat(shift, turn)

        def moved(motion: Motion) -> Motion:
            def inner(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                pos, quat = motion(t)
                return pos @ R.T + shift, geom.quat_mul(turn, quat)

            return inner

        bodies = [
            replace(b, pos=R @ b.pos + shift, quat=geom.quat_mul(turn, b.quat), linvel=R @ b.linvel,
                    angvel=R @ b.angvel, motion=moved(b.motion) if b.motion else None)
            for b in self.bodies
        ]  # fmt: skip
        views = {name: replace(v, T_world_cam=T @ v.T_world_cam) for name, v in self.views.items()}
        lights = [replace(x, quat=list(geom.quat_mul(turn, x.quat))) if x.kind == "sun" else x for x in self.lights]
        background = {i: (mesh.moved(shift, turn), color) for i, (mesh, color) in self.background.items()}
        return replace(self, bodies=bodies, views=views, lights=lights, background=background,
                       T_world_table=T @ self.T_world_table)  # fmt: skip
