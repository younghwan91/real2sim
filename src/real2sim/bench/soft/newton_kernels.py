"""What acts on a scene from outside, as Warp kernels, so that it goes into Newton's recorded graph. Container only."""

import warp as wp


@wp.kernel
def tick(step: wp.array(dtype=wp.int32)):
    step[0] = step[0] + 1


@wp.kernel
def follow(q: wp.array(dtype=wp.transform), body: int, z: float, step: wp.array(dtype=wp.int32), way: float):
    at = q[body]
    q[body] = wp.transform(wp.vec3(at[0], at[1], z + float(step[0]) * way), wp.transform_get_rotation(at))


@wp.kernel
def push(f: wp.array(dtype=wp.spatial_vector), body: int, up: float):
    f[body] = f[body] + wp.spatial_vector(0.0, 0.0, up, 0.0, 0.0, 0.0)


@wp.kernel
def air(v: wp.array(dtype=wp.vec3), m: wp.array(dtype=float), f: wp.array(dtype=wp.vec3), k: float):
    i = wp.tid()
    f[i] = f[i] - k * m[i] * v[i]
