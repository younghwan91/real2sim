"""The image `base`: Python 3.12, ffmpeg and the CPU packages of the host, in the same versions, so that a module
gives the same bytes here and there.

An area that needs more has an `image.py` of its own like this one, or starts from this `build()` and adds to it.
The runner mounts the project's source on top when a container starts, so editing code never rebuilds an image.
"""

import modal


def build() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libegl1", "libgl1", "libgles2", "libglib2.0-0")  # EGL: MuJoCo renders on the CPU
        .uv_pip_install(
            "mujoco==4.2.0",
            "numpy==2.5.5",
            "opencv-python-headless==5.1.0.95",
            "pillow==13.0.0",
            "scipy==1.18.1",
            "trimesh==5.2.6",
        )
    )
