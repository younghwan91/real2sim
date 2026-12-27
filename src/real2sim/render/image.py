"""The image `render`: the packages of `base` and Blender 5.3.1, the official Linux build.

Blender is GNU GPL (its binaries: version 3 or later) and is fetched from blender.org when the image is built; nothing of
it is in this repository. It runs as a process of its own. Only `inside.py`, which runs inside Blender, imports `bpy`.
Pictures made with Blender are not covered by its licence. Its Cycles finds the T4 through CUDA without a display and
without OptiX, and it brings the OpenImageDenoise 2.5.0 (Apache-2.0) that `denoise.py` uses.
"""

import modal

from ..core import image as base

BLENDER = "/opt/blender"
RELEASE = "https://download.blender.org/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz"
SHA256 = "32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe"  # from blender-5.3.1.sha256
LIBRARIES = ("libx11-6", "libxrender1", "libxxf86vm1", "libxfixes3", "libxi6", "libxkbcommon0", "libsm6", "libice6")


def build() -> modal.Image:
    return (
        base.build()
        .apt_install("curl", "xz-utils", "ca-certificates", "libxext6", *LIBRARIES)
        .run_commands(
            f"curl -fsSL -o /tmp/blender.tar.xz {RELEASE}",
            f"echo '{SHA256}  /tmp/blender.tar.xz' | sha256sum -c -",
            f"mkdir {BLENDER} && tar -xJf /tmp/blender.tar.xz -C {BLENDER} --strip-components=1",
            "rm /tmp/blender.tar.xz",
            f"{BLENDER}/blender --version",
        )
    )
