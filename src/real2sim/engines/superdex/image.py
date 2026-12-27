"""The image of `engines.superdex`: SuperDex Physics 1.2.0 (first-party code Apache-2.0) with two laws of our own.

The released wheel keeps the engine (`libmochi_physics.so`) apart from its Python bindings. Only that library is built again,
here in the image by `library.sh`, from the commit of the release with `filling.patch` and `woven.patch`, and laid over the
released one. Each patch gives a meaning to a corner that nobody uses: a fibre without stiffness (`alpha` = 0) in
ACTIVE_NEO_HOOKEAN is a filling, and a first Lame parameter below zero in a shell is a woven cloth. All other laws stay as they are.

Then both laws are compared with their formulas in numpy (`filling.check`, `woven.check`); the programs that do it stay in OURS.
Base image, packages, tools and sources are pinned so that somebody else gets the same library. `.github/workflows/engine.yml` builds it
as well, on a GitHub runner, for its tests. Two such builds on two kinds of computers had the same machine code byte for byte, that of
CODE; their files differ in one text of HDF5 with date and kernel of the building computer. The last step says whether this one has it too.

What is in the image: the wheel and this library. Their parts are MIT, BSD, Apache-2.0, zlib, HDF5 and MPL-2.0 (Eigen). The GPL
tool `superdex_mesh_cli` and the assets with licences of their own are not fetched. On top lie ffmpeg and OpenCV, as in the image
`base`: a step that scores a run asks the engine again and looks at the film. The image has not been built with these two yet.
"""

from pathlib import Path

import modal

VERSION, COMMIT = "1.2.0", "6ea0823f577a6e1186b16a82a4846f4b346bd6a3"
CODE = "b1e46555a98cfff453f21b27c962ea01f9860945dd6bd189a641cd39a5f6a85b"  # sha256 of its machine code, see machine_code.py
# The bindings want the C++ runtime of GCC 13 or newer. Packages come from the archive as it was at that time.
BASE = "ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09"
ARCHIVE = "20261227T000000Z"
PACKAGES = (f"superdex-physics=={VERSION}", "mujoco==4.2.0", "numpy==2.5.5", "scipy==1.18.1", "pillow==13.0.0")
OURS = "/opt/real2sim-superdex"
LAWS = ("filling", "woven")
NATIVE = "$(python -c 'import superdex.physics as s; print(s.__path__[0])')/_native"  # the wheel's libraries


def build() -> modal.Image:
    image = modal.Image.from_registry(BASE, add_python="3.12").pip_install(*PACKAGES)
    ours = lambda image, name: image.add_local_file(Path(__file__).with_name(name), f"{OURS}/{name}", copy=True)
    for name in ["library.sh", *(f"{law}{end}" for law in LAWS for end in (".patch", "_check.cpp"))]:
        image = ours(image, name)
    image = image.run_commands(f"cd {OURS} && bash library.sh {VERSION} {COMMIT} {ARCHIVE}")
    for law in LAWS:
        test = f"import {law}; print({law}.check(['./{law}_check']))"
        image = ours(image, f"{law}.py").run_commands(f'cd {OURS} && LD_LIBRARY_PATH={NATIVE} python -c "{test}"')
    found = f"$(python {OURS}/machine_code.py {NATIVE}/libmochi_physics.so)"
    image = ours(image, "machine_code.py").run_commands(
        f"[ {found} = {CODE} ] && echo 'the machine code of CODE' || echo 'another machine code than CODE, with the same two laws'"
    )
    # Last, because everything before takes long: for steps that score a run, look at the film and ask this engine again
    return image.apt_install("ffmpeg", "libglib2.0-0").pip_install("opencv-python-headless==5.1.0.95")
