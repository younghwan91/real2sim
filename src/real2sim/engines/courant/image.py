"""The image `engines.courant`, built by the Dockerfile beside this file: OpenCourant as its makers publish it, and a Python to call it.

- github.com/OpenCourant/OpenCourant, release latest-20261011 by the digest of its container, AGPL-3.0-or-later. It continues OpenRadioss from
  its last public commit. Nothing of it is changed or copied.
- Two closed libraries of Siemens in it, its reader of decks and one of its output formats, may be used with this engine only.
- Open MPI (BSD-3-Clause) and Rocky Linux 9, with its Python, NumPy, SciPy and Pillow in the versions of `base`.
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent


def build() -> modal.Image:
    return modal.Image.from_dockerfile(HERE / "Dockerfile", context_dir=HERE)
