"""The image `iq`: the evaluator of Physics-IQ as its authors released it, and what it needs.

- physics-IQ-benchmark at commit 4d3a79a (23 December 2026), Apache-2.0, unchanged: github.com/google-deepmind/physics-IQ-benchmark
- OpenCV (Apache-2.0), NumPy, pandas and joblib (BSD-3) and tqdm (MPL-2.0 and MIT) in the versions of its own lock file: another decoder
  reads other grey values
- LIST: name and sha256 of every file of Physics-IQ Verified, as its public list has them. The files themselves are behind a login
  and not here
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "4d3a79acc3e4c1ed12c8a8824997260762fc1ac1"
VERIFIED = "fb91f66b0fafb68405f6f75763e7afa14ed8bdca"  # the revision whose list of files is kept, of 17 November 2026
CODE, LIST = "/opt/physics-iq", "/opt/verified.json"
REPOSITORY = "https://github.com/google-deepmind/physics-IQ-benchmark"
RELEASE = f"https://huggingface.co/api/datasets/Anates-Labs-Research/Physics-IQ-Verified/revision/{VERIFIED}?blobs=true"
PACKAGES = (
    "joblib==1.5.3",
    "numpy==2.4.4",
    "opencv-python-headless==4.13.0.92",
    "pandas==3.0.2",
    "pillow==13.0.0",
    "tqdm==4.67.3",
)
_KEEP = (
    "import json, sys; files = json.load(sys.stdin)['siblings']; "
    "json.dump({f['rfilename']: f['lfs']['sha256'] for f in files if f.get('lfs')}, sys.stdout)"
)


def build() -> modal.Image:
    import modal  # `benchmark` reads the paths in the container, where it is not installed

    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ffmpeg", "git", "libglib2.0-0")
        .uv_pip_install(*PACKAGES)
        .run_commands(
            f"git clone --quiet --filter=blob:none --no-checkout {REPOSITORY} {CODE}"
            f" && git -C {CODE} sparse-checkout set physiq descriptions && git -C {CODE} checkout --quiet {COMMIT}",
            f'curl -sSfL "{RELEASE}" | python -c "{_KEEP}" > {LIST}',
        )
        .env({"PYTHONPATH": CODE})
    )
