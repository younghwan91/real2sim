"""What the page shares with the dashboard, laid into its folder: what others wrote, with the licence it comes with, and the colours and sizes."""

from __future__ import annotations

import shutil
from pathlib import Path

from ...dashboard import libraries

MINE = ("preact", "signals-core", "signals", "htm", "three")
TOKENS = Path(libraries.__file__).parent / "web" / "css" / "tokens.css"


def into(folder: Path) -> dict[str, str]:
    """The import map of the page: the name under which a module is imported -> its place in the folder."""
    shutil.copyfile(TOKENS, folder / TOKENS.name)
    libraries.fetch()
    names = {}
    for file in libraries.files():
        library, name = file.place.split("/", 1)
        if library.rsplit("-", 1)[0] not in MINE or name.startswith("examples/"):
            continue
        place = folder / "lib" / file.place
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(libraries.folder() / file.place, place)
        if file.imported_as:
            names[file.imported_as] = f"./lib/{file.place}"
    return names
