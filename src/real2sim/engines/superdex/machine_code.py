"""sha256 of the machine code of a library, its section `.text`. The file as a whole is never the same twice: HDF5, a part of SuperDex, writes the
date and the kernel of the computer that built it into a text beside the code."""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path


def digest(library: str | Path) -> str:
    data = Path(library).read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"{library} is no 64-bit library of Linux")
    first, size, count, names = *struct.unpack_from("<Q", data, 40), *struct.unpack_from("<HHH", data, 58)
    # Of a section: where its name begins in the table of names, and where it lies in the file and how long it is
    rows = [struct.unpack_from("<I20xQQ", data, first + k * size) for k in range(count)]
    for name, at, long in rows:
        start = rows[names][1] + name
        if data[start : data.index(b"\0", start)] == b".text":
            return hashlib.sha256(data[at : at + long]).hexdigest()
    raise ValueError(f"{library} has no machine code")


if __name__ == "__main__":
    print(digest(sys.argv[1]))
