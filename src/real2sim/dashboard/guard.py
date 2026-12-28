"""Who may ask, what a page may do, and what gets out.

Every account of this computer reaches the port. So everything but the files of the program itself lies below the key of this start, the
first part of the address that the dashboard prints. It is no cookie, because a browser hands those to every port of the computer, and
behind one of them somebody else may listen. A page from elsewhere can make the browser send requests here, and a foreign name can be made
to point here: so `Host` has to be a name of this computer, and `Origin` the very address the page came from. What gets out are files of
runs, of the store and of the dashboard's cache, and no answer names the home folder.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import json
import re
import secrets
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..core import runs
from ..core.store import default_root
from . import Trouble, kept

HOST = re.compile(r"(127\.0\.0\.1|localhost|\[::1\])(:\d+)?")
OPEN = ("/web/", "/lib/")  # the program itself, the same for everybody
KINDS = {
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".mp4": "video/mp4",
    ".json": "application/json",
}  # all others are only data
OWN = "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
HEADERS = {
    "x-content-type-options": "nosniff",
    "cross-origin-resource-policy": "same-origin",
    "referrer-policy": "no-referrer",
    # for a script that runs as a worker: MuJoCo makes the calls between the languages while it runs
    "content-security-policy": f"{OWN}; script-src 'self' 'unsafe-eval'",
}


def new_key() -> str:
    return secrets.token_urlsafe(16)


def fingerprint(script: str) -> str:
    """How a content policy names an inline script."""
    return f"'sha256-{base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()}'"


def page_policy(*inline: str) -> str:
    return f"{OWN}; script-src 'self' {' '.join(map(fingerprint, inline))}"


def guarded(app: ASGIApp, key: str, refused: Callable[[Request, Trouble], Response]) -> ASGIApp:
    """`app` behind the rules above."""

    async def ask(scope: Scope, receive: Receive, send: Send) -> None:
        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in HEADERS.items():
                    headers.setdefault(name, value)
            await send(message)

        answered = app
        if scope["type"] == "http":
            request = Request(scope)
            try:
                scope = scope | {"path": _below(request, key)}
            except Trouble as trouble:
                answered = refused(request, trouble)
        await answered(scope, receive, with_headers)

    return ask


def _below(request: Request, key: str) -> str:
    """The address without the key, for who has it."""
    host, origin, path = request.headers.get("host", ""), request.headers.get("origin"), request.scope["path"]
    if not HOST.fullmatch(host):
        raise Trouble(403, "foreign_host", "This page is only for this computer.", "이 컴퓨터에서만 열 수 있습니다.")
    if origin is not None and origin != f"http://{host}":
        raise Trouble(403, "foreign_origin", "Another page asked for this.", "다른 페이지가 보낸 요청입니다.")
    if "\0" in path:
        raise nothing_here()
    if path.startswith(OPEN):
        return path
    given, _, rest = path.removeprefix("/").partition("/")
    if secrets.compare_digest(given.encode(errors="replace"), key.encode()):
        return f"/{rest}"
    en = (
        "Open the address that the dashboard printed when it was started: it holds the key. "
        "If it is gone, stop the dashboard and start it again."
    )
    ko = (
        "대시보드를 시작했을 때 나온 주소로 여세요. 그 주소에 열쇠가 들어 있습니다. "
        "주소를 잃어버렸다면 대시보드를 멈췄다가 다시 시작하세요."
    )
    raise Trouble(403, "locked", en, ko)


def nothing_here() -> Trouble:
    return Trouble(404, "no_such_address", "There is nothing at this address.", "이 주소에는 아무것도 없습니다.")


def text(value: Any) -> str:
    """JSON without the home folder."""
    said = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return said.replace(json.dumps(str(Path.home()), ensure_ascii=False)[1:-1], "~")


def file(path: Path) -> Response:
    """Hand out a file, but none that lies elsewhere or that a link leads to elsewhere."""
    real = path.resolve()
    ours = (runs(), default_root(), kept())
    if not real.is_file() or not any(real.is_relative_to(folder.resolve()) for folder in ours):
        raise Trouble(404, "no_such_file", "There is no such file.", "그런 파일이 없습니다.")
    return FileResponse(real, media_type=KINDS.get(real.suffix, "application/octet-stream"))


async def received(request: Request, target: Path, most_bytes: int) -> None:
    """Write the body of a request to `target` as it comes in, so that a film never has to fit into memory. Of one that is larger than
    `most_bytes`, or that breaks off, nothing is left."""
    if int(request.headers.get("content-length", 0)) > most_bytes:
        raise _too_large(most_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    part, size = target.with_name(f".{uuid.uuid4().hex}.part"), 0
    try:
        async with await anyio.open_file(part, "wb") as film:
            async for chunk in request.stream():
                if (size := size + len(chunk)) > most_bytes:
                    raise _too_large(most_bytes)
                await film.write(chunk)
        part.replace(target)
    except OSError as error:
        if error.errno != errno.ENOSPC:
            raise
        en, ko = "The disk of this computer is full.", "이 컴퓨터의 디스크가 가득 찼습니다."
        raise Trouble(507, "disk_full", en, ko) from error
    finally:
        part.unlink(missing_ok=True)


def _too_large(most_bytes: int) -> Trouble:
    most = f"{most_bytes / 1e9:.1f} GB" if most_bytes >= 1e9 else f"{most_bytes / 1e6:.0f} MB"
    return Trouble(
        413, "too_large", f"The file is too large. {most} is the most.", f"파일이 너무 큽니다. {most}까지 됩니다."
    )
