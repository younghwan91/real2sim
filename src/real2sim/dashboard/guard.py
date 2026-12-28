"""Who may ask: only pages that this server handed out, on this computer.

A page from elsewhere can make a browser send requests to 127.0.0.1, and a foreign name can be made to point there. So `Host` has to
be a name of this computer, `Origin` the very address the page came from, and whatever changes something carries the token that
only our page was given.
"""

from __future__ import annotations

import secrets
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from . import Trouble

NAMES = {"127.0.0.1", "localhost", "::1"}
TOKEN = "x-real2sim-token"
CHANGES_NOTHING = {"GET", "HEAD"}


def new_token() -> str:
    return secrets.token_urlsafe(32)


def guarded(app: ASGIApp, token: str, refuse) -> ASGIApp:
    """`app` behind the rules above; `refuse(trouble)` makes the answer for whoever breaks one."""

    async def ask(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (trouble := wrong(Request(scope), token)):
            await refuse(trouble)(scope, receive, send)
        else:
            await app(scope, receive, send)

    return ask


def wrong(request: Request, token: str) -> Trouble | None:
    host, origin = request.headers.get("host", ""), request.headers.get("origin")
    if urlsplit(f"//{host}").hostname not in NAMES:
        return Trouble(403, "foreign_host", "This page is only for this computer.", "이 컴퓨터에서만 열 수 있습니다.")
    if origin is not None and origin != f"http://{host}":
        return Trouble(403, "foreign_origin", "Another page asked for this.", "다른 페이지가 보낸 요청입니다.")
    if request.method not in CHANGES_NOTHING and not secrets.compare_digest(request.headers.get(TOKEN, ""), token):
        return Trouble(
            403,
            "old_page",
            "The dashboard was started anew. Load the page again.",
            "대시보드가 다시 시작되었습니다. 페이지를 새로 고치세요.",
        )
    return None
