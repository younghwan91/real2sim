"""Asks Hugging Face from inside a container which gated models a token may read.

The token lives in a Modal secret, key `HF_TOKEN` (`probe.py` finds it), and only this file and `fetch.py` ever run beside it: no
third-party code, no third-party package. A redirect is not followed, because it leads to another host and would take
the token along. What comes back is one word of `ANSWERS` for each model, never a text that was received nor an error's
own words: Python quotes a header it does not like, and with it the token. Nothing here lists the environment either: a
secret that was filled in the wrong way round has the token as the name of a variable.
"""

from __future__ import annotations

import http.client
import os
import re

HOST = "huggingface.co"
ANSWERS = {
    "granted": "granted",
    "waiting": "asked, not approved yet",
    "unlisted": "not on the maker's list: not asked, or by another account",
    "declined": "declined by the maker",
    "token_scope": "the token may not read gated repositories: allow it in the token's settings",
    "token_unknown": "Hugging Face does not know this token",
    "token_missing": "HF_TOKEN is empty or holds no token",
    "file_gone": "the file is not there any more: look at the pinned revision",
    "unclear": "no clear answer, ask again",
}
# What Hugging Face writes in `X-Error-Message`, in the order in which it is looked for.
SAID = (
    (r"awaiting a review", "waiting"),
    (r"rejected", "declined"),
    (r"enable access to public gated|fine-grained", "token_scope"),
    (r"not in the authorized list|ask for access", "unlisted"),
)


def token() -> str | None:
    """The token of the secret, or None when there is nothing that a header can carry."""
    value = os.environ.get("HF_TOKEN", "").strip()
    return value if re.fullmatch(r"[\x21-\x7e]{8,}", value) else None


def ask(files: dict[str, str]) -> dict[str, str]:
    """{model: `<owner>/<repo>/resolve/<revision>/<file>` of a weight file} -> {model: a word of ANSWERS}."""
    return {name: _ask(path) for name, path in files.items()}


def _ask(path: str) -> str:
    secret = token()
    if secret is None:
        return "token_missing"
    try:
        line = http.client.HTTPSConnection(HOST, timeout=20)
        line.request("HEAD", f"/{path}", headers={"Authorization": f"Bearer {secret}"})
        answer = line.getresponse()
        status, said = answer.status, answer.headers.get("X-Error-Message") or ""
    except Exception:  # noqa: BLE001 - its text may hold the header
        return "unclear"
    if status in (200, 302, 307):  # a redirect to the storage is what a reader gets
        return "granted"
    if status == 401:
        return "token_unknown"
    if status == 404:
        return "file_gone"
    return next(
        (word for pattern, word in SAID if status == 403 and re.search(pattern, said, re.IGNORECASE)), "unclear"
    )
