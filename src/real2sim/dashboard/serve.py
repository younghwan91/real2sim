"""The command `r2s dashboard`."""

from __future__ import annotations

import itertools
import os
import socket
import sys
import webbrowser
from pathlib import Path

import uvicorn

from ..core import runs
from . import app, guard

HOST = "127.0.0.1"  # nobody else's computer reaches it
FIRST_PORT = 8800
WINDOWS = ("DISPLAY", "WAYLAND_DISPLAY")


def serve(port: int | None = None) -> int:
    key = guard.new_key()
    with listen(port) as door:
        _tell(door.getsockname()[1], key)
        # A page that listens to a run never hangs up by itself; that it is cut off at the end is no error to print. Those of ours `app` writes down
        config = uvicorn.Config(app.build(key), log_level="critical", timeout_graceful_shutdown=1)
        uvicorn.Server(config).run(sockets=[door])
    return 0


def _tell(port: int, key: str) -> None:
    """Where it is, in a browser of this computer when there is one."""
    address = f"http://{HOST}:{port}/{key}/"
    print(f"The dashboard is at\n\n    {address}\n", flush=True)
    print("Whoever has this address gets in. Ctrl-C ends it; a simulation that is being made goes on.", flush=True)
    if "SSH_CONNECTION" in os.environ:
        print(f"To open it on the computer you sit at:  ssh -L {port}:{HOST}:{port} <this computer>", flush=True)
    elif sys.stdout.isatty() and (sys.platform == "darwin" or any(name in os.environ for name in WINDOWS)):
        webbrowser.open(_way_in(address).as_uri())


def _way_in(address: str) -> Path:
    """A file that leads there and that nobody else can read. With the address itself a browser would show the key to every account of this
    computer, in the list of what runs. It lies with the runs, because some browsers may not read hidden folders."""
    page = runs() / ".dashboard.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.unlink(missing_ok=True)
    with open(os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        file.write(f'<!doctype html><meta http-equiv="refresh" content="0; url={address}">\n')
    return page


def listen(port: int | None) -> socket.socket:
    """The port that was asked for, or the first free one."""
    for number in [port] if port else itertools.count(FIRST_PORT):
        try:
            return socket.create_server((HOST, number))
        except OSError as error:
            taken = error
    raise LookupError(f"Port {port} cannot be used: {taken.strerror}. Take another one with --port, or none.")
