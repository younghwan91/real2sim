"""The command `r2s dashboard`."""

from __future__ import annotations

import itertools
import os
import socket
import sys
import webbrowser

import uvicorn

from . import app

HOST = "127.0.0.1"  # nobody else's computer reaches it
FIRST_PORT = 8800
WINDOWS = ("DISPLAY", "WAYLAND_DISPLAY")


def serve(port: int | None = None) -> int:
    with listen(port) as door:
        _tell(door.getsockname()[1])
        # A page that listens to a run never hangs up by itself
        config = uvicorn.Config(app.build(), log_level="warning", timeout_graceful_shutdown=1)
        uvicorn.Server(config).run(sockets=[door])
    return 0


def _tell(port: int) -> None:
    """Where it is, in a browser of this computer when there is one."""
    address = f"http://{HOST}:{port}"
    print(f"The dashboard is at {address}  (Ctrl-C ends it; a simulation that is being made goes on)", flush=True)
    if "SSH_CONNECTION" in os.environ:
        print(f"To open it on the computer you sit at:  ssh -L {port}:{HOST}:{port} <this computer>", flush=True)
    elif sys.stdout.isatty() and (sys.platform == "darwin" or any(name in os.environ for name in WINDOWS)):
        webbrowser.open(address)


def listen(port: int | None) -> socket.socket:
    """The port that was asked for, or the first free one."""
    for number in [port] if port else itertools.count(FIRST_PORT):
        try:
            return socket.create_server((HOST, number))
        except OSError as error:
            taken = error
    raise LookupError(f"Port {port} cannot be used: {taken.strerror}. Take another one with --port, or none.")
