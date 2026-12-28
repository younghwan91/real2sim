"""The routes. What they answer is made elsewhere: scenes, films, the scene for the browser, tries, drafts, jobs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp

from .. import __version__
from ..core import runs
from . import Trouble, beside, drafts, export, guard, jobs, libraries, media, quiz, scenes, tries
from .drafts import progress

LOG = logging.getLogger(__name__)
WEB = Path(__file__).with_name("web")
AGAIN_S = 10  # until the libraries are asked for again
LOOK_S = 5  # until somebody looks for a new scene again


def build(key: str) -> ASGIApp:
    """The dashboard for whoever has this key."""

    @contextlib.asynccontextmanager
    async def life(app: Starlette) -> AsyncIterator[None]:
        over = threading.Event()
        work = _fetch_libraries(app), first_scene(), _make_films(over)
        beside = [asyncio.create_task(one) for one in work]
        yield
        over.set()  # what runs in a thread cannot be cancelled, and Python waits for it
        for task in beside:
            task.cancel()
        await asyncio.to_thread(tries.close)

    routes = [
        Route("/ui", _page(key, "ui.html")),
        Mount("/api", routes=API),
        Mount("/web", StaticFiles(directory=WEB)),
        Mount("/lib", StaticFiles(directory=libraries.folder(), check_dir=False)),
        Route("/crash", beside.crash),
        Route("/crash/{name:path}", beside.crash),
        # Which view it is the page itself knows, and also when there is none
        Route("/{address:path}", _page(key, "index.html")),
    ]
    app = Starlette(
        routes=routes,
        lifespan=life,
        exception_handlers={Trouble: refused, Exception: broken},
    )
    app.state.lost = None
    return guard.guarded(app, key, turned_away)


def _page(key: str, name: str) -> Callable[[Request], Response]:
    """Its `<base>` holds the key, and no address in it begins at the root: so all that it asks for lies below the key as well."""
    imports = json.dumps({"imports": libraries.imports()})
    html = (WEB / name).read_text().replace("%base%", f"/{key}/").replace("%imports%", imports)
    headers = {"cache-control": "no-store", "content-security-policy": guard.page_policy(imports)}
    return lambda _: HTMLResponse(html, headers=headers)


def answer(value: Any, status: int = 200) -> Response:
    return Response(guard.text(value), status, media_type="application/json")


def refused(_: Request, trouble: Trouble) -> Response:
    return answer({"code": trouble.code, "say": trouble.say}, trouble.status)


def turned_away(request: Request, trouble: Trouble) -> Response:
    """Somebody who opens an address gets a page to read, and only the page itself gets data."""
    if "/api/" in request.scope["path"]:
        return refused(request, trouble)
    html = (WEB / "locked.html").read_text()
    for language, said in trouble.say.items():
        html = html.replace(f"%{language}%", said)
    return HTMLResponse(html, trouble.status, {"cache-control": "no-store"})


def broken(request: Request, error: Exception) -> Response:
    LOG.error("%s %s", request.method, request.url.path, exc_info=error)
    trouble = Trouble(500, "broken", "Something in the dashboard broke.", "대시보드에 문제가 생겼습니다.")
    return refused(request, trouble)


async def _fetch_libraries(app: Starlette) -> None:
    while libraries.missing():
        try:
            await asyncio.to_thread(libraries.fetch)
            app.state.lost = None
        except (OSError, ValueError) as error:
            LOG.warning("%s", error)
            app.state.lost = error
            await asyncio.sleep(AGAIN_S)


async def first_scene() -> None:
    """Who starts for the first time finds a scene on its way."""
    if not await asyncio.to_thread(scenes.listed, runs()):
        with contextlib.suppress(Trouble):  # somebody else has just started one
            await asyncio.to_thread(jobs.first, runs())


async def _make_films(over: threading.Event) -> None:
    made: set[str] = set()
    while True:
        try:
            await asyncio.to_thread(scenes.prepare, runs(), made, over, tries.beforehand)
        except Exception as error:  # noqa: BLE001 - what is wrong with the runs now may be gone at the next look
            LOG.warning("no films are made: %r", error)
        await asyncio.sleep(LOOK_S)


# --- /api -------------------------------------------------------------------------------------------


def ask(path: str, made: Callable[..., Any], method: str = "GET", status: int = 200) -> Route:
    """A route that answers with what `made` returns. It is called with the names in the path, in a thread."""

    async def endpoint(request: Request) -> Response:
        return answer(await asyncio.to_thread(made, *request.path_params.values()), status)

    return Route(path, endpoint, methods=[method])


def tell(path: str, made: Callable[..., Any], method: str = "POST", status: int = 200) -> Route:
    """The same, and `made` gets the body as well."""

    async def endpoint(request: Request) -> Response:
        body = await _body(request)
        return answer(await asyncio.to_thread(made, *request.path_params.values(), body), status)

    return Route(path, endpoint, methods=[method])


async def _body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise Trouble(400, "not_understood", "The request could not be read.", "요청을 읽지 못했습니다.")
    return body


def of_runs(made: Callable[..., Any], *more: Any) -> Callable[..., Any]:
    """`made` for the folder of runs as it is called now."""
    return lambda *names: made(runs(), *names, *more)


def scene(runs: Path, scene_id: str) -> dict[str, Any]:
    today = None
    with contextlib.suppress(Trouble):  # nobody can compute it again: then the run counts that its film was drawn from
        today = tries.own(runs, scene_id)
    return scenes.described(runs, scene_id, today)


def here(request: Request) -> Response:
    ready, lost = not libraries.missing(), request.app.state.lost
    return answer(
        {
            "version": __version__,
            "libraries": "ready" if ready else "failed" if lost else "fetching",
            "lost": None if ready else getattr(lost, "hosts", None),  # whose servers do not answer
            "account": jobs.account(),
            "language": "ko" if request.headers.get("accept-language", "").lower().startswith("ko") else "en",
        }
    )


def scene_file(request: Request) -> Response:
    scene_id, name = request.path_params["id"], request.path_params["name"]
    if name in media.FILES:
        return guard.file(scenes.film(runs(), scene_id, name))
    return guard.file(export.file(scenes.parts(runs(), scene_id), name))


def quiz_picture(request: Request) -> Response:
    """Without its name or its age: they would tell which one is real."""
    path = quiz.picture(request.path_params["id"], request.path_params["number"])
    kind = "image/jpeg" if path.suffix == ".jpg" else "video/mp4"
    return Response(path.read_bytes(), media_type=kind, headers={"cache-control": "no-store"})


def tries_of_scene(request: Request) -> Response:
    return answer(tries.about(runs(), request.query_params.get("scene", "")))


def try_file(request: Request) -> Response:
    name = request.path_params["id"]
    if request.path_params["name"] == "scene.zip":
        return _download(tries.as_model(runs(), name), "application/zip", f"try-{name[:6]}.zip")
    if request.path_params["name"] == "film.mp4":
        film = guard.file(tries.film(runs(), name))
        film.headers["content-disposition"] = f'attachment; filename="try-{name[:6]}.mp4"'
        return film
    return guard.file(export.file(tries.parts(runs(), name), request.path_params["name"]))


async def try_film(request: Request) -> Response:
    return answer(await tries.receive_film(runs(), request.path_params["id"], request), 201)


def sweep_numbers(request: Request) -> Response:
    name = request.path_params["id"]
    return _download(tries.as_table(runs(), name), "text/csv; charset=utf-8", f"range-{name[:6]}.csv")


def _download(body: str | bytes, media_type: str, name: str) -> Response:
    return Response(body, media_type=media_type, headers={"content-disposition": f'attachment; filename="{name}"'})


async def begin_draft(request: Request) -> Response:
    return answer(await drafts.receive(request.query_params.get("name", ""), request), 201)


def draft_file(request: Request) -> Response:
    return guard.file(drafts.file(request.path_params["id"], request.path_params["name"]))


def job_events(request: Request) -> Response:
    job = request.path_params["id"]
    jobs.read(runs(), job)

    async def lines() -> AsyncIterator[str]:
        async for state in jobs.told(runs(), job):
            yield f"data: {guard.text(state)}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(lines(), media_type="text/event-stream", headers={"cache-control": "no-store"})


def job_picture(request: Request) -> Response:
    job = request.path_params["id"]
    jobs.read(runs(), job)
    return guard.file(progress.picture(runs() / job, request.path_params["step"]))


def unknown(_: Request) -> Response:
    raise guard.nothing_here()


API = [
    Route("/here", here),
    ask("/libraries", libraries.listed),
    ask("/scenes", of_runs(scenes.listed)),
    ask("/scenes/{id}", of_runs(scene)),
    Route("/scenes/{id}/{name:path}", scene_file),
    tell("/quiz", of_runs(quiz.begin), status=201),
    Route("/quiz/{id}/{number:int}", quiz_picture),
    tell("/quiz/{id}/{number:int}", quiz.answered),
    Route("/tries", tries_of_scene),
    tell("/tries", of_runs(tries.start), status=201),
    tell("/tries/sweep", of_runs(tries.sweep), status=201),
    ask("/tries/sweep/{id}", of_runs(tries.find_sweep)),
    tell("/tries/sweep/{id}", of_runs(tries.keep, True), "PUT"),
    ask("/tries/sweep/{id}/stop", of_runs(tries.stop_sweep), "POST"),
    Route("/tries/sweep/{id}/numbers.csv", sweep_numbers),
    ask("/tries/{id}", of_runs(tries.find)),
    tell("/tries/{id}", of_runs(tries.keep), "PUT"),
    ask("/tries/{id}/stop", of_runs(tries.stop), "POST"),
    Route("/tries/{id}/film", try_film, methods=["POST"]),
    Route("/tries/{id}/{name:path}", try_file),
    ask("/drafts", drafts.offers),
    Route("/drafts", begin_draft, methods=["POST"]),
    ask("/drafts/example", drafts.example, "POST", 201),
    tell("/drafts/{id}", drafts.answer, "PUT"),
    ask("/drafts/{id}", drafts.forget, "DELETE"),
    ask("/drafts/{id}", drafts.read),
    Route("/drafts/{id}/{name}", draft_file),
    tell("/jobs", of_runs(jobs.start), status=201),
    ask("/jobs/{id}", of_runs(scenes.on_its_way)),
    Route("/jobs/{id}/events", job_events),
    Route("/jobs/{id}/{step}.jpg", job_picture),
    ask("/jobs/{id}/stop", of_runs(jobs.stop), "POST"),
    Route("/{rest:path}", unknown),
]
