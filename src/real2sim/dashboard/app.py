"""The routes. What they answer is made elsewhere: scenes, films, the scene for the browser, tries, drafts, jobs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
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
from . import Trouble, drafts, export, guard, jobs, kept, libraries, media, quiz, scenes, tries
from .drafts import progress

LOG = logging.getLogger(__name__)
WEB = Path(__file__).with_name("web")
AGAIN_S = 10  # until the libraries are asked for again
LOOK_S = 5  # until somebody looks for a new scene again
MOST_FILM_BYTES = 2 * 1024**3  # of the pictures of a film that the page has drawn


def build() -> ASGIApp:
    token = guard.new_token()
    page = _page(token, "index.html")

    @contextlib.asynccontextmanager
    async def life(app: Starlette) -> AsyncIterator[None]:
        work = _fetch_libraries(app), _hold_to_the_cap(), first_scene(), _make_films()
        beside = [asyncio.create_task(one) for one in work]
        yield
        for task in beside:
            task.cancel()
        await asyncio.to_thread(tries.close)

    routes = [
        Route("/ui", _page(token, "ui.html")),
        Mount("/api", routes=API),
        Mount("/web", StaticFiles(directory=WEB)),
        Mount("/lib", StaticFiles(directory=libraries.folder(), check_dir=False)),
        Route("/{address:path}", page),  # which view it is the page itself knows, and also when there is none
    ]
    app = Starlette(
        routes=routes,
        lifespan=life,
        exception_handlers={Trouble: refused, Exception: broken},
    )
    app.state.lost = None
    return guard.guarded(app, token, refused)


def _page(token: str, name: str) -> Callable[[Request], Response]:
    imports = json.dumps({"imports": libraries.imports()})
    html = (WEB / name).read_text().replace("%token%", token).replace("%imports%", imports)
    headers = {"cache-control": "no-store", "content-security-policy": guard.page_policy(imports)}
    return lambda _: HTMLResponse(html, headers=headers)


def answer(value: Any, status: int = 200) -> Response:
    return Response(guard.text(value), status, media_type="application/json")


def refused(_: Request, trouble: Trouble) -> Response:
    return answer({"code": trouble.code, "say": trouble.say}, trouble.status)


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
    """Who starts for the first time finds a scene on its way: the one that costs nothing and needs nothing."""
    if not await asyncio.to_thread(scenes.listed, runs()):
        with contextlib.suppress(Trouble):  # somebody else has just started one
            await asyncio.to_thread(jobs.start, runs(), {"scene": "offline"})


async def _make_films() -> None:
    made: set[str] = set()
    while True:
        await asyncio.to_thread(scenes.prepare, runs(), made)
        await asyncio.sleep(LOOK_S)


async def _hold_to_the_cap() -> None:
    while True:
        await asyncio.to_thread(jobs.hold_to_the_cap, runs())
        await asyncio.sleep(jobs.LOOK_S)


# --- /api -------------------------------------------------------------------------------------------


def here(request: Request) -> Response:
    ready = not libraries.missing()
    return answer(
        {
            "version": __version__,
            "libraries": "ready" if ready else "failed" if request.app.state.lost else "fetching",
            "account": jobs.account(),
            "language": "ko" if request.headers.get("accept-language", "").lower().startswith("ko") else "en",
        }
    )


def scene_list(_: Request) -> Response:
    return answer(scenes.listed(runs()))


def scene(request: Request) -> Response:
    return answer(scenes.described(runs(), request.path_params["id"]))


def scene_file(request: Request) -> Response:
    scene_id, name = request.path_params["id"], request.path_params["name"]
    if name in media.FILES:
        return guard.file(scenes.film(runs(), scene_id, name))
    return guard.file(export.file(scenes.parts(runs(), scene_id), name))


async def begin_quiz(request: Request) -> Response:
    return answer(await asyncio.to_thread(quiz.begin, runs(), await _body(request)), 201)


def quiz_picture(request: Request) -> Response:
    path = quiz.picture(request.path_params["id"], request.path_params["number"])
    kind = "image/jpeg" if path.suffix == ".jpg" else "video/mp4"
    return Response(
        path.read_bytes(), media_type=kind, headers={"cache-control": "no-store"}
    )  # not a word more about it


async def answer_quiz(request: Request) -> Response:
    return answer(quiz.answered(request.path_params["id"], request.path_params["number"], await _body(request)))


async def start_try(request: Request) -> Response:
    return answer(await asyncio.to_thread(tries.start, runs(), await _body(request)), 201)


async def start_sweep(request: Request) -> Response:
    return answer(await asyncio.to_thread(tries.sweep, runs(), await _body(request)), 201)


def tries_of_scene(request: Request) -> Response:
    return answer(tries.about(runs(), request.query_params.get("scene", "")))


def read_try(request: Request) -> Response:
    return answer(tries.find(runs(), request.path_params["id"]))


def read_sweep(request: Request) -> Response:
    return answer(tries.find_sweep(runs(), request.path_params["id"]))


def stop_try(request: Request) -> Response:
    return answer(tries.stop(runs(), request.path_params["id"]))


def stop_sweep(request: Request) -> Response:
    return answer(tries.stop_sweep(runs(), request.path_params["id"]))


async def keep_try(request: Request) -> Response:
    return answer(tries.keep(runs(), request.path_params["id"], await _body(request)))


async def keep_sweep(request: Request) -> Response:
    return answer(tries.keep(runs(), request.path_params["id"], await _body(request), sweeps=True))


def try_file(request: Request) -> Response:
    name = request.path_params["id"]
    if request.path_params["name"] == "scene.zip":
        return download(tries.as_model(runs(), name), "application/zip", f"try-{name[:6]}.zip")
    if request.path_params["name"] == "film.mp4":
        made = guard.file(tries.film(runs(), name))
        made.headers["content-disposition"] = f'attachment; filename="try-{name[:6]}.mp4"'
        return made
    return guard.file(export.file(tries.parts(runs(), name), request.path_params["name"]))


async def try_film(request: Request) -> Response:
    """The page draws the pictures of a film and sends them all at once."""
    name = request.path_params["id"]
    pictures = kept("tries", f"{uuid.uuid4().hex}.pictures")
    try:
        await guard.received(request, pictures, MOST_FILM_BYTES)
        await asyncio.to_thread(tries.as_film, runs(), name, pictures)
    finally:
        pictures.unlink(missing_ok=True)
    return answer({"film": f"/api/tries/{name}/film.mp4"}, 201)


def sweep_numbers(request: Request) -> Response:
    name = request.path_params["id"]
    return download(tries.as_table(runs(), name), "text/csv; charset=utf-8", f"range-{name[:6]}.csv")


def download(body: str | bytes, media_type: str, name: str) -> Response:
    return Response(body, media_type=media_type, headers={"content-disposition": f'attachment; filename="{name}"'})


async def begin_draft(request: Request) -> Response:
    return answer(await drafts.receive(request.query_params.get("name", ""), request), 201)


def begin_example(_: Request) -> Response:
    return answer(drafts.example(), 201)


def draft_offers(_: Request) -> Response:
    return answer(drafts.offers())


async def answer_draft(request: Request) -> Response:
    body = await _body(request)
    return answer(await asyncio.to_thread(drafts.answer, request.path_params["id"], body))


def read_draft(request: Request) -> Response:
    return answer(drafts.read(request.path_params["id"]))


def forget_draft(request: Request) -> Response:
    return answer(drafts.forget(request.path_params["id"]))


def draft_file(request: Request) -> Response:
    return guard.file(drafts.file(request.path_params["id"], request.path_params["name"]))


async def start_job(request: Request) -> Response:
    body = await _body(request)
    return answer(await asyncio.to_thread(jobs.start, runs(), body), 201)


def stop_job(request: Request) -> Response:
    return answer(jobs.stop(runs(), request.path_params["id"], "person"))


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


async def _body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise Trouble(400, "not_understood", "The request could not be read.", "요청을 읽지 못했습니다.")
    return body


def unknown(_: Request) -> Response:
    raise Trouble(404, "no_such_address", "There is nothing at this address.", "이 주소에는 아무것도 없습니다.")


API = [
    Route("/here", here),
    Route("/scenes", scene_list),
    Route("/scenes/{id}", scene),
    Route("/scenes/{id}/{name:path}", scene_file),
    Route("/quiz", begin_quiz, methods=["POST"]),
    Route("/quiz/{id}/{number:int}", quiz_picture),
    Route("/quiz/{id}/{number:int}", answer_quiz, methods=["POST"]),
    Route("/tries", tries_of_scene),
    Route("/tries", start_try, methods=["POST"]),
    Route("/tries/sweep", start_sweep, methods=["POST"]),
    Route("/tries/sweep/{id}", read_sweep),
    Route("/tries/sweep/{id}", keep_sweep, methods=["PUT"]),
    Route("/tries/sweep/{id}/stop", stop_sweep, methods=["POST"]),
    Route("/tries/sweep/{id}/numbers.csv", sweep_numbers),
    Route("/tries/{id}", read_try),
    Route("/tries/{id}", keep_try, methods=["PUT"]),
    Route("/tries/{id}/stop", stop_try, methods=["POST"]),
    Route("/tries/{id}/film", try_film, methods=["POST"]),
    Route("/tries/{id}/{name:path}", try_file),
    Route("/drafts", draft_offers),
    Route("/drafts", begin_draft, methods=["POST"]),
    Route("/drafts/example", begin_example, methods=["POST"]),
    Route("/drafts/{id}", answer_draft, methods=["PUT"]),
    Route("/drafts/{id}", forget_draft, methods=["DELETE"]),
    Route("/drafts/{id}", read_draft),
    Route("/drafts/{id}/{name}", draft_file),
    Route("/jobs", start_job, methods=["POST"]),
    Route("/jobs/{id}/events", job_events),
    Route("/jobs/{id}/{step}.jpg", job_picture),
    Route("/jobs/{id}/stop", stop_job, methods=["POST"]),
    Route("/{rest:path}", unknown),
]
