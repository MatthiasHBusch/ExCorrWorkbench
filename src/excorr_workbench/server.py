"""The local web server: API modules and the pages. It listens on 127.0.0.1 only.

Each part of the application brings its own router module (routes_*.py) and its own page in web/; this file only
puts them together. Two guards keep other web sites out of the local API: the Host header must name this machine
(against DNS rebinding), and every request that changes something must carry the header X-ExCorr (a page from another
site cannot send it without a CORS preflight, which this server does not answer).
"""
import math
import pathlib

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, release, routes_data, routes_map, routes_own, routes_predict
from .data import Dataset, FilterError

WEB = pathlib.Path(__file__).resolve().parent / "web"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
# pages may only load from this server; Plotly needs eval and the pages set inline styles; drawings are SVG
CSP = ("default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
ROUTERS = [routes_data.router, routes_map.router, routes_predict.router, routes_own.router]
from . import routes_campaigns  # noqa: E402 - stage 3, active-learning campaigns
ROUTERS.append(routes_campaigns.router)
# ---- agent (stage 4): the agent's routes; every router gets the agent's guard (agent.py) ----
from fastapi import Depends  # noqa: E402
from . import agent, routes_agent  # noqa: E402
ROUTERS.append(routes_agent.router)
# ---- end agent (stage 4) ----


def _finite(v):
    """A copy in which every NaN or infinity is its text ("nan", "inf"), so that it can be sent as JSON."""
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


def create_app(dataset: Dataset | None = None, data_error: str | None = None, auto_download: bool = False) -> FastAPI:
    """auto_download: no data file was found at all, so download the release (if its address is known) and load it;
    the page shows the progress."""
    app = FastAPI(title="ExCorr Workbench", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.dataset = dataset
    app.state.data_error = data_error
    app.state.server = None                       # set by cli.main: the uvicorn server, for /api/quit
    app.state.download = release.Download()
    if auto_download and dataset is None and release.sources():
        app.state.download.start(on_done=lambda p: routes_data.use_data(app, p))
    agent.install(app)            # agent (stage 4): the activity list; inside the guard below, which runs first

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if host not in LOCAL_HOSTS:
            return JSONResponse({"detail": "Only requests to 127.0.0.1 or localhost are answered."}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-excorr") != "1":
            return JSONResponse({"detail": "Missing header X-ExCorr."}, status_code=403)
        response = await call_next(request)
        h = response.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("Content-Security-Policy", CSP)
        if not request.url.path.startswith("/api/"):
            h.setdefault("Cache-Control", "no-cache")   # pages and scripts: revalidated, so an update takes effect
        return response

    @app.exception_handler(FilterError)
    async def bad_filter(request: Request, exc: FilterError):
        return JSONResponse({"detail": f"Filter: {exc}."}, status_code=400)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        """A body of the wrong shape: 422 with one line of text (the pages show `detail`). The errors are made
        JSON-safe first: a NaN or Infinity in the body (which Python's JSON reader accepts) is part of an error's
        input and would otherwise make the answer itself fail with 500."""
        errors = jsonable_encoder(_finite(exc.errors()))
        where = lambda e: ".".join(str(p) for p in e.get("loc", ()) if p != "body") or "body"
        text = "; ".join(f"{where(e)}: {e.get('msg', 'invalid')}" for e in errors)
        return JSONResponse({"detail": f"Invalid request: {text}.", "errors": errors}, status_code=422)

    for r in ROUTERS:
        app.include_router(r, dependencies=[Depends(agent.guard)])      # agent (stage 4): the level of each route
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
