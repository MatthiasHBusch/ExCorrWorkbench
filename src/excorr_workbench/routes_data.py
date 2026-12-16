"""API of the data view: description of the data, queries with facet counts, single rows, structure drawings,
choosing the data file, downloading the release, and the native file dialog."""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import __version__, chem, config, files, ownview, release
from .data import FACETS, Dataset, DataError
from .deps import dataset

router = APIRouter(prefix="/api")


class Query(BaseModel):
    filters: dict = Field(default_factory=dict)
    sort: str = "sample_id"
    desc: bool = False
    page: int = 0
    size: int = 100
    own: bool = False                  # with the user's samples (ownview.py); the release alone by default


class DataChoice(BaseModel):
    path: str


class FileDialog(BaseModel):
    kind: str = "open"                 # open, save, folder
    purpose: str = "data"              # file types offered (files.TYPES)
    title: str | None = None
    initialdir: str | None = None
    initialfile: str | None = None


@router.get("/meta")
def meta(request: Request):
    ds = request.app.state.dataset
    return {"app": "ExCorr Workbench", "version": __version__, "data": ds.meta() if ds else None,
            "data_error": request.app.state.data_error,
            "release": {"name": release.RELEASE["name"], "default_path": str(config.default_data_path()),
                        "sources": [s["label"] for s in release.sources()],
                        "download": request.app.state.download.status()},
            "facets": [{"key": k, "label": label} for k, label in FACETS]}


@router.post("/query")
def query(q: Query, request: Request, ds: Dataset = Depends(dataset)):
    """The rows of the release; with `own` also the user's samples, when the store holds any (counts["own"]); a
    store that cannot be read now gives the release alone and `own_error`."""
    if q.own:
        view, err = ownview.views(request.app).get(ds)
        res = (view or ds).query(q.filters, q.sort, q.desc, q.page, q.size)
        if err:
            res["own_error"] = err
        return res
    return ds.query(q.filters, q.sort, q.desc, q.page, q.size)


@router.get("/view/own")
def own_view(request: Request, ds: Dataset = Depends(dataset)):
    """Whether the data view and the map can show the user's samples: how many the store holds, how many of them
    are usable (a readable structure and a value of at most 100 %), and the message when it cannot be read now."""
    view, err = ownview.views(request.app).get(ds)
    keys = view._keys()[view.own] if view else None
    return {"samples": view.own_count if view else 0, "usable": view.own_usable if view else 0,
            "structures": int(keys[keys != ""].nunique()) if view else 0, "error": err, "label": ownview.LABEL}


@router.get("/row/{sample_id}")
def row(sample_id: str, request: Request, ds: Dataset = Depends(dataset)):
    """One row of the release; an id of the user's samples ("own:...") from the view of the store."""
    if sample_id.startswith(ownview.PREFIX):
        view, err = ownview.views(request.app).get(ds)
        if view is None:
            raise HTTPException(503 if err else 404, err or f"No row with sample_id {sample_id}.")
        ds = view
    r = ds.row(sample_id)
    if r is None:
        raise HTTPException(404, f"No row with sample_id {sample_id}.")
    return r


@router.get("/structure.svg")
def structure(smiles: str, size: str = "s"):
    try:
        s = chem.svg(smiles, size)
    except chem.StructureTooLarge as e:          # refused before drawing (see chem.py); the pages show a placeholder
        raise HTTPException(422, str(e)) from None
    if s is None:
        raise HTTPException(404, "RDKit cannot read this SMILES.")
    return Response(s, media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"})


@router.post("/data")
def choose_data(choice: DataChoice, request: Request):
    """Load another data file and remember it for the next start."""
    try:
        ds = use_data(request.app, config.clean_path(choice.path))
    except DataError as e:
        raise HTTPException(400, str(e)) from None
    return ds.meta()


def use_data(app, path) -> Dataset:
    """Load a data file into the running app and remember it for the next start."""
    ds = Dataset(path)
    app.state.dataset, app.state.data_error = ds, None
    try:                                               # one step with the other writers of config.json
        config.update(lambda cfg: cfg.__setitem__("data", str(ds.path)))
    except config.ConfigUnavailable:                   # loaded; only the note for the next start is missing
        pass
    return ds


@router.post("/quit")
def quit_app(request: Request):
    """Stop the server (the link 'quit' on the pages); the browser tab stays open."""
    server = getattr(request.app.state, "server", None)
    if server is None:
        raise HTTPException(409, "This server was not started by the command excorr-workbench; stop it where it runs.")
    server.should_exit = True
    return {"stopping": True}


class External(BaseModel):
    url: str


OPEN_LIMIT = (5, 10.0)              # at most 5 addresses per 10 seconds


def external_url(text: str) -> str:
    """The address to open, normalised; ValueError when it is refused: anything but http or https (either case),
    user info, whitespace, quotes, backslashes, angle brackets or control characters, an invalid port, and hosts that
    are this machine or a private network (loopback, private, link-local and other non-global addresses, localhost):
    the pages link only to public sites (doi.org), and the route must not open local services. A host that is not an
    IP address must be a public DNS name: labels of letters, digits and hyphens with a dot between them and a last
    label that starts with a letter. That refuses the spellings a browser reads as an address of this machine
    (127.1, 2130706433, 0x7f.0.0.1, a percent-encoded host) and names without a dot (hosts of the local network)."""
    import ipaddress
    import re
    import urllib.parse
    if not text or len(text) > 2000 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in "\"'<>`\\{}|^"
                                           for c in text):
        raise ValueError("characters that do not belong into an address")
    u = urllib.parse.urlsplit(text)
    scheme = u.scheme.lower()
    if scheme not in ("http", "https") or not u.netloc:
        raise ValueError("only http and https addresses")
    if "@" in u.netloc or u.username is not None or u.password is not None:
        raise ValueError("no user name or password in the address")
    host = (u.hostname or "").rstrip(".")
    port = u.port                                     # ValueError when it is not a number in range
    if not host:
        raise ValueError("no host")
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("not this machine")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and not ip.is_global:
        raise ValueError("not this machine or a private network")
    if ip is None:
        try:
            name = host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            raise ValueError("not a host name") from None
        if len(name) > 253 or not re.fullmatch(
                r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?", name):
            raise ValueError("not a public host name")
    netloc = (f"[{host}]" if ip is not None and ip.version == 6 else host.lower()) + (f":{port}" if port else "")
    return urllib.parse.urlunsplit((scheme, netloc, u.path, u.query, u.fragment))


@router.post("/open-external")
def open_external(link: External, request: Request):
    """Open a link that leaves the workbench (a DOI) in the default browser: the app window of the launcher
    (launcher.py) has no tabs, and its own Edge profile is not the person's browser. Only public http and https
    addresses (external_url); at most OPEN_LIMIT; like every changing request, only with the header X-ExCorr
    (server.py)."""
    import collections
    import time
    import webbrowser
    try:
        url = external_url(link.url)
    except ValueError as e:
        raise HTTPException(400, f"This address is not opened: {e}.") from None
    recent = getattr(request.app.state, "opened", None)
    if recent is None:
        recent = request.app.state.opened = collections.deque()
    now = time.monotonic()
    while recent and now - recent[0] > OPEN_LIMIT[1]:
        recent.popleft()
    if len(recent) >= OPEN_LIMIT[0]:
        raise HTTPException(429, "Too many addresses in a short time; wait a few seconds.")
    recent.append(now)
    return {"opened": bool(webbrowser.open(url))}


@router.get("/data/download")
def download_status(request: Request):
    return request.app.state.download.status()


@router.post("/data/download")
def download_start(request: Request):
    """Download the release into the data folder and load it when done."""
    if not release.sources():
        raise HTTPException(409, "No download address of ExCorr 2.0 is set. Choose the file instead.")
    request.app.state.download.start(on_done=lambda p: use_data(request.app, p))
    return request.app.state.download.status()


@router.post("/files/dialog")
def file_dialog(q: FileDialog):
    """The operating system's file dialog, on this computer; {"path": null} when cancelled."""
    try:
        return {"path": files.ask(q.kind, q.purpose, q.title, q.initialdir, q.initialfile)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except files.DialogError as e:
        raise HTTPException(409, str(e)) from None
