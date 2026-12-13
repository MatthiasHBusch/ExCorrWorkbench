"""API of the data view: description of the data, queries with facet counts, single rows, structure drawings,
choosing the data file, downloading the release, and the native file dialog."""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import __version__, chem, config, files, release
from .data import FACETS, Dataset, DataError
from .deps import dataset

router = APIRouter(prefix="/api")


class Query(BaseModel):
    filters: dict = Field(default_factory=dict)
    sort: str = "sample_id"
    desc: bool = False
    page: int = 0
    size: int = 100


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
def query(q: Query, ds: Dataset = Depends(dataset)):
    return ds.query(q.filters, q.sort, q.desc, q.page, q.size)


@router.get("/row/{sample_id}")
def row(sample_id: str, ds: Dataset = Depends(dataset)):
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
    cfg = config.load()
    cfg["data"] = str(ds.path)
    config.save(cfg)
    return ds


@router.post("/quit")
def quit_app(request: Request):
    """Stop the server (the link 'quit' on the pages); the browser tab stays open."""
    server = getattr(request.app.state, "server", None)
    if server is None:
        raise HTTPException(409, "This server was not started by the command excorr-workbench; stop it where it runs.")
    server.should_exit = True
    return {"stopping": True}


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
