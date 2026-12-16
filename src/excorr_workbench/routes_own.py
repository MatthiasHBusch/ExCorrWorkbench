"""API of the page "Your data": reading a table of own samples, assigning its columns to those of ExCorr 2.0,
checking and adding them to the store on this computer, listing, removing and exporting them. Thin: the work is done
by own.py. A table read here is kept in memory under a token (own.Tables), so check and add do not read the file
again; an unknown, expired or replaced token answers 410, and the page reads the file again. A store file another
program holds answers 503 (own.StoreUnavailable: nothing was changed)."""
import contextlib
import pathlib

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from . import files, own
from .data import Dataset
from .deps import dataset
from .prediction import clean

router = APIRouter(prefix="/api/own")
TABLES = own.Tables()


class ReadQ(BaseModel):
    path: str
    sheet: str | None = None
    header_row: int | None = Field(None, ge=1)          # the row of the file with the column names; None: found


class CheckQ(BaseModel):
    token: str
    mapping: dict = Field(default_factory=dict)


class AddQ(CheckQ):
    skip_duplicates: bool = True
    label: str = ""


class ExportQ(BaseModel):
    path: str


def _chosen(path):
    if not files.was_chosen(path):
        raise HTTPException(403, "Choose the file in the file dialog of the workbench.")


@contextlib.contextmanager
def _store():
    """own.StoreUnavailable (a store file held by another program) as 503 with its message for the page."""
    try:
        yield
    except own.StoreUnavailable as e:
        raise HTTPException(503, str(e)) from None


def _file_key(path) -> str:
    """The same file read again (another sheet or header row) replaces its earlier table in memory."""
    p = pathlib.Path(str(path).strip().strip('"'))
    try:
        p = p.resolve()
    except OSError:
        pass
    return str(p).lower()


def _table(token):
    hit = TABLES.get(token)
    if hit is None:
        raise HTTPException(410, "The table is no longer in memory (the workbench was restarted or other tables "
                                 "were loaded since). Load the file again.")
    return hit


# ---- stage 2 (training sets): after a change of the store the models are refitted in the background ----
def _refit(request: Request) -> dict:
    """Tell the prediction service (if the page Predict made one) that the store changed; what the page of Your
    data says about it: whether the samples are used, and the rough refit time (predict.FIT_SECONDS)."""
    svc = getattr(request.app.state, "prediction", None)
    if svc is None:
        from . import training
        sp = training.settings()
        return {"use_own": sp["use_own"], "own_factor": sp["own_factor"], "refitting": False, "refit_seconds": None}
    svc.training_changed()
    t = svc.training_status()
    return {"use_own": t["use_own"], "own_factor": t["own_factor"], "refitting": bool(t["stale"] and t["use_own"]),
            "refit_seconds": t["refit_seconds"]}
# ---- end stage 2 ----


@router.get("/state")
def state():
    with _store():
        return own.state()


@router.post("/read")
def read(q: ReadQ, ds: Dataset = Depends(dataset)):
    _chosen(q.path)
    try:
        t = own.read_table(q.path, q.sheet, q.header_row)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:                       # noqa: BLE001 - a file the readers choke on
        raise HTTPException(400, f"The table cannot be read: {type(e).__name__}: {e}") from None
    prop = own.propose(t, ds.df)
    token = TABLES.put(t, key=_file_key(q.path))
    return clean({"token": token, "file": t.file, "sheet": t.sheet, "sheets": t.sheets, "rows": len(t),
                  "header_row": t.header_row,
                  "columns": prop["columns"], "mapping": prop["mapping"], "preview": t.preview(),
                  "lines": t.lines[:own.PREVIEW_ROWS]})


@router.post("/check")
def check(q: CheckQ, ds: Dataset = Depends(dataset)):
    t, cache = _table(q.token)
    try:
        with _store():
            return clean(own.check(t, q.mapping, ds.df, cache=cache, release_key=ds.sha256))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@router.post("/add")
def add(q: AddQ, request: Request, ds: Dataset = Depends(dataset)):
    t, cache = _table(q.token)
    try:
        with _store():
            res = own.add(t, q.mapping, ds.df, skip_duplicates=q.skip_duplicates, label=q.label, data_path=ds.path,
                          cache=cache, release_key=ds.sha256)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:
        raise HTTPException(500, f"The samples cannot be saved: {e}") from None
    models = _refit(request) if res.get("added") else None                          # stage 2
    with _store():
        st = own.state()
    return clean({**res, "state": {k: v for k, v in st.items() if k in ("samples", "batches", "kept")},
                  "models": models})


@router.get("/batches")
def batches():
    with _store():
        return clean({"batches": own.batches(), "samples": int(len(own.samples())), "kept": own.kept_copies()})


@router.get("/rows")
def rows(batch: str | None = None, offset: int = 0, limit: int = 100):
    with _store():
        return clean(own.rows(batch, offset, limit))


@router.delete("/batches/{batch_id}")
def remove(batch_id: str, request: Request):
    try:
        with _store():
            n = own.remove_batch(batch_id)
    except KeyError:
        raise HTTPException(404, f"No batch {batch_id!r}.") from None
    except OSError as e:
        raise HTTPException(500, f"The samples cannot be saved: {e}") from None
    return clean({"removed": n, **batches(), "models": _refit(request) if n else None})          # stage 2


@router.post("/export")
def export(q: ExportQ):
    _chosen(q.path)
    try:
        with _store():
            return {"path": str(own.export(q.path))}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:
        raise HTTPException(400, f"The file cannot be written: {e}") from None
