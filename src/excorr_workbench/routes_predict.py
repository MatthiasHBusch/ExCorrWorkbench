"""API of the prediction page: preparing the models of the loaded build (background), predicting with the uncertainty
metrics, reading a table of queries and saving the results. See prediction.py."""
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from . import files, prediction
from .data import Dataset
from .deps import dataset

router = APIRouter(prefix="/api/predict")
_LOCK = threading.Lock()


class Prepare(BaseModel):
    models: list[str] = Field(default_factory=lambda: list(prediction.DEFAULT_MODELS))


class Query(BaseModel):
    items: list[dict] = Field(default_factory=list)
    models: list[str] = Field(default_factory=lambda: list(prediction.DEFAULT_MODELS))


class TablePath(BaseModel):
    path: str


class Export(BaseModel):
    path: str
    result: dict


def service(request: Request, ds: Dataset = Depends(dataset)) -> prediction.Service:
    """The prediction service of the loaded data (new when another data file is chosen)."""
    with _LOCK:
        svc = getattr(request.app.state, "prediction", None)
        if svc is None or svc.ds is not ds:
            svc = request.app.state.prediction = prediction.Service(ds)
    return svc


def _models(names) -> list[str]:
    bad = [n for n in names if n not in prediction.MODELS]
    if bad:
        raise HTTPException(400, f"Unknown models {bad}; known: {', '.join(prediction.MODELS)}.")
    if not names:
        raise HTTPException(400, "Choose at least one model.")
    return list(dict.fromkeys(names))


@router.get("/status")
def status(svc: prediction.Service = Depends(service)):
    return svc.status()


@router.post("/prepare")
def prepare(q: Prepare, svc: prediction.Service = Depends(service)):
    return svc.prepare(_models(q.models))


@router.post("")
def predict(q: Query, svc: prediction.Service = Depends(service)):
    names = _models(q.models)
    if not svc.ready(names):
        svc.prepare(names)
        raise HTTPException(409, "The models are being prepared; the page shows the progress.")
    try:
        return svc.predict(q.items, names)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


def _chosen(path):
    if not files.was_chosen(path):
        raise HTTPException(403, "Choose the file in the file dialog of the workbench.")


@router.post("/table")
def table(q: TablePath):
    _chosen(q.path)
    try:
        return prediction.read_table(q.path)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:                       # a file pandas cannot read
        raise HTTPException(400, f"The table cannot be read: {e}") from None


@router.post("/export")
def export(q: Export):
    _chosen(q.path)
    try:
        return {"path": str(prediction.write_export(q.result, q.path))}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:
        raise HTTPException(400, f"The file cannot be written: {e}") from None
