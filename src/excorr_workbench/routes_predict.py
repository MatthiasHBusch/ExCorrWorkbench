"""API of the prediction page: preparing the models of the loaded build (background), predicting with the uncertainty
metrics, reading a table of queries and saving the results. See prediction.py."""
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from . import config, files, materials, prediction, training
from .data import Dataset
from .deps import dataset

router = APIRouter(prefix="/api/predict")
_LOCK = threading.Lock()


class Prepare(BaseModel):
    models: list[str] = Field(default_factory=lambda: list(prediction.DEFAULT_MODELS))


class Query(BaseModel):
    items: list[dict] = Field(default_factory=list)
    models: list[str] = Field(default_factory=lambda: list(prediction.DEFAULT_MODELS))


class Check(BaseModel):
    items: list[dict] = Field(default_factory=list)


class Material(BaseModel):
    name: str
    metal: str
    composition: dict = Field(default_factory=dict)
    replaces: str | None = None          # the name of an own alloy this one renames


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
            if svc is not None:
                svc.close()                # its thread stops at its next step and writes only into the old service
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
def status(request: Request, svc: prediction.Service = Depends(service)):
    from . import agent                  # agent (stage 4): below run an agent's look starts no refit
    if agent.is_agent(request) and agent.rank(agent.level()) < agent.rank("run"):
        return svc.status(check=False)
    return svc.status()


@router.post("/prepare")
def prepare(q: Prepare, svc: prediction.Service = Depends(service)):
    return svc.prepare(_models(q.models))


class Training(BaseModel):
    use_own: Any = None              # checked strictly below: JSON true or false
    own_factor: Any = None           # checked strictly below: a JSON number


@router.post("/training")
def set_training(q: Training, svc: prediction.Service = Depends(service)):
    """Change the training-set settings (use my samples, their weight; training.py) and refit in the background;
    the ready models answer until the new ones are ready. With no change (an empty body) it retries a refit that
    failed. Returns the status (its `training` part). Types are strict: "off", 1 or "3" are refused (422)."""
    if q.use_own is not None and not isinstance(q.use_own, bool):
        raise HTTPException(422, f"use_own must be true or false, not {training._shown(q.use_own)}.")
    if q.own_factor is not None and (isinstance(q.own_factor, bool) or not isinstance(q.own_factor, (int, float))):
        raise HTTPException(422, f"The weight of your samples must be a number, not "
                                 f"{training._shown(q.own_factor)}.")
    if svc.spec is not None:
        raise HTTPException(409, "This service uses a fixed training set.")
    try:
        training.save_settings(use_own=q.use_own, own_factor=q.own_factor)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except config.ConfigUnavailable as e:            # held by another program: nothing was written
        raise HTTPException(503, str(e)) from None
    except OSError as e:
        raise HTTPException(500, f"The settings cannot be saved: {e}") from None
    svc.training_changed()                           # refits what was prepared before, in the background
    return svc.status()


@router.get("/options")
def options(svc: prediction.Service = Depends(service)):
    """Suggestion lists for the page's inputs; {"ready": false, ...} with the parts that need no data until the
    training rows are loaded (the page asks again when the step "rows" is done). Never waits for the rows."""
    return svc.options()


@router.post("/check")
def check(q: Check, svc: prediction.Service = Depends(service)):
    """What the server reads from each item, without any model (works before the models are ready)."""
    try:
        return svc.check(q.items)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@router.get("/materials")
def list_materials():
    """The user's own alloys (materials.json in the settings folder)."""
    ms = materials.load()
    return {"materials": [{**m, "text": materials.composition_text(m["composition"], m["metal"])} for m in ms],
            "max": materials.MAX_MATERIALS}


@router.post("/materials")
def save_material(q: Material, svc: prediction.Service = Depends(service)):
    """Create or replace one own alloy (same name, case ignored). Changes state: the app's guard asks for the header
    X-ExCorr on every request that is not GET, HEAD or OPTIONS."""
    try:
        m = materials.save(q.model_dump(exclude={"replaces"}), svc.known_metals(), replaces=q.replaces)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:
        raise HTTPException(500, f"The alloys cannot be saved: {e}") from None
    return {"saved": m, **list_materials()}


@router.delete("/materials/{name:path}")
def delete_material(name: str):
    try:
        if not materials.delete(name):
            raise HTTPException(404, f"No own alloy {name!r}.")
    except OSError as e:
        raise HTTPException(500, f"The alloys cannot be saved: {e}") from None
    return list_materials()


@router.post("")
def predict(q: Query, svc: prediction.Service = Depends(service)):
    names = _models(q.models)
    if not svc.ready(names):
        # a model that failed for the ready set (and is not being prepared again) does not hold the others back: the
        # answer lists it in not_available; one still to be prepared (or no reference yet) means: wait
        miss = svc.unavailable(names)
        if not svc.ready([n for n in names if n not in miss]) or any(r is None for r in miss.values()):
            svc.prepare(names)
            raise HTTPException(409, "The models are being prepared; the page shows the progress.")
        if len(miss) == len(names):
            raise HTTPException(400, "None of the chosen models is available: " + "; ".join(
                f"{prediction.LABELS[n]}: {r}" for n, r in miss.items()) + ". Prepare them again to retry.")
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
