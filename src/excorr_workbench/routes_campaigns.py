"""API of the page "Active learning" (prefix /api/campaigns). Thin: the work is done by campaigns.py. Every request
that changes something needs the header X-ExCorr (server.py). A file is read or written only at a path a file dialog
of this session returned (files.was_chosen)."""
import contextlib
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import campaigns, files, own
from .campaigns import CampaignError
from .data import Dataset
from .deps import dataset

router = APIRouter(prefix="/api/campaigns")
TABLES = own.Tables(size=2)
_LOCK = threading.Lock()


class CreateQ(BaseModel):
    name: str
    goal: str = "inhibitor"
    target: dict = Field(default_factory=dict)
    settings: dict = Field(default_factory=dict)


class UpdateQ(BaseModel):
    name: str | None = None
    goal: str | None = None
    target: dict | None = None
    settings: dict | None = None


class PoolQ(BaseModel):
    source: str
    filters: dict | None = None
    token: str | None = None
    mapping: dict = Field(default_factory=dict)


class ReadQ(BaseModel):
    path: str
    sheet: str | None = None
    header_row: int | None = Field(None, ge=1)
    value: bool = False


class ResultQ(BaseModel):
    value: Any
    scale: str = "IE"
    proposal: str | None = None
    smiles: str | None = None
    name: str | None = None
    cas: str | None = None


class EditQ(BaseModel):
    value: Any
    scale: str = "IE"


class MarkQ(BaseModel):
    undo: bool = False


class TableResultsQ(BaseModel):
    token: str
    mapping: dict = Field(default_factory=dict)
    scale: str = "IE"


class TransferQ(BaseModel):
    ids: list[str] | None = None
    skip_duplicates: bool = True


class ExportQ(BaseModel):
    path: str
    ids: list[str] | None = None
    what: str = "results"            # or "evaluation" (campaigns.export_evaluation)


class CheckQ(BaseModel):
    filters: dict = Field(default_factory=dict)
    model: str = "gp"


class DeleteQ(BaseModel):
    confirm: str


def data(request: Request, ds: Dataset = Depends(dataset)) -> campaigns.Data:
    """The release and its training rows (the prediction service's rows when it has loaded them)."""
    svc = getattr(request.app.state, "prediction", None)
    d = svc.d if svc is not None and getattr(svc, "ds", None) is ds and getattr(svc, "d", None) is not None else None
    return campaigns.Data(ds, d)


@contextlib.contextmanager
def _answer():
    """CampaignError 400, unknown campaign 404, damaged 409, a store held by another program 503, a running job
    409."""
    try:
        yield
    except campaigns.Damaged as e:
        raise HTTPException(409, str(e)) from None
    except CampaignError as e:
        raise HTTPException(400, str(e)) from None
    except KeyError as e:
        raise HTTPException(404, f"No campaign or item {e.args[0]!r}.") from None
    except campaigns.Busy as e:
        raise HTTPException(409, str(e)) from None
    except own.StoreUnavailable as e:
        raise HTTPException(503, str(e)) from None


def by(request: Request) -> str | None:
    """"agent" for a request of the agent (the header X-ExCorr-Agent, agent.py), else None (the user): the
    functions of campaigns.py write it with the change."""
    from .agent import is_agent
    return "agent" if is_agent(request) else None


def _chosen(path):
    if not files.was_chosen(path):
        raise HTTPException(403, "Choose the file in the file dialog of the workbench.")


def _refit(request: Request) -> dict:
    from .routes_own import _refit as refit
    return refit(request)


# ---------------------------------------------------------------------------------------------- campaigns
@router.get("")
def list_all():
    with _answer():
        out = campaigns.list_campaigns()
    out["options"] = {"goals": campaigns.GOALS, "strategies": campaigns.STRATEGIES, "models": campaigns.MODEL_LABELS,
                      "settings": campaigns.DEFAULT_SETTINGS, "k_range": campaigns.K_RANGE,
                      "batch_range": campaigns.BATCH_RANGE, "weight_range": campaigns.WEIGHT_RANGE,
                      "target_fields": campaigns.TARGET_FIELDS, "pool_max": campaigns.POOL_MAX,
                      "check_max_rows": campaigns.CHECK_MAX_ROWS}
    out["jobs"] = campaigns.jobs()
    return out


@router.post("")
def create(q: CreateQ, request: Request):
    with _answer():
        return campaigns.create(q.name, q.goal, q.target, q.settings, by=by(request))


@router.get("/checks")
def checks():
    return {"checks": campaigns.list_checks(), "folder": str(campaigns.checks_dir())}


@router.post("/checks/estimate")
def check_estimate(q: CheckQ, d: campaigns.Data = Depends(data)):
    with _answer():
        return campaigns.check_estimate(d, q.filters, q.model)


@router.post("/checks")
def check_start(q: CheckQ, d: campaigns.Data = Depends(data)):
    with _answer():
        return campaigns.start_check(d, q.filters, q.model)


@router.get("/checks/{check_id}")
def check_get(check_id: str):
    with _answer():
        return campaigns.get_check(check_id)


@router.get("/jobs/{job_id}")
def job(job_id: str):
    with _answer():
        return campaigns.job_info(job_id)


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    with _answer():
        return campaigns.cancel_job(job_id)


@router.get("/{cid}")
def get(cid: str):
    with _answer():
        c = campaigns.get(cid)
    c["jobs"] = campaigns.jobs(cid)
    return c


@router.post("/{cid}")
def update(cid: str, q: UpdateQ, request: Request, d: campaigns.Data = Depends(data)):
    with _answer():
        return campaigns.update(cid, q.name, q.goal, q.target, q.settings, d, by=by(request))


@router.post("/{cid}/delete")
def delete(cid: str, q: DeleteQ):
    """Move the campaign's folder to the trash; the body must repeat the id (the page asks twice)."""
    if q.confirm != cid:
        raise HTTPException(400, "Confirm the deletion with the campaign's id.")
    with _answer():
        return campaigns.delete(cid)


@router.post("/{cid}/restore")
def restore(cid: str):
    with _answer():
        return campaigns.restore(cid)


@router.post("/{cid}/target/read")
def read_target(cid: str, q: UpdateQ, d: campaigns.Data = Depends(data)):
    """What the target conditions are read as (the given target, else the campaign's)."""
    with _answer():
        c = campaigns._read(cid)
        if q.target is not None:
            c["target"] = campaigns.check_target(q.target)
        return campaigns.read_target(c, d.d)


# ---------------------------------------------------------------------------------------------- the pool
@router.post("/{cid}/table")
def read_table(cid: str, q: ReadQ, ds: Dataset = Depends(dataset)):
    """Read a table for the pool (or for results, value=true): the columns and the proposed assignment."""
    _chosen(q.path)
    try:
        t = own.read_table(q.path, q.sheet, q.header_row)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:                                  # noqa: BLE001 - a file the readers choke on
        raise HTTPException(400, f"The table cannot be read: {type(e).__name__}: {e}") from None
    token = TABLES.put(t)
    return campaigns.clean({"token": token, "file": t.file, "sheet": t.sheet, "sheets": t.sheets, "rows": len(t),
                            "columns": t.columns, "mapping": campaigns.propose_mapping(t, ds.df, q.value),
                            "preview": t.preview(5)})


def _table(token):
    hit = TABLES.get(token or "")
    if hit is None:
        raise HTTPException(410, "The table is no longer in memory. Load the file again.")
    return hit[0]


@router.post("/{cid}/pool")
def set_pool(cid: str, q: PoolQ, request: Request, d: campaigns.Data = Depends(data)):
    t = _table(q.token) if q.source == "table" else None
    with _answer():
        return campaigns.set_pool(cid, d, q.source, q.filters, t, q.mapping, by=by(request))


@router.get("/{cid}/pool")
def pool(cid: str, offset: int = 0, limit: int = 50, sort: str = "rank"):
    with _answer():
        return campaigns.pool_page(cid, offset, limit, sort)


@router.post("/{cid}/measured")
def measured(cid: str, d: campaigns.Data = Depends(data)):
    with _answer():
        return campaigns.refresh_measured(cid, d)


# ---------------------------------------------------------------------------------------------- ranking
@router.post("/{cid}/rank")
def rank(cid: str, request: Request, d: campaigns.Data = Depends(data)):
    with _answer():
        return campaigns.start_rank(cid, d, by=by(request))


# ---------------------------------------------------------------------------------------------- results
@router.post("/{cid}/results")
def add_result(cid: str, q: ResultQ, request: Request):
    with _answer():
        return campaigns.add_result(cid, q.value, q.scale, q.proposal, q.smiles, q.name, q.cas, by=by(request))


@router.post("/{cid}/results/table")
def results_table(cid: str, q: TableResultsQ, request: Request):
    t = _table(q.token)
    with _answer():
        return campaigns.results_from_table(cid, t, q.mapping, q.scale, by=by(request))


@router.post("/{cid}/results/{rid}")
def edit_result(cid: str, rid: str, q: EditQ, request: Request):
    with _answer():
        return campaigns.edit_result(cid, rid, q.value, q.scale, by=by(request))


@router.delete("/{cid}/results/{rid}")
def remove_result(cid: str, rid: str, request: Request):
    with _answer():
        return campaigns.remove_result(cid, rid, by=by(request))


@router.post("/{cid}/proposals/{pid}/not-measured")
def not_measured(cid: str, pid: str, q: MarkQ, request: Request):
    with _answer():
        return campaigns.mark_not_measured(cid, pid, q.undo, by=by(request))


@router.post("/{cid}/transfer/check")
def transfer_check(cid: str, d: campaigns.Data = Depends(data)):
    with _answer():
        return campaigns.transfer_check(cid, d)


@router.post("/{cid}/transfer")
def transfer(cid: str, q: TransferQ, request: Request, d: campaigns.Data = Depends(data)):
    with _answer():
        res = campaigns.transfer(cid, d, q.ids, q.skip_duplicates, by=by(request))
    res["models"] = _refit(request) if res.get("added") else None
    return res


@router.post("/{cid}/export")
def export(cid: str, q: ExportQ):
    _chosen(q.path)
    try:
        with _answer():
            if q.what == "evaluation":
                files_ = campaigns.export_evaluation(cid, q.path)
                return {"path": str(files_[0]), "files": [str(f) for f in files_]}
            if q.what != "results":
                raise CampaignError("what must be results or evaluation.")
            return {"path": str(campaigns.export(cid, q.path, q.ids))}
    except OSError as e:
        raise HTTPException(400, f"The file cannot be written: {e}") from None


# ---------------------------------------------------------------------------------------------- the map
def _map_data(request: Request, ds: Dataset = Depends(dataset)):
    from .routes_map import map_data
    return map_data(request, ds)


@router.get("/{cid}/map")
def campaign_map(cid: str, layout: str = "umap", have: str | None = None, md=Depends(_map_data)):
    """The campaign's map (campaigns.map_layers; `have`: the static_version the page holds, then background and pool
    are not sent again); while the layout of the build is computed: the map's status with ready false (the page asks
    again)."""
    if layout not in ("umap", "pca"):
        raise HTTPException(400, "layout must be umap or pca.")
    if md.layout is None:
        return {"ready": False, "status": md.status()}
    with _answer():
        out = campaigns.map_layers(cid, md.layout, getattr(md, "placed", None), layout, have=have)
    out["ready"] = True
    return JSONResponse(out)
