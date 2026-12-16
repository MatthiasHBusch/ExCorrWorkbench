"""API of the chemical space map: state of the layout, the points of a filter of the data view, one structure, and
placing new molecules. The layout is computed in the background at the first map request of a data build (see
space.py); until it is ready the endpoints that need it answer 409 and the page polls /api/map/status."""
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from typing import Literal

from pydantic import BaseModel, Field

from . import config, ownview, space
from .data import Dataset, DataError
from .deps import dataset

router = APIRouter(prefix="/api/map")
_LOCK = threading.Lock()
MAX_PLACE = 5000


class Share(BaseModel):
    """Optional colour property: share of a structure's values at or above `at` on `scale` (off when absent)."""
    scale: Literal["IP", "IE"]
    at: float = Field(allow_inf_nan=False)


class PointsQuery(BaseModel):
    filters: dict = Field(default_factory=dict)
    share: Share | None = None
    own: bool = False                  # with the user's samples (ownview.py); the release alone by default


class StructureQuery(BaseModel):
    inchikey: str
    filters: dict = Field(default_factory=dict)
    share: Share | None = None
    own: bool = False


class PlaceQuery(BaseModel):
    smiles: list[str] = Field(default_factory=list)


def map_data(request: Request, ds: Dataset = Depends(dataset)) -> space.MapData:
    """The map's data of the loaded dataset (new when another data file is chosen); starts the layout."""
    with _LOCK:
        md = getattr(request.app.state, "map_data", None)
        if md is None or md.space.ds is not ds:
            try:
                md = space.MapData(ds, config.cache_dir())
            except DataError as e:
                raise HTTPException(409, str(e)) from None
            request.app.state.map_data = md
    # agent (stage 4): an agent below the level run reads only a stored layout; it does not start computing one
    from . import agent
    md.start(compute=not (agent.is_agent(request) and agent.rank(agent.level()) < agent.rank("run")))
    return md


def ready_layout(md: space.MapData) -> space.Layout:
    if md.layout is None:
        st = md.status()
        raise HTTPException(409, st.get("message") or f"The layout of the map is {st['state']}.")
    return md.layout


@router.get("/status")
def status(md: space.MapData = Depends(map_data)):
    return md.status()


@router.post("/retry")
def retry(md: space.MapData = Depends(map_data)):
    md.retry()
    return md.status()


def own_view(request: Request, md: space.MapData, wanted: bool):
    """(view, message) of the user's samples when the page asks for them (ownview.py), else (None, None)."""
    if not wanted:
        return None, None
    return ownview.views(request.app).get(md.space.ds)


@router.post("/points")
def points(q: PointsQuery, request: Request, md: space.MapData = Depends(map_data)):
    """The points of a filter; with `own` the user's samples count like rows of the release: a structure only they
    hold is placed by its most similar structures (in memory, never into the files of the layout); every point
    carries `own_rows` and `own_only`."""
    view, err = own_view(request, md, q.own)
    mask = (view or md.space.ds).mask(q.filters)   # a wrong filter is told at once, also while the layout is computed
    layout = ready_layout(md)
    # JSONResponse directly: FastAPI's encoder walks every value, which costs more than the query for 5,000 points
    share = q.share.model_dump() if q.share else None
    if view is None:
        res = space.points(md.space, layout, mask, md.placed, share)
        if err:
            res["own_error"] = err
        return JSONResponse(res)
    sp, placed, only = ownview.views(request.app).map(md, view, layout)
    res = space.points(sp, layout, mask, placed, share)
    res["columns"].update(ownview.own_columns(sp, view, mask, res["columns"]["inchikey"], only))
    n = res["columns"]["own_rows"]
    res["own"] = {"rows": int((mask & view.own).sum()), "points": sum(1 for x in n if x),
                  "own_only": sum(res["columns"]["own_only"]), "label": ownview.LABEL}
    return JSONResponse(res)


@router.post("/structure")
def structure(q: StructureQuery, request: Request, md: space.MapData = Depends(map_data)):
    view, err = own_view(request, md, q.own)
    sp = view.space() if view is not None else md.space
    mask = sp.ds.mask(q.filters)
    rec = sp.detail(q.inchikey, mask, share=q.share.model_dump() if q.share else None)
    if rec is None:
        raise HTTPException(404, f"No structure with InChIKey {q.inchikey}.")
    if view is not None:
        mine = sp.key_codes == sp.key_index.get_loc(q.inchikey)
        rec["own_rows"] = int((mine & mask & view.own).sum())
        rec["own_rows_all"] = int((mine & view.own).sum())
        rec["own_only"] = q.inchikey not in md.space.key_index
    elif err:
        rec["own_error"] = err
    return rec


@router.post("/place")
def place(q: PlaceQuery, md: space.MapData = Depends(map_data)):
    layout = ready_layout(md)
    if len(q.smiles) > MAX_PLACE:
        raise HTTPException(400, f"At most {MAX_PLACE:,} SMILES at once.")
    return {"method": f"UMAP: mean position of the {space.K_PLACE} most similar structures (Tanimoto on Morgan "
                      f"count fingerprints); PCA: projection of the scaled descriptors",
            "results": layout.place(q.smiles)}
