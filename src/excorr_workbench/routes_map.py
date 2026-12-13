"""API of the chemical space map: state of the layout, the points of a filter of the data view, one structure, and
placing new molecules. The layout is computed in the background at the first map request of a data build (see
space.py); until it is ready the endpoints that need it answer 409 and the page polls /api/map/status."""
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from typing import Literal

from pydantic import BaseModel, Field

from . import config, space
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


class StructureQuery(BaseModel):
    inchikey: str
    filters: dict = Field(default_factory=dict)
    share: Share | None = None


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
    md.start()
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


@router.post("/points")
def points(q: PointsQuery, md: space.MapData = Depends(map_data)):
    mask = md.space.ds.mask(q.filters)          # a wrong filter is told at once, also while the layout is computed
    layout = ready_layout(md)
    # JSONResponse directly: FastAPI's encoder walks every value, which costs more than the query for 5,000 points
    share = q.share.model_dump() if q.share else None
    return JSONResponse(space.points(md.space, layout, mask, md.placed, share))


@router.post("/structure")
def structure(q: StructureQuery, md: space.MapData = Depends(map_data)):
    rec = md.space.detail(q.inchikey, md.space.ds.mask(q.filters), share=q.share.model_dump() if q.share else None)
    if rec is None:
        raise HTTPException(404, f"No structure with InChIKey {q.inchikey}.")
    return rec


@router.post("/place")
def place(q: PlaceQuery, md: space.MapData = Depends(map_data)):
    layout = ready_layout(md)
    if len(q.smiles) > MAX_PLACE:
        raise HTTPException(400, f"At most {MAX_PLACE:,} SMILES at once.")
    return {"method": f"UMAP: mean position of the {space.K_PLACE} most similar structures (Tanimoto on Morgan "
                      f"count fingerprints); PCA: projection of the scaled descriptors",
            "results": layout.place(q.smiles)}
