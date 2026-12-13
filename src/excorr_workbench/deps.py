"""Shared pieces of the API modules: access to the loaded data."""
from fastapi import HTTPException, Request

from .data import Dataset


def dataset(request: Request) -> Dataset:
    """The loaded dataset, or 409 with the reason when no usable data file is chosen yet."""
    ds = request.app.state.dataset
    if ds is None:
        raise HTTPException(409, request.app.state.data_error or "No data file chosen yet.")
    return ds
