"""The training rows and the target, as the paper builds them, with the build id of the data attached.

`load()` is the paper's `data.load()` (vendored in modeling/paper/data.py): rows of the default filter, without the
rows flagged `retraction_noted` and without the marked repeats of earlier papers; `paper_group` joins linked papers;
target `y` = IP = -log10(1 - IE/100), IE capped at 99.99 from above only, accelerators kept as negative IP.

The build id (first 12 hex digits of the file's SHA-256, as the paper's `data.build_id`) travels with the frame in
`d.attrs["build"]`; pandas keeps `attrs` through slicing, so every model fitted on rows of this frame can record it.
"""
import hashlib
import pathlib

import numpy as np
import pandas as pd

from .paper import data as pdata
from .vendored import guard

TARGET = pdata.TARGET                  # "ip_cap99.99_neg"
MATERIAL = pdata.MATERIAL_DEFAULT      # "base+comp"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(source, build: str | None = None, **kw) -> pd.DataFrame:
    """Rows of the paper's experiments from the release table.

    source  path of excorr_v2_0.parquet, or the release table as a DataFrame (e.g. `Dataset.df` of the data view;
            then pass `build`, since a frame has no file to hash).
    kw      passed to the paper's load (drop_flags, keep_repeats)."""
    sha = None
    if not isinstance(source, pd.DataFrame):
        source = pathlib.Path(source)
        sha = file_sha256(source)
        build = build or sha[:12]
    with guard("reading the rows (the paper's data.load)"):
        d = pdata.load(source, **kw)
    d.attrs.update(build=build or "unknown", sha256=sha, target=TARGET, material=MATERIAL)
    return d


def build_of(frame) -> str:
    return frame.attrs.get("build", "unknown") if isinstance(frame, pd.DataFrame) else "unknown"


def parse_where(items) -> dict:
    """["BaseMaterial=Mg", "Method=EIS,weight loss"] -> {"BaseMaterial": ["Mg"], "Method": ["EIS", "weight loss"]}."""
    spec = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--where needs COLUMN=VALUE[,VALUE...], got {item!r}")
        col, vals = item.split("=", 1)
        spec.setdefault(col.strip(), []).extend(v.strip() for v in vals.split(","))
    return spec


def mask(d: pd.DataFrame, spec: dict) -> np.ndarray:
    """Rows whose columns take one of the given values (all columns must match). Values are compared as text, so
    categories, numbers and strings are treated alike. An empty spec selects every row."""
    m = np.ones(len(d), bool)
    for col, vals in (spec or {}).items():
        if col not in d.columns:
            raise KeyError(f"no column {col!r} in the rows")
        vals = [vals] if isinstance(vals, str) or not hasattr(vals, "__iter__") else list(vals)
        m &= d[col].astype(str).isin([str(v) for v in vals]).to_numpy()
    return m


def select(d: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """The rows of `spec` as a frame of their own (index reset, attrs kept)."""
    out = d[mask(d, spec)].reset_index(drop=True)
    out.attrs.update(d.attrs, selection=spec)
    return out
