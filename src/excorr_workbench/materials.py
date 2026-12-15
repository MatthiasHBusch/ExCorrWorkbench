"""The user's own alloys for the page Predict: a name, a base metal and a composition in wt% of the model's elements
(the paper's alloy.IN_ELEMENTS; the base metal is the balance). Stored in a file of their own in the settings folder
(config.config_dir() / "materials.json"), never in config.json:

    {"format": 1, "materials": [{"name": "my steel", "metal": "Fe", "composition": {"C": 0.2, "Mn": 0.5}}, ...]}

Written atomically (a temporary file renamed); a missing or damaged file reads as no alloys, a damaged entry is
skipped; before a damaged file is replaced by a new one it is kept as materials.damaged.json. Names are unique, case
ignored, and may not be an element symbol or a metal's name (those mean the metal itself in the field material). The prediction reads an own alloy through modeling.predict.resolve_material:
its composition goes to the model as the analysis "C 0.2, Mn 0.5, Fe bal (wt%)" (composition_text), which the paper's
parse_analysis reads back to the same numbers.
"""
import json
import math
import os
import threading
import unicodedata
import uuid

import numpy as np

from . import config
from .modeling.paper import alloy as palloy

FORMAT = 1
MAX_MATERIALS = 300
MAX_NAME = 80
_LOCK = threading.Lock()


def path():
    return config.config_dir() / "materials.json"


def composition_text(composition: dict, metal: str) -> str:
    """The analysis as parse_analysis reads it: the elements in the order of IN_ELEMENTS, the base metal as the
    balance, "(wt%)" at the end. Numbers in their shortest exact form ("0.00001", not "1e-05")."""
    parts = [f"{e} {np.format_float_positional(float(composition[e]), trim='-')}" for e in palloy.IN_ELEMENTS
             if e in composition and e != metal]
    return ", ".join(parts + [f"{metal} bal"]) + " (wt%)"


def check(entry, known_metals=None) -> dict:
    """A valid alloy from user input, or ValueError with the reason. The base metal: a known base metal of the
    training rows or an element symbol the paper's alloy code knows (a metal's name such as "iron" is read as its
    symbol); the composition: elements of IN_ELEMENTS only, finite values >= 0, the elements other than the base metal
    at most 100 wt% together (a value for the base metal itself is dropped: it is the balance)."""
    from .modeling.predict import METAL_NAMES
    if not isinstance(entry, dict):
        raise ValueError("An alloy needs a name, a base metal and a composition.")
    name = str(entry.get("name") or "").strip()
    if not 1 <= len(name) <= MAX_NAME:
        raise ValueError(f"The name needs 1 to {MAX_NAME} characters.")
    if any(unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp") for ch in name):
        raise ValueError("The name may not hold control characters.")
    if not name.strip("."):
        raise ValueError("The name needs a letter or a digit.")
    if name.lower() in METAL_NAMES or name.lower() in {x.lower() for x in palloy.SYMBOLS}:
        raise ValueError(f"{name!r} is the name of a metal or an element: in the field material it means the metal "
                         "itself. Give the alloy another name.")
    metal = str(entry.get("metal") or "").strip()
    metal = METAL_NAMES.get(metal.lower(), metal)
    if len(metal) <= 2:
        metal = metal[:1].upper() + metal[1:].lower()
    if not metal or metal == "RE" or (metal not in palloy.SYMBOLS and metal not in set(known_metals or ())):
        raise ValueError(f"Unknown base metal {metal!r}: give an element symbol such as Fe, Cu, Mg.")
    comp = entry.get("composition") or {}
    if not isinstance(comp, dict):
        raise ValueError("The composition must map elements to wt%.")
    out = {}
    for e, v in comp.items():
        if e not in palloy.IN_ELEMENTS:
            raise ValueError(f"{e!r} is not one of the model's elements ({', '.join(palloy.IN_ELEMENTS)}).")
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            raise ValueError(f"{e}: not a number ({v!r}).")
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{e}: not a number ({v!r}).") from None
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"{e}: give a number of 0 or more.")
        if e != metal:
            out[e] = x
    if sum(out.values()) > 100:
        raise ValueError("The elements other than the base metal add up to more than 100 wt%.")
    return {"name": name, "metal": metal, "composition": {e: out[e] for e in palloy.IN_ELEMENTS if e in out}}


def load() -> list[dict]:
    """The saved alloys (valid entries only); [] for a missing or damaged file (whatever is wrong with it: the
    page must still predict)."""
    entries = _entries()
    out, seen = [], set()
    for entry in entries or []:
        try:
            m = check(entry)
        except Exception:                # noqa: BLE001 - a damaged entry is skipped, whatever it holds
            continue
        if m["name"].lower() not in seen:
            seen.add(m["name"].lower())
            out.append(m)
    return out


def _entries():
    """The list of entries in the file; None if there is no file, or if it is not a file of this format (not
    readable, not JSON, too deeply nested, or without a list of materials)."""
    try:
        obj = json.loads(path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    items = obj.get("materials") if isinstance(obj, dict) else None
    return items if isinstance(items, list) else None


def lookup() -> dict:
    """name (lower case) -> alloy, for modeling.predict.resolve_material."""
    return {m["name"].lower(): m for m in load()}


def _write(items: list[dict]) -> None:
    d = config.config_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"materials.json.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps({"format": FORMAT, "materials": items}, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        if path().exists() and _entries() is None:       # a damaged file: keep it, it may hold the user's alloys
            try:
                os.replace(path(), d / "materials.damaged.json")
            except OSError:
                pass
        os.replace(tmp, path())
    finally:
        tmp.unlink(missing_ok=True)


def save(entry, known_metals=None, replaces: str | None = None) -> dict:
    """Create or replace one alloy (same name, case ignored); `replaces`: the name of an alloy this one renames
    (removed). Returns the stored alloy."""
    m = check(entry, known_metals)
    with _LOCK:
        items = load()
        drop = {m["name"].lower()} | ({str(replaces).strip().lower()} if replaces else set())
        items = [x for x in items if x["name"].lower() not in drop]
        if len(items) >= MAX_MATERIALS:
            raise ValueError(f"At most {MAX_MATERIALS} own alloys; delete some first.")
        items.append(m)
        items.sort(key=lambda x: x["name"].lower())
        _write(items)
    return m


def delete(name: str) -> bool:
    """Remove the alloy of this name (case ignored); False if there is none."""
    with _LOCK:
        items = load()
        keep = [x for x in items if x["name"].lower() != str(name).strip().lower()]
        if len(keep) == len(items):
            return False
        _write(keep)
    return True
