"""The user's own samples (the page "Your data"): tables of measurements read from a file, their columns assigned to
columns of ExCorr 2.0, checked, harmonised as the prediction harmonises a query, and stored on this computer in a
store of their own. Nothing here writes to the release table of ExCorr 2.0 or next to it, and nothing goes over the
network. The functions take and return plain Python and pandas objects, so that later stages (retraining with the
own samples, campaigns, agent tools) can call them without a web request; routes_own.py only wraps them.

Reading a file
    read_table(path, sheet=None) -> Table      CSV (comma, semicolon or tab; UTF-8, else Windows-1252), .tsv, .txt,
                                               Excel (.xlsx, .xlsm; one sheet, Table.sheets lists them) and .parquet.
                                               Every cell as text, the column names as in the file (duplicates and
                                               empty names kept: columns are addressed by position). At most
                                               MAX_BYTES (50 MB), MAX_ROWS (20,000 rows) and MAX_COLUMNS (500 columns)
Assigning columns
    TARGETS, target_list()                     the columns of ExCorr 2.0 a measurement can fill, with a description
    propose(table, release=None) -> dict       the automatic assignment: per column "name" (the header names the
                                               column), "guess" (a similar header or the content) or none, each with
                                               its reason in words; one target per column and one column per target
Checking and adding
    check(table, mapping, release=None, own_rows=None) -> dict    dry run of an import: what would be added, what
                                               not and why, columns discarded, messages of the harmonisation,
                                               duplicates and repeats (DUPLICATE RULE below), hints. Writes nothing
    add(table, mapping, release=None, skip_duplicates=True, label="", origin="import") -> dict
                                               adds the usable rows as one batch; returns what was added and skipped
    harmonise(items, rows=None)                modeling.predict.build_queries for many rows (identical rows once)
The store (folder store_dir() = config.data_dir() / "own")
    samples.parquet   one row per sample: SCHEMA (bookkeeping own_id, batch, row, added_at, origin, messages; the
                      harmonised query-frame columns of predict.build_queries; IUPAC, CAS, other_condition, DOI, Year,
                      locator; the value IE in percent as given and IP = scale.ip_of(IE); and given_<target>: every
                      assigned cell as printed in the file)
    batches.json      {"format": 1, "batches": [{id, label, file, sheet, added_at, rows, rows_in_file, mapping,
                      columns, skipped}]}: one entry per import
    samples() -> frame, batches() -> list, rows(batch=None, offset=0, limit=100) -> dict, remove_batch(id) -> int,
    export(path) -> path (CSV or Excel, ExCorr 2.0 column names, with the spreadsheet formula guard)
Written atomically (a temporary file renamed) under a lock; a missing file reads as empty, a damaged one reads as
empty too and is kept as samples.damaged-<time>.parquet (batches.damaged-<time>.json) before the next write.

DUPLICATE RULE (dup_keys, one place): two rows describe the same experiment when they agree in
    the compound (inchikey_skeleton: first InChIKey block of the largest fragment, as the release's column; for a
    structure without an InChIKey its canonical SMILES),
    the base metal, the medium family, the medium's molarity, the inhibitor concentration (mM; else ppm),
    the temperature, the duration and the method,
where numbers count as equal after rounding to 3 significant figures, texts are compared without case, and a value
missing on both sides counts as equal. With the same value (IE within IE_TOLERANCE = 0.5 percentage points) the row
is a duplicate; with another value it is a repeat under the same conditions (a new measurement: reported, added).
Checked inside the file (against earlier rows), against the own store and against every row of the loaded release.
"""
import csv
import datetime
import difflib
import io
import json
import math
import os
import pathlib
import re
import secrets
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict

import numpy as np
import pandas as pd

from . import config, scale

FORMAT = 1
MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLUMNS = 500
MAX_CELL = 10_000            # characters kept of one cell
PREVIEW_ROWS = 100
PREVIEW_CELL = 300           # characters of a cell shown in the preview
IE_TOLERANCE = 0.5           # percentage points: the same value
STRUCT = "isomeric_SMILES"
SIG = 3                      # significant figures of numbers in the duplicate key
LIST_CAP = 20                # row numbers listed per reason
EXAMPLES = 10                # examples per kind of duplicate
SUFFIXES = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".parquet")

# (key, label, group, description): the columns of ExCorr 2.0 a measurement can fill (the release spells the
# temperature column Temperatue_Celsius; the page shows the label)
TARGETS = [
    ("isomeric_SMILES", "SMILES", "compound", "The structure as SMILES (salts and counter-ions as written). Required."),
    ("IUPAC", "name", "compound", "Name of the compound, kept as given."),
    ("CAS", "CAS", "compound", "CAS number, kept as given."),
    ("IE", "IE (%)", "value", "Inhibition efficiency in percent; negative = accelerator. Required."),
    ("BaseMaterial", "base metal", "material", "Base metal as a symbol or a name: Fe, Cu, Mg, iron."),
    ("Alloy", "alloy", "material", "Alloy or material as printed: mild steel, AZ31B, brass (gives the base metal "
                                   "when that is not assigned)."),
    ("material_composition", "composition", "material", "Analysis in wt%, such as \"C 0.2, Mn 0.5, Fe bal (wt%)\"."),
    ("AggressiveComponent", "medium", "medium", "The medium as printed: 1 M HCl, 3.5 wt.% NaCl."),
    ("medium_family", "medium family", "medium", "Instead of the medium as printed: the electrolyte alone (HCl, "
                                                 "NaCl), with its molarity in medium strength."),
    ("medium_conc_M", "medium strength (M)", "medium", "Molarity of the medium, with the medium family."),
    ("conc_value", "concentration", "conditions", "Inhibitor concentration: a number with its unit in another "
                                                  "column, or one text such as \"200 ppm\"."),
    ("conc_unit", "concentration unit", "conditions", "Unit of the concentration: mM, M, µM, ppm, mg/L, g/L, wt%."),
    ("conc_mM", "concentration (mM)", "conditions", "Inhibitor concentration in mM (instead of value and unit)."),
    ("Temperatue_Celsius", "Temperature (°C)", "conditions", "Test temperature in °C."),
    ("duration_h", "time (h)", "conditions", "Immersion or test time in hours."),
    ("pH", "pH", "conditions", "pH of the medium."),
    ("Method", "method", "conditions", "Method: weight loss, potentiodynamic polarization, impedance."),
    ("other_condition", "other conditions", "conditions", "Anything else about the test, as text; kept as given."),
    ("DOI", "DOI", "source", "DOI of the paper or report the value comes from."),
    ("Year", "year", "source", "Year of the publication or the measurement."),
    ("locator", "locator", "source", "Where in the source: table, figure, page."),
]
TARGET_KEYS = [t[0] for t in TARGETS]
LABELS = {t[0]: t[1] for t in TARGETS}
REQUIRED = ("isomeric_SMILES", "IE")
GROUPS = [("compound", "Compound"), ("value", "Value"), ("material", "Material"), ("medium", "Medium"),
          ("conditions", "Conditions"), ("source", "Source")]
# target -> field of predict.build_queries' items
ITEM_FIELD = {"isomeric_SMILES": "smiles", "BaseMaterial": "metal", "Alloy": "alloy",
              "material_composition": "material_composition", "AggressiveComponent": "medium",
              "medium_family": "medium_family", "medium_conc_M": "medium_conc_M", "conc_value": "conc",
              "conc_unit": "conc_unit", "conc_mM": "conc_mM", "Temperatue_Celsius": "temperature_C",
              "duration_h": "duration_h", "pH": "pH", "Method": "method"}
KEPT_AS_GIVEN = ("IUPAC", "CAS", "other_condition", "DOI", "locator")

# headers (normalised: lower case, words only, the unit in brackets removed) that name a target; "CONC" and "T"
# are decided by the unit in the header
ALIASES = {
    "isomeric_SMILES": ["smiles", "isomeric smiles", "canonical smiles", "smiles code", "smiles string",
                        "inhibitor smiles", "structure", "struktur"],
    "IUPAC": ["iupac", "iupac name", "name", "inhibitor", "inhibitor name", "compound", "compound name", "molecule",
              "chemical", "chemical name", "substance", "verbindung", "substanz", "inhibitorname"],
    "CAS": ["cas", "cas no", "cas number", "cas rn", "casrn", "cas nr"],
    "IE": ["ie", "ie pct", "ie percent", "efficiency", "inhibition efficiency", "inhibitor efficiency", "eta", "η",
           "ie value", "wirkungsgrad", "inhibitionseffizienz", "inhibierungseffizienz", "schutzwirkung",
           "inhibition", "protection efficiency", "ie mean", "mean ie"],
    "BaseMaterial": ["basematerial", "base material", "metal", "base metal", "substrate metal", "metall",
                     "grundmetall", "basismetall", "element"],
    "Alloy": ["alloy", "material", "substrate", "steel", "steel grade", "grade", "legierung", "werkstoff",
              "sample material", "specimen", "probe", "material name"],
    "material_composition": ["composition", "material composition", "chemical composition", "zusammensetzung",
                             "analysis", "alloy composition"],
    "AggressiveComponent": ["aggressivecomponent", "aggressive component", "medium", "electrolyte", "solution",
                            "corrosive medium", "corrosive", "environment", "elektrolyt", "lösung", "losung",
                            "korrosionsmedium", "test solution", "media"],
    "medium_family": ["medium family", "electrolyte family", "acid", "säure"],
    "medium_conc_M": ["medium conc", "medium conc m", "medium m", "medium concentration", "medium strength",
                      "electrolyte concentration", "acid concentration", "elektrolytkonzentration"],
    "CONC": ["conc", "concentration", "inhibitor concentration", "inhibitor conc", "conc value", "c inh", "cinh",
             "c inhibitor", "dose", "dosage", "konzentration", "inhibitorkonzentration", "c"],
    "conc_unit": ["conc unit", "unit", "units", "concentration unit", "einheit"],
    "conc_mM": ["conc mm", "concentration mm", "conc mmol", "c mm"],
    "Temperatue_Celsius": ["temperatue celsius", "temperature", "temperature c", "temp", "temperatur", "t c",
                           "temp c", "temperature celsius", "test temperature"],
    "T": ["t"],
    "duration_h": ["duration", "duration h", "time", "time h", "immersion time", "exposure time", "immersion",
                   "test time", "zeit", "dauer", "immersion duration", "exposure", "auslagerungszeit",
                   "immersion h", "t h"],
    "pH": ["ph", "ph value", "ph wert"],
    "Method": ["method", "technique", "measurement method", "test method", "methode", "messmethode", "verfahren",
               "measurement"],
    "DOI": ["doi", "reference doi", "source doi", "paper doi"],
    "Year": ["year", "jahr", "publication year", "pub year"],
    "locator": ["locator", "table", "figure", "location in source", "fundstelle", "source location", "page"],
    "other_condition": ["other condition", "other conditions", "notes", "note", "remarks", "remark", "comment",
                        "comments", "bemerkung", "bemerkungen", "conditions", "kommentar"],
}
TIME_UNITS = {"h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0, "std": 1.0, "stunden": 1.0,
              "min": 1 / 60, "mins": 1 / 60, "minutes": 1 / 60, "s": 1 / 3600, "sec": 1 / 3600,
              "d": 24.0, "day": 24.0, "days": 24.0, "tag": 24.0, "tage": 24.0}
TEMP_UNITS = {"c": "C", "°c": "C", "degc": "C", "celsius": "C", "oc": "C", "k": "K", "kelvin": "K", "f": "F",
              "°f": "F"}
DOI_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.\d{4,9}/\S+$", re.I)
CAS_RE = re.compile(r"^\d{2,7}-\d{2}-\d$")
SMILES_CHARS = re.compile(r"^[A-Za-z0-9@+\-\[\]()=#$/\\%.:*~]+$")
_LOCK = threading.RLock()


# =============================================================================================== reading a file
class Table:
    """A table as read from a file: `columns` the names as in the file (text; may repeat or be empty), `frame` the
    cells as text with the column positions 0..n-1 as its columns, `lines` the row number of each data row in the
    file (the header is row 1 of a CSV file; Excel: the sheet's row number)."""

    def __init__(self, columns, frame: pd.DataFrame, lines, file="", sheet=None, sheets=()):
        self.columns = [str(c) for c in columns]
        self.frame = frame
        self.lines = [int(x) for x in lines]
        self.file, self.sheet, self.sheets = file, sheet, list(sheets)

    def __len__(self):
        return len(self.frame)

    def preview(self, n: int = PREVIEW_ROWS) -> list[list[str]]:
        """The first n rows as text, each cell cut to PREVIEW_CELL characters."""
        out = []
        for row in self.frame.head(n).itertuples(index=False):
            out.append([c if len(c) <= PREVIEW_CELL else c[:PREVIEW_CELL] + "…" for c in row])
        return out


def _cell(v) -> str:
    """A cell as text: numbers in their short form (12, 92.5), dates as ISO, missing as ""; at most MAX_CELL chars."""
    if v is None:
        s = ""
    elif isinstance(v, bool):
        s = "TRUE" if v else "FALSE"
    elif isinstance(v, (int, np.integer)):
        s = str(int(v))
    elif isinstance(v, (float, np.floating)):
        f = float(v)
        s = "" if math.isnan(f) else (str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f))
    elif isinstance(v, datetime.datetime):
        s = v.date().isoformat() if v.time() == datetime.time() else v.isoformat()
    elif isinstance(v, datetime.date):
        s = v.isoformat()
    elif v is pd.NA or v is pd.NaT:
        s = ""
    else:
        s = str(v)
    s = s.strip()
    return s[:MAX_CELL]


def _build(raw_rows, file, sheet=None, sheets=()) -> Table:
    """Table from rows of cells (lists) with their row numbers: the first row that is not empty is the header;
    empty rows are dropped, short rows padded; columns without a name and without any value are dropped."""
    header, body, lines = None, [], []
    for line, cells in raw_rows:
        cells = [_cell(c) for c in cells]
        if not any(cells):
            continue
        if header is None:
            header = cells
            continue
        body.append(cells)
        lines.append(line)
        if len(body) > MAX_ROWS:
            raise ValueError(f"The table has more than {MAX_ROWS:,} rows; at most {MAX_ROWS:,} are read at once. "
                             "Split it into several files.")
    if header is None:
        raise ValueError("The file holds no table (it is empty).")
    width = max([len(header)] + [len(r) for r in body])
    if width > MAX_COLUMNS:
        raise ValueError(f"The table has {width:,} columns; at most {MAX_COLUMNS} are read.")
    header = header + [""] * (width - len(header))
    body = [r + [""] * (width - len(r)) for r in body]
    keep = [j for j in range(width) if header[j] or any(r[j] for r in body)]
    header = [header[j] for j in keep]
    frame = pd.DataFrame([[r[j] for j in keep] for r in body], columns=range(len(keep)), dtype=object)
    if not len(keep):
        raise ValueError("The file holds no table (no column has a name or a value).")
    return Table(header, frame, lines, file=file, sheet=sheet, sheets=sheets)


def _delimiter(text: str, suffix: str) -> str:
    if suffix == ".tsv":
        return "\t"
    try:
        return csv.Sniffer().sniff(text[:20000], delimiters=",;\t").delimiter
    except csv.Error:
        first = next((x for x in text.splitlines() if x.strip()), "")
        counts = {d: first.count(d) for d in (";", "\t", ",")}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] else ","


def read_table(path, sheet: str | None = None) -> Table:
    """The table of a file (see the module docstring); ValueError with the reason in words."""
    from .prediction import _text
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_file():
        raise ValueError(f"There is no file {p}.")
    suffix = p.suffix.lower()
    if suffix == ".xls":
        raise ValueError("Old Excel files (.xls) cannot be read; save the sheet as .xlsx or as CSV.")
    if suffix not in SUFFIXES:
        raise ValueError(f"Files of the type {suffix or '(none)'} cannot be read; give a CSV, Excel (.xlsx) or "
                         "parquet file.")
    size = p.stat().st_size
    if size > MAX_BYTES:
        raise ValueError(f"The file has {size / 1e6:,.1f} MB; at most {MAX_BYTES // (1024 * 1024)} MB are read. "
                         "Split it into several files.")
    if suffix in (".xlsx", ".xlsm"):
        return _read_excel(p, sheet)
    if suffix == ".parquet":
        df = pd.read_parquet(p)
        if len(df) > MAX_ROWS:
            raise ValueError(f"The table has {len(df):,} rows; at most {MAX_ROWS:,} are read at once.")
        rows = [(0, list(df.columns))] + [(i + 2, list(r)) for i, r in enumerate(df.itertuples(index=False))]
        return _build(rows, p.name)
    text = _text(p)
    if not text.strip():
        raise ValueError("The file holds no table (it is empty).")
    reader = csv.reader(io.StringIO(text), delimiter=_delimiter(text, suffix))
    rows, filled, line = [], 0, 1
    try:
        for cells in reader:
            rows.append((line, cells))                  # the row number where the row starts
            line = reader.line_num + 1
            if any(x.strip() for x in cells):
                filled += 1
                if filled > MAX_ROWS + 1:               # _build says so
                    break
    except csv.Error as e:
        raise ValueError(f"The file cannot be read as a table ({e}).") from None
    return _build(rows, p.name)


def _read_excel(p: pathlib.Path, sheet) -> Table:
    try:
        import openpyxl
    except ImportError:                                   # pragma: no cover - a dependency of the workbench
        raise ValueError("Reading Excel files needs the package openpyxl; save the sheet as CSV.") from None
    try:
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    except Exception as e:                                # noqa: BLE001 - any file openpyxl cannot open
        raise ValueError(f"The Excel file cannot be read ({type(e).__name__}: {e}).") from None
    try:
        names = list(wb.sheetnames)
        if not names:
            raise ValueError("The Excel file has no sheet.")
        name = sheet if sheet else names[0]
        if name not in names:
            raise ValueError(f"The Excel file has no sheet {name!r}; it has {', '.join(names)}.")
        ws = wb[name]
        rows, filled = [], 0
        for k, values in enumerate(ws.iter_rows(values_only=True), start=1):
            rows.append((k, list(values)))
            if any(v is not None and str(v).strip() for v in values):
                filled += 1
                if filled > MAX_ROWS + 1:
                    break
        return _build(rows, p.name, sheet=name, sheets=names)
    finally:
        wb.close()


# =============================================================================================== the targets
def target_list() -> list[dict]:
    return [{"key": k, "label": lab, "group": g, "description": d, "required": k in REQUIRED}
            for k, lab, g, d in TARGETS]


def _norm(s) -> str:
    """Lower case, words and digits only (blanks, underscores, dots and the like become one blank)."""
    s = unicodedata.normalize("NFKC", str(s)).lower().replace("ß", "ss")
    return re.sub(r"[^0-9a-zäöüµη%°]+", " ", s).replace("%", " ").strip()


def _ukey(unit: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(unit)).lower()).replace("º", "°").replace("μ", "µ")


def _known_unit(u: str) -> bool:
    from .modeling.paper import harmonize
    k = _ukey(u)
    if not k:
        return False
    if k in TIME_UNITS or k in TEMP_UNITS or k == "%":
        return True
    return harmonize.conc_convert("1", u, 100.0)[2] not in ("unit_not_convertible", "no_value")


def split_header(h) -> tuple[str, str]:
    """(normalised name, unit as written) of a header: "Temperature (°C)" -> ("temperature", "°C"),
    "inhibitor concentration [mM]" -> ("inhibitor concentration", "mM"), "IE%" -> ("ie", "%"), "T/K" -> ("t", "K"),
    "time in h" -> ("time", "h")."""
    s = unicodedata.normalize("NFKC", str(h)).strip()
    unit = ""
    m = re.search(r"[(\[]([^()\[\]]*)[)\]]\s*$", s)
    if m:
        unit, s = m.group(1).strip(), s[:m.start()]
    else:
        m = re.search(r"(?:\s*/\s*|\s+in\s+)([^/\s]+)\s*$", s)
        if m and _known_unit(m.group(1)):
            unit, s = m.group(1), s[:m.start()]
        elif s.endswith("%"):
            unit, s = "%", s[:-1]
    base = _norm(s)
    if not unit and base.endswith(" °c"):
        unit, base = "°C", base[:-3].strip()
    return base, unit


_ALIAS_OF = {}
for _t, _names in ALIASES.items():
    for _n in _names:
        _ALIAS_OF.setdefault(_norm(_n), _t)
_KEY_OF = {_norm(k): k for k in TARGET_KEYS}


def _resolve(alias_target: str, unit: str) -> tuple[str | None, str]:
    """The target an alias group means with this header unit, and a note on the unit."""
    u = _ukey(unit)
    if alias_target == "CONC":
        if u in ("mm", "mmol/l", "mmol/dm3", "mmoll-1"):
            return "conc_mM", "unit mM in the header"
        if u and _known_unit(unit) and u not in TIME_UNITS and u not in TEMP_UNITS:
            return "conc_value", f"unit {unit} in the header (used when no unit column is assigned)"
        return "conc_value", (f"unit {unit!r} in the header not known" if u else "")
    if alias_target == "T":
        if u in TIME_UNITS:
            return "duration_h", f"unit {unit} in the header"
        if u in TEMP_UNITS:
            return "Temperatue_Celsius", f"unit {unit} in the header"
        return None, ""
    if alias_target == "duration_h" and u and u not in TIME_UNITS:
        return "duration_h", f"unit {unit!r} in the header not known: values are read in hours"
    if alias_target == "duration_h" and u and TIME_UNITS[u] != 1.0:
        return "duration_h", f"unit {unit} in the header: converted to hours"
    if alias_target == "Temperatue_Celsius" and u and TEMP_UNITS.get(u, "C") != "C":
        return "Temperatue_Celsius", f"unit {unit} in the header: converted to °C"
    return alias_target, ""


def _name_candidates(h) -> list[tuple]:
    """(target, score, reason) from the header alone."""
    base, unit = split_header(h)
    if not base:
        return []
    shown = str(h).strip()
    out = []
    if base in _KEY_OF:
        t = _KEY_OF[base]
        t2, note = _resolve(t, unit)
        out.append((t2 or t, 101, f"the header {shown!r} is the ExCorr 2.0 column {t}" + (f"; {note}" if note else "")))
        return out
    if base in _ALIAS_OF:
        t, note = _resolve(_ALIAS_OF[base], unit)
        if t is not None:
            out.append((t, 100, f"the header {shown!r} is a usual name for {LABELS[t]}" + (f"; {note}" if note else "")))
            return out
        if _ALIAS_OF[base] == "T":            # "T" without a unit: most often the temperature
            out.append(("Temperatue_Celsius", 80, f"the header {shown!r} is most often the temperature"))
            return out
    words = f" {base} "
    best = {}
    for alias, t in _ALIAS_OF.items():
        if len(alias) >= 4 and f" {alias} " in words:
            t2, note = _resolve(t, unit)
            if t2 is None:
                continue
            score = 70 + min(len(alias), 20) / 4
            if score > best.get(t2, (0,))[0]:
                best[t2] = (score, f"the header {shown!r} contains {alias!r}, a name for {LABELS[t2]}"
                            + (f"; {note}" if note else ""))
    for t, (score, why) in best.items():
        out.append((t, score, why))
    if not out:
        names = list(_ALIAS_OF) + list(_KEY_OF)
        close = difflib.get_close_matches(base, names, n=1, cutoff=0.8)
        if close:
            t = _KEY_OF.get(close[0]) or _ALIAS_OF[close[0]]
            t2, note = _resolve(t, unit)
            if t2 is not None:
                ratio = difflib.SequenceMatcher(None, base, close[0]).ratio()
                out.append((t2, 60 + 10 * ratio, f"the header {shown!r} is similar to {close[0]!r}, a name for "
                                                 f"{LABELS[t2]}"))
    return out


def _num(s: str):
    """A number from a cell ("92.5", "92,5", "92.5 %", "−3"), or None."""
    t = str(s).strip().replace("−", "-").replace(" ", "").replace(" ", "")
    if t.endswith("%"):
        t = t[:-1]
    if re.fullmatch(r"[-+]?\d+,\d+", t):
        t = t.replace(",", ".")
    try:
        x = float(t)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _looks_smiles(values) -> float:
    """Share of the values RDKit reads as a structure (cheap text test first)."""
    from rdkit import Chem

    from . import chem
    if not values:
        return 0.0
    cand = [v for v in values if SMILES_CHARS.match(v) and not re.fullmatch(r"[-+\d.,]+", v)]
    if len(cand) < 0.8 * len(values):
        return 0.0
    ok = 0
    for v in cand:
        if chem.size_problem(v):
            continue
        try:
            ok += Chem.MolFromSmiles(v) is not None
        except Exception:                             # noqa: BLE001 - not a structure
            pass
    return ok / len(values)


def _content_candidates(values: list[str], header: str, voc) -> list[tuple]:
    """(target, score, reason) from the values of a column (up to 40 non-empty ones)."""
    from .modeling import predict
    from .modeling.paper import harmonize
    if not values:
        return []
    n = len(values)
    out = []
    share = lambda k: k / n                                           # noqa: E731
    sm = _looks_smiles(values)
    if sm >= 0.8:
        out.append(("isomeric_SMILES", 96 if sm >= 0.9 else 58, f"{round(100 * sm)} % of the values read as SMILES"))
    nums = [_num(v) for v in values]
    numeric = [x for x in nums if x is not None]
    hb = _norm(header)
    if len(numeric) >= 0.9 * n and numeric and all(-100 <= x <= 100 for x in numeric) and \
            re.search(r"eff|^ie\b|\bie\b|η|inhib|wirk|schutz|protect", hb):
        out.append(("IE", 58, "numbers between -100 and 100 in a column whose name speaks of efficiency"))
    if len(numeric) >= 0.9 * n and numeric and all(float(x).is_integer() and 1900 <= x <= 2100 for x in numeric):
        out.append(("Year", 55, "whole numbers between 1900 and 2100"))
    doi = sum(1 for v in values if DOI_RE.match(v))
    if doi >= 0.8 * n:
        out.append(("DOI", 59, f"{round(100 * share(doi))} % of the values are DOIs"))
    cas = sum(1 for v in values if CAS_RE.match(v))
    if cas >= 0.8 * n:
        out.append(("CAS", 59, f"{round(100 * share(cas))} % of the values are CAS numbers"))
    if not numeric or len(numeric) < 0.5 * n:
        med = sum(1 for v in values if re.search(r"[A-Za-z]", v) and harmonize.medium_parse(v)[0] != "other")
        if med >= 0.6 * n:
            out.append(("AggressiveComponent", 50 + 8 * share(med),
                        f"{round(100 * share(med))} % of the values read as a medium (such as 1 M HCl)"))
        methods = set(predict.METHOD_NAMES) | set(m.lower() for m in predict.METHOD_NAMES.values()) | {"weight loss"}
        if voc:
            methods |= set(voc["methods"])
        met = sum(1 for v in values if v.lower() in methods)
        if met >= 0.6 * n:
            out.append(("Method", 50 + 8 * share(met), f"{round(100 * share(met))} % of the values are methods"))
        metals = set(m.lower() for m in (voc["metals"] if voc else set(predict.METAL_NAMES.values())))
        metals |= set(predict.METAL_NAMES)
        mt = sum(1 for v in values if v.lower() in metals)
        if mt >= 0.8 * n:
            out.append(("BaseMaterial", 50 + 8 * share(mt), f"{round(100 * share(mt))} % of the values are metals"))
        if voc:
            al = sum(1 for v in values if v.lower().strip() in voc["alloys"])
            if al >= 0.5 * n and mt < 0.8 * n:
                out.append(("Alloy", 50 + 6 * share(al),
                            f"{round(100 * share(al))} % of the values are alloys of the training rows"))
        units = sum(1 for v in values if _known_unit(v) and _ukey(v) not in TIME_UNITS and _ukey(v) not in TEMP_UNITS)
        if units >= 0.8 * n:
            out.append(("conc_unit", 55, f"{round(100 * share(units))} % of the values are concentration units"))
        cu = 0
        for v in values:
            m = predict.NUM_UNIT.match(v)
            if m and m.group(2) and _known_unit(m.group(2)) and _ukey(m.group(2)) not in TIME_UNITS:
                cu += 1
        if cu >= 0.8 * n and "AggressiveComponent" not in [o[0] for o in out]:
            out.append(("conc_value", 54, f"{round(100 * share(cu))} % of the values are a number with a "
                                          "concentration unit (such as 200 ppm)"))
    return out


def propose(table: Table, release: pd.DataFrame | None = None) -> dict:
    """The automatic assignment of the table's columns. Returns {"columns": [{index, name, target, how, reason}],
    "mapping": {target: column index}}; how is "name" (the header names the column, green on the page), "guess"
    (a similar header or the content, yellow) or None (not assigned, red). Deterministic: candidates by score, then
    column position, then the order of TARGETS; each target goes to one column and each column gets one target (the
    better candidate wins, the other column stays unassigned for that target)."""
    from .modeling import predict
    voc = predict.vocabulary(release) if release is not None else None
    cands = []
    for j, h in enumerate(table.columns):
        named = _name_candidates(h)
        values = [v for v in table.frame[j].head(400) if v][:40] if len(table) else []
        content = _content_candidates(values, h, voc)
        if any(t == "isomeric_SMILES" and s >= 90 for t, s, _ in content):     # names are no SMILES
            named = [c for c in named if c[0] != "IUPAC"]
        for t, s, why in named + content:
            cands.append((-s, j, TARGET_KEYS.index(t), t, why))
    cands.sort()
    mapping, cols = {}, {}
    for neg, j, _, t, why in cands:
        if t in mapping or j in cols:
            continue
        mapping[t] = j
        cols[j] = (t, "name" if -neg >= 100 else "guess", why)
    out = []
    for j, h in enumerate(table.columns):
        t, how, why = cols.get(j, (None, None, ""))
        out.append({"index": j, "name": h, "target": t, "how": how,
                    "reason": why or "no column of ExCorr 2.0 found for this header or these values"})
    return {"columns": out, "mapping": mapping}


# =============================================================================================== harmonising
def check_mapping(table: Table, mapping) -> dict:
    """{target: column index} with the targets of TARGETS and valid positions; ValueError otherwise."""
    if not isinstance(mapping, dict):
        raise ValueError("The assignment must map columns of ExCorr 2.0 to columns of the file.")
    out, seen = {}, {}
    for t, j in mapping.items():
        if j is None or j == "":
            continue
        if t not in LABELS:
            raise ValueError(f"{t!r} is not a column of ExCorr 2.0 that can be assigned.")
        try:
            j = int(j)
        except (TypeError, ValueError):
            raise ValueError(f"The column for {LABELS[t]} is not a column position.") from None
        if not 0 <= j < len(table.columns):
            raise ValueError(f"The file has no column {j + 1} (for {LABELS[t]}).")
        if j in seen:
            raise ValueError(f"The column {table.columns[j]!r} is assigned twice ({LABELS[seen[j]]} and {LABELS[t]}).")
        seen[j] = t
        out[t] = j
    return out


def harmonise(items: list[dict], rows: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[list[str]]]:
    """predict.build_queries for many items; identical items are harmonised once."""
    from .modeling import predict
    keys = [tuple(sorted((k, str(v)) for k, v in it.items())) for it in items]
    pos, uniq = {}, []
    for k in keys:
        if k not in pos:
            pos[k] = len(uniq)
            uniq.append(k)
    q, msgs = predict.build_queries([dict(k) for k in uniq] or [{}], rows)
    q.attrs.pop("material_kind", None)        # a list per row: pandas would deep-copy it at every access
    if not items:
        return q.iloc[0:0].reset_index(drop=True), []
    idx = [pos[k] for k in keys]
    return q.iloc[idx].reset_index(drop=True), [list(msgs[i]) for i in idx]


def _convert(values: pd.Series, target: str, header: str) -> tuple[pd.Series, str]:
    """Values of a temperature or time column converted by the unit in its header (K, °F; min, s, d), and a note."""
    unit = split_header(header)[1]
    u = _ukey(unit)
    if target == "Temperatue_Celsius" and TEMP_UNITS.get(u, "C") != "C":
        f = (lambda x: x - 273.15) if TEMP_UNITS[u] == "K" else (lambda x: (x - 32) * 5 / 9)
    elif target == "duration_h" and u in TIME_UNITS and TIME_UNITS[u] != 1.0:
        factor = TIME_UNITS[u]
        f = lambda x: x * factor                                          # noqa: E731
    else:
        return values, ""
    conv = values.map(lambda v: (lambda x: v if x is None else f"{f(x):.6g}")(_num(v)) if v else v)
    return conv, (f"{LABELS[target]}: the column {header!r} is in {unit}; values converted to "
                  f"{'°C' if target == 'Temperatue_Celsius' else 'hours'}")


class Prepared:
    """A table and an assignment, harmonised (prepare): the items, the query rows q and their messages, the value
    ie (percent; NaN where none), the reason a row cannot be added ("" if it can) and the usable row positions.
    cache: a dict kept with the table; harmonised rows are reused from it while the assignment of the columns that
    build_queries reads stays the same (the page checks again after every change)."""

    def __init__(self, table: Table, mapping: dict, release: pd.DataFrame | None, cache: dict | None = None):
        from .modeling import predict
        self.table, self.mapping = table, check_mapping(table, mapping)
        n = len(table)
        cols = {t: table.frame[j].reset_index(drop=True) if n else pd.Series([], dtype=object)
                for t, j in self.mapping.items()}
        self.given = dict(cols)                          # as printed
        self.notes = []
        for t in ("Temperatue_Celsius", "duration_h"):
            if t in cols:
                cols[t], note = _convert(cols[t], t, table.columns[self.mapping[t]])
                if note:
                    self.notes.append(note)
        header_unit = ""
        if "conc_value" in self.mapping and "conc_unit" not in self.mapping:
            unit = split_header(table.columns[self.mapping["conc_value"]])[1]
            if unit and _known_unit(unit) and _ukey(unit) not in TIME_UNITS and _ukey(unit) not in TEMP_UNITS:
                header_unit = unit
                self.notes.append(f"concentration: the unit {unit} is taken from the header "
                                  f"{table.columns[self.mapping['conc_value']]!r}")
        items = []
        arrays = {t: cols[t].to_numpy(object) for t in ITEM_FIELD if t in cols}
        for i in range(n):
            it = {}
            for t, a in arrays.items():
                if a[i]:
                    it[ITEM_FIELD[t]] = a[i]
            if header_unit and it.get("conc") and "conc_unit" not in it:
                m = predict.NUM_UNIT.match(it["conc"])
                if not (m and m.group(2)):
                    it["conc_unit"] = header_unit
            items.append(it)
        self.items = items
        self.cols = cols
        key = (id(release), tuple(sorted((t, j) for t, j in self.mapping.items() if t in ITEM_FIELD)),
               "|".join(self.notes))
        hit = cache.get("harmonised") if cache is not None else None
        if hit is not None and hit[0] == key:
            self.q, self.msgs = hit[1], hit[2]
        else:
            self.q, self.msgs = harmonise(items, release)
            if cache is not None:
                cache["harmonised"] = (key, self.q, self.msgs)
        # the value
        ie_text = cols["IE"] if "IE" in cols else pd.Series([""] * n, dtype=object)
        self.ie = np.array([np.nan if (x := _num(v)) is None else x for v in ie_text], float) if n else np.zeros(0)
        reasons = []
        smiles_in = self.q["input_smiles"].to_numpy(object) if n else []
        smiles_ok = self.q["smiles_ok"].to_numpy(bool) if n else []
        ie_given = ie_text.to_numpy(object) if n else []
        for i in range(n):
            if not smiles_in[i] or (isinstance(smiles_in[i], float) and math.isnan(smiles_in[i])):
                reasons.append("no structure")
            elif not smiles_ok[i]:
                reasons.append("structure not readable")
            elif not ie_given[i]:
                reasons.append("no value")
            elif np.isnan(self.ie[i]):
                reasons.append("value not a number")
            else:
                reasons.append("")
        self.reason = reasons
        self.usable = [i for i in range(n) if not reasons[i]]


# =============================================================================================== duplicates
def _sig(values) -> np.ndarray:
    v = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float) + 0.0
    out = np.full(len(v), "", dtype=object)
    ok = np.isfinite(v)
    out[ok] = [f"{x:.{SIG}g}" for x in v[ok]]
    return out


def _text_col(frame: pd.DataFrame, col: str) -> np.ndarray:
    if col not in frame.columns:
        return np.full(len(frame), "", dtype=object)
    s = frame[col].astype(object).where(frame[col].notna(), "").astype(str).str.strip().str.lower()
    return s.where(~s.isin(["(none)", "nan", "none"]), "").to_numpy(object)


def dup_keys(frame: pd.DataFrame) -> np.ndarray:
    """The duplicate key of each row (DUPLICATE RULE in the module docstring); "" for a row without a compound.
    Works on the release table, the own store and the harmonised rows of a file alike."""
    n = len(frame)
    if "inchikey_skeleton" in frame.columns:
        skel = _text_col(frame, "inchikey_skeleton")
    elif "compound_key" in frame.columns:
        skel = _text_col(frame, "compound_key")
    else:
        skel = np.array([s.split("-")[0] for s in _text_col(frame, "inchikey")], dtype=object)
    # a structure without an InChIKey (RDKit gives none for some inorganic and metal species): its canonical SMILES
    iso = np.array([x if x else "" for x in frame[STRUCT].astype(object).where(frame[STRUCT].notna(), "")],
                   dtype=object) if STRUCT in frame.columns else np.full(n, "", dtype=object)
    skel = np.where(skel != "", skel, np.where(iso != "", np.array(["smiles:" + str(x) for x in iso], dtype=object), ""))
    get = lambda c: frame[c] if c in frame.columns else pd.Series(np.nan, index=frame.index)   # noqa: E731
    mm, ppm = _sig(get("conc_mM")), _sig(get("conc_ppm"))
    conc = np.array([m or (f"ppm:{p}" if p else "") for m, p in zip(mm, ppm)], dtype=object)
    parts = [skel, _text_col(frame, "BaseMaterial"), _text_col(frame, "medium_family"), _sig(get("medium_conc_M")),
             conc, _sig(get("Temperatue_Celsius")), _sig(get("duration_h")), _text_col(frame, "Method")]
    keys = np.array(["|".join(map(str, t)) for t in zip(*parts)], dtype=object) if n else np.zeros(0, dtype=object)
    keys[skel == ""] = ""
    return keys


_RELEASE_INDEX: dict = {}


def release_index(release: pd.DataFrame) -> dict:
    """key -> [(sample_id, IE)] of the release rows, built once per loaded table (kept for the last one)."""
    hit = _RELEASE_INDEX.get("frame")
    if hit is not None and hit is release and _RELEASE_INDEX.get("n") == len(release):
        return _RELEASE_INDEX["index"]
    keys = dup_keys(release)
    sid = release["sample_id"].astype(str).to_numpy() if "sample_id" in release.columns else \
        np.array([str(i) for i in range(len(release))])
    ie = pd.to_numeric(release["IE"], errors="coerce").to_numpy(float) if "IE" in release.columns else \
        np.full(len(release), np.nan)
    index: dict = {}
    for k, s, v in zip(keys, sid, ie):
        if k:
            index.setdefault(k, []).append((s, float(v)))
    with _LOCK:
        _RELEASE_INDEX.clear()
        _RELEASE_INDEX.update(frame=release, n=len(release), index=index)
    return index


def _same(a: float, b: float) -> bool:
    return np.isfinite(a) and np.isfinite(b) and abs(a - b) <= IE_TOLERANCE + 1e-9


def _duplicates(prep: Prepared, release: pd.DataFrame | None, own_rows: pd.DataFrame) -> dict:
    """Per usable row (by position): ("duplicate" | "repeat", kind, what it matches) or absent."""
    keys = dup_keys(prep.q)
    rel = release_index(release) if release is not None and len(release) else {}
    own_index: dict = {}
    if len(own_rows):
        ok = dup_keys(own_rows)
        ids = own_rows["own_id"].astype(str).to_numpy()
        bl = own_rows["batch"].astype(str).to_numpy()
        ie = pd.to_numeric(own_rows["IE"], errors="coerce").to_numpy(float)
        for k, i, b, v in zip(ok, ids, bl, ie):
            if k:
                own_index.setdefault(k, []).append((i, b, float(v)))
    seen: dict = {}
    out = {}
    lines = prep.table.lines
    for i in prep.usable:
        k, v = keys[i], prep.ie[i]
        found = None
        earlier = seen.get(k, [])
        d = next((j for j in earlier if _same(prep.ie[j], v)), None)
        if d is not None:
            found = ("duplicate", "file", {"row": lines[d], "IE": float(prep.ie[d])})
        if found is None:
            d = next((x for x in own_index.get(k, []) if _same(x[2], v)), None)
            if d is not None:
                found = ("duplicate", "own", {"own_id": d[0], "batch": d[1], "IE": d[2]})
        if found is None:
            d = next((x for x in rel.get(k, []) if _same(x[1], v)), None)
            if d is not None:
                found = ("duplicate", "release", {"sample_id": d[0], "IE": d[1]})
        if found is None:
            if earlier:
                j = earlier[0]
                found = ("repeat", "file", {"row": lines[j], "IE": float(prep.ie[j])})
            elif own_index.get(k):
                x = own_index[k][0]
                found = ("repeat", "own", {"own_id": x[0], "batch": x[1], "IE": x[2]})
            elif rel.get(k):
                x = rel[k][0]
                found = ("repeat", "release", {"sample_id": x[0], "IE": None if np.isnan(x[1]) else x[1]})
        if found is not None:
            out[i] = found
        if k:
            seen.setdefault(k, []).append(i)
    return out


# =============================================================================================== check and add
def _num_hints(prep: Prepared) -> list[str]:
    hints = []
    ie = prep.ie[~np.isnan(prep.ie)] if len(prep.ie) else prep.ie
    if len(ie) >= 3 and np.all((ie >= 0) & (ie <= 1)) and np.any(ie > 0):
        hints.append("All values lie between 0 and 1: are they fractions instead of percent? IE is read in percent "
                     "(multiply by 100 in the file first).")
    above = int(np.sum(ie > 100)) if len(ie) else 0
    if above:
        hints.append(f"{above} value{'s' if above > 1 else ''} above 100 %: check {'them' if above > 1 else 'it'} "
                     "(added as given; IP caps IE at 99.99 %).")
    if "Temperatue_Celsius" in prep.cols:
        t = np.array([np.nan if (x := _num(v)) is None else x for v in prep.cols["Temperatue_Celsius"]], float)
        hot = int(np.sum(t > 200))
        if hot:
            hints.append(f"{hot} temperature{'s' if hot > 1 else ''} above 200: Kelvin? Temperatures are read in °C "
                         "(a header such as \"T (K)\" converts them).")
    return hints


def _group_messages(prep: Prepared) -> list[dict]:
    """The messages of the harmonisation of the usable rows, grouped by text and counted (problems first)."""
    groups: dict = {}
    for i in prep.usable:
        for m in prep.msgs[i]:
            if m.startswith("no SMILES") or m.startswith("SMILES not readable"):
                continue
            g = groups.setdefault(m, {"text": m, "count": 0, "rows": [],
                                      "kind": "note" if m.startswith("note:") else "problem"})
            g["count"] += 1
            if len(g["rows"]) < 10:
                g["rows"].append(prep.table.lines[i])
    return sorted(groups.values(), key=lambda g: (g["kind"] != "problem", -g["count"], g["text"]))


def check(table: Table, mapping: dict, release: pd.DataFrame | None = None,
          own_rows: pd.DataFrame | None = None, cache: dict | None = None) -> dict:
    """Everything the warning of the page needs, without writing (see the module docstring). release: the loaded
    release table (Dataset.df; for the vocabulary of the harmonisation and the duplicates); own_rows: the store
    (default: samples()); cache: see Prepared."""
    prep = Prepared(table, mapping, release, cache)
    own_rows = samples() if own_rows is None else own_rows
    n = len(table)
    missing = [LABELS[t] for t in REQUIRED if t not in prep.mapping]
    used = set(prep.mapping.values())
    discarded = [{"index": j, "name": h} for j, h in enumerate(table.columns) if j not in used]
    refused: dict = {}
    for i, r in enumerate(prep.reason):
        if r:
            g = refused.setdefault(r, {"reason": r, "count": 0, "rows": []})
            g["count"] += 1
            if len(g["rows"]) < LIST_CAP:
                g["rows"].append(table.lines[i])
    dups = _duplicates(prep, release, own_rows) if not missing else {}
    kinds = {}
    for what in ("duplicate", "repeat"):
        for kind in ("file", "own", "release"):
            sel = [(i, x[2]) for i, x in dups.items() if x[0] == what and x[1] == kind]
            kinds.setdefault(what, {})[kind] = {
                "count": len(sel),
                "examples": [{"row": table.lines[i], "IE": float(prep.ie[i]), "match": other}
                             for i, other in sel[:EXAMPLES]]}
    ndup = sum(1 for x in dups.values() if x[0] == "duplicate")
    usable = len(prep.usable) if not missing else 0
    msgs = _group_messages(prep) if not missing else []
    return {
        "rows": n, "ready": not missing, "missing": missing,
        "usable": usable, "add_skipping": usable - ndup, "add_keeping": usable,
        "refused": {"count": sum(g["count"] for g in refused.values()), "by_reason": list(refused.values())},
        "discarded_columns": discarded,
        "messages": msgs[:40], "message_groups": len(msgs),
        "duplicates": kinds["duplicate"], "repeats": kinds["repeat"],
        "hints": _num_hints(prep) if n else [], "notes": prep.notes,
        "rule": DUPLICATE_RULE,
    }


DUPLICATE_RULE = ("Same compound (first block of the InChIKey), base metal, medium family and molarity, inhibitor "
                  "concentration, temperature, duration and method (numbers rounded to 3 significant figures; missing "
                  f"on both sides counts as equal). Same value within {IE_TOLERANCE} percentage points: duplicate; "
                  "another value: repeat under the same conditions (added).")


def add(table: Table, mapping: dict, release: pd.DataFrame | None = None, skip_duplicates: bool = True,
        label: str = "", origin: str = "import", data_path=None, cache: dict | None = None) -> dict:
    """Add the usable rows of the table as one batch. Returns {"batch": entry, "added": n, "added_rows": [row
    numbers], "skipped": {"duplicates": [...], "refused": [...]}, "message": text}. data_path: the loaded release
    file, never inside the store folder (checked)."""
    if data_path is not None and pathlib.Path(data_path).resolve().parent == store_dir().resolve():
        raise ValueError("The store of your samples may not be the folder of the release table.")
    prep = Prepared(table, mapping, release, cache)
    missing = [LABELS[t] for t in REQUIRED if t not in prep.mapping]
    if missing:
        raise ValueError(f"Assign {' and '.join(missing)} first: without {'them' if len(missing) > 1 else 'it'} "
                         "no sample can be added.")
    label = str(label or "").strip()[:200]
    with _LOCK:
        own_rows = samples()
        dups = _duplicates(prep, release, own_rows)
        take = [i for i in prep.usable if not (skip_duplicates and dups.get(i, ("",))[0] == "duplicate")]
        skipped_dup = [table.lines[i] for i in prep.usable if i not in set(take)]
        refused = [table.lines[i] for i, r in enumerate(prep.reason) if r]
        if not take:
            why = ("all usable rows are duplicates of rows already there" if prep.usable else
                   "no row has both a readable structure and a value")
            return {"batch": None, "added": 0, "added_rows": [], "skipped": {"duplicates": skipped_dup,
                    "refused": refused}, "message": f"Nothing added: {why}."}
        now = datetime.datetime.now().astimezone()
        bid = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        new = _sample_rows(prep, take, bid, now.isoformat(timespec="seconds"), origin)
        entry = {"id": bid, "label": label or table.file, "file": table.file, "sheet": table.sheet,
                 "added_at": now.isoformat(timespec="seconds"), "origin": origin, "rows": len(take),
                 "rows_in_file": len(table),
                 "mapping": {t: table.columns[j] for t, j in prep.mapping.items()},
                 "columns": {t: j for t, j in prep.mapping.items()},
                 "discarded_columns": [h for j, h in enumerate(table.columns) if j not in set(prep.mapping.values())],
                 "skipped": {"duplicates": len(skipped_dup), "refused": len(refused)}}
        all_rows = pd.concat([own_rows, new], ignore_index=True) if len(own_rows) else new
        _write_samples(all_rows)
        entries = _read_batches()
        entries.append(entry)
        _write_batches(entries)
    parts = [f"Added {len(take)} sample{'s' if len(take) != 1 else ''}"]
    if skipped_dup:
        parts.append(f"{len(skipped_dup)} duplicate{'s' if len(skipped_dup) != 1 else ''} skipped")
    if refused:
        parts.append(f"{len(refused)} row{'s' if len(refused) != 1 else ''} without a usable structure or value")
    return {"batch": entry, "added": len(take), "added_rows": [table.lines[i] for i in take],
            "skipped": {"duplicates": skipped_dup, "refused": refused}, "message": "; ".join(parts) + "."}


def _sample_rows(prep: Prepared, take: list[int], bid: str, when: str, origin: str) -> pd.DataFrame:
    q = prep.q.iloc[take].reset_index(drop=True).copy()
    q["paper_group"] = f"own:{bid}"
    lines = [prep.table.lines[i] for i in take]
    out = pd.DataFrame({"own_id": [f"{bid}:{r}" for r in lines], "batch": bid, "row": lines, "added_at": when,
                        "origin": origin, "messages": [" | ".join(prep.msgs[i]) for i in take]})
    out = pd.concat([out, q], axis=1)
    for t in KEPT_AS_GIVEN:
        out[t] = prep.given[t].iloc[take].to_numpy() if t in prep.given else ""
    out["Year"] = [(lambda x: None if x is None or not float(x).is_integer() else int(x))(_num(v)) for v in
                   (prep.given["Year"].iloc[take] if "Year" in prep.given else [""] * len(take))]
    out["IE"] = prep.ie[take]
    out["IP"] = scale.ip_of(out["IE"].to_numpy(float))
    for t in TARGET_KEYS:
        out[f"given_{t}"] = prep.given[t].iloc[take].to_numpy() if t in prep.given else ""
    return conform(out)


# =============================================================================================== the store
def store_dir() -> pathlib.Path:
    return config.data_dir() / "own"


def samples_path() -> pathlib.Path:
    return store_dir() / "samples.parquet"


def batches_path() -> pathlib.Path:
    return store_dir() / "batches.json"


_SCHEMA: dict = {}


def schema() -> dict:
    """column -> "str" | "float" | "bool" | "int" | "Int64" of samples.parquet (the query columns from
    predict.build_queries itself, so they follow it)."""
    if not _SCHEMA:
        from .modeling import predict
        q, _ = predict.build_queries([{}])
        s = {"own_id": "str", "batch": "str", "row": "int", "added_at": "str", "origin": "str", "messages": "str"}
        for c in q.columns:
            dt = q[c].dtype
            s[c] = "bool" if pd.api.types.is_bool_dtype(dt) else "float" if pd.api.types.is_numeric_dtype(dt) else "str"
        for t in KEPT_AS_GIVEN:
            s[t] = "str"
        s.update({"Year": "Int64", "IE": "float", "IP": "float"})
        for t in TARGET_KEYS:
            s[f"given_{t}"] = "str"
        _SCHEMA.update(s)
    return dict(_SCHEMA)


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """The frame with every column of schema() in its type (missing ones added, empty or NaN); other columns kept
    after them."""
    sch = schema()
    n = len(df)
    out = {}
    for c, kind in sch.items():
        s = df[c] if c in df.columns else pd.Series([None] * n, index=df.index, dtype=object)
        if kind == "str":
            s = s.astype(object).where(s.notna(), "").map(str).astype(str)
        elif kind == "float":
            s = pd.to_numeric(s, errors="coerce").astype("float64")
        elif kind == "bool":
            s = s.astype(object).where(s.notna(), False).map(bool).astype(bool)
        elif kind == "int":
            s = pd.to_numeric(s, errors="coerce").fillna(0).astype("int64")
        else:
            s = pd.to_numeric(s, errors="coerce").astype("Int64")
        out[c] = s
    res = pd.DataFrame(out, index=df.index)
    extra = [c for c in df.columns if c not in sch]
    if extra:
        res = pd.concat([res, df[extra]], axis=1)
    return res.reset_index(drop=True)


def empty() -> pd.DataFrame:
    return conform(pd.DataFrame())


def samples() -> pd.DataFrame:
    """Every stored sample (an empty frame when there is no store or it is damaged)."""
    p = samples_path()
    if not p.exists():
        return empty()
    try:
        return conform(pd.read_parquet(p))
    except Exception:                                   # noqa: BLE001 - damaged: read as empty, kept at the next write
        return empty()


def _keep_damaged(p: pathlib.Path, readable) -> None:
    if p.exists() and not readable(p):
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        try:
            os.replace(p, p.with_name(f"{p.stem}.damaged-{stamp}{p.suffix}"))
        except OSError:
            pass


def _parquet_ok(p) -> bool:
    try:
        pd.read_parquet(p)
        return True
    except Exception:                                   # noqa: BLE001
        return False


def _json_ok(p) -> bool:
    return _batches_raw(p) is not None


def _atomic(p: pathlib.Path, write) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def _write_samples(df: pd.DataFrame) -> None:
    p = samples_path()
    with _LOCK:
        _keep_damaged(p, _parquet_ok)
        _atomic(p, lambda t: conform(df).to_parquet(t, index=False))


def _batches_raw(p):
    try:
        obj = json.loads(pathlib.Path(p).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    items = obj.get("batches") if isinstance(obj, dict) else None
    return items if isinstance(items, list) else None


def _read_batches() -> list[dict]:
    items = _batches_raw(batches_path()) or []
    return [b for b in items if isinstance(b, dict) and isinstance(b.get("id"), str)]


def _write_batches(items: list[dict]) -> None:
    p = batches_path()
    with _LOCK:
        _keep_damaged(p, _json_ok)
        text = json.dumps({"format": FORMAT, "batches": items}, indent=2, ensure_ascii=False)
        _atomic(p, lambda t: t.write_text(text, encoding="utf-8"))


def batches() -> list[dict]:
    """The imports, newest first, each with `stored`: its rows in the store now. Rows of a batch the list does not
    name (a file written by hand or half a write) appear as a batch "(no record)"."""
    df = samples()
    counts = df["batch"].value_counts().to_dict() if len(df) else {}
    out = []
    for b in _read_batches():
        out.append({**b, "stored": int(counts.pop(b["id"], 0))})
    for bid, n in counts.items():
        out.append({"id": bid, "label": "(no record)", "file": "", "added_at": "", "rows": int(n), "stored": int(n)})
    return sorted(out, key=lambda b: str(b.get("added_at") or ""), reverse=True)


VIEW = ["own_id", "row", "IUPAC", "isomeric_SMILES", "BaseMaterial", "Alloy", "AggressiveComponent", "medium_family",
        "medium_conc_M", "conc_value", "conc_unit", "conc_mM", "Temperatue_Celsius", "duration_h", "pH", "Method",
        "IE", "IP", "DOI", "Year", "locator", "messages"]


def rows(batch: str | None = None, offset: int = 0, limit: int = 100) -> dict:
    """A page of the stored samples (of one batch), in ExCorr 2.0 column names: {"total", "offset", "limit",
    "columns", "rows"}."""
    from .data import py
    df = samples()
    if batch:
        df = df[df["batch"] == batch]
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    part = df.iloc[offset:offset + limit]
    return {"total": int(len(df)), "offset": offset, "limit": limit, "columns": VIEW,
            "rows": [{c: py(r[c]) for c in VIEW} for r in part.to_dict("records")]}


def remove_batch(batch_id: str) -> int:
    """Remove a batch and its samples; the number of samples removed (0 and no batch: KeyError)."""
    with _LOCK:
        entries = _read_batches()
        df = samples()
        n = int((df["batch"] == batch_id).sum()) if len(df) else 0
        keep = [b for b in entries if b.get("id") != batch_id]
        if n == 0 and len(keep) == len(entries):
            raise KeyError(batch_id)
        if n:
            _write_samples(df[df["batch"] != batch_id])
        if len(keep) != len(entries):
            _write_batches(keep)
    return n


EXPORT = ["own_id", "isomeric_SMILES", "inchikey", "inchikey_skeleton", "IUPAC", "CAS", "BaseMaterial", "Alloy",
          "alloy_family", "material_composition", "AggressiveComponent", "medium_family", "medium_conc_M",
          "conc_value", "conc_unit", "conc_mM", "conc_ppm", "Temperatue_Celsius", "duration_h", "pH", "Method",
          "other_condition", "IE", "DOI", "Year", "locator", "batch", "row", "added_at", "origin", "messages"]


def export(path) -> pathlib.Path:
    """Every stored sample as CSV or Excel (by the ending) in ExCorr 2.0 column names, with the batch's label and
    file; text cells that a spreadsheet would run as a formula get a leading '."""
    from .prediction import _no_formula
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_absolute():
        raise ValueError("Give the full path of the file (choose it in the dialog).")
    df = samples()
    if not len(df):
        raise ValueError("There are no samples to export yet.")
    out = df[EXPORT].copy()
    info = {b["id"]: b for b in batches()}
    out.insert(out.columns.get_loc("batch") + 1, "batch_label", [info.get(b, {}).get("label", "") for b in out["batch"]])
    out.insert(out.columns.get_loc("batch_label") + 1, "file", [info.get(b, {}).get("file", "") for b in out["batch"]])
    for c in out.columns:
        if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].map(_no_formula)
    if p.suffix.lower() == ".xlsx":
        out.to_excel(p, index=False)
    else:
        if p.suffix.lower() != ".csv":
            p = p.with_suffix(".csv")
        out.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def state() -> dict:
    df = samples()
    return {"folder": str(store_dir()), "samples": int(len(df)), "batches": len(batches()),
            "targets": target_list(), "groups": [{"key": k, "label": lab} for k, lab in GROUPS],
            "limits": {"bytes": MAX_BYTES, "rows": MAX_ROWS, "columns": MAX_COLUMNS, "preview": PREVIEW_ROWS},
            "rule": DUPLICATE_RULE}


# =============================================================================================== tables in memory
class Tables:
    """Tables read for the page, kept in memory under a token for check and add (the file is read once): at most
    `size` tables, each for `ttl` seconds after its last use."""

    def __init__(self, size: int = 4, ttl: float = 3 * 3600):
        self.size, self.ttl = size, ttl
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def put(self, table: Table) -> str:
        token = secrets.token_urlsafe(12)
        with self._lock:
            self._d[token] = [table, time.monotonic(), {}]
            while len(self._d) > self.size:
                self._d.popitem(last=False)
        return token

    def get(self, token: str):
        """(table, cache dict) or None when unknown or expired."""
        with self._lock:
            hit = self._d.get(str(token or ""))
            if hit is None:
                return None
            if time.monotonic() - hit[1] > self.ttl:
                del self._d[token]
                return None
            hit[1] = time.monotonic()
            self._d.move_to_end(token)
            return hit[0], hit[2]

    def drop(self, token: str) -> None:
        with self._lock:
            self._d.pop(str(token or ""), None)
