"""The user's own samples (the page "Your data"): tables of measurements read from a file, their columns assigned to
columns of ExCorr 2.0, checked, harmonised as the prediction harmonises a query, and stored on this computer in a
store of their own. Nothing here writes to the release table of ExCorr 2.0 or next to it, and nothing goes over the
network. The functions take and return plain Python and pandas objects, so that later stages (retraining with the
own samples, campaigns, agent tools) can call them without a web request; routes_own.py only wraps them.

Reading a file
    read_table(path, sheet=None, header_row=None) -> Table
                                               CSV (comma, semicolon or tab; by its byte order mark UTF-8 or UTF-16,
                                               UTF-16 without one, else UTF-8, else Windows-1252), .tsv, .txt, Excel
                                               (.xlsx, .xlsm; one sheet, the first visible by default, Table.sheets
                                               lists them) and .parquet. The column names come from the first row
                                               with at least two filled cells and a row below it (a title above is
                                               skipped), or from the row header_row of the file (Table.header_row says
                                               which). Every cell as text, the column names as in the file
                                               (duplicates and empty names kept: columns are addressed by position).
                                               At most MAX_BYTES (50 MB), MAX_ROWS (20,000 rows) and MAX_COLUMNS (500)
Assigning columns
    TARGETS, target_list()                     the columns of ExCorr 2.0 a measurement can fill, with a description
    propose(table, release=None) -> dict       the automatic assignment: per column "name" (the header names the
                                               column), "guess" (a similar header or the content) or none, each with
                                               its reason in words; one target per column and one column per target.
                                               A unit in the header decides before the words ("Inhibitor (mM)" is a
                                               concentration, "Conc. HCl (M)" the medium strength); a unit not
                                               understood for the target makes the match a guess. Temperatures in K
                                               or °F and times in min, s, d or weeks are converted (TEMP_UNITS,
                                               TIME_UNITS); the check lists every conversion. Two or more columns
                                               with a value of one method each ("IE EIS (%)", "IE WL (%)") are not
                                               assigned: one row holds one value
Numbers
    "92,5" is read as 92.5; "1,000" (1 to 3 digits, a comma, three digits) is ambiguous and read as the other values
    of its column read (a decimal comma or a decimal point elsewhere; else the other numbers of the file; else a
    decimal comma); the check lists such values with their rows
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
    export(path) -> path (to exactly that path, .csv or .xlsx, other endings refused; ExCorr 2.0 column names, with
    the spreadsheet formula guard)
Sending (to CONTACT_EMAIL, through the user's own mail program: mailer.py)
    prepare_send(batch_ids=None, anonymous=False) -> dict   the usable samples as .xlsx in outbox_dir() (the 20
                      newest kept) and what the page shows before the mail is opened; outbox(), outbox_file(name),
                      delete_outbox(name). Nothing is sent from here.
Written atomically (a temporary file renamed) under a lock; a missing file reads as empty. A file that cannot be
read at the moment (another program holds it) is read again READ_TRIES times, then StoreUnavailable (an OSError; the
routes answer 503 "cannot be read at the moment: nothing was changed"): it is never taken for empty. Only a file
that reads but does not parse is damaged: it reads as empty and is kept as samples.damaged-<time>.parquet
(batches.damaged-<time>.json) before the next write; entries of batches.json that cannot be used are kept in such a
copy before a write drops them. state()["kept"] lists the copies, and the page says so.
Tables in memory (Tables): at most 4 tables and CACHE_CELLS (5 million) cells together, the newest always kept.

DUPLICATE RULE (dup_keys, one place): two rows describe the same experiment when they agree in
    the compound (inchikey_skeleton: first InChIKey block of the largest fragment, as the release's column; for a
    structure without an InChIKey its canonical SMILES),
    the base metal, the medium family, the medium's molarity, the inhibitor concentration (mM; else ppm),
    the temperature, the duration and the method,
where numbers count as equal after rounding to 3 significant figures, texts are compared without case, and a value
missing on both sides counts as equal. With the same value (IE within IE_TOLERANCE = 0.5 percentage points) the row
is a duplicate; with another value it is a repeat under the same conditions (a new measurement: reported, added).
Checked inside the file (against earlier rows), against the own store and against every row of the loaded release.
Known limit: a structure without an InChIKey (some metal complexes written with dative bonds) is compared by its
canonical SMILES, which can differ from the release's spelling of the same complex: such a row is then not found as
a duplicate of its release row.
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
HEADER_SEARCH = 20           # rows (not empty) searched for the row with the column names
CACHE_CELLS = 5_000_000      # cells of the tables kept in memory for the page together (Tables; the newest is kept)
READ_TRIES, READ_WAIT = 5, 0.1   # a store file another program holds: read again after 0.1, 0.2, ... s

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
# units of a header, as _ukey writes them (lower case, no blanks, no dot at the end: "min." -> "min")
TIME_UNITS = {"h": 1.0, "hr": 1.0, "hrs": 1.0, "hour": 1.0, "hours": 1.0, "std": 1.0, "stunde": 1.0, "stunden": 1.0,
              "min": 1 / 60, "mins": 1 / 60, "minute": 1 / 60, "minutes": 1 / 60, "minuten": 1 / 60,
              "s": 1 / 3600, "sec": 1 / 3600, "secs": 1 / 3600, "second": 1 / 3600, "seconds": 1 / 3600,
              "sekunden": 1 / 3600,
              "d": 24.0, "day": 24.0, "days": 24.0, "tag": 24.0, "tage": 24.0,
              "w": 168.0, "wk": 168.0, "wks": 168.0, "week": 168.0, "weeks": 168.0, "woche": 168.0, "wochen": 168.0}
TEMP_UNITS = {"c": "C", "°c": "C", "degc": "C", "deg.c": "C", "celsius": "C", "oc": "C",
              "k": "K", "°k": "K", "degk": "K", "kelvin": "K",
              "f": "F", "°f": "F", "degf": "F", "deg.f": "F", "fahrenheit": "F"}
PERCENT_UNITS = {"%", "pct", "percent", "prozent"}
MOLAR_UNITS = {"m", "mol/l", "mol/dm3", "mol/dm³", "moll-1", "mol·l-1", "mol.l-1", "moldm-3", "mol/liter"}
MILLIMOLAR_UNITS = {"mm", "mmol/l", "mmol/dm3", "mmoll-1", "mmol·l-1", "mmol.l-1"}
# columns of text: a unit of measurement in their header means the header is not about them ("Measurement (%)")
TEXT_TARGETS = {"isomeric_SMILES", "IUPAC", "CAS", "BaseMaterial", "Alloy", "AggressiveComponent", "medium_family",
                "Method", "DOI", "locator", "other_condition", "conc_unit"}
NUMERIC_TARGETS = ("IE", "Temperatue_Celsius", "duration_h", "pH", "medium_conc_M", "conc_mM", "conc_value", "Year")
# words of a header about the strength of the medium ("Conc. HCl (M)", "concentration of NaCl", "acid concentration")
CONC_WORDS = {"c", "conc", "concentration", "konz", "konzentration", "strength", "molarity", "molarität"}
FILLER_WORDS = {"of", "the", "in", "der", "des", "von", "the"}
MEDIUM_WORDS = {"acid", "säure", "saure", "electrolyte", "elektrolyt", "medium", "media", "salt", "solution",
                "lösung", "losung", "brine"}
# words of a header that name a method ("IE EIS (%)", "IE WL (%)"): several such value columns are not assigned
METHOD_WORDS = {"eis", "pdp", "wl", "lpr", "efm", "tafel", "impedance", "polarization", "polarisation", "gravimetric",
                "gasometric", "weight loss", "mass loss", "hydrogen evolution", "potentiodynamic", "weightloss"}
VALUE_WORDS = re.compile(r"eff|^ie\b|\bie\b|η|\beta\b|inhib|wirk|schutz|protect")
DOI_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.\d{4,9}/\S+$", re.I)
CAS_RE = re.compile(r"^\d{2,7}-\d{2}-\d$")
SMILES_CHARS = re.compile(r"^[A-Za-z0-9@+\-\[\]()=#$/\\%.:*~]+$")
_LOCK = threading.RLock()


# =============================================================================================== reading a file
class Table:
    """A table as read from a file: `columns` the names as in the file (text; may repeat or be empty), `frame` the
    cells as text with the column positions 0..n-1 as its columns, `lines` the row number of each data row in the
    file (CSV: the line where the row starts; Excel: the sheet's row number), `header_row` the row of the file the
    column names were taken from (None for parquet)."""

    def __init__(self, columns, frame: pd.DataFrame, lines, file="", sheet=None, sheets=(), header_row=None):
        self.columns = [str(c) for c in columns]
        self.frame = frame
        self.lines = [int(x) for x in lines]
        self.file, self.sheet, self.sheets = file, sheet, list(sheets)
        self.header_row = header_row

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


def _header_index(filled) -> int:
    """Position (among the rows that are not empty) of the row with the column names: the first row in which at
    least two cells are filled and below which another row follows (so a title in one merged cell above the table
    is skipped); the first row when no row of the first HEADER_SEARCH is like that (a table of one column)."""
    for i in range(min(len(filled) - 1, HEADER_SEARCH)):
        if sum(1 for c in filled[i][1] if c) >= 2:
            return i
    return 0


def _build(raw_rows, file, sheet=None, sheets=(), header_row=None, numbered=True) -> Table:
    """Table from rows of cells (lists) with their row numbers. The header is the row header_row of the file when
    given, else found by _header_index; rows above it are not read, empty rows are dropped, short rows padded;
    columns without a name and without any value are dropped. numbered=False (parquet): the header is no row."""
    filled, seen = [], set()
    for line, cells in raw_rows:
        seen.add(line)
        cells = [_cell(c) for c in cells]
        if any(cells):
            filled.append((line, cells))
    if not filled:
        raise ValueError("The file holds no table (it is empty).")
    if header_row is not None and numbered:
        at = next((i for i, (line, _) in enumerate(filled) if line == header_row), None)
        if at is None:
            raise ValueError(f"Row {header_row} of the file is empty: give the row with the column names."
                             if header_row in seen else f"The file has no row {header_row} with values.")
    else:
        at = _header_index(filled) if numbered else 0
    header = filled[at][1]
    body = [c for _, c in filled[at + 1:]]
    lines = [line for line, _ in filled[at + 1:]]
    if len(body) > MAX_ROWS:
        raise ValueError(f"The table has more than {MAX_ROWS:,} rows; at most {MAX_ROWS:,} are read at once. "
                         "Split it into several files.")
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
    return Table(header, frame, lines, file=file, sheet=sheet, sheets=sheets,
                 header_row=filled[at][0] if numbered else None)


def _decode(raw: bytes) -> str:
    """The text of a file: by its byte order mark (UTF-8, UTF-16 LE or BE), as UTF-16 when it holds NUL bytes (Excel's
    "Unicode Text" without a mark), else UTF-8, else Windows-1252 (CSV saved by a German Excel: "°C", "µM")."""
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw[3:].decode("utf-8")
        except UnicodeDecodeError:
            return raw[3:].decode("cp1252", errors="replace")
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace")
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    head = raw[:4096]
    if b"\x00" in head:
        odd, even = head[1::2].count(0), head[0::2].count(0)        # "A\0" (LE): the NULs at odd positions
        enc = "utf-16-le" if odd >= even else "utf-16-be"
        return raw[:len(raw) - len(raw) % 2].decode(enc, errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _delimiter(text: str, suffix: str) -> str:
    """The delimiter that splits most of the first lines into the same number (2 or more) of fields; a title line
    above the table does not decide it. Ties: csv.Sniffer's choice, then ";", tab, ","."""
    if suffix == ".tsv":
        return "\t"
    try:
        sniffed = csv.Sniffer().sniff(text[:20000], delimiters=",;\t").delimiter
    except csv.Error:
        sniffed = None
    lines = [x for x in text[:200000].splitlines() if x.strip()][:60]
    order = ([sniffed] if sniffed else []) + [d for d in (";", "\t", ",") if d != sniffed]
    best, best_score = None, 0
    for d in order:
        widths = []
        for x in lines:
            try:
                widths.append(len(next(csv.reader([x], delimiter=d))))
            except (csv.Error, StopIteration):
                widths.append(0)
        many = [w for w in widths if w >= 2]
        score = max((many.count(w) for w in set(many)), default=0)
        if score > best_score:
            best, best_score = d, score
    return best or sniffed or ","


def read_table(path, sheet: str | None = None, header_row: int | None = None) -> Table:
    """The table of a file (see the module docstring); ValueError with the reason in words. header_row: the row of
    the file (1-based) with the column names; None finds it (_header_index)."""
    if header_row is not None:
        try:
            header_row = int(header_row)
        except (TypeError, ValueError):
            raise ValueError("The row with the column names must be a whole number.") from None
        if header_row < 1:
            raise ValueError("The row with the column names must be 1 or more.")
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
        return _read_excel(p, sheet, header_row)
    if suffix == ".parquet":
        df = pd.read_parquet(p)
        if len(df) > MAX_ROWS:
            raise ValueError(f"The table has {len(df):,} rows; at most {MAX_ROWS:,} are read at once.")
        rows = [(0, list(df.columns))] + [(i + 2, list(r)) for i, r in enumerate(df.itertuples(index=False))]
        return _build(rows, p.name, numbered=False)
    text = _decode(p.read_bytes())
    if not text.strip():
        raise ValueError("The file holds no table (it is empty).")
    reader = csv.reader(io.StringIO(text), delimiter=_delimiter(text, suffix))
    rows, filled, line = [], 0, 1
    stop = _read_limit(header_row)
    try:
        for cells in reader:
            rows.append((line, cells))                  # the row number where the row starts
            line = reader.line_num + 1
            if any(x.strip() for x in cells):
                filled += 1
                if filled > stop:                       # _build says so
                    break
    except csv.Error as e:
        raise ValueError(f"The file cannot be read as a table ({e}).") from None
    return _build(rows, p.name, header_row=header_row)


def _read_limit(header_row) -> int:
    """Rows that are not empty read at most: enough for the rows above the header, the header and one row more
    than MAX_ROWS (so that _build can say the table is too long)."""
    return MAX_ROWS + 2 + max(HEADER_SEARCH, header_row or 0)


def _read_excel(p: pathlib.Path, sheet, header_row=None) -> Table:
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
        visible = [w.title for w in wb.worksheets if getattr(w, "sheet_state", "visible") == "visible"]
        name = sheet if sheet else (visible or names)[0]          # a hidden sheet is not the default
        if name not in names:
            raise ValueError(f"The Excel file has no sheet {name!r}; it has {', '.join(names)}.")
        ws = wb[name]
        rows, filled, stop = [], 0, _read_limit(header_row)
        for k, values in enumerate(ws.iter_rows(values_only=True), start=1):
            rows.append((k, list(values)))
            if any(v is not None and str(v).strip() for v in values):
                filled += 1
                if filled > stop:
                    break
        return _build(rows, p.name, sheet=name, sheets=names, header_row=header_row)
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
    k = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(unit)).lower()).replace("º", "°").replace("μ", "µ")
    return k.rstrip(".") if len(k) > 1 else k


def _unit_kind(unit: str) -> str:
    """What a unit of a header measures: "" (none), "time", "temp", "percent", "mM", "molar", "conc" (another
    concentration unit: ppm, mg/L, wt%) or "unknown"."""
    k = _ukey(unit)
    if not k:
        return ""
    if k in TIME_UNITS:
        return "time"
    if k in TEMP_UNITS:
        return "temp"
    if k in PERCENT_UNITS:
        return "percent"
    if k in MILLIMOLAR_UNITS:
        return "mM"
    if k in MOLAR_UNITS:
        return "molar"
    return "conc" if _known_unit(unit) else "unknown"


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


def _not_understood(unit: str, what: str) -> str:
    return f"the unit {unit!r} in the header is not understood ({what})"


def _resolve(alias_target: str, unit: str) -> tuple[str | None, str, bool]:
    """(target, note, sure) of an alias group with this header unit: the unit decides before the name ("Inhibitor
    (mM)" is a concentration, "Measurement (%)" no method); sure is False when the unit is not understood for the
    target (then the assignment is at most a guess, the note says why). target None: the header is not about it."""
    k = _unit_kind(unit)
    u = _ukey(unit)
    if alias_target == "T":
        if k == "time":
            return _resolve("duration_h", unit)
        if k == "temp":
            return _resolve("Temperatue_Celsius", unit)
        if not k:
            return None, "", False
        return "Temperatue_Celsius", _not_understood(unit, "a temperature is read in °C"), False
    if alias_target in ("CONC", "conc_mM"):
        if k == "mM":
            return "conc_mM", "unit mM in the header", True
        if k in ("molar", "conc", "percent"):
            return "conc_value", f"unit {unit} in the header (used when no unit column is assigned)", True
        if not k:
            return ("conc_value" if alias_target == "CONC" else "conc_mM"), "", True
        return "conc_value", _not_understood(unit, "for a concentration"), False
    if alias_target == "duration_h":
        if not k:
            return alias_target, "", True
        if k == "time":
            note = "" if TIME_UNITS[u] == 1.0 else f"unit {unit} in the header: converted to hours"
            return alias_target, note, True
        return alias_target, _not_understood(unit, "a time is read in hours"), False
    if alias_target == "Temperatue_Celsius":
        if not k:
            return alias_target, "", True
        if k == "temp":
            return alias_target, ("" if TEMP_UNITS[u] == "C" else f"unit {unit} in the header: converted to °C"), True
        return alias_target, _not_understood(unit, "a temperature is read in °C"), False
    if alias_target == "IE":
        if not k or k == "percent":
            return alias_target, "", True
        return alias_target, _not_understood(unit, "IE is read in percent"), False
    if alias_target == "medium_conc_M":
        if not k or k == "molar":
            return alias_target, "", True
        return alias_target, (f"the medium strength is read in M; the unit {unit!r} in the header is not a molarity "
                              "(convert the values to M in the file, or assign the medium as printed)"), False
    if alias_target in TEXT_TARGETS and k and k != "unknown":
        if alias_target == "IUPAC" and k in ("mM", "molar", "conc"):         # "Inhibitor (mM)": its concentration
            t, _, sure = _resolve("CONC", unit)
            return t, f"the header names the inhibitor with the concentration unit {unit}", sure
        if alias_target in ("AggressiveComponent", "medium_family") and k in ("molar", "mM", "conc", "percent"):
            t, note, sure = _resolve("medium_conc_M", unit)                  # "Medium (M)": its strength
            return t, note or f"the header names the medium with the unit {unit}: its strength", sure
        return None, "", False                                               # "Measurement (%)": no method
    return alias_target, "", True


def _medium_strength(base: str) -> bool:
    """Whether a header (normalised) speaks of the concentration of a medium or an electrolyte: a word for a
    concentration and, besides it, only words for a medium or the name of one (HCl, NaCl, H2SO4)."""
    from .modeling.paper import harmonize
    words = base.split()
    if not any(w in CONC_WORDS for w in words):
        return False
    rest = [w for w in words if w not in CONC_WORDS and w not in FILLER_WORDS]
    if not rest:
        return False
    if all(w in MEDIUM_WORDS for w in rest):
        return True
    return harmonize.medium_parse(" ".join(rest))[0] not in ("", "other")


def _medium_named(text: str) -> bool:
    from .modeling.paper import harmonize
    return harmonize.medium_parse(_norm(text))[0] not in ("", "other")


def _name_candidates(h) -> list[tuple]:
    """(target, score, reason) from the header alone."""
    base, unit = split_header(h)
    if unit and _unit_kind(unit) == "unknown" and _medium_named(unit):     # "c(H2SO4)": a medium, not a unit
        base, unit = _norm(f"{base} {unit}"), ""
    if not base:
        return []
    shown = str(h).strip()
    out = []
    note_of = lambda n: f"; {n}" if n else ""                             # noqa: E731
    if base in _KEY_OF:
        t = _KEY_OF[base]
        t2, note, sure = _resolve(t, unit)
        if t2 is not None:
            out.append((t2, 101 if sure else GUESS,
                        f"the header {shown!r} is the ExCorr 2.0 column {t}{note_of(note)}"))
            return out
    if base in _ALIAS_OF:
        t, note, sure = _resolve(_ALIAS_OF[base], unit)
        if t is not None:
            out.append((t, 100 if sure else GUESS,
                        f"the header {shown!r} is a usual name for {LABELS[t]}{note_of(note)}"))
            return out
        if _ALIAS_OF[base] == "T" and not unit:   # "T" without a unit: most often the temperature
            out.append(("Temperatue_Celsius", 80, f"the header {shown!r} is most often the temperature"))
            return out
    if _medium_strength(base):                    # "Conc. HCl (M)": the strength of the medium, not the inhibitor's
        t, note, sure = _resolve("medium_conc_M", unit)
        if t is not None:
            sure = sure and _unit_kind(unit) == "molar"
            why = f"the header {shown!r} names the concentration of the medium"
            if not unit:
                note = "no unit in the header: the medium strength is read in M"
            out.append((t, 100 if sure else GUESS, why + note_of(note)))
        return out
    words = f" {base} "
    best = {}
    for alias, t in _ALIAS_OF.items():
        if len(alias) >= 4 and f" {alias} " in words:
            t2, note, _ = _resolve(t, unit)
            if t2 is None:
                continue
            score = 70 + min(len(alias), 20) / 4
            if score > best.get(t2, (0,))[0]:
                best[t2] = (score, f"the header {shown!r} contains {alias!r}, a name for {LABELS[t2]}{note_of(note)}")
    for t, (score, why) in best.items():
        out.append((t, score, why))
    if not out:
        names = list(_ALIAS_OF) + list(_KEY_OF)
        close = difflib.get_close_matches(base, names, n=1, cutoff=0.8)
        if close:
            t = _KEY_OF.get(close[0]) or _ALIAS_OF[close[0]]
            t2, note, _ = _resolve(t, unit)
            if t2 is not None:
                ratio = difflib.SequenceMatcher(None, base, close[0]).ratio()
                out.append((t2, 60 + 10 * ratio, f"the header {shown!r} is similar to {close[0]!r}, a name for "
                                                 f"{LABELS[t2]}{note_of(note)}"))
    return out


GUESS = 75                   # score of a header match the unit makes uncertain (a guess, yellow on the page)


def _method_value(header) -> bool:
    """Whether a header names a value of one method ("IE EIS (%)", "IE WL (%)", "η (PDP)")."""
    base, unit = split_header(header)
    text = f" {_norm(f'{base} {unit}')} "
    return bool(VALUE_WORDS.search(base)) and any(f" {w} " in text for w in METHOD_WORDS)


def value_columns(table: Table) -> list[int]:
    """The columns that each hold the value of one method; two or more are not assigned automatically (one row of
    ExCorr 2.0 holds one value: the file is imported once per method)."""
    cols = [j for j, h in enumerate(table.columns) if _method_value(h)]
    return cols if len(cols) >= 2 else []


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
    several = value_columns(table)
    cands = []
    for j, h in enumerate(table.columns):
        named = _name_candidates(h)
        values = [v for v in table.frame[j].head(400) if v][:40] if len(table) else []
        content = _content_candidates(values, h, voc)
        if any(t == "isomeric_SMILES" and s >= 90 for t, s, _ in content):     # names are no SMILES
            named = [c for c in named if c[0] != "IUPAC"]
        for t, s, why in named + content:
            if j in several and t in ("IE", "Method"):                         # one value per row: the user picks
                continue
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
        if not why and j in several:
            why = (f"one of {len(several)} columns with a value of one method each: one row holds one value, so "
                   "assign one of them (and import the file once per method)")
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
    """Values of a temperature or time column converted by the unit in its header (K, °F; min, s, d, weeks), and a
    note that lists the conversions ("time (h): ... 60 min read as 1 h (20 rows)")."""
    unit = split_header(header)[1]
    u = _ukey(unit)
    if target == "Temperatue_Celsius" and TEMP_UNITS.get(u, "C") != "C":
        f = (lambda x: x - 273.15) if TEMP_UNITS[u] == "K" else (lambda x: (x - 32) * 5 / 9)
        to = "°C"
    elif target == "duration_h" and TIME_UNITS.get(u, 1.0) != 1.0:
        factor = TIME_UNITS[u]
        f = lambda x: x * factor                                          # noqa: E731
        to = "h"
    else:
        return values, ""
    done: dict = {}

    def one(v):
        x = _num(v) if v else None
        if x is None:
            return v
        y = f"{f(x):.6g}"
        d = done.setdefault(v, [y, 0])
        d[1] += 1
        return y
    conv = values.map(one)
    if not done:
        return conv, ""
    top = sorted(done.items(), key=lambda kv: -kv[1][1])
    parts = [f"{v} {unit} read as {y} {to} ({n} row{'s' if n != 1 else ''})" for v, (y, n) in top[:5]]
    more = len(top) - 5
    return conv, (f"{LABELS[target]}: the header {header!r} gives the unit {unit}, converted to "
                  f"{'°C' if to == '°C' else 'hours'}: " + ", ".join(parts) +
                  (f" and {more} other value{'s' if more != 1 else ''}" if more > 0 else ""))


# a number at the start of a cell: sign, digits with "," or "." between them, the rest (a unit, %)
_NUMTOK = re.compile(r"^(\s*[-+−]?)(\d+(?:[.,]\d+)*)(.*)$", re.S)


def _numtok(v: str):
    """(kind, sign, number, rest) of a cell that starts with a number, or None. kind: "plain" (digits only),
    "point" (one decimal point), "comma" (decimal comma, not three digits after it), "ambiguous" (1 to 3 digits, a
    comma, exactly three digits: "1,000", "12,500"), "thousands" ("1,000.5", "1,000,000"), "grouped_comma"
    ("1.000,5")."""
    m = _NUMTOK.match(v) if v else None
    if not m:
        return None
    sign, tok, rest = m.groups()
    if "," not in tok:
        dots = tok.count(".")
        kind = "plain" if not dots else "point" if dots == 1 else None
    elif re.fullmatch(r"[1-9]\d{0,2},\d{3}", tok):
        kind = "ambiguous"
    elif re.fullmatch(r"\d+,\d+", tok):
        kind = "comma"
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok):
        kind = "thousands"
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", tok):
        kind = "grouped_comma"
    else:
        kind = None
    return None if kind is None else (kind, sign, tok, rest)


def _rewrite(tokv, decimal_comma: bool) -> str:
    kind, sign, tok, rest = tokv
    if kind == "comma" or (kind == "ambiguous" and decimal_comma):
        tok = tok.replace(",", ".")
    elif kind in ("thousands", "ambiguous"):
        tok = tok.replace(",", "")
    elif kind == "grouped_comma":
        tok = tok.replace(".", "").replace(",", ".")
    return sign + tok + rest


def _read_commas(cols: dict, lines: list[int]) -> tuple[dict, list[str], str]:
    """The numeric columns with commas resolved: a decimal comma read as a point, a thousands separator dropped,
    and the ambiguous "1,000" read as the column reads (other values with a decimal comma or a decimal point; else
    the other numeric columns of the file; else a decimal comma). Returns (columns, hints, key of the readings)."""
    toks = {t: [_numtok(v) for v in cols[t]] for t in NUMERIC_TARGETS if t in cols}
    count = {t: {"comma": 0, "point": 0, "ambiguous": 0} for t in toks}
    for t, ks in toks.items():
        c = count[t]
        for x in ks:
            if x is None:
                continue
            if x[0] in ("comma", "grouped_comma"):
                c["comma"] += 1
            elif x[0] in ("point", "thousands"):
                c["point"] += 1
            elif x[0] == "ambiguous":
                c["ambiguous"] += 1
    all_comma = sum(c["comma"] for c in count.values())
    all_point = sum(c["point"] for c in count.values())
    out, hints, key = dict(cols), [], []
    for t, ks in toks.items():
        c = count[t]
        if not any(c.values()):
            continue
        if c["comma"] and not c["point"]:
            dec, why = True, "other values of this column use a decimal comma"
        elif c["point"] and not c["comma"]:
            dec, why = False, "other values of this column use a decimal point"
        elif all_comma and not all_point:
            dec, why = True, "other numbers of the file use a decimal comma"
        elif all_point and not all_comma:
            dec, why = False, "other numbers of the file use a decimal point"
        else:
            dec, why = True, "nothing else in the file decides it"
        vals = cols[t].tolist()
        out[t] = pd.Series([v if x is None else _rewrite(x, dec) for v, x in zip(vals, ks)], dtype=object)
        key.append(f"{t}:{int(dec)}")
        amb = [i for i, x in enumerate(ks) if x is not None and x[0] == "ambiguous"]
        if amb:
            shown = []
            for i in amb[:5]:
                x = _num(out[t].iat[i])
                shown.append(f"{vals[i]} as {x:g} (row {lines[i]})" if x is not None else f"{vals[i]} (row {lines[i]})")
            n = len(amb)
            hints.append(f"{LABELS[t]}: {n} value{'s' if n != 1 else ''} with a comma followed by three digits, read "
                         f"with {'a decimal comma' if dec else 'the comma as a thousands separator'} ({why}): "
                         + "; ".join(shown) + (f"; and {n - 5} more" if n > 5 else "") + ".")
    return out, hints, "|".join(key)


def _release_key(release, given=None):
    """What identifies the release table in the cache of harmonised rows: the dataset's sha256 (given by the
    routes), else the build or sha256 in the frame's attrs, "none" without a release; None: the frame itself (the
    cache then keeps a reference to it, so the key cannot point at another table)."""
    if given:
        return str(given)
    if release is None:
        return "none"
    a = getattr(release, "attrs", {}) or {}
    s = a.get("sha256") or a.get("build")
    return f"{s}:{len(release)}" if s and s != "unknown" else None



# Element symbols of metals a sample can be on: a material given as one of them alone is the base metal (the release
# holds Fe, Al, Cu, Mg, Zn, Ni, Ag, Sn, Ti, Pb, Co, In; a user's samples may be on another). Alkali and alkaline
# earth metals other than Li, Be and Mg are left out: "Cs", "Ca", "Na" in a material column are not substrates.
METAL_SYMBOLS = frozenset("""Li Be Mg Al Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Y Zr Nb Mo Ru Rh Pd Ag Cd In Sn Sb La Ce Nd
Hf Ta W Re Os Ir Pt Au Pb Bi""".split())


def _metal_symbol(text, voc=None) -> str:
    """The base metal if the material is the symbol of a metal alone, else ''. A base metal of the training rows is
    read in any case ("fe", "CU": as the page Predict reads the field material); another metal only when written as
    a symbol ("Pt", not "PT") and only if the alloy reader does not know the text as an alloy ("CS" and "cs" are
    carbon steel, not caesium; "CR" is cold-rolled, not chromium)."""
    from .modeling import predict
    t = str(text or "").strip()
    if not 0 < len(t) <= 2:
        return ""
    cap = t[:1].upper() + t[1:].lower()
    if voc and cap in voc["metals"]:
        return cap
    if t not in METAL_SYMBOLS:
        return ""
    base = predict._base_of_alloy(t, voc)[0]
    return t if base in ("", t) else ""


def _rows_word(k: int) -> str:
    return f"{k} row{'s' if k != 1 else ''}"


class Prepared:
    """A table and an assignment, harmonised (prepare): the items, the query rows q and their messages, the value
    ie (percent; NaN where none), the reason a row cannot be added ("" if it can) and the usable row positions.
    cache: a dict kept with the table; harmonised rows are reused from it while the assignment of the columns that
    build_queries reads stays the same (the page checks again after every change)."""

    def _family_from_header(self, cols: dict) -> None:
        """A column of medium strength whose header names exactly one electrolyte ("Conc. HCl (M)"), with no medium
        and no medium family column assigned: the family comes from the header (harmonize.medium_parse, the reader
        of the medium) for the rows that have a strength; noted under how values were read."""
        from .modeling.paper import harmonize
        if "medium_conc_M" not in self.mapping or "AggressiveComponent" in self.mapping or \
                "medium_family" in self.mapping:
            return
        header = self.table.columns[self.mapping["medium_conc_M"]]
        fam, _, _, mixed = harmonize.medium_parse(header)
        if fam in ("", "other") or mixed:
            return
        strength = cols["medium_conc_M"]
        cols["medium_family"] = pd.Series([fam if v else "" for v in strength], dtype=object)
        n = int(sum(1 for v in strength if v))
        if n:
            self.notes.append(f"medium family {fam} taken from the header {header!r} ({n} row{'s' if n != 1 else ''})")

    def __init__(self, table: Table, mapping: dict, release: pd.DataFrame | None, cache: dict | None = None,
                 release_key=None):
        from .modeling import predict
        self.table, self.mapping = table, check_mapping(table, mapping)
        n = len(table)
        cols = {t: table.frame[j].reset_index(drop=True) if n else pd.Series([], dtype=object)
                for t, j in self.mapping.items()}
        self.given = dict(cols)                          # as printed
        cols, self.comma_hints, readings = _read_commas(cols, table.lines)
        self.notes = []
        for t in ("Temperatue_Celsius", "duration_h"):
            if t in cols:
                cols[t], note = _convert(cols[t], t, table.columns[self.mapping[t]])
                if note:
                    self.notes.append(note)
        self._family_from_header(cols)
        header_unit = ""
        if "conc_value" in self.mapping and "conc_unit" not in self.mapping:
            unit = split_header(table.columns[self.mapping["conc_value"]])[1]
            if unit and _known_unit(unit) and _ukey(unit) not in TIME_UNITS and _ukey(unit) not in TEMP_UNITS:
                header_unit = unit
                self.notes.append(f"concentration: the unit {unit} is taken from the header "
                                  f"{table.columns[self.mapping['conc_value']]!r}")
        items, symbols = [], {}
        voc = predict.vocabulary(release) if release is not None else None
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
            sym = _metal_symbol(it.get("alloy"), voc) if "metal" not in it else ""
            if sym:                                   # a column "Material" holding Fe, Cu, Pt: the metal, no alloy
                symbols[sym] = symbols.get(sym, 0) + 1
                it["metal"] = sym
                del it["alloy"]
            items.append(it)
        for sym, k in sorted(symbols.items()):
            self.notes.append(f"material {sym!r} read as the base metal, no alloy given ({_rows_word(k)})")
        self.items = items
        self.cols = cols
        key = (_release_key(release, release_key),
               tuple(sorted((t, j) for t, j in self.mapping.items() if t in ITEM_FIELD)),
               "|".join(self.notes), readings)
        hit = cache.get("harmonised") if cache is not None else None
        if hit is not None and hit[0] == key and (key[0] is not None or hit[3] is release):
            self.q, self.msgs = hit[1], hit[2]
        else:
            self.q, self.msgs = harmonise(items, release)
            if cache is not None:
                cache["harmonised"] = (key, self.q, self.msgs, release if key[0] is None else None)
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


class _Bins:
    """Entries (in the order added) per duplicate key, found by their value: the first entry of a key whose IE lies
    within IE_TOLERANCE of a value, without going through every entry of the key (bins of IE_TOLERANCE width)."""

    def __init__(self):
        self.first: dict = {}               # key -> first entry
        self.bins: dict = {}                # (key, bin) -> [(order, value, entry)]
        self.n = 0

    def add(self, key, value: float, entry) -> None:
        self.first.setdefault(key, entry)
        if np.isfinite(value):
            self.bins.setdefault((key, math.floor(value / IE_TOLERANCE)), []).append((self.n, value, entry))
        self.n += 1

    def same(self, key, value: float):
        if not np.isfinite(value):
            return None
        b = math.floor(value / IE_TOLERANCE)
        best = None
        for bb in (b - 1, b, b + 1):
            for order, v, entry in self.bins.get((key, bb), ()):
                if _same(v, value):
                    if best is None or order < best[0]:
                        best = (order, entry)
                    break                    # later entries of this bin come after it
        return None if best is None else best[1]


def _release_bins(release: pd.DataFrame) -> _Bins:
    """The release rows in _Bins, built once per loaded table (kept for the last one, as release_index)."""
    hit = _RELEASE_INDEX.get("bins")
    if hit is not None and hit[0] is release and hit[1] == len(release):
        return hit[2]
    bins = _Bins()
    for k, items in release_index(release).items():
        for s, v in items:
            bins.add(k, v, (s, v))
    with _LOCK:
        _RELEASE_INDEX["bins"] = (release, len(release), bins)
    return bins


def _duplicates(prep: Prepared, release: pd.DataFrame | None, own_rows: pd.DataFrame) -> dict:
    """Per usable row (by position): ("duplicate" | "repeat", kind, what it matches) or absent."""
    keys = dup_keys(prep.q)
    rel = _release_bins(release) if release is not None and len(release) else _Bins()
    own_index = _Bins()
    if len(own_rows):
        ok = dup_keys(own_rows)
        ids = own_rows["own_id"].astype(str).to_numpy()
        bl = own_rows["batch"].astype(str).to_numpy()
        ie = pd.to_numeric(own_rows["IE"], errors="coerce").to_numpy(float)
        for k, i, b, v in zip(ok, ids, bl, ie):
            if k:
                own_index.add(k, float(v), (i, b, float(v)))
    seen = _Bins()
    out = {}
    lines = prep.table.lines
    for i in prep.usable:
        k, v = keys[i], prep.ie[i]
        found = None
        d = seen.same(k, v)
        if d is not None:
            found = ("duplicate", "file", {"row": lines[d], "IE": float(prep.ie[d])})
        if found is None:
            d = own_index.same(k, v)
            if d is not None:
                found = ("duplicate", "own", {"own_id": d[0], "batch": d[1], "IE": d[2]})
        if found is None:
            d = rel.same(k, v)
            if d is not None:
                found = ("duplicate", "release", {"sample_id": d[0], "IE": d[1]})
        if found is None:
            if k in seen.first:
                j = seen.first[k]
                found = ("repeat", "file", {"row": lines[j], "IE": float(prep.ie[j])})
            elif k in own_index.first:
                x = own_index.first[k]
                found = ("repeat", "own", {"own_id": x[0], "batch": x[1], "IE": x[2]})
            elif k in rel.first:
                x = rel.first[k]
                found = ("repeat", "release", {"sample_id": x[0], "IE": None if np.isnan(x[1]) else x[1]})
        if found is not None:
            out[i] = found
        if k:
            seen.add(k, float(v), i)
    return out


# =============================================================================================== check and add
def _num_hints(prep: Prepared) -> list[str]:
    hints = []
    several = value_columns(prep.table)
    if several:
        names = ", ".join(repr(prep.table.columns[j]) for j in several)
        hints.append(f"The file has {len(several)} value columns ({names}): one row can hold one value, so assign one "
                     "of them and import the file once per method.")
    hints.extend(prep.comma_hints)
    ie = prep.ie[~np.isnan(prep.ie)] if len(prep.ie) else prep.ie
    if len(ie) >= 3 and np.all((ie >= 0) & (ie <= 1)) and np.any(ie > 0):
        hints.append("All values lie between 0 and 1: are they fractions instead of percent? IE is read in percent "
                     "(multiply by 100 in the file first).")
    above = int(np.sum(ie > 100)) if len(ie) else 0
    if above:
        hints.append(f"{above} value{'s' if above > 1 else ''} above 100 %: {'they are' if above > 1 else 'it is'} "
                     "stored, but the models do not train on such samples. A value above 100 % usually means the "
                     "wrong column or unit: check it.")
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
            # "the data hold no rows on …": for a query a warning; for a sample it says the value is new to the data
            new = m.startswith("the data hold no rows")
            text = "new to the data, kept as given: " + m if new else m
            g = groups.setdefault(m, {"text": text, "count": 0, "rows": [],
                                      "kind": "note" if new or m.startswith("note:") else "problem"})
            g["count"] += 1
            if len(g["rows"]) < 10:
                g["rows"].append(prep.table.lines[i])
    return sorted(groups.values(), key=lambda g: (g["kind"] != "problem", -g["count"], g["text"]))


def check(table: Table, mapping: dict, release: pd.DataFrame | None = None,
          own_rows: pd.DataFrame | None = None, cache: dict | None = None, release_key=None) -> dict:
    """Everything the warning of the page needs, without writing (see the module docstring). release: the loaded
    release table (Dataset.df; for the vocabulary of the harmonisation and the duplicates); own_rows: the store
    (default: samples()); cache, release_key (the dataset's sha256): see Prepared."""
    prep = Prepared(table, mapping, release, cache, release_key)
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
        "value_columns": [{"index": j, "name": table.columns[j]} for j in value_columns(table)],
        "rule": DUPLICATE_RULE,
    }


DUPLICATE_RULE = ("Same compound (first block of the InChIKey), base metal, medium family and molarity, inhibitor "
                  "concentration, temperature, duration and method (numbers rounded to 3 significant figures; missing "
                  f"on both sides counts as equal). Same value within {IE_TOLERANCE} percentage points: duplicate; "
                  "another value: repeat under the same conditions (added).")


def add(table: Table, mapping: dict, release: pd.DataFrame | None = None, skip_duplicates: bool = True,
        label: str = "", origin: str = "import", data_path=None, cache: dict | None = None,
        release_key=None, by: str | None = None, row_notes: dict | None = None) -> dict:
    """Add the usable rows of the table as one batch. Returns {"batch": entry, "added": n, "added_rows": [row
    numbers], "skipped": {"duplicates": [...], "refused": [...]}, "message": text}. data_path: the loaded release
    file, never inside the store folder (checked). StoreUnavailable when the store cannot be read or written now
    (nothing changed). by: "agent" when an agent adds them (the routes pass it), else the user; the import record
    says who ("by") and every sample added by an agent says so in its bookkeeping field `messages`. row_notes: {row
    number of the table: a note for that sample's `messages`} (a transfer: "value entered by an agent", "value
    corrected by an agent" or both)."""
    if data_path is not None and pathlib.Path(data_path).resolve().parent == store_dir().resolve():
        raise ValueError("The store of your samples may not be the folder of the release table.")
    prep = Prepared(table, mapping, release, cache, release_key)
    missing = [LABELS[t] for t in REQUIRED if t not in prep.mapping]
    if missing:
        raise ValueError(f"Assign {' and '.join(missing)} first: without {'them' if len(missing) > 1 else 'it'} "
                         "no sample can be added.")
    label = str(label or "").strip()[:200]
    with _LOCK:
        own_rows = samples()
        dups = _duplicates(prep, release, own_rows)
        take = [i for i in prep.usable if not (skip_duplicates and dups.get(i, ("",))[0] == "duplicate")]
        taken = set(take)
        skipped_dup = [table.lines[i] for i in prep.usable if i not in taken]
        refused = [table.lines[i] for i, r in enumerate(prep.reason) if r]
        if not take:
            why = ("all usable rows are duplicates of rows already there" if prep.usable else
                   "no row has both a readable structure and a value")
            return {"batch": None, "added": 0, "added_rows": [], "skipped": {"duplicates": skipped_dup,
                    "refused": refused}, "message": f"Nothing added: {why}."}
        now = datetime.datetime.now().astimezone()
        bid = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        notes = dict(row_notes or {})
        if by == "agent":
            for i in take:
                line = table.lines[i]
                notes[line] = "; ".join(x for x in ("added by an agent", notes.get(line)) if x)
        new = _sample_rows(prep, take, bid, now.isoformat(timespec="seconds"), origin, notes)
        by_agent = sum(1 for i in take if table.lines[i] in notes and "agent" in notes[table.lines[i]])
        entry = {"id": bid, "label": label or table.file, "file": table.file, "sheet": table.sheet,
                 "added_at": now.isoformat(timespec="seconds"), "origin": origin, "rows": len(take),
                 "rows_in_file": len(table),
                 "mapping": {t: table.columns[j] for t, j in prep.mapping.items()},
                 "columns": {t: j for t, j in prep.mapping.items()},
                 "header_row": table.header_row,
                 "discarded_columns": [h for j, h in enumerate(table.columns) if j not in set(prep.mapping.values())],
                 "skipped": {"duplicates": len(skipped_dup), "refused": len(refused)},
                 "by": "agent" if by == "agent" else "user"}
        if by_agent:
            entry["by_agent"] = by_agent
            if by == "agent":
                how = "added by an agent"
            else:                                  # a transfer: the row notes say entered and / or corrected
                said = [notes[table.lines[i]] for i in take if "agent" in notes.get(table.lines[i], "")]
                ent = any("entered" in x for x in said)
                cor = any("corrected" in x for x in said)
                how = ("entered or corrected by an agent" if ent and cor else
                       "corrected by an agent" if cor else "entered by an agent")
            entry["note"] = f"{by_agent} of these {len(take)} values were {how}."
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


def _sample_rows(prep: Prepared, take: list[int], bid: str, when: str, origin: str,
                 notes: dict | None = None) -> pd.DataFrame:
    q = prep.q.iloc[take].reset_index(drop=True).copy()
    q["paper_group"] = f"own:{bid}"
    lines = [prep.table.lines[i] for i in take]
    notes = notes or {}
    out = pd.DataFrame({"own_id": [f"{bid}:{r}" for r in lines], "batch": bid, "row": lines, "added_at": when,
                        "origin": origin, "messages": [" | ".join(list(prep.msgs[i]) + ([notes[line]] if notes.get(line)
                                                                                       else []))
                                                       for i, line in zip(take, lines)]})
    out = pd.concat([out, q], axis=1)
    for t in KEPT_AS_GIVEN:
        out[t] = prep.given[t].iloc[take].to_numpy() if t in prep.given else ""
    out["Year"] = [(lambda x: None if x is None or not float(x).is_integer() else int(x))(_num(v)) for v in
                   (prep.cols["Year"].iloc[take] if "Year" in prep.cols else [""] * len(take))]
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


class StoreUnavailable(OSError):
    """A file of the store cannot be read or written now (another program holds it, a network drive is away):
    nothing was changed. Not a damaged file: that one reads, but does not parse."""


BUSY_READ = "The file with your samples cannot be read at the moment (open in another program?): nothing was changed."
BUSY_WRITE = ("The file with your samples cannot be written at the moment (open in another program?): nothing was "
              "changed.")


def _retry(fn, message: str, p: pathlib.Path):
    """fn() tried READ_TRIES times on OSError (waits READ_WAIT, 2 READ_WAIT, ...), then StoreUnavailable."""
    last = None
    for k in range(READ_TRIES):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except OSError as e:
            last = e
            if k < READ_TRIES - 1:
                time.sleep(READ_WAIT * (k + 1))
    raise StoreUnavailable(f"{message} ({p.name}: {type(last).__name__})")


def _read_bytes(p: pathlib.Path) -> bytes | None:
    """The bytes of a store file; None when there is none; StoreUnavailable when it cannot be read now."""
    try:
        return _retry(p.read_bytes, BUSY_READ, p)
    except FileNotFoundError:
        return None


def _parse_samples(raw: bytes):
    """The frame of the bytes of samples.parquet, or None when they do not parse (a damaged file)."""
    try:
        return conform(pd.read_parquet(io.BytesIO(raw)))
    except Exception:                                   # noqa: BLE001 - pyarrow raises several types
        return None


def samples() -> pd.DataFrame:
    """Every stored sample: an empty frame when there is no store, or when the file reads but does not parse (a
    damaged file: kept as samples.damaged-<time>.parquet before the next write, listed by state()). A file that
    cannot be read at the moment (another program holds it) is read again a few times, then StoreUnavailable: it
    is never taken for empty."""
    raw = _read_bytes(samples_path())
    if raw is None:
        return empty()
    df = _parse_samples(raw)
    return empty() if df is None else df


def _keep_copy(p: pathlib.Path, move: bool) -> None:
    """Keep a store file as <stem>.damaged-<time><suffix> beside it (moved, or copied when it is still needed);
    StoreUnavailable when that is not possible (then nothing is written over it)."""
    import shutil
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = p.with_name(f"{p.stem}.damaged-{stamp}{p.suffix}")
    if dest.exists():
        dest = p.with_name(f"{p.stem}.damaged-{stamp}-{uuid.uuid4().hex[:4]}{p.suffix}")
    _retry((lambda: os.replace(p, dest)) if move else (lambda: shutil.copy2(p, dest)), BUSY_WRITE, p)


def kept_copies() -> list[dict]:
    """The copies of store files kept because they could not be read or held entries that could not be used:
    [{"name", "date", "bytes"}], oldest first."""
    d = store_dir()
    out = []
    for p in sorted(d.glob("*.damaged-*")) if d.is_dir() else []:
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({"name": p.name, "bytes": int(st.st_size),
                    "date": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")})
    return sorted(out, key=lambda x: x["date"])


def _atomic(p: pathlib.Path, write) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        _retry(lambda: os.replace(tmp, p), BUSY_WRITE, p)
    finally:
        tmp.unlink(missing_ok=True)


def _write_samples(df: pd.DataFrame) -> None:
    p = samples_path()
    with _LOCK:
        raw = _read_bytes(p)
        if raw is not None and _parse_samples(raw) is None:
            _keep_copy(p, move=True)
        _atomic(p, lambda t: conform(df).to_parquet(t, index=False))


def _parse_batches(raw: bytes):
    """The list of entries of the bytes of batches.json, or None when they do not parse."""
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return None
    items = obj.get("batches") if isinstance(obj, dict) else None
    return items if isinstance(items, list) else None


def _valid_batch(b) -> bool:
    return isinstance(b, dict) and isinstance(b.get("id"), str)


def _read_batches() -> list[dict]:
    raw = _read_bytes(batches_path())
    items = (_parse_batches(raw) if raw is not None else None) or []
    return [b for b in items if _valid_batch(b)]


def _write_batches(items: list[dict]) -> None:
    p = batches_path()
    with _LOCK:
        raw = _read_bytes(p)
        if raw is not None:
            old = _parse_batches(raw)
            if old is None:
                _keep_copy(p, move=True)                         # damaged
            elif not all(_valid_batch(b) for b in old):
                _keep_copy(p, move=False)                        # entries this write drops: kept in a copy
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
    """Every stored sample as CSV or Excel in ExCorr 2.0 column names, with the batch's label and file, written to
    exactly this path: the ending decides the format (.csv or .xlsx); any other ending is refused (ValueError,
    nothing written). Text cells that a spreadsheet would run as a formula get a leading '."""
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_absolute():
        raise ValueError("Give the full path of the file (choose it in the dialog).")
    if p.suffix.lower() not in (".csv", ".xlsx"):
        raise ValueError(f"The export is written as .csv or .xlsx; {p.name!r} has "
                         f"{'the ending ' + p.suffix if p.suffix else 'no ending'}. Choose a name ending in .csv or "
                         ".xlsx: nothing was written.")
    df = samples()
    if not len(df):
        raise ValueError("There are no samples to export yet.")
    out = _export_frame(df)
    if p.suffix.lower() == ".xlsx":
        out.to_excel(p, index=False)
    else:
        out.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def _export_frame(df: pd.DataFrame, anonymous: bool = False) -> pd.DataFrame:
    """The samples in ExCorr 2.0 column names (EXPORT) with each import's label and file name (only the name, never
    its folder), text cells guarded against spreadsheet formulas. anonymous: the columns ANONYMOUS_EMPTY (label,
    file name and the messages of the import, which quote cells of the file) are empty, and the other_condition the
    app wrote for a sample from a campaign (origin "campaign:..." and the text CAMPAIGN_NOTE + name) loses the
    campaign's name; a user's own text there is never touched. Ids, time stamps and origin stay."""
    from .prediction import _no_formula
    out = df[EXPORT].copy().reset_index(drop=True)
    info = {b["id"]: b for b in batches()}
    lab = ["" if anonymous else info.get(b, {}).get("label", "") for b in out["batch"]]
    fil = ["" if anonymous else pathlib.PurePath(str(info.get(b, {}).get("file", "") or "")).name
           for b in out["batch"]]
    out.insert(out.columns.get_loc("batch") + 1, "batch_label", lab)
    out.insert(out.columns.get_loc("batch_label") + 1, "file", fil)
    if anonymous:
        for c in ANONYMOUS_EMPTY:
            out[c] = ""
        oc = out["other_condition"].astype(object).where(out["other_condition"].notna(), "").astype(str)
        made = out["origin"].astype(str).str.startswith("campaign:") & oc.str.startswith(CAMPAIGN_NOTE + " ")
        out.loc[made, "other_condition"] = CAMPAIGN_NOTE
    for c in out.columns:
        if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].map(_no_formula)
    return out


# =============================================================================================== sending
CONTACT_EMAIL = "matthias.busch@tuhh.de"
CONTACT_NAME = "Matthias Busch, authors of ExCorr 2.0"
OUTBOX_KEEP = 20             # attachments kept in the outbox folder (the newest)
SEND_PREVIEW = 8             # rows shown in the page before the mail is opened
OUTBOX_NAME = re.compile(r"excorr2_samples_\d{8}-\d{6}(?:-[0-9a-f]{6}|-\d{1,3})?\.xlsx")   # fullmatch only
ANONYMOUS_EMPTY = ("batch_label", "file", "messages")   # emptied with "leave out the labels and file names"
CAMPAIGN_NOTE = "active-learning campaign"               # campaigns.py writes "<this> <name>" into other_condition
ANONYMOUS_TEXT = {"emptied": "the columns batch_label, file and messages, and the name of a campaign in "
                             "other_condition (it reads \"active-learning campaign\")",
                  "kept": "the ids and time stamps of the import (own_id, batch, added_at), the row numbers and origin"}
SEND_BOOKKEEPING = ("own_id, batch, row (the row number in your file), added_at, origin, messages (how the values "
                    "were read), batch_label and file (the label and the file name of the import, not its folder)")


def outbox_dir() -> pathlib.Path:
    return store_dir() / "outbox"


def outbox() -> list[dict]:
    """The attachments written for mails, newest first (by modification time, then name): [{"name", "bytes",
    "date"}]."""
    d = outbox_dir()
    out = []
    for p in d.glob("excorr2_samples_*.xlsx") if d.is_dir() else []:
        if not OUTBOX_NAME.fullmatch(p.name):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({"name": p.name, "bytes": int(st.st_size), "_t": st.st_mtime_ns,
                    "date": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")})
    out.sort(key=lambda x: (x["_t"], x["name"]), reverse=True)
    for x in out:
        del x["_t"]
    return out


def _prune_outbox(keep_name: str) -> None:
    """Keeps the OUTBOX_KEEP newest attachments; the one just written (keep_name) always stays."""
    others = [x["name"] for x in outbox() if x["name"] != keep_name]
    for name in others[max(0, OUTBOX_KEEP - 1):]:
        try:
            (outbox_dir() / name).unlink()
        except OSError:
            pass


def outbox_file(name) -> pathlib.Path:
    """The attachment of this name in the outbox: names only (no folders), as outbox() lists them; KeyError
    when there is none, ValueError for a name that is no attachment's."""
    name = str(name or "")
    if not OUTBOX_NAME.fullmatch(name):
        raise ValueError("Not a file of the outbox: give its name as the page lists it.")
    p = outbox_dir() / name
    if not p.is_file():
        raise KeyError(name)
    return p


def delete_outbox(name) -> None:
    p = outbox_file(name)
    p.unlink()


ABOVE_100 = "IE above 100 %"   # training._reasons' word for it (a test holds the two together)


def _send_reasons(df: pd.DataFrame) -> list[str]:
    """Per stored sample: why it is not attached ("" if it is): no readable structure or no finite IE, in the
    words of training._reasons. A value above 100 % IS attached as it stands: the models here do not train on
    it, but the authors want to see such values and sort them out themselves."""
    from . import training
    return ["" if r == ABOVE_100 else r for r in training._reasons(df)] if len(df) else []


def mail_text(n: int, version: str, build: str) -> tuple[str, str]:
    """(subject, body) of the mail as the page proposes it; the user edits it before it goes to the mail program.
    Nothing is answered on the user's behalf."""
    subject = f"Data for ExCorr: {n:,} measurement{'s' if n != 1 else ''}"
    body = (f"Dear authors of ExCorr 2.0,\n\n"
            f"attached are {n:,} measurement{'s' if n != 1 else ''} of inhibition efficiency in the column names of "
            f"ExCorr 2.0 (written by ExCorr Workbench {version}, data build {build}).\n\n"
            "Source of the data (publication / DOI, or 'unpublished'):\n"
            "Name and affiliation for the acknowledgement or authorship:\n"
            "These data may be included in a later release of ExCorr under the licence CC BY 4.0: yes / no\n"
            "Remarks:\n\n"
            "Best regards,\n")
    return subject, body


def prepare_send(batch_ids=None, anonymous: bool = False, version: str = "", build: str = "") -> dict:
    """Writes the attachment of a mail to the authors: the usable samples (of these imports; all when None) as
    .xlsx in ExCorr 2.0 column names into the outbox (outbox_dir(); the OUTBOX_KEEP newest are kept). Usable here
    means a readable structure and a finite IE; values above 100 % go along and are counted (`above_100`). Returns
    what the page shows before the mail is opened: file, folder, counts, what is left out and why, the first rows, the
    bookkeeping that goes along, the recipient and the proposed subject and body. Sends nothing."""
    df = samples()
    if batch_ids is not None:
        ids = {str(b) for b in batch_ids}
        known = set(df["batch"].astype(str)) | {b["id"] for b in _read_batches()}
        missing = sorted(ids - known)
        if missing:
            raise KeyError(missing[0])
        df = df[df["batch"].astype(str).isin(ids)]
    reasons = _send_reasons(df) if len(df) else []
    left: dict = {}
    for r in reasons:
        if r:
            left[r] = left.get(r, 0) + 1
    keep = df[[not r for r in reasons]] if len(df) else df
    if not len(keep):
        raise ValueError("There is no sample to send: " + (
            ("none is stored yet." if batch_ids is None else "the chosen imports hold none.") if not len(df) else
            "none of them has a readable structure and a finite value."))
    above = int((pd.to_numeric(keep["IE"], errors="coerce") > 100).sum())
    out = _export_frame(keep, anonymous)
    d = outbox_dir()
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    while True:                                   # a random part: a name is never used twice
        p = d / f"excorr2_samples_{stamp}-{secrets.token_hex(3)}.xlsx"
        if not p.exists():
            break
    _atomic(p, lambda t: out.to_excel(t, index=False, engine="openpyxl"))
    _prune_outbox(p.name)
    subject, body = mail_text(len(out), version, build)
    from .data import py
    head = out.head(SEND_PREVIEW)
    return {"file": p.name, "folder": str(d), "samples": int(len(out)), "selected": int(len(df)),
            "batches": None if batch_ids is None else sorted({str(b) for b in batch_ids}),
            "left_out": [{"reason": r, "count": c} for r, c in left.items()], "above_100": above,
            "columns": list(out.columns), "rows": [[py(v) for v in r] for r in head.itertuples(index=False)],
            "anonymous": bool(anonymous), "bookkeeping": SEND_BOOKKEEPING, "emptied": list(ANONYMOUS_EMPTY),
            "anonymous_text": ANONYMOUS_TEXT,
            "to": CONTACT_EMAIL, "to_name": CONTACT_NAME, "subject": subject, "body": body,
            "outbox": outbox()}


def state() -> dict:
    """The page's start: folder, counts, targets, limits, the duplicate rule and `kept`, the copies of store files
    that could not be read (kept_copies), so that the page can say so."""
    df = samples()
    return {"folder": str(store_dir()), "samples": int(len(df)), "batches": len(batches()),
            "kept": kept_copies(),
            "targets": target_list(), "groups": [{"key": k, "label": lab} for k, lab in GROUPS],
            "limits": {"bytes": MAX_BYTES, "rows": MAX_ROWS, "columns": MAX_COLUMNS, "preview": PREVIEW_ROWS,
                       "cells_in_memory": CACHE_CELLS},
            "rule": DUPLICATE_RULE}


# =============================================================================================== tables in memory
class Tables:
    """Tables read for the page, kept in memory under a token for check and add (the file is read once): at most
    `size` tables and at most `cells` cells (rows x columns) together, the least recently used dropped first (the
    newest table is always kept, so one table of the largest size, 20,000 x 500, can be read), each for `ttl`
    seconds after its last use. A table put under the `key` of an earlier one (the same file read again: another
    sheet, another header row) replaces it."""

    def __init__(self, size: int = 4, ttl: float = 3 * 3600, cells: int = CACHE_CELLS):
        self.size, self.ttl, self.cells = size, ttl, cells
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _cells(table: Table) -> int:
        return max(1, len(table)) * max(1, len(table.columns))

    def put(self, table: Table, key=None) -> str:
        token = secrets.token_urlsafe(12)
        with self._lock:
            if key is not None:
                for old in [t for t, v in self._d.items() if v[3] == key]:
                    del self._d[old]
            self._d[token] = [table, time.monotonic(), {}, key, self._cells(table)]
            while len(self._d) > 1 and (len(self._d) > self.size or
                                        sum(v[4] for v in self._d.values()) > self.cells):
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
