"""Predictions for new compounds in the app: the models of modeling/ fitted on every row of the loaded build, and for
each query the uncertainty metrics of modeling/uncertainty.py (chemical distance, distance in the conditions, spread
of the near compounds, model-based uncertainties, the cross-validated error at that distance, a domain verdict).

One Service per data build, kept by the app. Preparing it takes a while the first time, in a background thread whose
progress the page shows:
    rows          the paper's training rows of the build (a few seconds)
    reference     what the metrics compare a query with (a few seconds)
    models        each chosen model fitted on every row, or read from the cache folder (predict.get; FIT_SECONDS)
    calibration   the expected error by distance: one 5-fold cross-validation by paper group of the compact model
                  (about 3 minutes), stored in the cache folder per build
Later starts read models and calibration from the cache. No row and no value is left out (no value filter).

With the user's own samples (page Your data; setting "use my samples", training.py) the models are fitted on ExCorr 2.0
plus those samples, each weighted own_factor times a row of ExCorr 2.0, and stored under the training set's id; a
change of the samples or the settings refits in the background while the ready models keep answering (Service). The
calibration stays the one of ExCorr 2.0 alone. Without own samples everything is as before (training.set_id).
"""
import csv
import json
import math
import pathlib
import threading
import time

import numpy as np
import pandas as pd

from . import config, training
from .data import Dataset

MODELS = ["compact", "lgbm_fp", "rf", "knn", "gp"]
DEFAULT_MODELS = ["compact", "knn", "gp"]
LABELS = {
    "compact": "compact LightGBM (the paper's model)",
    "lgbm_fp": "LightGBM on Morgan fingerprints",
    "rf": "random forest",
    "knn": "measured analogues (k nearest neighbours)",
    "gp": "Gaussian process (Tanimoto kernel)",
}
NOT_STORED = {"rf"}            # 139 MB on disk: fitted at every start instead (about 25 s)
CALIBRATION_MODEL = "compact"
MAX_QUERIES = 500
# columns a table may have (case and blanks ignored) -> the field of predict.build_queries
TABLE_FIELDS = {
    "smiles": "smiles", "isomeric_smiles": "smiles", "structure": "smiles",
    "metal": "metal", "base_metal": "metal", "basematerial": "metal",
    "alloy": "alloy", "material": "material",
    "composition": "material_composition", "material_composition": "material_composition",
    "composition_wt%": "material_composition", "composition,_wt%": "material_composition",
    "medium": "medium", "aggressivecomponent": "medium", "electrolyte": "medium",
    "medium_family": "medium_family", "medium_conc_m": "medium_conc_M", "medium_m": "medium_conc_M",   # as exported
    "conc": "conc", "concentration": "conc", "conc_value": "conc", "conc_unit": "conc_unit", "unit": "conc_unit",
    "conc_mm": "conc_mM",
    "temperature_c": "temperature_C", "temperature": "temperature_C", "t_c": "temperature_C",
    "temperatue_celsius": "temperature_C",
    "duration_h": "duration_h", "time_h": "duration_h", "immersion_h": "duration_h", "time": "duration_h",
    "ph": "pH", "method": "method", "name": "name", "id": "name", "label": "name",
}


CALIBRATION_FORMAT = 1


def _code_key() -> str:
    """Short hash of what a stored calibration depends on besides the data: its own format and the calibrated model
    (feature version, interval). Library versions do not count: the table holds cross-validated errors by distance,
    which a newer LightGBM does not change in substance, and a shipped calibration (bundle.py) must fit any install."""
    import hashlib

    from .modeling import models
    m = models.make(CALIBRATION_MODEL)
    parts = [CALIBRATION_FORMAT, CALIBRATION_MODEL, m.feature_version, getattr(m, "interval", "")]
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8]


def calibration_file(build: str, cache) -> pathlib.Path:
    """Where the calibration of a data build is stored (also inside a bundle, relative to the cache folder)."""
    return pathlib.Path(cache) / "calibration" / f"{build}__{CALIBRATION_MODEL}__kfold5__{_code_key()}.json"


def clean(obj):
    """JSON-safe copy: NaN and infinities become None, numpy values plain Python."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


class Service:
    """The models, the reference and the calibration of one data build, prepared in the background.

    The models are fitted on a training set (training.py): ExCorr 2.0 alone, or with the user's own samples, as the
    settings say (spec None) or as a fixed spec says (e.g. training.RELEASE for the bundle). The ready set (active)
    answers every prediction; when the store of own samples or the settings change (training_changed(), or seen by
    status() and predict() from the store file and config.json), the set of the new spec is prepared in the
    background (pending) and replaces the ready one when its reference and models are done, so predictions never
    fail meanwhile. A newer change while one is prepared ends that one at the next step (a fit already running is
    finished) and goes on with the newest spec; one thread at a time. The calibration is that of ExCorr 2.0 alone."""

    def __init__(self, ds: Dataset, cache=None, spec=None):
        self.ds, self.build = ds, ds.sha256[:12]
        self.cache = pathlib.Path(cache) if cache else config.cache_dir()
        self.d = self.cal = None
        self.active = None             # the ready training set (training.TrainingSet with ref and models)
        self.pending = None            # the training set being prepared to replace it
        self.spec = None if spec is None else training.spec(spec)
        self.steps: dict = {}          # step -> {"state", "label", "expected_s", "started", "seconds", "error"}
        self._lock = threading.Lock()
        self._thread = None
        self._running = False          # a thread runs or is about to (set and cleared under the lock)
        self._wanted: list = []
        self._files: dict = {}         # (model, set id) -> its stored files
        self._gen = 0                  # counts changes of the spec or the store
        self._target = None            # training set of the newest spec seen by the thread
        self._target_gen = -1
        self._building = None          # the set the steps of the thread fill
        self._sig = self._signature()
        self._store_count = (None, 0)  # (signature, samples in the store)

    # ------------------------------------------------------------------ the ready training set
    @property
    def ref(self):
        return self.active.ref if self.active is not None else None

    @property
    def models(self) -> dict:
        return self.active.models if self.active is not None else {}

    def current_spec(self) -> dict:
        return dict(self.spec) if self.spec is not None else training.settings()

    def _signature(self):
        return (tuple(sorted(self.current_spec().items())), training.store_signature())

    def _check(self):
        """A change of the settings or of the store file since the last look starts a refit (if anything was
        prepared before)."""
        sig = self._signature()
        if sig != self._sig:
            self._sig = sig
            self.training_changed()

    def training_changed(self) -> None:
        """The spec or the store of own samples changed: prepare the newest training set in the background (once
        anything was prepared; otherwise prepare() will)."""
        with self._lock:
            self._gen += 1
            self._sig = self._signature()
            if self._wanted and self.d is not None and not self._running:
                self._start()

    def _start(self):                   # under the lock
        self._running = True
        self._thread = threading.Thread(target=self._run, name="excorr-prediction", daemon=True)
        self._thread.start()

    def _own_in_store(self) -> int:
        sig = self._sig[1]
        if self._store_count[0] != sig:
            n = 0
            if sig is not None:
                from . import own
                n = int(len(own.samples()))
            self._store_count = (sig, n)
        return self._store_count[1]

    def training_status(self) -> dict:
        """The training sets: the settings, the ready set, the one being prepared and whether the ready one is stale
        (a newer spec or store is not ready yet)."""
        from .modeling import predict
        sp = self.current_spec()
        act, pen = self.active, self.pending
        stale = act is not None and (self._target_gen != self._gen or
                                     (self._target is not None and self._target.id != act.id))
        names = self._wanted or DEFAULT_MODELS
        est = sum(predict.FIT_SECONDS.get(n, 60) for n in names) + 10
        return {"use_own": bool(sp["use_own"]), "own_factor": float(sp["own_factor"]),
                "factor_range": [training.FACTOR_MIN, training.FACTOR_MAX], "fixed": self.spec is not None,
                "own_in_store": self._own_in_store(),
                "own_rows_used": act.own_rows if act is not None else None,
                "ready_id": act.id if act is not None else None, "ready": act.info() if act is not None else None,
                "preparing_id": pen.id if pen is not None else None,
                "preparing": pen.info() if pen is not None else None,
                "stale": bool(stale), "refit_seconds": est,
                "calibration": "ExCorr 2.0 only: the expected error comes from a cross-validation on ExCorr 2.0 "
                               "alone and is not recomputed with your samples"}

    # ------------------------------------------------------------------ state
    def status(self) -> dict:
        from .modeling import predict
        self._check()
        now = time.monotonic()
        steps = []
        rank = {"rows": 0, "training": 1, "reference": 2, "calibration": 4}
        for key, s in sorted(list(self.steps.items()), key=lambda kv: rank.get(kv[0], 3)):    # stable: models in order
            st = dict(s)
            if st["state"] == "running" and st.get("started"):
                st["seconds"] = round(now - st["started"], 1)
            st.pop("started", None)
            steps.append({"step": key, **st})
        return {"build": self.build, "ready_models": sorted(self.models), "calibrated": self.cal is not None,
                "preparing": bool(self._running or (self._thread and self._thread.is_alive())), "steps": steps,
                "models": [{"name": m, "label": LABELS[m], "fit_seconds": predict.FIT_SECONDS.get(m),
                            "stored": m not in NOT_STORED, "ready": m in self.models,
                            "cached": self._model_cached(m)} for m in MODELS],
                "default_models": DEFAULT_MODELS, "training": self.training_status()}

    def ready(self, names) -> bool:
        return self.ref is not None and all(n in self.models for n in names)

    def _model_cached(self, name, ts=None) -> bool:
        """Is there a stored model to read for the training set (default: the one being prepared, else the ready
        one, else the release build): the pickle of this install, or for a release build the portable file (shipped
        in the bundle of the build, or written after a fit)?"""
        if name in NOT_STORED:
            return False
        ts = ts or self.pending or self.active
        sid = ts.id if ts is not None else self.build
        if (name, sid) not in self._files:       # the key hashes code and versions: computed once per process
            from .modeling import predict
            folder = self.cache / "models"
            self._files[(name, sid)] = [predict.model_file(name, sid, None, folder)]
            if name in predict.PORTABLE_MODELS and sid == self.build:
                self._files[(name, sid)].append(predict.portable_file(name, sid, None, folder))
        return any(f.exists() for f in self._files[(name, sid)])

    # ------------------------------------------------------------------ preparing
    def prepare(self, names=None) -> dict:
        names = [n for n in (names or DEFAULT_MODELS) if n in MODELS]
        self._check()
        with self._lock:
            self._wanted = list(dict.fromkeys(self._wanted + names))
            alive = self._running
            if not alive:                                       # asking again retries what failed
                for k in [k for k, s in self.steps.items() if s["state"] == "failed"]:
                    del self.steps[k]
            stale = self.active is not None and (self._target_gen != self._gen or self._target is None or
                                                 self._target.id != self.active.id)
            if not alive and (stale or not (self.ready(self._wanted) and self.cal is not None)):
                self._start()
        return self.status()

    def _step(self, key, label, expected, fn):
        if self.steps.get(key, {}).get("state") == "done":
            return True
        self.steps[key] = {"state": "running", "label": label, "expected_s": expected, "started": time.monotonic(),
                           "seconds": None, "error": None}
        t0 = time.monotonic()
        try:
            fn()
        except (Exception, SystemExit) as e:                     # shown on the page; the other steps go on
            self.steps[key].update(state="failed", error=f"{type(e).__name__}: {e}",
                                   seconds=round(time.monotonic() - t0, 1))
            return False
        self.steps[key].update(state="done", seconds=round(time.monotonic() - t0, 1))
        return True

    def _run(self):
        try:
            self._loop()
        finally:
            with self._lock:
                self._running = False

    def _finish(self) -> bool:
        """True when the thread may end: no change came in since the target was made (checked under the lock, so
        that a change is never lost between this check and the end of the thread)."""
        with self._lock:
            if self._gen != self._target_gen:
                return False
            self._running = False
            return True

    def _loop(self):
        from .modeling import predict
        if not self._step("rows", "training rows of the build", 5, self._load_rows):
            return
        while True:
            gen = self._gen
            if self._target is None or self._target_gen != gen:
                try:
                    tgt = training.build(self.d, self.current_spec())
                except Exception as e:                       # noqa: BLE001 - e.g. a store that cannot be read
                    self.steps["training"] = {"state": "failed", "label": "training set with your samples",
                                              "expected_s": 1, "started": None, "seconds": None,
                                              "error": f"{type(e).__name__}: {e}"}
                    tgt = training.build(self.d, training.RELEASE)
                self._target, self._target_gen = tgt, gen
            tgt = self._target
            if self.active is None:                          # the first set: prepared in place, as always
                self.active = tgt
            if tgt is not self.active and tgt.id != self.active.id:
                if self.pending is not tgt:                  # a new set: its own steps
                    for k in [k for k in self.steps if k == "reference" or k.startswith("model:")]:
                        del self.steps[k]
                    self.pending = tgt
                if not self._prepare_set(tgt, gen):
                    continue                                 # a newer change came in: the newest spec next
                if tgt.ref is None or any(n not in tgt.models and
                                          self.steps.get(f"model:{n}", {}).get("state") != "failed"
                                          for n in self._wanted):
                    if self._finish():                       # the reference failed: the ready set stays
                        return
                    continue
                self.active, self.pending = tgt, None        # ready: it answers from now on
                continue
            if self.pending is not None and self.pending is not tgt:
                self.pending = None                          # back to the ready set's spec
            if tgt is not self.active:                       # same id (e.g. a store change that does not count)
                tgt.ref, tgt.models = self.active.ref, self.active.models
                self.active = tgt
            if not self._prepare_set(self.active, gen):      # models asked for later (also during the calibration)
                continue
            if self.cal is None and self.steps.get("calibration", {}).get("state") != "failed":
                self._step("calibration", "expected error by distance (5-fold cross-validation by paper, once per "
                           "build)", 200 if not self._calibration_file().exists() else 1, self._calibrate)
                continue
            if self._finish():
                return

    def _prepare_set(self, ts, gen) -> bool:
        """The reference and the wanted models of training set ts; False when a newer change came in (the set is
        then left half done)."""
        from .modeling import predict, uncertainty
        self._building = ts
        own = ts.own_rows > 0
        if ts.ref is None:
            self._step("reference", "reference for the uncertainty metrics" + (f" on {ts.describe()}" if own else ""),
                       10, lambda: setattr(ts, "ref", uncertainty.Reference(ts.frame)))
        while True:
            if self._gen != gen:
                return False
            todo = [n for n in self._wanted if n not in ts.models and
                    self.steps.get(f"model:{n}", {}).get("state") != "failed"]
            if not todo:
                return True
            n = todo[0]
            cached = self._model_cached(n, ts)
            where = f" on {ts.describe()}" if own else " on every row"
            self._step(f"model:{n}", ("reading " if cached else "fitting ") + LABELS[n] + where,
                       1 if cached else predict.FIT_SECONDS.get(n, 60), lambda n=n: self._fit(n))

    def _load_rows(self):
        from .modeling import rows
        self.d = rows.load(self.ds.path)
        if self.d.attrs.get("build") != self.build:          # the file changed on disk since the data view loaded it
            raise RuntimeError("the data file changed since it was loaded; restart the workbench")

    def _fit(self, name, ts=None):
        """Model `name` of training set ts (default: the one the thread prepares)."""
        from .modeling import predict
        ts = ts or self._building or self.active
        if ts.weights is None:                               # ExCorr 2.0 alone: exactly as without own samples
            if name in NOT_STORED:
                ts.models[name] = predict.fit(name, ts.frame)
            else:
                ts.models[name] = predict.get(name, ts.frame, folder=self.cache / "models")[0]
        elif name in NOT_STORED:
            m = predict.fit(name, ts.frame, weights=ts.weights)
            m.info["training_set"] = {"id": ts.id, "own_rows": ts.own_rows, "own_factor": ts.own_factor}
            ts.models[name] = m
        else:
            ts.models[name] = predict.get(name, ts.frame, folder=self.cache / "models", weights=ts.weights,
                                          set_id=ts.id)[0]

    def _calibration_file(self) -> pathlib.Path:
        return calibration_file(self.build, self.cache)

    def _calibrate(self):
        from .modeling import evaluate, models, uncertainty
        f = self._calibration_file()
        if f.exists():
            try:
                obj = json.loads(f.read_text(encoding="utf-8"))
                self.cal = uncertainty.Calibration(pd.DataFrame(obj["table"]), obj["model"], obj["scheme"])
                return
            except (OSError, ValueError, KeyError, TypeError):
                f.unlink(missing_ok=True)                     # damaged: computed again below
        res = evaluate.cross_validate(models.make(CALIBRATION_MODEL), self.d, k=5, seed=0)
        cal = uncertainty.calibrate(self.d, res.mean, res.folds, lo=res.lo, hi=res.hi, model=CALIBRATION_MODEL,
                                    scheme="kfold5")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(clean({"model": cal.model, "scheme": cal.scheme, "build": self.build,
                                         "table": cal.table.to_dict("records")})), encoding="utf-8")
        tmp.replace(f)
        self.cal = cal

    # ------------------------------------------------------------------ input help (no model needed)
    def options(self) -> dict:
        """Suggestion lists for the page's inputs (predict.options); ready False until the rows are loaded."""
        from .modeling import predict
        return clean(predict.options(self.d))

    def check(self, items) -> dict:
        """What the server reads from each item, without a model (predict.check); with fewer checks before the rows
        are loaded."""
        from .modeling import predict
        if len(items) > MAX_QUERIES:
            raise ValueError(f"At most {MAX_QUERIES} rows at once.")
        from . import materials
        return clean(predict.check(items, self.d, materials.lookup()))

    def known_metals(self) -> set:
        """The base metals of the training rows (empty before they are loaded)."""
        from .modeling import predict
        voc = predict.vocabulary(self.d)
        return set(voc["metals"]) if voc else set()

    # ------------------------------------------------------------------ predicting
    def predict(self, items, names) -> dict:
        """Records of uncertainty.assess for the items (dicts of predict.build_queries' fields)."""
        from . import materials
        from .modeling import predict, uncertainty
        self._check()
        act = self.active                          # the ready training set; a refit swaps it, never half
        if act is None or act.ref is None:
            raise ValueError("The models are being prepared; the page shows the progress.")
        names = [n for n in names if n in act.models]
        if not items:
            raise ValueError("No compound given.")
        if len(items) > MAX_QUERIES:
            raise ValueError(f"At most {MAX_QUERIES} compounds at once.")
        labels = [str(it.get("name") or "") for it in items]
        # the input help reads the release rows (as the page's lists); the metrics compare with the training set
        q, msgs = predict.build_queries([{k: v for k, v in it.items() if k != "name"} for it in items], self.d,
                                        materials.lookup())
        recs = uncertainty.assess(q, models={n: act.models[n] for n in names}, calibration=self.cal,
                                  reference=act.ref)
        for k, (r, m, lab) in enumerate(zip(recs, msgs, labels)):
            r["messages"] = m + r.get("messages", [])
            r["name"] = lab
            if isinstance(r.get("query"), dict):          # the composition as read (exported, read back by a table)
                row = q.iloc[k].to_dict()
                basis = predict.composition_of(row)[1]
                own = q.attrs["material_kind"][k] == "own" and basis == "printed"
                r["query"].update(material_composition=row["material_composition"] or None,
                                  composition_basis="own alloy" if own else basis)
        return clean({"build": self.build, "models": names, "calibrated": self.cal is not None,
                      "domain_rules": uncertainty.DOMAIN_RULES, "records": recs, "training": act.info()})


# ---------------------------------------------------------------------------------------------- tables
def _text(p: pathlib.Path) -> str:
    """A text file as UTF-8, else as Windows-1252 (CSV saved by a German Excel: "°C", "µM")."""
    raw = p.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_table(path) -> dict:
    """Query items from a CSV (comma, semicolon or tab), a plain list of SMILES (.smi, .txt) or an Excel sheet
    (.xlsx, needs openpyxl). Columns are matched by name (TABLE_FIELDS); unknown columns are reported."""
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_file():
        raise ValueError(f"No file {p}.")
    suffix = p.suffix.lower()
    if suffix in (".smi", ".txt"):
        lines = [x.strip() for x in _text(p).splitlines()]
        items = [{"smiles": x.split()[0], "name": " ".join(x.split()[1:])} for x in lines if x and not x.startswith("#")]
        return {"items": items[:MAX_QUERIES], "rows": len(items), "columns": {"(first word)": "smiles"}, "ignored": []}
    if suffix in (".xlsx", ".xlsm"):
        try:
            t = pd.read_excel(p, dtype=str)
        except ImportError:
            raise ValueError("Reading Excel files needs the package openpyxl; save the sheet as CSV instead.") from None
    else:
        text = _text(p)
        try:
            sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t").delimiter
        except csv.Error:
            sep = ","
        from io import StringIO
        t = pd.read_csv(StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    used, ignored = {}, []
    for c in t.columns:
        key = str(c).strip().lower().replace(" ", "_").replace("°", "").replace("(", "").replace(")", "")
        field = TABLE_FIELDS.get(key)
        if field and field not in used.values():
            used[str(c)] = field
        else:
            ignored.append(str(c))
    if "smiles" not in used.values():
        raise ValueError("The table needs a column SMILES (also read: isomeric_SMILES, structure).")
    items = []
    for _, r in t.iterrows():
        it = {f: ("" if pd.isna(r[c]) else str(r[c]).strip()) for c, f in used.items()}
        if not it.get("smiles"):
            continue
        if it.get("conc_mM") and not it.get("conc"):            # the page has conc + unit
            it["conc"], it["conc_unit"] = it["conc_mM"], "mM"
        it.pop("conc_mM", None)
        fam, mol = it.pop("medium_family", ""), it.pop("medium_conc_M", "")
        if fam and not it.get("medium"):                       # the page has the medium as printed
            it["medium"] = f"{mol} M {fam}" if mol else fam
        items.append({k: v for k, v in it.items() if v != ""})
    return {"items": items[:MAX_QUERIES], "rows": len(items), "columns": used, "ignored": ignored}


def export_rows(result: dict) -> list[dict]:
    """One flat row per record: the query, the verdict, each model's prediction in IP and IE, the nearest similarity,
    the expected error, and the messages."""
    from . import scale
    out = []
    for r in result.get("records", []):
        q = r.get("query") or {}
        row = {"name": r.get("name", ""), "smiles": q.get("input_smiles"), "base_metal": q.get("BaseMaterial"),
               "alloy": q.get("Alloy"), "composition": q.get("material_composition"),
               "composition_basis": q.get("composition_basis"),
               "medium_family": q.get("medium_family"), "medium_M": q.get("medium_conc_M"),
               "conc_mM": q.get("conc_mM"), "T_C": q.get("Temperatue_Celsius"), "time_h": q.get("duration_h"),
               "pH": q.get("pH"), "method": q.get("Method"),
               "verdict": (r.get("domain") or {}).get("verdict"),
               "reasons": "; ".join((r.get("domain") or {}).get("reasons") or [])}
        for sec in (r.get("sections") or {}).values():
            for m in sec:
                name, v = m.get("name", ""), m.get("value")
                if name.endswith("_prediction") and isinstance(v, list) and len(v) == 3:
                    model = name[: -len("_prediction")]
                    for lab, x in zip(("IP", "IP_lo90", "IP_hi90"), v):
                        row[f"{model}_{lab}"] = x
                    for lab, x in zip(("IE", "IE_lo90", "IE_hi90"), v):
                        row[f"{model}_{lab}_pct"] = None if x is None else round(float(scale.ie_of(x)), 2)
                elif name == "expected_abs_error" and isinstance(v, list) and len(v) == 2:
                    row["expected_abs_error_IP_median"], row["expected_abs_error_IP_q90"] = v
                elif name in ("nearest_similarity", "top5_mean_similarity", "near_structures", "near_values",
                              "near_mean", "near_sd", "model_disagreement_sd", "skill_in_cells"):
                    row[name] = v if not isinstance(v, list) else json.dumps(v)
        row["messages"] = " | ".join(r.get("messages") or [])
        tr = result.get("training") or {}
        if tr:                                   # the training set the prediction was made with
            row["training_set"] = tr.get("id")
            row["training_own_samples"] = tr.get("own_rows")
            row["training_own_factor"] = tr.get("own_factor")
        out.append(row)
    return out


def _no_formula(v):
    """A text cell that a spreadsheet would run as a formula (=, +, -, @ first) is written with a leading '."""
    return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def write_export(result: dict, path) -> pathlib.Path:
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_absolute():
        raise ValueError("Give the full path of the file (choose it in the dialog).")
    rows_ = export_rows(result)
    if not rows_:
        raise ValueError("Nothing to save.")
    df = pd.DataFrame(rows_)
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].map(_no_formula)
    if p.suffix.lower() == ".xlsx":
        try:
            df.to_excel(p, index=False)
        except ImportError:
            raise ValueError("Writing Excel files needs the package openpyxl; save as .csv instead.") from None
    else:
        if p.suffix.lower() != ".csv":
            p = p.with_suffix(".csv")
        df.to_csv(p, index=False, encoding="utf-8-sig")       # with BOM: Excel opens umlauts and Greek letters
    return p
