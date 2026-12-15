"""The prediction service of the app (prediction.py) and its API (routes_predict.py) on the synthetic release of the
model tests: preparation in the background, cached models and calibration, records, tables in and out."""
import hashlib
import time
import types

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from excorr_workbench import prediction, routes_predict
from excorr_workbench.server import create_app
from test_modeling import synthetic_release

H = {"X-ExCorr": "1"}


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    """What the service needs of a Dataset: the file and its SHA-256."""
    f = tmp_path_factory.mktemp("rel") / "excorr_v2_0.parquet"
    synthetic_release().to_parquet(f)
    return types.SimpleNamespace(path=f, sha256=hashlib.sha256(f.read_bytes()).hexdigest())


@pytest.fixture(scope="module")
def svc(ds, tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("EXCORR_WORKBENCH_CACHE", str(cache))
        s = prediction.Service(ds, cache=cache)
        s.prepare(["compact", "knn"])
        wait(s)
    return s


def wait(s, timeout=300):
    t0 = time.time()
    while s.status()["preparing"] and time.time() - t0 < timeout:
        time.sleep(0.1)
    return s.status()


def test_prepare_fits_stores_and_calibrates(svc):
    st = svc.status()
    assert st["ready_models"] == ["compact", "knn"] and st["calibrated"] and not st["preparing"]
    assert {s["step"]: s["state"] for s in st["steps"]} == {
        "rows": "done", "reference": "done", "model:compact": "done", "model:knn": "done", "calibration": "done"}
    assert (svc.cache / "models").is_dir() and any((svc.cache / "models").glob("*compact*.pkl.gz"))
    assert svc._calibration_file().is_file()


def test_a_second_start_reads_the_cache(svc, ds):
    s2 = prediction.Service(ds, cache=svc.cache)
    assert {m["name"]: m["cached"] for m in s2.status()["models"]}["compact"]
    s2.prepare(["compact"])
    st = wait(s2)
    steps = {s["step"]: s for s in st["steps"]}
    assert steps["model:compact"]["label"].startswith("reading") and st["calibrated"]


def test_a_start_from_the_bundle_reads_and_does_not_fit(svc, ds, tmp_path, monkeypatch):
    """What a first start after the download finds: the bundle's files only (portable model, calibration), no
    pickles. The model is read, nothing is fitted or cross-validated."""
    import shutil

    from excorr_workbench.modeling import predict
    b, fresh = ds.sha256[:12], tmp_path / "fresh"
    made = predict.portable_file("compact", b, folder=svc.cache / "models")
    if not made.exists():
        predict.save_portable(svc.models["compact"], made)
    for src, dst in [(made, predict.portable_file("compact", b, folder=fresh / "models")),
                     (svc._calibration_file(), prediction.calibration_file(b, fresh))]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(fresh))
    monkeypatch.setattr(predict, "fit", lambda *a, **k: pytest.fail("fitted although the bundle has the model"))
    s = prediction.Service(ds, cache=fresh)
    assert {m["name"]: m["cached"] for m in s.status()["models"]}["compact"]
    s.prepare(["compact"])
    st = wait(s)
    steps = {x["step"]: x for x in st["steps"]}
    assert steps["model:compact"]["state"] == "done" and steps["model:compact"]["label"].startswith("reading")
    assert st["calibrated"] and s.models["compact"].info["loaded_from"] == "portable"
    assert not list(fresh.rglob("*.pkl.gz"))


def test_records(svc):
    out = svc.predict([{"name": "a", "smiles": "c1ccc2[nH]nnc2c1", "metal": "Cu", "medium": "3.5 % NaCl",
                        "conc": "1", "conc_unit": "mM", "temperature_C": "30", "duration_h": "24"},
                       {"smiles": "not a smiles", "metal": "Cu"}], ["compact", "knn"])
    assert out["calibrated"] and out["models"] == ["compact", "knn"] and len(out["records"]) == 2
    a, b = out["records"]
    assert a["name"] == "a" and a["domain"]["verdict"] in ("inside", "borderline", "outside")
    names = {m["name"] for sec in a["sections"].values() for m in sec}
    assert {"compact_prediction", "knn_prediction", "nearest_similarity", "expected_abs_error"} <= names
    assert b["error"] and any("SMILES" in m for m in b["messages"])
    with pytest.raises(ValueError, match="No compound"):
        svc.predict([], ["compact"])


def test_tables_in_and_out(svc, tmp_path):
    f = tmp_path / "q.csv"
    f.write_text("Name;SMILES;Metal;Medium;Conc;Unit;T (°C);colour\nx;CCO;Fe;1 M HCl;1;mM;30;red\n;;Fe;;;;;\n",
                 encoding="utf-8")
    t = prediction.read_table(f)
    assert t["rows"] == 1 and t["items"][0] == {"name": "x", "smiles": "CCO", "metal": "Fe", "medium": "1 M HCl",
                                                "conc": "1", "conc_unit": "mM", "temperature_C": "30"}
    assert t["ignored"] == ["colour"]
    smi = tmp_path / "q.smi"
    smi.write_text("# list\nCCO ethanol\nc1ccccc1\n", encoding="utf-8")
    assert [i["smiles"] for i in prediction.read_table(smi)["items"]] == ["CCO", "c1ccccc1"]
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SMILES"):
        prediction.read_table(bad)

    res = svc.predict([{"smiles": "c1ccc2[nH]nnc2c1", "metal": "Cu", "medium": "NaCl"}], ["compact", "knn"])
    p = prediction.write_export(res, tmp_path / "out")                  # no suffix: CSV
    df = pd.read_csv(p)
    assert p.suffix == ".csv" and {"verdict", "compact_IP", "compact_IE_pct", "knn_IP_lo90", "nearest_similarity",
                                   "expected_abs_error_IP_median"} <= set(df.columns)


def test_api(svc, ds, config_dir):
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: svc
    c = TestClient(app, base_url="http://127.0.0.1")
    st = c.get("/api/predict/status").json()
    assert st["ready_models"] == ["compact", "knn"] and st["default_models"] == prediction.DEFAULT_MODELS
    r = c.post("/api/predict", json={"items": [{"smiles": "CCO", "metal": "Fe"}], "models": ["compact"]}, headers=H)
    assert r.status_code == 200 and r.json()["records"][0]["query"]["BaseMaterial"] == "Fe"
    assert c.post("/api/predict", json={"items": [], "models": ["nope"]}, headers=H).status_code == 400
    assert c.post("/api/predict/table", json={"path": "C:/no/such/file.csv"}, headers=H).status_code == 403
    from excorr_workbench import files
    files._CHOSEN.add(files._norm("C:/no/such/file.csv"))                 # as if the dialog had returned it
    assert c.post("/api/predict/table", json={"path": "C:/no/such/file.csv"}, headers=H).status_code == 400
    files._CHOSEN.clear()
    assert c.post("/api/predict", json={"items": [{"smiles": "CCO"}]}).status_code == 403      # the guard


def test_export_is_safe_for_spreadsheets(svc, tmp_path):
    res = svc.predict([{"name": "=HYPERLINK(1)", "smiles": "CCO", "metal": "Fe"}], ["compact"])
    p = prediction.write_export(res, tmp_path / "x.csv")
    assert pd.read_csv(p)["name"][0] == "'=HYPERLINK(1)"
    with pytest.raises(ValueError, match="full path"):
        prediction.write_export(res, "relative.csv")


def test_export_reads_back_as_the_same_queries(svc, tmp_path):
    """A saved result, loaded again as a table and predicted, gives the same query fields: the medium strength was
    lost before (the export writes medium_M, which the import did not know)."""
    items = [{"name": "a", "smiles": "c1ccc2[nH]nnc2c1", "metal": "Cu", "medium": "3.5 % NaCl", "conc": "1",
              "conc_unit": "mM", "temperature_C": "30", "duration_h": "24", "pH": "7", "method": "impedance"},
             {"name": "b", "smiles": "NC(N)=S", "alloy": "C1018", "medium": "0.5 M HCl", "conc": "200",
              "conc_unit": "ppm", "temperature_C": "25"},
             {"name": "c", "smiles": "CCO", "metal": "Mg", "medium": "NaCl"}]
    first = prediction.write_export(svc.predict(items, ["knn"]), tmp_path / "first.csv")
    t = prediction.read_table(first)
    assert t["rows"] == 3 and "medium_M" in t["columns"]
    second = prediction.write_export(svc.predict(t["items"], ["knn"]), tmp_path / "second.csv")
    a, b = pd.read_csv(first), pd.read_csv(second)
    fields = ["name", "smiles", "base_metal", "alloy", "medium_family", "medium_M", "conc_mM", "T_C", "time_h", "pH",
              "method"]
    assert a["medium_M"].notna().sum() == 2
    for c in fields:
        if pd.api.types.is_numeric_dtype(a[c]):
            assert a[c].to_numpy() == pytest.approx(b[c].to_numpy(), rel=1e-9, nan_ok=True), c
        else:
            assert a[c].fillna("").tolist() == b[c].fillna("").tolist(), c


def test_table_from_german_excel(tmp_path):
    f = tmp_path / "g.csv"
    f.write_bytes("SMILES;Metal;T (°C);conc_mM;medium_family;medium_conc_M\nCCO;Fe;30;5;HCl;1\n".encode("cp1252"))
    t = prediction.read_table(f)
    assert t["ignored"] == [] and t["items"][0] == {"smiles": "CCO", "metal": "Fe", "temperature_C": "30",
                                                    "conc": "5", "conc_unit": "mM", "medium": "1 M HCl"}


def test_failed_steps_are_retried_and_late_models_fitted(ds, tmp_path, monkeypatch):
    s = prediction.Service(ds, cache=tmp_path)
    real = s._fit
    calls = {"n": 0}

    def flaky(name):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("broken file")
        real(name)
    monkeypatch.setattr(s, "_fit", flaky)
    s.prepare(["knn"])
    st = wait(s)
    assert {x["step"]: x["state"] for x in st["steps"]}["model:knn"] == "failed"
    s.prepare(["knn"])                                   # asking again retries
    assert wait(s)["ready_models"] == ["knn"]
    s.prepare(["knn", "compact"])                        # a model asked for later
    assert wait(s)["ready_models"] == ["compact", "knn"]


def test_options_and_check_api(svc, ds, config_dir):
    """/options and /check: from the training rows when they are loaded; before that the static lists and fewer
    checks (a new service, nothing prepared), without waiting and without starting the preparation."""
    app = create_app(None, "no data")
    c = TestClient(app, base_url="http://127.0.0.1")
    fresh = prediction.Service(ds, cache=svc.cache)
    app.dependency_overrides[routes_predict.service] = lambda: fresh
    o = c.get("/api/predict/options").json()
    assert o["ready"] is False and o["alloys"] == [] and "Fe" in [m["value"] for m in o["metals"]]
    r = c.post("/api/predict/check", json={"items": [{"smiles": "CCO", "alloy": "AZ31", "method": "divination"}]},
               headers=H).json()
    assert not r["rows_loaded"] and r["note"] and r["records"][0]["metal"]["value"] == "Mg"
    assert r["records"][0]["method"]["known"] is None
    assert fresh.d is None and not fresh.status()["preparing"]                  # nothing was started

    app.dependency_overrides[routes_predict.service] = lambda: svc
    o = c.get("/api/predict/options").json()
    counts = svc.d.BaseMaterial.astype(str).value_counts()
    assert o["ready"] and {m["value"]: m["rows"] for m in o["metals"]} == {k: int(n) for k, n in counts.items() if n}
    assert o["alloys"] and all(set(a) == {"value", "metal", "rows"} for a in o["alloys"])
    r = c.post("/api/predict/check", json={"items": [
        {"smiles": "CCO", "alloy": "mild steel", "composition": "C 0,2, Mn 0,5", "medium": "1 M HCl",
         "method": "divination"},
        {"smiles": None, "metal": 7, "conc": {"x": 1}, "temperature_C": [1]}]}, headers=H)
    assert r.status_code == 200
    a, b = r.json()["records"]
    assert a["metal"]["how"].startswith("from the alloy") and a["composition"]["basis"] == "printed"
    assert a["composition"]["elements"]["C"] == 0.2 and a["method"]["known"] is False
    assert b["messages"]
    too_many = c.post("/api/predict/check", json={"items": [{"smiles": "C"}] * (prediction.MAX_QUERIES + 1)},
                      headers=H)
    assert too_many.status_code == 400
    assert c.post("/api/predict/check", json={"items": []}).status_code == 403                  # the guard


def test_composition_in_tables_and_results(svc, tmp_path):
    """A composition column is read (also as material_composition), predicted with, exported and read back."""
    f = tmp_path / "c.csv"
    f.write_text("SMILES;alloy;composition, wt%;medium\nCCO;AZ31;Al 3,1, Zn 0,9 (wt%);NaCl\n", encoding="utf-8")
    t = prediction.read_table(f)
    assert t["ignored"] == [] and t["items"][0]["material_composition"] == "Al 3,1, Zn 0,9 (wt%)"
    f2 = tmp_path / "c2.csv"
    f2.write_text("smiles,material_composition\nCCO,C 0.2\n", encoding="utf-8")
    assert prediction.read_table(f2)["items"][0] == {"smiles": "CCO", "material_composition": "C 0.2"}
    res = svc.predict(t["items"] + [{"smiles": "CCO", "metal": "Fe"}], ["knn"])
    assert res["records"][0]["query"]["material_composition"] == "Al 3.1, Zn 0.9 (wt%)"
    assert res["records"][1]["query"]["material_composition"] is None
    rows_ = prediction.export_rows(res)
    assert rows_[0]["composition"] == "Al 3.1, Zn 0.9 (wt%)" and list(rows_[0]).index("composition") == 4
    back = prediction.read_table(prediction.write_export(res, tmp_path / "out.csv"))
    assert back["items"][0]["material_composition"] == "Al 3.1, Zn 0.9 (wt%)"
    assert "material_composition" not in back["items"][1]


def test_materials_api(svc, config_dir):
    """Own alloys: listed, saved, renamed and deleted through the API; both changing routes need the header X-ExCorr
    (the app's guard for every request that is not GET, HEAD or OPTIONS); a prediction of an own alloy exports its
    composition with the basis "own alloy"."""
    from excorr_workbench import materials
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: svc
    c = TestClient(app, base_url="http://127.0.0.1")
    assert c.get("/api/predict/materials").json()["materials"] == []
    body = {"name": "my AZ31", "metal": "Mg", "composition": {"Al": 2.9, "Zn": 0.8, "Mn": 0.3}}
    assert c.post("/api/predict/materials", json=body).status_code == 403
    r = c.post("/api/predict/materials", json=body, headers=H)
    assert r.status_code == 200 and r.json()["saved"]["name"] == "my AZ31"
    assert r.json()["materials"][0]["text"] == "Mn 0.3, Al 2.9, Zn 0.8, Mg bal (wt%)"
    assert materials.path().parent == config_dir                                      # the test's settings folder
    assert c.post("/api/predict/materials", json={**body, "composition": {"W": 1}}, headers=H).status_code == 400
    chk = c.post("/api/predict/check", json={"items": [{"smiles": "CCO", "material": "MY az31"}]}, headers=H).json()
    rec = chk["records"][0]
    assert rec["composition"]["own"] and rec["composition"]["elements"]["Al"] == 2.9 and rec["metal"]["value"] == "Mg"
    res = svc.predict([{"smiles": "CCO", "material": "my AZ31"}, {"smiles": "CCO", "material": "Mg"}], ["knn"])
    rows_ = prediction.export_rows(res)
    assert rows_[0]["composition_basis"] == "own alloy" and rows_[0]["alloy"] == "my AZ31"
    assert rows_[1]["composition_basis"] == "none" and rows_[1]["base_metal"] == "Mg"
    r = c.post("/api/predict/materials", json={**body, "name": "AZ31 mine", "replaces": "my AZ31"}, headers=H)
    assert [m["name"] for m in r.json()["materials"]] == ["AZ31 mine"]
    assert c.delete("/api/predict/materials/AZ31%20mine").status_code == 403
    assert c.delete("/api/predict/materials/AZ31%20mine", headers=H).json()["materials"] == []
    assert c.delete("/api/predict/materials/AZ31%20mine", headers=H).status_code == 404
    f = config_dir / "t.csv"
    f.write_text("SMILES,material,metal\nCCO,AZ31,Mg\n", encoding="utf-8")
    assert prediction.read_table(f)["items"][0] == {"smiles": "CCO", "material": "AZ31", "metal": "Mg"}
