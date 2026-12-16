"""Training sets with the user's own samples (training.py), the weighted and pruned model store (predict.get_own,
prune_own), the prediction service's refit in the background (prediction.Service) and its routes. Without own samples
nothing may differ from a workbench that has none: same frame, id, model files and predictions."""
import hashlib
import json
import os
import threading
import time
import types

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from excorr_workbench import config, own, prediction, routes_predict, training
from excorr_workbench.modeling import features, models, predict, rows, uncertainty
from excorr_workbench.server import create_app
from test_modeling import synthetic_release

H = {"X-ExCorr": "1"}
BTA = "c1ccc2[nH]nnc2c1"
NEW = "CCCCCCCCCCCCCCCCN"            # not among the structures of the synthetic release


@pytest.fixture(autouse=True)
def folders(config_dir):
    """Settings, data folder (own store) and cache of each test in its own temporary folders."""
    yield config_dir


@pytest.fixture(scope="module")
def rel_file(tmp_path_factory):
    f = tmp_path_factory.mktemp("rel") / "excorr_v2_0.parquet"
    synthetic_release().to_parquet(f)
    return f


@pytest.fixture(scope="module")
def d(rel_file):
    return rows.load(rel_file)


@pytest.fixture()
def ds(rel_file):
    return types.SimpleNamespace(path=rel_file, sha256=hashlib.sha256(rel_file.read_bytes()).hexdigest())


def table(rows_, cols=("SMILES", "metal", "medium", "conc_mM", "T", "IE")):
    frame = pd.DataFrame([list(r) for r in rows_], columns=range(len(cols)), dtype=object)
    return own.Table(list(cols), frame, list(range(2, 2 + len(rows_))), file="mine.csv")


MAP = {"isomeric_SMILES": 0, "BaseMaterial": 1, "AggressiveComponent": 2, "conc_mM": 3, "Temperatue_Celsius": 4,
       "IE": 5}


def add(rows_, label="mine"):
    return own.add(table(rows_), MAP, None, skip_duplicates=False, label=label)


def fake_calibration(self):
    """The 5-fold cross-validation takes long; the tests of the training sets need a calibration only to finish."""
    d_ = self.d
    self.cal = uncertainty.calibrate(d_, d_["y"].to_numpy() + 0.1, np.arange(len(d_)) % 5, model="compact",
                                     scheme="kfold5")


def wait(s, timeout=300):
    t0 = time.time()
    while s.status()["preparing"] and time.time() - t0 < timeout:
        time.sleep(0.05)
    return s.status()


# =============================================================================================== (1) nothing changes
def test_without_own_samples_the_release_frame_itself(d):
    for sp, samples in ((None, own.empty()), (training.RELEASE, None), ({"use_own": False}, own.empty())):
        ts = training.build(d, sp, samples=samples)
        assert ts.frame is d and ts.weights is None and ts.id == d.attrs["build"] and ts.own_rows == 0
    # samples in the store but switched off, or none usable: still the release alone
    add([[BTA, "Cu", "1 M HCl", "1", "25", "80"]])
    s = own.samples()
    assert training.build(d, {"use_own": False}).frame is d
    bad = s.assign(IE=np.nan)
    assert training.build(d, {"use_own": True}, samples=bad).frame is d


def test_without_own_samples_same_files_and_predictions(ds, d, monkeypatch):
    """The service with an empty store fits exactly what the unchanged functions fit (models.make(...).fit on
    rows.load), stores it under the release build's file names, and predicts the same values bit for bit."""
    monkeypatch.setattr(prediction.Service, "_calibrate", fake_calibration)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(["knn", "gp"])
    st = wait(s)
    assert st["ready_models"] == ["gp", "knn"] and st["training"]["ready_id"] == s.build
    assert not st["training"]["stale"] and st["training"]["own_rows_used"] == 0
    assert s.active.frame is s.d and s.active.weights is None
    names = sorted(p.name for p in (s.cache / "models").glob("*.pkl.gz"))
    assert names == sorted(predict.model_file(n, s.build, None, s.cache / "models").name for n in ("gp", "knn"))
    assert prediction.calibration_file(s.build, s.cache) == s._calibration_file()
    assert {x["step"] for x in st["steps"]} == {"rows", "reference", "model:knn", "model:gp", "calibration"}
    items = [{"smiles": BTA, "metal": "Cu", "medium": "3.5 % NaCl", "conc": "1", "conc_unit": "mM",
              "temperature_C": "30"}, {"smiles": "CCO", "metal": "Fe", "medium": "1 M HCl"}]
    res = s.predict(items, ["knn", "gp"])
    assert res["training"]["id"] == s.build and res["training"]["own_rows"] == 0
    q, _ = predict.build_queries(items, d)
    for name in ("knn", "gp"):
        mean, lo, hi = models.make(name).fit(d, d["y"]).predict(q)
        got = [next(m["value"] for m in r["sections"]["models"] if m["name"] == f"{name}_prediction")
               for r in res["records"]]
        assert [g[0] for g in got] == [float(x) for x in mean]                  # bit for bit
        assert [g[1] for g in got] == [float(x) for x in lo] and [g[2] for g in got] == [float(x) for x in hi]
    ref = uncertainty.Reference(d)
    old = uncertainty.assess(q, models={}, reference=ref)
    assert [r["sections"]["chemistry"] for r in res["records"]] == [prediction.clean(r["sections"]["chemistry"])
                                                                    for r in old]
    assert not any("own_values" in a for r in res["records"] for a in r.get("analogues", []))
    exp = prediction.export_rows(res)
    assert exp[0]["training_set"] == s.build and exp[0]["training_own_samples"] == 0


def test_weights_without_an_id_are_refused(d):
    with pytest.raises(ValueError, match="set_id"):
        predict.get("knn", d, weights=np.ones(len(d)))


# =============================================================================================== (2) with own rows
def test_the_frame_with_own_rows(d):
    add([[BTA, "Cu", "3.5 % NaCl", "1", "25", "-40"],                      # an accelerator: negative IP kept
         [NEW, "Zn", "0.1 M Na2SO4", "2", "30", "100"],                      # a new metal; IE 100 capped at 99.99
         ["NC(N)=S", "", "", "", "", "55"],                                  # no metal, no medium: still used
         ["not a smiles", "Cu", "1 M HCl", "1", "25", "50"]], label="first")
    ts = training.build(d, {"use_own": True, "own_factor": 4})
    n = len(d)
    f = ts.frame
    assert ts.own_rows == 3 and len(f) == n + 3 and ts.id.startswith(d.attrs["build"] + "-own-")
    assert f.attrs["build"] == d.attrs["build"] and f.attrs["training_set"] == ts.id
    # the release part is unchanged
    part = f.iloc[:n][list(d.columns)].reset_index(drop=True)
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            assert list(f[c].cat.categories[:len(d[c].cat.categories)]) == list(d[c].cat.categories), c
            assert part[c].astype(str).tolist() == d[c].astype(str).tolist(), c
        else:
            assert part[c].dtype == d[c].dtype, c
            pd.testing.assert_series_equal(part[c], d[c], check_names=False)
    assert not f[training.MARK].iloc[:n].any() and f[training.MARK].iloc[n:].all()
    o = f.iloc[n:]
    assert o["paper_group"].str.startswith("own:").all() and o["own_label"].tolist() == ["first"] * 3
    ie = np.array([-40.0, 100.0, 55.0])
    want = np.sort(-np.log10(1 - np.minimum(ie, 99.99) / 100))
    assert np.allclose(np.sort(o["y"].to_numpy(float)), want)
    assert (o["y"] < 0).sum() == 1 and o["y"].max() == pytest.approx(4.0)
    assert set(o["BaseMaterial"].astype(str)) == {"Cu", "Zn", "(none)"} and "Zn" in f["BaseMaterial"].cat.categories
    assert ts.weights[:n].tolist() == [1.0] * n and ts.weights[n:].tolist() == [4.0] * 3
    # one consistent category list for the features: the release's first, new ones after them
    fe = features.Features("compact").fit(f)
    for c, cats in fe.categories.items():
        if c in d.columns and isinstance(d[c].dtype, pd.CategoricalDtype):
            assert cats[:len(d[c].cat.categories)] == list(d[c].cat.categories)
    assert fe.transform(f).shape[0] == len(f)


def test_the_id_rules(d):
    add([[BTA, "Cu", "3.5 % NaCl", "1", "25", "40"], ["NC(N)=S", "Fe", "1 M HCl", "1", "30", "70"]], label="a")
    add([[NEW, "Cu", "3.5 % NaCl", "5", "25", "90"]], label="b")
    s = own.samples()
    labels = {b["id"]: b["label"] for b in own.batches()}
    base = training.build(d, {"own_factor": 3}, samples=s, labels=labels).id
    # the order of the store and the labels do not count
    assert training.build(d, {"own_factor": 3}, samples=s.iloc[::-1], labels=labels).id == base
    assert training.build(d, {"own_factor": 3}, samples=s, labels={k: "x" for k in labels}).id == base
    # a value, a row, the factor do
    changed = s.copy()
    changed.loc[0, "IE"] = 41.0
    assert training.build(d, {"own_factor": 3}, samples=changed, labels=labels).id != base
    assert training.build(d, {"own_factor": 3}, samples=s.iloc[1:], labels=labels).id != base
    assert training.build(d, {"own_factor": 3.5}, samples=s, labels=labels).id != base
    cond = s.copy()
    cond.loc[0, "Temperatue_Celsius"] = 26.0
    assert training.build(d, {"own_factor": 3}, samples=cond, labels=labels).id != base


def test_a_heavily_weighted_own_sample_pulls_the_model(d):
    """A measured compound on Cu in NaCl, measured again by the user with a much lower value: the weighted models
    predict that sample's conditions closer to the user's value than the release-only models."""
    add([[BTA, "Cu", "3.5 % NaCl", "5", "30", "-50"]])
    ts = training.build(d, {"own_factor": 50})
    q, _ = predict.build_queries([{"smiles": BTA, "metal": "Cu", "medium": "3.5 % NaCl", "conc_mM": "5",
                                   "temperature_C": "30"}], d)
    own_y = float(ts.frame["y"].iloc[-1])
    for name in ("knn", "gp", "rf", "lgbm_fp"):          # rf and lgbm_fp: a few seconds on these rows
        plain = predict.fit(name, d).predict(q)[0][0]
        mine = predict.fit(name, ts.frame, weights=ts.weights).predict(q)[0][0]
        assert abs(mine - own_y) < abs(plain - own_y), name
    m, loaded = predict.get("knn", ts.frame, config.cache_dir() / "models", weights=ts.weights, set_id=ts.id)
    assert not loaded and m.info["training_set"]["id"] == ts.id
    assert predict.model_file("knn", ts.id, None, config.cache_dir() / "models").exists()
    assert not (config.cache_dir() / "models" / "portable").exists()            # no portable file for own sets
    m2, loaded2 = predict.get("knn", ts.frame, config.cache_dir() / "models", weights=ts.weights, set_id=ts.id)
    assert loaded2 and m2.info["loaded_from"] == "pickle"


# =============================================================================================== (5) pruning
def test_old_own_model_files_are_pruned(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    keep = ["abc__knn__v1.pkl.gz", "abc__gp__v1.pkl.gz", "abc-own-0000000001__gp__v1.pkl.gz", "other.txt"]
    for name in keep:
        (folder / name).write_bytes(b"x")
    t = time.time() - 1000
    for k in range(4):
        p = folder / f"abc-own-{k:010d}__knn__v1.pkl.gz"
        p.write_bytes(b"x")
        os.utime(p, (t + k, t + k))
    gone = predict.prune_own("knn", folder)
    assert sorted(p.name for p in gone) == ["abc-own-0000000000__knn__v1.pkl.gz", "abc-own-0000000001__knn__v1.pkl.gz"]
    left = sorted(p.name for p in folder.iterdir())
    assert left == sorted(keep + ["abc-own-0000000002__knn__v1.pkl.gz", "abc-own-0000000003__knn__v1.pkl.gz"])


def test_get_own_keeps_two_sets(d):
    folder = config.cache_dir() / "models"
    predict.get("knn", d, folder)                                          # the release model: never pruned
    ids = []
    for k, ie in enumerate(("10", "20", "30")):
        if k:
            own.remove_batch(own.batches()[0]["id"])
        add([[BTA, "Cu", "3.5 % NaCl", "1", "25", ie]])
        ts = training.build(d, {"own_factor": 3})
        predict.get("knn", ts.frame, folder, weights=ts.weights, set_id=ts.id)
        ids.append(ts.id)
        time.sleep(0.02)
    have = sorted(p.name.split("__")[0] for p in folder.glob("*__knn__*.pkl.gz"))
    assert have == sorted([d.attrs["build"]] + ids[1:])


# =============================================================================================== (6) the reference
def test_the_reference_finds_and_labels_own_samples(d):
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "75"], [NEW, "Cu", "3.5 % NaCl", "2", "25", "80"]],
        label="my lab, 2026")
    ts = training.build(d, {"own_factor": 3})
    ref = uncertainty.Reference(ts.frame)
    rec = uncertainty.assess([{"smiles": NEW, "metal": "Cu", "medium": "3.5 % NaCl", "conc_mM": "1",
                               "temperature_C": "25"}], reference=ref)[0]
    nn = next(m for m in rec["sections"]["chemistry"] if m["name"] == "nearest_similarity")
    assert nn["value"] == 1.0 and "your samples (my lab, 2026)" in nn["context"]
    a = rec["analogues"][0]
    assert a["similarity"] == 1.0 and a["own_values"] == 2 and a["batches"] == ["my lab, 2026"] and a["dois"] == []
    cd = next(m for m in rec["sections"]["conditions"] if m["name"] == "condition_distance_near")
    assert "your sample, my lab, 2026" in cd["context"]
    assert "your sample" in uncertainty.format_record(rec)
    # the release alone: no own marks
    rec0 = uncertainty.assess([{"smiles": BTA, "metal": "Cu"}], reference=uncertainty.Reference(d))[0]
    assert all("own_values" not in x for x in rec0["analogues"])


# =============================================================================================== settings
def test_settings_default_validate_and_keep_other_keys():
    assert training.settings() == {"use_own": True, "own_factor": 3.0}
    config.save({"data": "C:/x.parquet", "other": [1]})
    assert training.save_settings(own_factor=7) == {"use_own": True, "own_factor": 7.0}
    assert training.save_settings(use_own=False)["use_own"] is False
    cfg = config.load()
    assert cfg["data"] == "C:/x.parquet" and cfg["other"] == [1] and cfg["training"] == {"use_own": False,
                                                                                          "own_factor": 7.0}
    for bad in (0, -1, 0.5, 51, float("nan"), "x"):
        with pytest.raises(ValueError):
            training.save_settings(own_factor=bad)
    config.save({"training": {"use_own": "yes", "own_factor": 500}})
    assert training.settings() == {"use_own": True, "own_factor": 3.0}               # unusable values: defaults


# =============================================================================================== (3) the service
def test_the_service_refits_in_the_background(ds, d, monkeypatch):
    monkeypatch.setattr(prediction.Service, "_calibrate", fake_calibration)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(["knn", "gp"])
    wait(s)
    assert s.status()["training"]["ready_id"] == s.build
    item = [{"smiles": NEW, "metal": "Cu", "medium": "3.5 % NaCl", "conc_mM": "1"}]
    before = s.predict(item, ["knn", "gp"])
    # block the fits of a new set until released, to predict meanwhile
    gate, fitted = threading.Event(), []
    real = prediction.Service._fit

    def slow(self, name, ts=None):
        ts = ts or self._building
        fitted.append((ts.id, name))
        if ts.own_rows:
            assert gate.wait(60)
        return real(self, name, ts)
    monkeypatch.setattr(prediction.Service, "_fit", slow)
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    st = s.status()                                        # the store file changed: seen here, refit started
    assert st["training"]["stale"] and st["preparing"] and st["training"]["own_in_store"] == 1
    t0 = time.time()
    while s.pending is None and time.time() - t0 < 30:
        time.sleep(0.02)
    st = s.status()
    assert st["training"]["preparing_id"] and st["training"]["preparing_id"] != s.build
    assert st["training"]["ready_id"] == s.build and st["ready_models"] == ["gp", "knn"]
    mid = s.predict(item, ["knn", "gp"])                   # the old models answer meanwhile
    assert mid["training"]["id"] == s.build and mid["records"] == before["records"]
    gate.set()
    st = wait(s)
    new_id = st["training"]["ready_id"]
    assert new_id.startswith(s.build + "-own-") and not st["training"]["stale"] and st["training"]["preparing_id"] is None
    assert st["training"]["own_rows_used"] == 1
    labels = {x["step"]: x["label"] for x in st["steps"]}
    assert "on ExCorr 2.0 and 1 of your samples (each counts 3 times)" in labels["model:knn"]
    after = s.predict(item, ["knn", "gp"])
    assert after["training"] == {**after["training"], "id": new_id, "own_rows": 1, "own_factor": 3.0}
    assert any(a.get("own_values") for a in after["records"][0]["analogues"])

    # two quick changes: the service ends on the last one without fitting the first one through
    gate.clear()
    fitted.clear()
    training.save_settings(own_factor=5)
    s.training_changed()
    t0 = time.time()
    while not fitted and time.time() - t0 < 30:
        time.sleep(0.02)
    training.save_settings(own_factor=7)
    s.training_changed()
    assert sum(t.name == "excorr-prediction" for t in threading.enumerate()) == 1
    gate.set()
    st = wait(s)
    want = training.build(d, {"own_factor": 7}).id
    assert st["training"]["ready_id"] == want and not st["training"]["stale"]
    first = {i for i, _ in fitted} - {want}
    assert len(first) == 1 and sum(1 for i, _ in fitted if i in first) == 1        # one fit of the obsolete set
    # switched off: back to the release models (read from the cache, not fitted again)
    fitted.clear()
    training.save_settings(use_own=False)
    st = s.status()
    st = wait(s)
    assert st["training"]["ready_id"] == s.build and s.active.frame is s.d
    assert s.predict(item, ["knn", "gp"])["records"] == before["records"]


# =============================================================================================== (4) the routes
def test_the_routes(ds, monkeypatch, table_file):
    monkeypatch.setattr(prediction.Service, "_calibrate", fake_calibration)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(["knn"])
    wait(s)
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: s
    c = TestClient(app, base_url="http://127.0.0.1")
    t = c.get("/api/predict/status").json()["training"]
    assert t["use_own"] is True and t["own_factor"] == 3.0 and t["ready_id"] == s.build and t["own_in_store"] == 0
    assert t["factor_range"] == [1.0, 50.0] and not t["stale"] and "ExCorr 2.0 only" in t["calibration"]
    assert c.post("/api/predict/training", json={"own_factor": 5}).status_code == 403              # no header
    for bad in (0, 51, -3):
        r = c.post("/api/predict/training", json={"own_factor": bad}, headers=H)
        assert r.status_code == 400 and "weight" in r.json()["detail"]
    assert c.post("/api/predict/training", json={"own_factor": "x"}, headers=H).status_code == 422
    r = c.post("/api/predict/training", json={"own_factor": 5, "use_own": True}, headers=H)
    assert r.status_code == 200 and r.json()["training"]["own_factor"] == 5.0
    assert json.loads((config.config_dir() / "config.json").read_text(encoding="utf-8"))["training"] == {
        "use_own": True, "own_factor": 5.0}
    # adding and removing a batch on the page Your data refits the service the app holds
    from excorr_workbench import files
    from excorr_workbench.data import Dataset
    app2 = create_app(Dataset(table_file))
    app2.state.prediction = s
    c2 = TestClient(app2, base_url="http://127.0.0.1")
    f = config.config_dir().parent / "mine.csv"
    f.write_text("SMILES,metal,IE\n" + NEW + ",Cu,80\n", encoding="utf-8")
    files._CHOSEN.add(files._norm(str(f)))
    try:
        r = c2.post("/api/own/read", json={"path": str(f)}, headers=H).json()
        a = c2.post("/api/own/add", json={"token": r["token"], "mapping": r["mapping"]}, headers=H).json()
    finally:
        files._CHOSEN.clear()
    assert a["added"] == 1 and a["models"]["refitting"] and a["models"]["refit_seconds"] > 0
    st = wait(s)
    assert st["training"]["own_rows_used"] == 1 and st["training"]["ready_id"] != s.build
    bid = own.batches()[0]["id"]
    rm = c2.delete(f"/api/own/batches/{bid}", headers=H).json()
    assert rm["removed"] == 1 and rm["models"]["use_own"] is True
    assert wait(s)["training"]["ready_id"] == s.build


# =============================================================================================== (7) the state machine
# The audit of a79fae4 (findings 1-4): each test below failed on that commit. The fits are gated with events, never
# synchronised by sleeping; every wait has a timeout, so a bug makes a test fail, not hang.
def gated_fits(monkeypatch, gates=None, started=None, fail=None):
    """Service._fit with, for sets with own rows, an event to wait for per model (gates), an event set when that fit
    begins (started) and a failure (fail(name, ts) True: RuntimeError). Returns the log of (set id, model)."""
    real = prediction.Service._fit
    log = []

    def fit(self, name, ts=None):
        ts = ts or self._building
        log.append((ts.id, name))
        if ts.own_rows:
            if started and name in started:
                started[name].set()
            if gates and name in gates:
                assert gates[name].wait(15)
            if fail and fail(name, ts):
                raise RuntimeError("boom")
        return real(self, name, ts)
    monkeypatch.setattr(prediction.Service, "_fit", fit)
    return log


def ready_service(ds, monkeypatch, names=("knn",)):
    monkeypatch.setattr(prediction.Service, "_calibrate", fake_calibration)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(list(names))
    st = wait(s, timeout=60)
    assert st["ready_models"] == sorted(names) and st["training"]["ready_id"] == s.build
    return s


def ev(n=1):
    return [threading.Event() for _ in range(n)] if n > 1 else threading.Event()


def test_finding1_an_abandoned_set_never_satisfies_another(ds, monkeypatch):
    """B (own samples) fits knn, then gp; while gp runs the samples are switched off: the loop returns to the ready
    set A and fits gp and rf for A. On a79fae4 the "done" step model:gp of B counted for A: endless loop."""
    s = ready_service(ds, monkeypatch)
    gates, started = {"knn": ev(), "gp": ev()}, {"knn": ev(), "gp": ev()}
    log = gated_fits(monkeypatch, gates, started)
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    s.status()                                             # the store changed: B is prepared
    assert started["knn"].wait(15)
    s.prepare(["gp", "rf"])                                # asked for while B is prepared
    gates["knn"].set()
    assert started["gp"].wait(15)                          # B's gp fit runs
    training.save_settings(use_own=False)
    s.status()                                             # back to A's spec
    gates["gp"].set()
    st = wait(s, timeout=15)
    assert not st["preparing"], "the preparation did not end"
    assert st["ready_models"] == ["gp", "knn", "rf"] and st["training"]["ready_id"] == s.build
    assert not st["training"]["stale"] and st["training"]["preparing_id"] is None
    steps = {x["step"]: x for x in st["steps"]}
    assert all(steps[f"model:{n}"]["set"] == s.build and steps[f"model:{n}"]["state"] == "done" for n in ("gp", "rf"))
    assert (s.build, "gp") in log and (s.build, "rf") in log


def test_finding2_a_failed_fit_keeps_the_ready_set(ds, monkeypatch):
    """gp fails for sets with own rows: the ready set (knn and gp) stays and keeps answering with both models, the
    status says why, and an empty POST /api/predict/training retries. On a79fae4 the own set replaced it without gp."""
    s = ready_service(ds, monkeypatch, ("knn", "gp"))
    broken = {"gp": True}
    gated_fits(monkeypatch, fail=lambda name, ts: broken.get(name, False))
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    s.status()
    st = wait(s, timeout=30)
    t = st["training"]
    assert not st["preparing"] and t["ready_id"] == s.build and st["ready_models"] == ["gp", "knn"]
    assert t["stale"] and t["preparing_id"] is None and t["failed_id"].startswith(s.build + "-own-")
    assert "failed at the step" in t["error"] and "Gaussian process" in t["error"] and "boom" in t["error"]
    assert "ExCorr 2.0 only keep answering" in t["error"]
    res = s.predict([{"smiles": NEW, "metal": "Cu", "medium": "3.5 % NaCl"}], ["knn", "gp"])
    assert res["models"] == ["knn", "gp"] and res["training"]["id"] == s.build
    assert s.prepare(["knn", "gp"])["training"]["ready_id"] == s.build      # no change: retried, fails again
    assert wait(s, timeout=30)["training"]["error"]
    broken["gp"] = False
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: s
    r = TestClient(app, base_url="http://127.0.0.1").post("/api/predict/training", json={}, headers=H)
    assert r.status_code == 200
    st = wait(s, timeout=30)
    t = st["training"]
    assert t["ready_id"].startswith(s.build + "-own-") and t["error"] is None and not t["stale"]
    assert st["ready_models"] == ["gp", "knn"]


def test_finding3_one_thread_only_the_owner_clears_the_flag(ds, monkeypatch):
    """A thread that has finished its work but not yet ended must not clear the flag of the thread started after
    it. On a79fae4 it did, and the next change started a second thread."""
    s = ready_service(ds, monkeypatch)
    hold, held = ev(2)
    orig = prediction.Service._loop
    first = [True]

    def loop(self, *a):
        orig(self, *a)
        if first[0]:
            first[0] = False
            held.set()
            assert hold.wait(15)                           # finished, its finally not yet run
    monkeypatch.setattr(prediction.Service, "_loop", loop)
    gates, started = {"knn": ev()}, {"knn": ev()}
    gated_fits(monkeypatch, gates, started)
    s.training_changed()                                   # T1: nothing to do, ends
    assert held.wait(15)
    t1 = s._thread
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    s.training_changed()                                   # T2, started while T1 has not ended
    assert started["knn"].wait(15) and s._thread is not t1
    hold.set()
    t1.join(15)
    assert not t1.is_alive()
    assert s._running, "the first thread cleared the flag of the second"
    training.save_settings(own_factor=9)
    s.training_changed()
    assert sum(t.name == "excorr-prediction" and t.is_alive() for t in threading.enumerate()) == 1
    gates["knn"].set()
    st = wait(s, timeout=30)
    assert st["training"]["ready_id"] == training.build(s.d, {"own_factor": 9}).id


def test_finding4_a_failed_reference_leaves_no_phantom_refit(ds, monkeypatch):
    """The reference of the own set fails: no pending set is left (preparing_id None while nothing prepares), the
    status says why, no model of that set is fitted, and asking again retries. On a79fae4 preparing_id stayed set."""
    s = ready_service(ds, monkeypatch)
    log = gated_fits(monkeypatch)
    real = uncertainty.Reference

    def bad(frame):
        if training.MARK in frame.columns:
            raise MemoryError("no memory")
        return real(frame)
    monkeypatch.setattr(uncertainty, "Reference", bad)
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    s.status()
    st = wait(s, timeout=30)
    t = st["training"]
    assert not st["preparing"] and t["preparing_id"] is None and t["preparing"] is None
    assert t["stale"] and t["ready_id"] == s.build and "reference" in t["error"] and "MemoryError" in t["error"]
    assert not [x for x in log if x[0] != s.build]                     # its models were not fitted
    monkeypatch.setattr(uncertainty, "Reference", real)
    s.prepare(["knn"])                                                 # asking again retries
    st = wait(s, timeout=30)
    assert st["training"]["ready_id"].startswith(s.build + "-own-") and st["training"]["error"] is None


def test_a_store_that_cannot_be_read_is_an_error_not_an_empty_set(ds, monkeypatch):
    """own.samples() raises StoreUnavailable (another program holds the file): the status still answers, the ready
    set (with the samples) keeps answering, the error says so, and a retry after the file is free goes on. Never a
    silent switch to "no own samples"."""
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    monkeypatch.setattr(prediction.Service, "_calibrate", fake_calibration)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(["knn"])
    st = wait(s, timeout=60)
    own_id = st["training"]["ready_id"]
    assert own_id.startswith(s.build + "-own-")
    real = own.samples

    def held():
        raise own.StoreUnavailable("the file is held by another program")
    monkeypatch.setattr(own, "samples", held)
    s._store_count = (None, 0)                             # the next status reads the store again
    st = s.status()
    assert st["training"]["own_in_store"] is None
    s.training_changed()
    st = wait(s, timeout=30)
    t = st["training"]
    assert t["ready_id"] == own_id and t["stale"] and not st["preparing"] and t["preparing_id"] is None
    assert "cannot be read at the moment" in t["error"] and "keep answering" in t["error"]
    assert s.predict([{"smiles": NEW, "metal": "Cu"}], ["knn"])["training"]["id"] == own_id
    # a first start while the store is held: ExCorr 2.0 alone answers, and the error says why
    s2 = prediction.Service(ds, cache=config.cache_dir())
    s2.prepare(["knn"])
    t2 = wait(s2, timeout=60)["training"]
    assert t2["ready_id"] == s2.build and t2["stale"] and "cannot be read" in t2["error"]
    monkeypatch.setattr(own, "samples", real)
    s.training_changed()                                   # the retry
    t = wait(s, timeout=30)["training"]
    assert t["ready_id"] == own_id and t["error"] is None and not t["stale"]
    s2.prepare(["knn"])
    t2 = wait(s2, timeout=30)["training"]
    assert t2["ready_id"] == own_id and t2["error"] is None


def test_a_closed_service_stops_and_writes_nothing_more(ds, monkeypatch):
    """A new data file gives a new service (routes_predict.service closes the old one): the old thread finishes the
    fit that runs, starts no other one, and ends."""
    s = ready_service(ds, monkeypatch, ("knn", "gp"))
    gates, started = {"knn": ev()}, {"knn": ev()}
    log = gated_fits(monkeypatch, gates, started)
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    s.status()
    assert started["knn"].wait(15)
    t = s._thread
    s.close()
    gates["knn"].set()
    t.join(15)
    assert not t.is_alive() and not s._running and s.pending is None
    assert [n for i, n in log if i != s.build] == ["knn"]              # gp of the own set never started
    s.training_changed()
    assert not s._running                                              # a closed service never starts again


# =============================================================================================== (8) what the page says
def test_messages_options_and_verdict_count_own_rows(d):
    add([[NEW, "Pt", "0.5 M H2SO4", "1", "25", "60"], [BTA, "Pt", "0.5 M H2SO4", "2", "25", "70"],
         [BTA, "Cu", "3.5 % NaCl", "1", "25", "80"]], label="lab")
    ts = training.build(d, {"own_factor": 3})
    item = {"smiles": NEW, "metal": "Pt", "medium": "0.5 M H2SO4", "conc_mM": "1"}
    assert "the data hold no rows on the base metal 'Pt'" in predict.build_queries([item], d)[1][0]
    msgs = predict.build_queries([item], ts.frame)[1][0]
    assert "the data hold 2 rows on the base metal 'Pt', all from your samples" in msgs
    assert "the data hold 2 rows in the medium 'H2SO4', all from your samples" in msgs
    assert not any("your samples" in m for m in predict.build_queries([dict(item, metal="Cu", medium="3.5 % NaCl")],
                                                                      ts.frame)[1][0])
    o = predict.options(ts.frame)
    pt = next(m for m in o["metals"] if m["value"] == "Pt")
    cu = next(m for m in o["metals"] if m["value"] == "Cu")
    assert pt["rows"] == 2 and pt["own"] == 2 and cu["own"] == 1 and cu["rows"] > 1
    assert all("own" not in m for m in predict.options(d)["metals"])           # the release: as before
    rec = uncertainty.assess(predict.build_queries([item], ts.frame)[0], reference=uncertainty.Reference(ts.frame))[0]
    why = " | ".join(rec["domain"]["reasons"])
    assert "only 2 rows from 1 papers on Pt in H2SO4 (2 of them from your samples" in why
    rows_ = next(m for m in rec["sections"]["conditions"] if m["name"] == "rows_metal_medium")
    assert "2 of them from your samples" in rows_["context"]


def test_ie_above_100_and_unusable_samples_are_skipped_and_counted(d):
    add([[BTA, "Cu", "3.5 % NaCl", "1", "25", "80"], [NEW, "Cu", "3.5 % NaCl", "1", "25", "90"]])
    s = own.samples().copy()
    s.loc[0, "IE"] = 150.0
    ts = training.build(d, {"own_factor": 3}, samples=s)
    assert ts.own_rows == 1 and ts.own_skipped == [{"reason": "IE above 100 %", "rows": 1}]
    s.loc[1, "IE"] = np.inf
    ts = training.build(d, {"own_factor": 3}, samples=s)
    assert ts.frame is d and sorted(x["reason"] for x in ts.own_skipped) == ["IE above 100 %", "no finite IE value"]
    assert training.build(d, {"own_factor": 3}).own_skipped == []


def test_settings_survive_any_config_file():
    f = config.config_dir() / "config.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    for text in ("[1, 2]", "{damaged", '"x"', "null", '{"training": [1]}', '{"training": {"own_factor": true}}',
                 '{"training": {"own_factor": 1e400}}'):
        f.write_text(text, encoding="utf-8")
        assert training.settings() == {"use_own": True, "own_factor": 3.0}, text
    f.write_text("[1, 2]", encoding="utf-8")
    assert training.save_settings(own_factor=4)["own_factor"] == 4.0
    config.save({"data": "C:/x.parquet", "training": "nonsense"})
    training.save_settings(use_own=False)
    assert config.load() == {"data": "C:/x.parquet", "training": {"use_own": False, "own_factor": 3.0}}
    with pytest.raises(ValueError, match="50.0000001 was given"):
        training.check_factor(50.0000001)
    for bad in (True, 10 ** 400, [3]):
        with pytest.raises(ValueError):
            training.check_factor(bad)


def test_the_route_types_are_strict(ds, monkeypatch):
    s = ready_service(ds, monkeypatch)
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: s
    c = TestClient(app, base_url="http://127.0.0.1")
    for body in ({"use_own": "off"}, {"use_own": 1}, {"use_own": "true"}, {"own_factor": True}, {"own_factor": "3"},
                 {"own_factor": [3]}):
        r = c.post("/api/predict/training", json=body, headers=H)
        assert r.status_code == 422 and isinstance(r.json()["detail"], str), body
    assert training.settings() == {"use_own": True, "own_factor": 3.0}
    assert c.post("/api/predict/training", json={"own_factor": 4}, headers=H).json()["training"]["own_factor"] == 4.0


def test_own_files_are_pruned_per_build(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    t = time.time() - 1000
    for b in ("aaa", "bbb"):
        for k in range(3):
            p = folder / f"{b}-own-{k:010d}__knn__v1.pkl.gz"
            p.write_bytes(b"x")
            os.utime(p, (t + k + (100 if b == "aaa" else 0), t + k + (100 if b == "aaa" else 0)))
    gone = sorted(p.name for p in predict.prune_own("knn", folder))
    assert gone == ["aaa-own-0000000000__knn__v1.pkl.gz", "bbb-own-0000000000__knn__v1.pkl.gz"]


def test_an_own_alloy_without_a_base_metal_gives_no_base_metal(d):
    """A sample whose alloy was not recognised has no base metal: a query with that alloy string must not get the
    base metal "(none)" from it."""
    add([[BTA, "Cu", "3.5 % NaCl", "1", "25", "80"], [NEW, "Cu", "3.5 % NaCl", "1", "25", "90"]])
    s = own.samples().copy()
    s.loc[0, "BaseMaterial"] = ""
    s.loc[0, "Alloy"] = "Sonderwerkstoff 7"
    ts = training.build(d, {"own_factor": 3}, samples=s)
    q, msgs = predict.build_queries([{"smiles": NEW, "alloy": "Sonderwerkstoff 7", "medium": "3.5 % NaCl"}], ts.frame)
    assert not any("(none) taken from the alloy" in m for m in msgs[0])
    assert "sonderwerkstoff 7" not in predict.vocabulary(ts.frame)["alloys"]


# =============================================================================================== (9) second review
def test_config_reads_and_saves_under_concurrent_writes():
    """Tight readers against repeated saves for about 2 s: no read falls back to the defaults, no save fails, and
    the other keys of config.json stay (on Windows a read during os.replace fails for a moment: retried)."""
    config.save({"data": "C:/x.parquet", "training": {"use_own": False, "own_factor": 7.0}})
    bad, errors, stop = [], [], threading.Event()

    def reader():
        while not stop.is_set():
            st = training.settings()
            if st["use_own"] is not False or st["own_factor"] not in (7.0, 8.0):
                bad.append(st)

    def saver(k):
        n = 0
        while not stop.is_set():
            try:
                training.save_settings(own_factor=7.0 + (n + k) % 2)
            except Exception as e:                         # noqa: BLE001
                errors.append(repr(e))
            n += 1

    threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=saver, args=(k,))
                                                                     for k in range(2)]
    for t in threads:
        t.start()
    time.sleep(2.0)                                        # the length of the run, not a synchronisation
    stop.set()
    for t in threads:
        t.join(30)
    assert not bad and not errors
    cfg = config.load()
    assert cfg["data"] == "C:/x.parquet" and cfg["training"]["use_own"] is False


def test_a_config_file_that_cannot_be_read_is_never_written(ds, monkeypatch):
    config.save({"data": "C:/x.parquet", "training": {"use_own": True, "own_factor": 5.0}})
    assert training.settings()["own_factor"] == 5.0
    real = config.load

    def held(strict=False):
        if strict:
            raise config.ConfigUnavailable("held by another program")
        return {}
    monkeypatch.setattr(config, "load", held)
    assert training.settings() == {"use_own": True, "own_factor": 5.0}          # the last read, not the defaults
    with pytest.raises(config.ConfigUnavailable):
        training.save_settings(own_factor=9)
    s = ready_service(ds, monkeypatch)
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: s
    r = TestClient(app, base_url="http://127.0.0.1").post("/api/predict/training", json={"own_factor": 9}, headers=H)
    assert r.status_code == 503 and "held by another program" in r.json()["detail"]
    monkeypatch.setattr(config, "load", real)
    assert config.load() == {"data": "C:/x.parquet", "training": {"use_own": True, "own_factor": 5.0}}
    assert len(str(pytest.raises(ValueError, training.check_factor, 10 ** 400).value)) < 200


def test_a_failed_first_own_set_falls_back_to_excorr_alone(ds, monkeypatch):
    """First start with own samples whose reference fails (or a wanted model): ExCorr 2.0 alone is prepared, the
    predictions work, and the status says why; a retry after the cause is gone gives the own set."""
    monkeypatch.setattr(prediction.Service, "_calibrate", fake_calibration)
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    real = uncertainty.Reference

    def bad(frame):
        if training.MARK in frame.columns:
            raise MemoryError("no memory")
        return real(frame)
    monkeypatch.setattr(uncertainty, "Reference", bad)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(["knn"])
    st = wait(s, timeout=60)
    t = st["training"]
    assert not st["preparing"] and t["ready_id"] == s.build and st["ready_models"] == ["knn"] and t["stale"]
    assert "fit with your samples" in t["error"] and "MemoryError" in t["error"] and "ExCorr 2.0 only" in t["error"]
    assert s.predict([{"smiles": NEW, "metal": "Cu"}], ["knn"])["training"]["id"] == s.build
    s.prepare(["knn"])                                     # a retry that fails again: the same state
    t = wait(s, timeout=60)["training"]
    assert t["ready_id"] == s.build and "MemoryError" in t["error"] and "ExCorr 2.0 only" in t["error"]
    monkeypatch.setattr(uncertainty, "Reference", real)
    s.prepare(["knn"])
    st = wait(s, timeout=60)
    assert st["training"]["ready_id"].startswith(s.build + "-own-") and st["training"]["error"] is None
    # a wanted model that fails on the first own set
    gated_fits(monkeypatch, fail=lambda name, ts: name == "gp")
    s2 = prediction.Service(ds, cache=config.cache_dir())
    s2.prepare(["knn", "gp"])
    st = wait(s2, timeout=60)
    assert st["training"]["ready_id"] == s2.build and st["ready_models"] == ["gp", "knn"]
    assert "Gaussian process" in st["training"]["error"]


def check_v(st):
    """Invariant (v) on one status snapshot."""
    t = st["training"]
    if t["preparing_id"]:
        assert st["preparing"], st
    if t["stale"] and not st["preparing"]:
        assert t["error"], st
    if not st["ready_models"] and not st["preparing"]:
        assert t["error"], st


def test_every_status_snapshot_is_consistent(ds, monkeypatch):
    s = ready_service(ds, monkeypatch)
    broken = {"on": False}
    gated_fits(monkeypatch, fail=lambda name, ts: broken["on"])
    stop, seen, errors = threading.Event(), [0], []

    def poll():
        while not stop.is_set():
            try:
                check_v(s.status())
                seen[0] += 1
            except Exception as e:                         # noqa: BLE001
                errors.append(repr(e)[:500])
                return
    pollers = [threading.Thread(target=poll) for _ in range(3)]
    for p in pollers:
        p.start()
    for k in range(6):                                     # changes while the pollers look
        if k == 0:
            add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
        broken["on"] = k in (2, 3)
        training.save_settings(own_factor=3 + k)
        s.training_changed()
        wait(s, timeout=30)
    training.save_settings(use_own=False)
    s.training_changed()
    wait(s, timeout=30)
    stop.set()
    for p in pollers:
        p.join(30)
    assert not errors and seen[0] > 20


def test_a_model_that_failed_is_named_not_dropped(ds, monkeypatch):
    """gp asked for during a refit and failing on the new set only: the answer names it in not_available."""
    s = ready_service(ds, monkeypatch)
    gates, started = {"knn": ev()}, {"knn": ev()}
    gated_fits(monkeypatch, gates, started, fail=lambda name, ts: name == "gp")
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])
    s.status()
    assert started["knn"].wait(15)
    s.prepare(["gp"])
    gates["knn"].set()
    st = wait(s, timeout=30)
    assert st["training"]["ready_id"].startswith(s.build + "-own-") and st["ready_models"] == ["knn"]
    app = create_app(None, "no data")
    app.dependency_overrides[routes_predict.service] = lambda: s
    c = TestClient(app, base_url="http://127.0.0.1")
    r = c.post("/api/predict", json={"items": [{"smiles": NEW, "metal": "Cu"}], "models": ["knn", "gp"]}, headers=H)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["models"] == ["knn"] and res["not_available"][0]["model"] == "gp"
    assert "boom" in res["not_available"][0]["reason"]
    r = c.post("/api/predict", json={"items": [{"smiles": NEW, "metal": "Cu"}], "models": ["gp"]}, headers=H)
    assert r.status_code == 400 and "boom" in r.json()["detail"]
    full = s.predict([{"smiles": NEW, "metal": "Cu"}], ["knn"])
    assert "not_available" not in full                    # nothing missing: the answer as before


def test_store_readable_again_and_calibration_retried(ds, monkeypatch):
    calls = {"n": 0}

    def cal(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("calibration broke")
        fake_calibration(self)
    monkeypatch.setattr(prediction.Service, "_calibrate", cal)
    s = prediction.Service(ds, cache=config.cache_dir())
    s.prepare(["knn"])
    st = wait(s, timeout=60)
    assert not st["calibrated"]
    add([[NEW, "Cu", "3.5 % NaCl", "1", "25", "99"]])       # a refit: the calibration is tried again
    s.status()
    st = wait(s, timeout=60)
    assert st["calibrated"] and st["training"]["ready_id"].startswith(s.build + "-own-")
    own_id = st["training"]["ready_id"]
    real = own.samples

    def held():
        raise own.StoreUnavailable("held")
    monkeypatch.setattr(own, "samples", held)
    s.training_changed()
    t = wait(s, timeout=30)["training"]
    assert "cannot be read" in t["error"]
    monkeypatch.setattr(own, "samples", real)
    monkeypatch.setattr(prediction, "STORE_RETRY_S", 0)
    s.status()                                             # the store reads again: the refit starts by itself
    t = wait(s, timeout=30)["training"]
    assert t["error"] is None and t["ready_id"] == own_id and not t["stale"]
