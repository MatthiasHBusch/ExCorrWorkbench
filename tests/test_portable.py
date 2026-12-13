"""Portable model files (modeling/predict.py: save_portable, read_portable, load_portable, portable_file, get): the
LightGBM models without pickle, for shipping pre-trained models with the data; on the synthetic table."""
import gzip
import json
import logging

import numpy as np
import pytest

from excorr_workbench.modeling import models, predict, rows
from test_modeling import synthetic_release

SMALL = {"members": 3, "lgbm": {"n_estimators": 30}}
BTA = "c1ccc2[nH]nnc2c1"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="module")
def d():
    return rows.load(synthetic_release(), build="synthetic")


@pytest.fixture(scope="module")
def queries(d):
    return predict.build_queries([{"smiles": BTA, "metal": "Cu", "medium": "3.5% NaCl", "conc": "1 mM",
                                   "temperature_C": 25, "method": "impedance"},
                                  {"smiles": "CCCCCCCCCCCCN", "alloy": "AZ31", "medium": "NaCl"},
                                  {"smiles": "C12C3C4C1C5C2C3C45", "metal": "Ti", "medium": "HNO3"}], d)[0]


def same(m1, m2, X):
    a, b = m1.predict(X), m2.predict(X)
    return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b)) and \
        np.array_equal(m1.member_sd(X), m2.member_sd(X), equal_nan=True)


def edit(path, out, change):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    change(obj)
    out.write_bytes(gzip.compress(json.dumps(obj).encode()))
    return out


@pytest.mark.parametrize("name", predict.PORTABLE_MODELS)
@pytest.mark.parametrize("interval", ["predictive", "model"])
def test_round_trip_is_bit_identical(d, queries, tmp_path, name, interval):
    m = models.make(name, interval=interval, **SMALL).fit(d, d.y)
    f = predict.save_portable(m, tmp_path / "m.lgbm.json.gz")
    obj = json.loads(gzip.decompress(f.read_bytes()))          # gzip JSON, nothing else (no pickle)
    assert obj["format"] == predict.PORTABLE_FORMAT and obj["format_version"] == predict.PORTABLE_VERSION
    assert obj["name"] == name and obj["build"] == "synthetic" and len(obj["members"]) == 3
    assert obj["booster"].startswith("tree\nversion=") and obj["written_with"]["lightgbm"]
    m2, why = predict.read_portable(f, d, name=name, settings={"interval": interval, **SMALL})
    assert why == "" and m2.info["loaded_from"] == "portable"
    assert m2.interval_used_ == m.interval_used_ == interval and m2.params == m.params
    assert same(m, m2, d) and same(m, m2, queries)              # training rows and plain query rows
    assert predict.load_portable(f) is not None                  # without data: no build check, still a model


def test_refusals_are_none_with_a_reason(d, tmp_path, caplog):
    m = models.make("cond", **SMALL).fit(d, d.y)
    f = predict.save_portable(m, tmp_path / "ok.lgbm.json.gz")
    other = d.copy()
    other.attrs.update(d.attrs, build="another")
    cases = {
        "no file": (tmp_path / "missing.lgbm.json.gz", d, {}),
        "format version": (edit(f, tmp_path / "v.gz", lambda o: o.update(format_version=99)), d, {}),
        "not a portable model file": (edit(f, tmp_path / "fmt.gz", lambda o: o.update(format="something")), d, {}),
        "build another": (f, other, {}),
        "rows": (f, d.iloc[:100], {}),
        "feature version": (edit(f, tmp_path / "fv.gz", lambda o: o.update(feature_version="cond/0")), d, {}),
        "other settings (members)": (f, d, {"settings": {**SMALL, "members": 5}}),
        "not 'compact'": (f, d, {"name": "compact"}),
        "feature columns": (edit(f, tmp_path / "col.gz", lambda o: o["features"]["columns"].pop()), d, {}),
        "does not read": (tmp_path / "cut.gz", d, {}),
    }
    (tmp_path / "cut.gz").write_bytes(f.read_bytes()[:500])
    for want, (path, data, kw) in cases.items():
        m2, why = predict.read_portable(path, data, **kw)
        assert m2 is None and want in why, (want, why)
    for junk in (b"", b"plain text", gzip.compress(b"[1, 2]"), gzip.compress(b"{\"format\": 1")):
        (tmp_path / "junk.gz").write_bytes(junk)
        m2, why = predict.read_portable(tmp_path / "junk.gz", d)
        assert m2 is None and why
    bad_booster = edit(f, tmp_path / "bb.gz", lambda o: o.update(booster="tree\nnot a model"))
    assert predict.read_portable(bad_booster, d)[0] is None
    with caplog.at_level(logging.INFO, logger=predict.__name__):
        assert predict.load_portable(tmp_path / "v.gz", d) is None
    assert "format version" in caplog.text
    # the library versions are recorded for information only: other ones never refuse a file
    old = edit(f, tmp_path / "old.gz", lambda o: o.update(written_with={"lightgbm": "3.3.5", "numpy": "1.21.0",
                                                                         "pandas": "1.3.5", "sklearn": "1.0"}))
    m3, why = predict.read_portable(old, d, name="cond", settings=SMALL)
    assert why == "" and same(m, m3, d) and m3.info["portable_written_with"]["lightgbm"] == "3.3.5"
    with pytest.raises(ValueError):
        predict.save_portable(models.make("knn").fit(d, d.y), tmp_path / "knn.gz")      # LightGBM models only


def test_get_prefers_pickle_then_portable_then_fit(d, queries, tmp_path, monkeypatch):
    pkl = predict.model_file("cond", "synthetic", SMALL, tmp_path)
    port = predict.portable_file("cond", "synthetic", SMALL, tmp_path)
    assert port.parent == tmp_path / "portable" and port.name.startswith("synthetic__cond__")
    assert port.name.endswith(".lgbm.json.gz") and port.name[len("synthetic__cond__"):-len(".lgbm.json.gz")] == \
        predict._hash(SMALL)
    assert predict.portable_file("compact", "f51ccae9a5cf").name == "f51ccae9a5cf__compact.lgbm.json.gz"
    m, loaded = predict.get("cond", d, folder=tmp_path, **SMALL)
    assert not loaded and m.info["loaded_from"] == "fitted" and pkl.exists() and port.exists()
    m2, loaded = predict.get("cond", d, folder=tmp_path, **SMALL)
    assert loaded and m2.info["loaded_from"] == "pickle"
    # other library or code versions: the pickle's name changes and it is not found; the portable file serves
    monkeypatch.setitem(predict._CODE, "h", "f" * 16)
    m3, loaded = predict.get("cond", d, folder=tmp_path, **SMALL)
    assert loaded and m3.info["loaded_from"] == "portable" and same(m, m3, queries)
    assert not predict.model_file("cond", "synthetic", SMALL, tmp_path).exists()    # a portable load writes no pickle
    # a broken pickle is passed over for the portable file
    predict.model_file("cond", "synthetic", SMALL, tmp_path).write_bytes(b"broken")
    m4, loaded = predict.get("cond", d, folder=tmp_path, **SMALL)
    assert loaded and m4.info["loaded_from"] == "portable"
    # neither usable: fit, and both files are written again (the portable one overwritten)
    predict.model_file("cond", "synthetic", SMALL, tmp_path).unlink()
    edit(port, port, lambda o: o.update(feature_version="cond/0"))
    m5, loaded = predict.get("cond", d, folder=tmp_path, **SMALL)
    assert not loaded and m5.info["loaded_from"] == "fitted" and "portable: feature version" in m5.info["refit_because"]
    assert predict.read_portable(port, d, name="cond", settings=SMALL)[0] is not None
    # other settings: other files; knn and gp have no portable file
    m6, loaded = predict.get("cond", d, folder=tmp_path, members=2, lgbm={"n_estimators": 30})
    assert not loaded and len(list((tmp_path / "portable").glob("*.lgbm.json.gz"))) == 2
    predict.get("knn", d, folder=tmp_path)
    assert len(list((tmp_path / "portable").glob("*"))) == 2 and not list(tmp_path.rglob("*.tmp"))
