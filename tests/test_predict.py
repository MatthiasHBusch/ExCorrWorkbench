"""Query rows from user input and models for use (modeling/predict.py), on the synthetic table."""
import gzip
import pickle
import re

import numpy as np
import pytest
from rdkit.Chem import Descriptors
from rdkit import Chem

from excorr_workbench.modeling import models, predict, rows
from test_modeling import synthetic_release


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="module")
def d():
    return rows.load(synthetic_release(), build="synthetic")


BTA = "c1ccc2[nH]nnc2c1"


def test_units_media_alloys_and_methods(d):
    mw = Descriptors.MolWt(Chem.MolFromSmiles(BTA))
    q, msgs = predict.build_queries([
        {"smiles": BTA, "metal": "iron", "medium": "1 M HCl", "conc": "200 ppm", "temperature_C": "30", "method": "PDP"},
        {"smiles": BTA, "alloy": "AZ31", "medium": "3.5 wt.% NaCl", "conc": 5, "conc_unit": "mM", "duration_h": 24},
        {"smiles": BTA, "alloy": "AZ91D", "medium_family": "NaCl", "medium_conc_M": 0.05, "conc": "0.1 g/L"},
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc": "1", "pH": 7, "method": "EIS"},
    ], d)
    assert q.loc[0, "conc_mM"] == pytest.approx(200 / mw) and q.loc[0, "conc_basis"] == "mass"
    assert q.loc[0, "BaseMaterial"] == "Fe" and q.loc[0, "medium_family"] == "HCl" and q.loc[0, "medium_conc_M"] == 1
    assert q.loc[0, "Method"] == "potentiodynamic polarization" and q.loc[0, "Temperatue_Celsius"] == 30
    assert q.loc[1, "BaseMaterial"] == "Mg" and q.loc[1, "alloy_family"] == "Mg AZ31" and q.loc[1, "Alloy"] == "AZ31"
    assert q.loc[1, "medium_conc_M"] == pytest.approx(0.61379)             # the build's density rule
    assert any("base metal Mg taken from the alloy" in m for m in msgs[1])
    assert q.loc[2, "BaseMaterial"] == "Mg" and any("nominal grade" in m for m in msgs[2])
    assert q.loc[2, "conc_mM"] == pytest.approx(100 / mw) and q.loc[2, "medium_conc_M"] == 0.05
    assert q.loc[3, "conc_mM"] == 1 and any("without a unit" in m for m in msgs[3])
    assert q.loc[3, "Method"] == "impedance" and q.loc[3, "pH"] == 7
    assert np.isclose(q.log_conc_mM, np.log10(q.conc_mM)).all()
    assert not [m for m in msgs[0] if not m.startswith("note:")]             # nothing wrong with the first row


def test_problems_are_messages_not_exceptions(d):
    q, msgs = predict.build_queries([
        {"smiles": "C1CC", "metal": "Fe", "medium": "HCl"},
        {"smiles": BTA, "metal": "Ti", "medium": "0.5 M HNO3", "conc": "3 furlongs", "temperature_C": "warm",
         "method": "divination"},
        {"smiles": BTA, "alloy": "unobtainium 9000"},
        {"smiles": BTA, "metal": "Mg", "alloy": "brass"},
        {},
    ], d)
    assert not q.loc[0, "smiles_ok"] and any("not readable" in m for m in msgs[0])
    text = " | ".join(msgs[1])
    for part in ("no rows on the base metal 'Ti'", "no rows in the medium 'HNO3'", "unknown concentration unit",
                 "temperature_C not a number", "no rows measured by 'divination'"):
        assert part in text, part
    assert np.isnan(q.loc[1, "conc_mM"]) and q.loc[1, "medium_conc_M"] == 0.5
    assert any("not recognised" in m for m in msgs[2])
    assert any("looks like Cu" in m for m in msgs[3])
    assert "no SMILES given" in msgs[4] and "no base metal given" in msgs[4]


def test_query_rows_feed_every_model(d):
    q, _ = predict.build_queries([{"smiles": BTA, "metal": "Cu", "medium": "3.5% NaCl", "conc": "1 mM",
                                   "temperature_C": 25, "method": "impedance"},
                                  {"smiles": "CCCCCCCCCCCCN", "alloy": "AZ31", "medium": "NaCl"}], d)
    for name, kw in (("compact", {"members": 2, "lgbm": {"n_estimators": 30}}), ("lgbm_fp", {"members": 0, "lgbm": {"n_estimators": 30}}),
                     ("rf", {"n_estimators": 20}), ("knn", {}), ("gp", {"max_rows": 150})):
        mean, lo, hi = predict.fit(name, d, **kw).predict(q)
        assert np.isfinite(mean).all(), name


def test_fit_save_load_get(d, tmp_path):
    m, loaded = predict.get("knn", d, folder=tmp_path)
    assert not loaded and m.info["rows"] == len(d) and m.info["fit_seconds"] >= 0
    f = predict.model_file("knn", "synthetic", {}, tmp_path)
    assert f.exists() and f.read_bytes()[:2] == b"\x1f\x8b"
    assert re.fullmatch(r"synthetic__knn__v[0-9a-f]{8}\.pkl\.gz", f.name)
    assert predict.model_file("knn", "synthetic", None, tmp_path) == f
    m2, loaded = predict.get("knn", d, folder=tmp_path)
    assert loaded
    q, _ = predict.build_queries({"smiles": BTA, "metal": "Cu", "medium": "NaCl"}, d)
    np.testing.assert_array_equal(m.predict(q)[0], m2.predict(q)[0])
    with pytest.raises(ValueError):
        predict.load(f, build="another")
    m3, loaded = predict.get("knn", d, folder=tmp_path, k=3)                 # other settings: another file
    assert not loaded and m3.k == 3 and len(list(tmp_path.glob("*.pkl.gz"))) == 2
    with pytest.raises(ValueError):
        predict.save(models.make("knn"), tmp_path / "x.pkl")                    # not fitted


def test_stored_model_key_and_refit(d, tmp_path, monkeypatch):
    """A stored model is keyed by build, name, settings and versions (workbench, feature version, libraries, the
    modeling code); a file that does not read, or holds another version, is fitted again and overwritten."""
    key = predict.store_key("knn")
    assert {"format", "workbench", "feature_version", "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "rdkit",
            "python", "code"} <= set(key) and key["feature_version"] == models.make("knn").feature_version
    assert predict.store_key("gp")["feature_version"].startswith("gp/2")
    f = predict.model_file("knn", "synthetic", None, tmp_path)
    m, loaded = predict.get("knn", d, folder=tmp_path)
    assert not loaded and "refit_because" not in m.info
    # another code version: another file name, and a file of the old one is not read for it
    monkeypatch.setitem(predict._CODE, "h", "0" * 16)
    f2 = predict.model_file("knn", "synthetic", None, tmp_path)
    assert f2 != f and predict.store_key("knn")["code"] == "0" * 16
    f2.write_bytes(f.read_bytes())                   # the old file under the new name: its key does not match
    m2, loaded = predict.get("knn", d, folder=tmp_path)
    assert not loaded and "another version" in m2.info["refit_because"] and "code" in m2.info["refit_because"]
    assert predict.get("knn", d, folder=tmp_path)[1]                         # the refit was stored over it
    with pytest.raises(ValueError, match="another version"):
        predict.load(f, "synthetic", key=predict.store_key("knn"))
    # a broken file (cut short, not gzip, not a model) is fitted again, never an error
    for junk in (f2.read_bytes()[:100], b"plain text", gzip.compress(pickle.dumps({"format": predict.FORMAT}))):
        f2.write_bytes(junk)
        m3, loaded = predict.get("knn", d, folder=tmp_path)
        assert not loaded and m3.info["refit_because"] and predict.get("knn", d, folder=tmp_path)[1]
    assert not list(tmp_path.glob("*.tmp"))


def test_impossible_values_and_units(d):
    mw = Descriptors.MolWt(Chem.MolFromSmiles(BTA))
    q, msgs = predict.build_queries([
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc": "200 ppm", "conc_unit": "ppm"},     # 0
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc": "200 ppm", "conc_unit": "mg/L"},    # 1: the same
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc": "200 ppm", "conc_unit": "mM"},      # 2: clash
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc": 0, "conc_unit": "mM"},              # 3: the blank
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc_mM": -1},                             # 4
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc_mM": 1, "duration_h": 0},             # 5
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "conc_mM": 1, "temperature_C": 2000, "pH": 20},  # 6
    ], d)
    for i in (0, 1):
        assert q.loc[i, "conc_mM"] == pytest.approx(200 / mw) and not [m for m in msgs[i] if not m.startswith("note:")]
    assert np.isnan(q.loc[2, "conc_mM"]) and any("give the unit once" in m for m in msgs[2])
    assert np.isnan(q.loc[3, "conc_mM"]) and np.isnan(q.loc[3, "log_conc_mM"]) and any("blank" in m for m in msgs[3])
    assert np.isnan(q.loc[4, "conc_mM"]) and any("below 0" in m for m in msgs[4])
    assert np.isnan(q.loc[5, "duration_h"]) and any("duration 0 h" in m for m in msgs[5])
    assert np.isnan(q.loc[6, "Temperatue_Celsius"]) and np.isnan(q.loc[6, "pH"])
    assert any("temperature 2000" in m for m in msgs[6]) and any("pH 20" in m for m in msgs[6])


def test_ph_checks(d):
    assert predict.strong_ph("HCl", 1.0) == pytest.approx((0.0, 0.0))
    lo, hi = predict.strong_ph("H2SO4", 0.5)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(np.log10(2))
    assert predict.strong_ph("NaOH", 0.1) == pytest.approx((13.0, 13.0)) and predict.strong_ph("NaCl", 0.6) is None
    dd = d.copy()
    dd["pH"] = np.where(dd.medium_family.astype(str) == "NaCl", 6.5 + (np.arange(len(dd)) % 3) * 0.5, np.nan)
    q, msgs = predict.build_queries([
        {"smiles": BTA, "metal": "Fe", "medium": "1 M HCl", "pH": 7},          # 0: not 1 M HCl; no Fe/HCl row has a pH
        {"smiles": BTA, "metal": "Fe", "medium": "1 M HCl", "pH": 0.2},        # 1: fits the acid
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "pH": 7},             # 2: inside the rows' pH
        {"smiles": BTA, "metal": "Cu", "medium": "NaCl", "pH": 10},            # 3: outside them
    ], dd)
    assert any("does not fit 1 M HCl" in m for m in msgs[0]) and any("gives a pH" in m for m in msgs[0])
    assert not any("does not fit" in m for m in msgs[1])
    assert not any("pH" in m for m in msgs[2])
    assert any("outside the pH of the training rows on Cu in NaCl" in m for m in msgs[3])
    assert q.loc[0, "pH"] == 7                                           # kept: a message, not a correction


def test_any_item_gives_a_row(d):
    q, msgs = predict.build_queries([BTA, None, 5, {"smiles": BTA, "metal": "Cu"}], d)
    assert len(q) == 4 and q.loc[0, "smiles_ok"] and q.loc[0, "input_smiles"] == BTA
    assert any("could not be read" in m for m in msgs[1]) and any("could not be read" in m for m in msgs[2])
    assert not q.loc[1, "smiles_ok"] and q.loc[3, "smiles_ok"]
