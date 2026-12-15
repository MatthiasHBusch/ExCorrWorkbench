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


# ---------------------------------------------------------------------------------------------- input help
QUERY_COLUMNS = ["input_smiles", "isomeric_SMILES", "smiles_ok", "smiles_problem", "flat_SMILES", "inchikey",
                 "inchikey_skeleton", "MW", "compound", "active_metal", "BaseMaterial", "Alloy", "alloy_family",
                 "medium_family", "AggressiveComponent", "medium_conc_M", "medium_conc_basis", "conc_value", "conc_unit",
                 "conc_mM", "conc_ppm", "conc_basis", "Temperatue_Celsius", "duration_h", "pH", "Method",
                 "material_composition", "material_designation", "substrate_as_reported", "inputs_not_used",
                 "conc_not_used", "log_conc_mM", "log_duration_h", "paper_group"]


def test_an_item_without_composition_gives_the_same_query_row(d):
    """The columns and values of build_queries before the composition field (checked once against the code of
    HEAD 8c6554d: same frame and messages); the composition inputs are the paper's for the alloy string."""
    from excorr_workbench.modeling.paper import alloy as palloy
    from excorr_workbench.modeling.paper import data as pdata
    item = {"smiles": BTA, "alloy": "mild steel", "medium": "1 M HCl", "conc": "1", "conc_unit": "mM",
            "temperature_C": "30", "duration_h": "24", "method": "weight loss"}
    q, msgs = predict.build_queries([item], d)
    assert list(q.columns) == QUERY_COLUMNS
    r = q.iloc[0]
    assert (r.BaseMaterial, r.Alloy, r.alloy_family, r.medium_family, r.medium_conc_M, r.conc_mM, r.Method) == (
        "Fe", "mild steel", "mild steel", "HCl", 1.0, 1.0, "weight loss")
    assert r.material_composition == "" and r.material_designation == "" and r.substrate_as_reported == ""
    assert msgs[0] == ["note: base metal Fe taken from the alloy 'mild steel' (the same alloy string in the training "
                       "rows)"]
    comp = pdata.composition_inputs(q.assign(BaseMaterial=q.BaseMaterial.astype("category")))
    c, basis = palloy.composition_one("", "", "mild steel", "", "Fe")
    assert basis == "typical"
    want = [np.log10(c[e]) if e in c else np.nan for e in palloy.IN_ELEMENTS]
    assert comp.iloc[0].to_numpy(float) == pytest.approx(np.array(want, float), nan_ok=True, rel=1e-6)


def test_composition_alias_decimal_comma_and_fallback(d):
    q, msgs = predict.build_queries([
        {"smiles": BTA, "alloy": "AZ31", "composition": "Al 3,1, Zn 0,9, Mn 0,3 (wt%)"},        # 0: alias, commas
        {"smiles": BTA, "alloy": "AZ31", "material_composition": "Al 3.1,Zn 0.9, Mn 0.3"},      # 1: unchanged
        {"smiles": BTA, "alloy": "AZ31", "material_composition": "Al3 Zn1"},                    # 2: no analysis
        {"smiles": BTA, "metal": "Fe", "material_composition": "C 0.2, W 1.5, Fe bal"},         # 3: W no input
    ], d)
    assert q.loc[0, "material_composition"] == "Al 3.1, Zn 0.9, Mn 0.3 (wt%)"
    assert any("decimal comma" in m for m in msgs[0])
    assert q.loc[1, "material_composition"] == "Al 3.1,Zn 0.9, Mn 0.3" and not any("comma" in m for m in msgs[1])
    assert any("gives no analysis" in m and "C 0.2, Mn 0.5" in m and "nominal composition" in m for m in msgs[2])
    assert any(m.startswith("note: W in the composition is not a model input") for m in msgs[3])
    assert predict.composition_of(q.iloc[0].to_dict())[1] == "printed"
    assert predict.composition_of(q.iloc[2].to_dict())[1] == "nominal"


def test_check_says_what_the_models_get(d):
    out = predict.check([
        {"smiles": BTA, "alloy": "mild steel", "medium": "1 M HCl", "conc": "1", "conc_unit": "mM",
         "method": "weight loss"},                                                                  # 0
        {"smiles": BTA, "metal": "Mg", "material_composition": "Al 3,0, Zn 1,0 (wt%)",
         "medium": "0.5 M HCl + 0.1 M NaCl", "method": "divination"},                               # 1
        {"smiles": BTA, "alloy": "AZ31", "composition": "nonsense"},                                # 2
        5, None, "CCO", {"smiles": ["x"], "metal": {"a": 1}, "conc": [1, 2], "pH": "acid"},         # 3-6
    ], d)
    assert out["rows_loaded"] and out["note"] == "" and len(out["records"]) == 7
    a, b, c = out["records"][:3]
    assert a["metal"] == {"value": "Fe", "how": "from the alloy 'mild steel' (the same alloy string in the training "
                                                "rows)", "known": True}
    assert a["composition"]["basis"] == "typical" and a["composition"]["class"] == "plain carbon steel"
    assert a["composition"]["elements"]["C"] == pytest.approx(0.17) and a["composition"]["balance"] == "Fe"
    assert a["medium"] == {"text": "1 M HCl", "family": "HCl", "molar": 1.0, "basis": "molar", "mixed": False,
                           "known": True}
    assert a["conc"]["mM"] == 1.0 and a["method"] == {"value": "weight loss", "known": True}
    assert b["metal"]["how"] == "given" and b["composition"]["basis"] == "printed"
    assert b["composition"]["elements"] == pytest.approx({"Al": 3.0, "Zn": 1.0, "Mg": 96.0})
    assert any("decimal comma" in m for m in b["messages"])
    assert b["medium"]["mixed"] and b["medium"]["family"] == "HCl" and b["medium"]["molar"] == 0.5
    assert b["method"] == {"value": "divination", "known": False}
    assert any("measured by 'divination'" in m for m in b["messages"])
    assert c["metal"]["value"] == "Mg" and c["composition"]["basis"] == "nominal"
    assert any("gives no analysis" in m for m in c["messages"])
    for r in out["records"][3:]:
        assert isinstance(r["messages"], list) and r["messages"]
    import json
    json.dumps(out, allow_nan=False)                         # no NaN: the page reads it as JSON
    # without the training rows: fewer checks, said so
    out = predict.check([{"smiles": BTA, "metal": "Fe", "medium": "HCl", "method": "divination"}])
    assert not out["rows_loaded"] and "not loaded" in out["note"]
    r = out["records"][0]
    assert r["metal"]["known"] is None and r["method"]["known"] is None and r["medium"]["known"] is None
    assert predict.check([], d)["records"] == []


def test_options_from_the_rows(d):
    o = predict.options(d)
    assert o["ready"] and o["elements"] == predict.palloy.IN_ELEMENTS and "µM" in o["units"]
    counts = d.BaseMaterial.astype(str).value_counts()
    assert [m["value"] for m in o["metals"]] == [k for k in counts.index if counts[k] > 0]
    assert all(m["rows"] == counts[m["value"]] for m in o["metals"])
    assert {m["value"] for m in o["methods"]} == set(d.Method.astype(str)) - {"", "(none)", "other"}
    media = {m["value"]: m for m in o["media"]}
    assert set(media) == set(d.medium_family.astype(str)) - {"", "(none)", "other"}
    assert media["HCl"]["molar"] and media["HCl"]["units"] == ["M", "N", "wt.%"]
    rows_ = [m["rows"] for m in o["metals"]]
    assert rows_ == sorted(rows_, reverse=True)
    for e in o["media_examples"]:                           # each example reads back as its family and molarity
        fam, mol, _, mixed = predict.harmonize.medium_parse(e["value"])
        assert fam == e["family"] and not mixed
        assert (mol is None and e["molar"] is None) or mol == pytest.approx(e["molar"], rel=1e-3)
    symbols = {m.lower() for m in counts.index}             # "Cu" as an alloy string: in `material` it is the metal
    assert {a["value"].lower() for a in o["alloys"]} == {s.lower() for s in d.Alloy.astype(str) if s} - symbols
    assert all(a["metal"] in counts.index for a in o["alloys"])
    static = predict.options(None)
    assert not static["ready"] and static["alloys"] == [] and static["media_examples"] == []
    assert all(m["rows"] is None for m in static["metals"] + static["media"])
    assert {"M", "wt.%"} <= set({m["value"]: m for m in static["media"]}["NaCl"]["units"])
    assert {m["value"]: m for m in static["media"]}["seawater"]["units"] == []


# ---------------------------------------------------------------------------------------------- the material field
def test_material_resolves_to_own_alloy_metal_or_alloy(d):
    from excorr_workbench import materials
    m = materials.save({"name": "My Steel", "metal": "Fe", "composition": {"C": 0.21, "Mn": 0.5, "Cr": 0.00001}})
    own = materials.lookup()
    items = [{"smiles": BTA, "material": "my steel"},                              # 0: own alloy (case ignored)
             {"smiles": BTA, "material": "fe"},                                    # 1: a metal: no alloy
             {"smiles": BTA, "material": "mild steel"},                            # 2: an alloy as printed
             {"smiles": BTA, "material": "copper"},                                # 3: a metal's name: an alloy as printed
             {"smiles": BTA, "material": "My Steel", "metal": "Cu", "composition": "Zn 30"}]   # 4: explicit wins
    q, msgs = predict.build_queries(items, d, own)
    assert q.attrs["material_kind"] == ["own", "metal", "alloy", "alloy", "own"]
    assert (q.loc[3, "BaseMaterial"], q.loc[3, "Alloy"]) == ("Cu", "copper")       # the pure metal, as in the release
    assert predict.composition_of(q.iloc[3].to_dict())[1] == "pure"
    assert any("as given in this row" in x for x in msgs[4])
    assert (q.loc[0, "BaseMaterial"], q.loc[0, "Alloy"]) == ("Fe", "My Steel")
    assert q.loc[0, "material_composition"] == "C 0.21, Mn 0.5, Cr 0.00001, Fe bal (wt%)"
    assert any("your alloy 'My Steel'" in x for x in msgs[0])
    assert (q.loc[1, "BaseMaterial"], q.loc[1, "Alloy"]) == ("Fe", "")
    assert (q.loc[2, "BaseMaterial"], q.loc[2, "Alloy"]) == ("Fe", "mild steel")
    dd = d.copy()                                       # where "copper" is an alloy string of the rows, it stays one
    dd["Alloy"] = dd.Alloy.astype(str).replace("Cu", "copper")
    q2, _ = predict.build_queries([{"smiles": BTA, "material": "copper"}], dd, own)
    assert q2.attrs["material_kind"] == ["alloy"] and (q2.loc[0, "BaseMaterial"], q2.loc[0, "Alloy"]) == ("Cu", "copper")
    assert (q.loc[4, "BaseMaterial"], q.loc[4, "material_composition"]) == ("Cu", "Zn 30")
    # the model's composition inputs of the own alloy are the saved values (printed), the base metal the balance
    from excorr_workbench.modeling.paper import alloy as palloy
    from excorr_workbench.modeling.paper import data as pdata
    comp = pdata.composition_inputs(q.assign(BaseMaterial=q.BaseMaterial.astype("category"))).iloc[0]
    want = {**m["composition"], "Fe": 100 - sum(m["composition"].values())}
    for e in palloy.IN_ELEMENTS:
        if e in want:
            assert comp[f"in_{e}"] == pytest.approx(np.log10(max(want[e], palloy.IN_FLOOR)), abs=1e-6), e
        else:
            assert np.isnan(comp[f"in_{e}"]), e
    assert predict.composition_of(q.iloc[0].to_dict()) == (pytest.approx(want), "printed")
    # the same items through the old fields give the same frame as through `material`
    old, _ = predict.build_queries([{"smiles": BTA, "metal": "Fe"}, {"smiles": BTA, "alloy": "mild steel"}], d)
    new, _ = predict.build_queries([{"smiles": BTA, "material": "Fe"}, {"smiles": BTA, "material": "mild steel"}], d)
    assert old.equals(new)
    c = predict.check(items[:2], d, own)["records"]
    assert c[0]["material"] == {"text": "my steel", "kind": "own"} and c[0]["composition"]["own"]
    assert c[0]["metal"]["how"] == "your alloy 'My Steel'" and c[1]["metal"]["how"] == "no alloy given"


def test_materials_file(tmp_path):
    import json

    from excorr_workbench import config, materials
    config_json = config.config_dir() / "config.json"
    config.save({"data": "x"})
    assert materials.load() == [] and not materials.path().exists()                   # missing: no alloys
    materials.save({"name": "A1", "metal": "iron", "composition": {"C": "0.2", "Fe": 99, "Mn": None}})
    materials.save({"name": "a1", "metal": "Fe", "composition": {"C": 0.3}})            # same name: replaced
    materials.save({"name": "B0", "metal": "Cu", "composition": {}})
    assert [(m["name"], m["metal"], m["composition"]) for m in materials.load()] == [
        ("a1", "Fe", {"C": 0.3}), ("B0", "Cu", {})]
    assert json.loads(materials.path().read_text(encoding="utf-8"))["format"] == 1
    assert json.loads(config_json.read_text(encoding="utf-8")) == {"data": "x"}        # config.json untouched
    assert not list(materials.path().parent.glob("*.tmp"))
    for bad, why in [({"name": "", "metal": "Fe"}, "name"), ({"name": "x" * 81, "metal": "Fe"}, "name"),
                     ({"name": "a\nb", "metal": "Fe"}, "control"), ({"name": "x", "metal": "Unobtainium"}, "metal"),
                     ({"name": "x", "metal": "Fe", "composition": {"W": 1}}, "model's elements"),
                     ({"name": "x", "metal": "Fe", "composition": {"C": -1}}, "0 or more"),
                     ({"name": "x", "metal": "Fe", "composition": {"C": float("inf")}}, "0 or more"),
                     ({"name": "x", "metal": "Fe", "composition": {"Cr": 60, "Ni": 50}}, "100")]:
        with pytest.raises(ValueError, match=why):
            materials.save(bad)
    materials.save({"name": "B2", "metal": "Cu", "composition": {"Zn": 30}}, replaces="B0")   # a rename
    assert [m["name"] for m in materials.load()] == ["a1", "B2"]
    assert materials.delete("A1") and not materials.delete("nope")
    for bad, why in [({"name": "Fe", "metal": "Cu"}, "metal or an element"), ({"name": "iron", "metal": "Fe"}, "metal or"),
                     ({"name": "..", "metal": "Fe"}, "letter"), ({"name": "a\u2028b", "metal": "Fe"}, "control"),
                     ({"name": "x", "metal": "Fe", "composition": {"C": True}}, "not a number")]:
        with pytest.raises(ValueError, match=why):
            materials.save(bad)
    # a damaged file of any kind reads as no alloys and never raises; it is kept when the next save replaces it
    for text in ("{broken", '{"materials": 5}', '{"materials": {"a": 1}}', "[1, 2]", "[" * 5000, '"x"',
                 '{"materials": [5, null, {"name": 7}]}'):
        materials.path().write_text(text, encoding="utf-8")
        assert materials.load() == [] and materials.lookup() == {}
    materials.path().write_text("{broken", encoding="utf-8")
    materials.save({"name": "after", "metal": "Fe"})
    assert (materials.path().parent / "materials.damaged.json").read_text(encoding="utf-8") == "{broken"
    assert [m["name"] for m in materials.load()] == ["after"]
    materials.path().write_bytes(b"\xef\xbb\xbf" + materials.path().read_bytes())     # a byte order mark is fine
    assert [m["name"] for m in materials.load()] == ["after"]
    materials.path().write_text(json.dumps({"materials": [{"name": "ok", "metal": "Mg"}, {"name": 5}, "x"]}),
                                encoding="utf-8")
    assert [m["name"] for m in materials.load()] == ["ok"]                             # bad entries skipped
    assert materials.composition_text({"C": 0.2, "Mn": 0.5}, "Fe") == "C 0.2, Mn 0.5, Fe bal (wt%)"


def test_own_alloy_name_does_not_set_another_family(d):
    """The name of an own alloy may look like an alloy of another metal: neither the family nor a message follows it."""
    own = {"az31b": {"name": "AZ31B", "metal": "Fe", "composition": {"C": 0.2}}}
    q, msgs = predict.build_queries([{"smiles": BTA, "material": "AZ31B"}], d, own)
    assert (q.loc[0, "BaseMaterial"], q.loc[0, "alloy_family"]) == ("Fe", "")
    assert predict.composition_of(q.iloc[0].to_dict())[1] == "printed"
    assert not any("looks like" in x for x in msgs[0])
