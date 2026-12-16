"""The user's own samples (own.py) and their API (routes_own.py): reading tables, the automatic assignment of the
columns, the check (refused rows, discarded columns, duplicates and repeats), the store (parquet round trip, damaged
files, removing a batch, the export) and the routes; the release table is never written."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from excorr_workbench import files, own, routes_own
from excorr_workbench.server import create_app

H = {"X-ExCorr": "1"}
BTA = "c1ccc2[nH]nnc2c1"


@pytest.fixture(autouse=True)
def folders(config_dir):
    """Every test with its own data folder (and so its own store)."""
    yield config_dir
    files._CHOSEN.clear()


def table(columns, rows, name="t.csv"):
    frame = pd.DataFrame([list(r) for r in rows], columns=range(len(columns)), dtype=object)
    return own.Table(columns, frame, list(range(2, 2 + len(rows))), file=name)


COLS = ["name", "SMILES", "metal", "medium_family", "medium_conc_M", "conc_mM", "T (°C)", "time (h)", "method", "IE",
        "notes"]


def row(ie, smiles=BTA, name="BTA", conc="1", t="25", h="24", method="impedance"):
    return [name, smiles, "Cu", "NaCl", "0.6", conc, t, h, method, ie, ""]


# =============================================================================================== reading
def test_reads_a_semicolon_csv_in_windows_1252(tmp_path):
    f = tmp_path / "de.csv"
    f.write_bytes("Inhibitor;SMILES;Temperatur [°C];IE (%)\nBTA;c1ccc2[nH]nnc2c1;25;92,5\n\n;;;\n"
                  "Thioharnstoff;NC(N)=S;30;71\n".encode("cp1252"))
    t = own.read_table(f)
    assert t.columns == ["Inhibitor", "SMILES", "Temperatur [°C]", "IE (%)"]
    assert len(t) == 2 and t.lines == [2, 5] and t.frame.iat[0, 3] == "92,5"


def test_reads_comma_csv_tsv_and_txt_with_odd_headers(tmp_path):
    (tmp_path / "a.csv").write_text('a,a,,d\n1,"x, y",,<b>=1+1</b>\n2,z\n', encoding="utf-8")
    t = own.read_table(tmp_path / "a.csv")
    assert t.columns == ["a", "a", "d"]                       # the empty column without values is dropped
    assert t.frame.values.tolist() == [["1", "x, y", "<b>=1+1</b>"], ["2", "z", ""]]
    (tmp_path / "b.tsv").write_text("SMILES\tIE\nCCO\t50\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("SMILES\tIE\nCCO\t50\n", encoding="utf-8")
    for n in ("b.tsv", "c.txt"):
        t = own.read_table(tmp_path / n)
        assert t.columns == ["SMILES", "IE"] and t.frame.values.tolist() == [["CCO", "50"]]
    (tmp_path / "one.csv").write_text("SMILES\nCCO\nCCN\n", encoding="utf-8")
    assert own.read_table(tmp_path / "one.csv").columns == ["SMILES"]


def test_reads_excel_sheets_and_parquet(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "first"
    ws.append(["SMILES", "IE", "Year"])
    ws.append(["CCO", 92.5, 2020])
    ws2 = wb.create_sheet("second")
    ws2.append([None])
    ws2.append(["smiles", "efficiency"])
    ws2.append(["CCN", 0.5])
    wb.save(tmp_path / "x.xlsx")
    t = own.read_table(tmp_path / "x.xlsx")
    assert t.sheets == ["first", "second"] and t.sheet == "first"
    assert t.frame.values.tolist() == [["CCO", "92.5", "2020"]]
    t2 = own.read_table(tmp_path / "x.xlsx", sheet="second")
    assert t2.columns == ["smiles", "efficiency"] and t2.lines == [3]
    with pytest.raises(ValueError, match="no sheet"):
        own.read_table(tmp_path / "x.xlsx", sheet="third")
    pd.DataFrame({"SMILES": ["CCO", None], "IE": [1.0, np.nan]}).to_parquet(tmp_path / "p.parquet")
    t3 = own.read_table(tmp_path / "p.parquet")
    assert t3.frame.values.tolist() == [["CCO", "1"]]          # the empty row is dropped


def test_refuses_what_it_cannot_read(tmp_path, monkeypatch):
    (tmp_path / "e.csv").write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        own.read_table(tmp_path / "e.csv")
    (tmp_path / "h.csv").write_text("SMILES,IE\n", encoding="utf-8")
    assert len(own.read_table(tmp_path / "h.csv")) == 0       # a header without rows: an empty table
    (tmp_path / "o.xls").write_bytes(b"x")
    with pytest.raises(ValueError, match=r"\.xls"):
        own.read_table(tmp_path / "o.xls")
    monkeypatch.setattr(own, "MAX_ROWS", 3)
    (tmp_path / "big.csv").write_text("a\n" + "1\n" * 5, encoding="utf-8")
    with pytest.raises(ValueError, match="more than 3 rows"):
        own.read_table(tmp_path / "big.csv")
    monkeypatch.setattr(own, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="MB"):
        own.read_table(tmp_path / "big.csv")


def test_wide_tables_and_long_cells(tmp_path):
    cols = [f"c{i}" for i in range(300)]
    (tmp_path / "w.csv").write_text(",".join(cols) + "\n" + ",".join(["x" * 5000] * 300) + "\n", encoding="utf-8")
    t = own.read_table(tmp_path / "w.csv")
    assert len(t.columns) == 300 and len(t.preview()[0][0]) == own.PREVIEW_CELL + 1
    p = own.propose(t)
    assert len(p["columns"]) == 300


# =============================================================================================== the matcher
HEADERS = {"Inhibitor": "IUPAC", "SMILES": "isomeric_SMILES", "Konzentration (mM)": "conc_mM",
           "Temperatur [°C]": "Temperatue_Celsius", "IE (%)": "IE", "Medium": "AggressiveComponent",
           "Legierung": "Alloy", "Zeit (h)": "duration_h", "Methode": "Method", "DOI": "DOI"}


def test_the_matcher_reads_english_and_german_headers(dataset):
    t = table(list(HEADERS) + ["Wirkungsgrad", "xyz"], [["BTA", BTA, "1", "25", "92", "1 M HCl", "mild steel", "24",
                                                          "weight loss", "10.1/abc", "90", "q"]])
    p = own.propose(t, dataset.df)
    got = {c["name"]: (c["target"], c["how"]) for c in p["columns"]}
    for h, target in HEADERS.items():
        assert got[h] == (target, "name"), h
    assert got["Wirkungsgrad"] == (None, None)                # IE is taken by "IE (%)", the better match
    assert got["xyz"] == (None, None)
    assert all(c["reason"] for c in p["columns"])
    assert own.propose(t, dataset.df) == p                    # deterministic


def test_the_matcher_alone_and_by_content(dataset):
    t = table(["Wirkungsgrad", "Inhibitor", "c (ppm)", "T/K", "time (min)", "Werte", "Quelle", "Jahr", "foo"],
              [["90", "CCO", "200", "298", "30", "1 M HCl", "10.1016/j.x.2020.1", "2020", "weight loss"],
               ["85", "CCN", "100", "298", "60", "0.5 M H2SO4", "10.1016/j.x.2020.2", "2021", "impedance"]])
    p = own.propose(t, dataset.df)
    got = {c["name"]: (c["target"], c["how"]) for c in p["columns"]}
    assert got["Wirkungsgrad"] == ("IE", "name")
    assert got["Inhibitor"] == ("isomeric_SMILES", "guess")    # the values are SMILES, not names
    assert got["c (ppm)"] == ("conc_value", "name")
    assert got["T/K"] == ("Temperatue_Celsius", "name")
    assert got["time (min)"] == ("duration_h", "name")
    assert got["Werte"] == ("AggressiveComponent", "guess")
    assert got["Quelle"] == ("DOI", "guess")
    assert got["Jahr"] == ("Year", "name")
    assert got["foo"] == ("Method", "guess")
    # header units: K and min converted, ppm used as the unit
    c = own.check(t, p["mapping"], dataset.df, own_rows=own.empty())
    assert any("K" in n for n in c["notes"]) and any("min" in n for n in c["notes"]) and any("ppm" in n for n in c["notes"])
    prep = own.Prepared(t, p["mapping"], dataset.df)
    assert prep.q["Temperatue_Celsius"].round(2).tolist() == [24.85, 24.85]
    assert prep.q["duration_h"].tolist() == [0.5, 1.0] and prep.q["conc_unit"].tolist() == ["ppm", "ppm"]


# =============================================================================================== check and add
def test_check_lists_refused_rows_discarded_columns_and_hints(dataset):
    rows = [row("92"), row("90", smiles=""), row("90", smiles="XYZ"), row(""), row("abc"),
            row("0.9", smiles="NC(N)=S", t="450")]
    t = table(COLS + ["extra"], [r + ["e"] for r in rows])
    m = own.propose(t, dataset.df)["mapping"]
    assert m["IE"] == 9 and m["isomeric_SMILES"] == 1 and "other_condition" in m
    c = own.check(t, m, dataset.df, own_rows=own.empty())
    assert c["ready"] and c["usable"] == 2
    reasons = {g["reason"]: g["rows"] for g in c["refused"]["by_reason"]}
    assert reasons == {"no structure": [3], "structure not readable": [4], "no value": [5], "value not a number": [6]}
    assert [d["name"] for d in c["discarded_columns"]] == ["extra"]
    assert any("Kelvin" in h for h in c["hints"])
    assert any(m_["kind"] == "problem" and "temperature 450" in m_["text"] for m_ in c["messages"])
    m2 = {k: v for k, v in m.items() if k != "IE"}
    c2 = own.check(t, m2, dataset.df, own_rows=own.empty())
    assert not c2["ready"] and c2["missing"] == ["IE (%)"] and c2["add_skipping"] == 0
    with pytest.raises(ValueError, match="IE"):
        own.add(t, m2, dataset.df)
    with pytest.raises(ValueError, match="assigned twice"):
        own.check(t, {"isomeric_SMILES": 1, "IUPAC": 1, "IE": 9}, dataset.df)
    t3 = table(["SMILES", "IE"], [[BTA, "0.5"], [BTA, "0.7"], ["CCO", "0.1"]])
    assert any("fractions" in h for h in own.check(t3, {"isomeric_SMILES": 0, "IE": 1}, dataset.df)["hints"])


def test_duplicates_of_every_kind_and_repeats(dataset):
    # 0001-00 of the synthetic release: BTA on Cu, NaCl 0.6 M, 1 mM, 25 C, 24 h, impedance, IE 92
    rows = [row("92.3"),                       # duplicate of the release
            row("70"),                         # repeat of the release ... and of the row above in the file
            row("92.3"),                       # duplicate of row 2 of the file
            row("50", conc="1.0004"),          # 3 significant figures: same concentration as row 2; repeat
            row("92", conc="2"),               # another concentration: new
            row("60", smiles="NC(N)=S", method="")]
    t = table(COLS, rows)
    m = own.propose(t, dataset.df)["mapping"]
    c = own.check(t, m, dataset.df, own_rows=own.empty())
    d, r = c["duplicates"], c["repeats"]
    assert d["release"]["count"] == 1 and d["release"]["examples"][0]["match"]["sample_id"] == "0001-00"
    assert d["file"]["count"] == 1 and d["file"]["examples"][0] == {"row": 4, "IE": 92.3, "match": {"row": 2, "IE": 92.3}}
    assert r["file"]["count"] == 2 and d["own"]["count"] == 0
    assert c["usable"] == 6 and c["add_skipping"] == 4 and c["add_keeping"] == 6
    a = own.add(t, m, dataset.df, label="first")
    assert a["added"] == 4 and a["skipped"]["duplicates"] == [2, 4] and a["added_rows"] == [3, 5, 6, 7]
    # the same file again: nothing new; with the duplicates kept, every usable row
    c2 = own.check(t, m, dataset.df)
    assert c2["duplicates"]["own"]["count"] == 4 and c2["add_skipping"] == 0
    a2 = own.add(t, m, dataset.df)
    assert a2["added"] == 0 and a2["batch"] is None and a2["message"].startswith("Nothing added")
    assert len(own.samples()) == 4 and len(own.batches()) == 1
    a3 = own.add(t, m, dataset.df, skip_duplicates=False)
    assert a3["added"] == 6 and len(own.samples()) == 10


def test_the_duplicate_key(dataset):
    k = own.dup_keys(dataset.df)
    assert k[0] != k[1]                                     # same compound, other duration and method
    a = pd.DataFrame({"inchikey_skeleton": ["X", "X", "X", ""], "BaseMaterial": ["Fe", "fe", "Fe", "Fe"],
                      "conc_mM": [1.2344, 1.2341, 1.25, 1], "Method": ["WL", "wl", "wl", "wl"],
                      "Temperatue_Celsius": [np.nan, np.nan, 25, 25]})
    k = own.dup_keys(a)
    assert k[0] == k[1] and k[1] != k[2] and k[3] == ""


# =============================================================================================== the store
def test_parquet_round_trip_empty_and_mixed_imports(dataset):
    sch = own.schema()
    own._write_samples(own.empty())
    s = own.samples()
    assert len(s) == 0 and list(s.columns) == list(sch)
    kinds = {"str": pd.api.types.is_string_dtype, "float": pd.api.types.is_float_dtype,
             "bool": pd.api.types.is_bool_dtype, "int": pd.api.types.is_integer_dtype,
             "Int64": lambda x: str(x) == "Int64"}
    assert all(kinds[sch[c]](s[c].dtype) for c in sch)
    t1 = table(["SMILES", "IE", "Year"], [[BTA, "92", "2020"]])
    t2 = table(["SMILES", "IE", "DOI", "metal", "T"], [["NC(N)=S", "70", "10.1/x", "Fe", "30"]], name="b.xlsx")
    own.add(t1, {"isomeric_SMILES": 0, "IE": 1, "Year": 2}, dataset.df)
    own.add(t2, {"isomeric_SMILES": 0, "IE": 1, "DOI": 2, "BaseMaterial": 3, "Temperatue_Celsius": 4}, dataset.df)
    s = own.samples()
    assert len(s) == 2 and list(s.columns) == list(sch)
    assert all(kinds[sch[c]](s[c].dtype) for c in sch)
    assert s["Year"].tolist()[0] == 2020 and pd.isna(s["Year"].tolist()[1])
    assert s["given_Year"].tolist() == ["2020", ""] and s["given_Temperatue_Celsius"].tolist() == ["", "30"]
    assert s["Temperatue_Celsius"].tolist()[1] == 30.0 and s["BaseMaterial"].tolist() == ["", "Fe"]
    assert s["IP"].round(4).tolist() == [round(float(-np.log10(1 - 0.92)), 4), round(float(-np.log10(0.3)), 4)]
    assert s["origin"].tolist() == ["import", "import"] and s["own_id"].is_unique
    assert s["inchikey_skeleton"].tolist()[0] == dataset.df["compound_key"][0]
    # the columns of a query row, as build_queries gives them
    from excorr_workbench.modeling import predict
    q, _ = predict.build_queries([{"smiles": BTA}])
    assert set(q.columns) <= set(s.columns)


def test_batches_rows_and_remove(dataset):
    t = table(["SMILES", "IE"], [[BTA, "92"], ["NC(N)=S", "50"], ["CCO", "10"]])
    a = own.add(t, {"isomeric_SMILES": 0, "IE": 1}, dataset.df, label="mine")
    b = own.batches()
    assert len(b) == 1 and b[0]["label"] == "mine" and b[0]["stored"] == 3 and b[0]["mapping"] == {
        "isomeric_SMILES": "SMILES", "IE": "IE"}
    r = own.rows(a["batch"]["id"], offset=1, limit=1)
    assert r["total"] == 3 and len(r["rows"]) == 1 and r["rows"][0]["IE"] == 50.0
    json.dumps(r)                                             # JSON-safe
    assert own.remove_batch(a["batch"]["id"]) == 3
    assert own.batches() == [] and len(own.samples()) == 0
    with pytest.raises(KeyError):
        own.remove_batch("nope")


def test_damaged_store_files_read_as_empty_and_are_kept(dataset):
    d = own.store_dir()
    d.mkdir(parents=True)
    own.samples_path().write_bytes(b"not parquet")
    own.batches_path().write_text("{broken", encoding="utf-8")
    assert len(own.samples()) == 0 and own.batches() == []
    assert own.state()["samples"] == 0
    own.add(table(["SMILES", "IE"], [[BTA, "92"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    names = sorted(p.name for p in d.iterdir())
    assert any(n.startswith("samples.damaged-") for n in names) and any(n.startswith("batches.damaged-") for n in names)
    assert len(own.samples()) == 1 and len(own.batches()) == 1


def test_export_guards_formulas(dataset, tmp_path):
    with pytest.raises(ValueError, match="no samples"):
        own.export(tmp_path / "e.csv")
    t = table(["SMILES", "IE", "name"], [[BTA, "92", "=HYPERLINK(\"x\")"], ["CCO", "-35", "@cmd"]])
    own.add(t, {"isomeric_SMILES": 0, "IE": 1, "IUPAC": 2}, dataset.df)
    p = own.export(tmp_path / "e.csv")
    e = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert e["IUPAC"].tolist() == ["'=HYPERLINK(\"x\")", "'@cmd"] and e["IE"].tolist() == ["92.0", "-35.0"]
    assert "isomeric_SMILES" in e.columns and "Temperatue_Celsius" in e.columns and "batch_label" in e.columns
    x = own.export(tmp_path / "e.xlsx")
    assert pd.read_excel(x, dtype=str)["IUPAC"].tolist()[0].startswith("'=")


# =============================================================================================== the routes
def chosen(path):
    files._CHOSEN.add(files._norm(path))
    return str(path)


def test_routes(client, tmp_path, table_file):
    before = hashlib.sha256(table_file.read_bytes()).hexdigest()
    beside = sorted(p.name for p in table_file.parent.iterdir() if p.is_file())
    tmp_path = tmp_path / "user"
    tmp_path.mkdir()
    st = client.get("/api/own/state").json()
    assert st["samples"] == 0 and st["folder"].endswith("own") and len(st["targets"]) == len(own.TARGETS)
    f = tmp_path / "mine.csv"
    f.write_text("Inhibitor,SMILES,IE (%),metal,junk\nBTA,c1ccc2[nH]nnc2c1,92,Cu,<script>x</script>\n"
                 "TU,NC(N)=S,70,Fe,\n", encoding="utf-8")
    assert client.post("/api/own/read", json={"path": str(f)}, headers=H).status_code == 403    # not chosen
    assert client.post("/api/own/read", json={"path": chosen(f)}).status_code == 403            # no header
    r = client.post("/api/own/read", json={"path": str(f)}, headers=H).json()
    assert r["rows"] == 2 and r["file"] == "mine.csv" and r["preview"][0][4] == "<script>x</script>"
    assert r["mapping"] == {"IUPAC": 0, "isomeric_SMILES": 1, "IE": 2, "BaseMaterial": 3} and r["lines"] == [2, 3]
    tok = r["token"]
    c = client.post("/api/own/check", json={"token": tok, "mapping": r["mapping"]}, headers=H).json()
    assert c["add_skipping"] == 2 and [d["name"] for d in c["discarded_columns"]] == ["junk"]
    bad = client.post("/api/own/check", json={"token": tok, "mapping": {"IE": 99}}, headers=H)
    assert bad.status_code == 400 and "no column" in bad.json()["detail"]
    assert client.post("/api/own/check", json={"token": "gone", "mapping": {}}, headers=H).status_code == 410
    a = client.post("/api/own/add", json={"token": tok, "mapping": r["mapping"], "label": "x"}, headers=H).json()
    assert a["added"] == 2 and a["state"] == {"samples": 2, "batches": 1}
    a2 = client.post("/api/own/add", json={"token": tok, "mapping": r["mapping"]}, headers=H).json()
    assert a2["added"] == 0
    bl = client.get("/api/own/batches").json()
    assert bl["samples"] == 2 and bl["batches"][0]["label"] == "x"
    bid = bl["batches"][0]["id"]
    rows = client.get(f"/api/own/rows?batch={bid}&limit=1").json()
    assert rows["total"] == 2 and len(rows["rows"]) == 1
    out = tmp_path / "out.csv"
    assert client.post("/api/own/export", json={"path": str(out)}, headers=H).status_code == 403
    assert client.post("/api/own/export", json={"path": chosen(out)}, headers=H).json()["path"] == str(out)
    assert client.delete(f"/api/own/batches/{bid}").status_code == 403                          # no header
    assert client.delete("/api/own/batches/none", headers=H).status_code == 404
    d = client.delete(f"/api/own/batches/{bid}", headers=H).json()
    assert d["removed"] == 2 and d["batches"] == []
    # the token expires
    own_tables = routes_own.TABLES
    own_tables._d[tok][1] -= own_tables.ttl + 1
    assert client.post("/api/own/check", json={"token": tok, "mapping": {}}, headers=H).status_code == 410
    # the release file is unchanged and nothing was written beside it; the store is not in its folder
    assert hashlib.sha256(table_file.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in table_file.parent.iterdir() if p.is_file()) == beside
    assert own.store_dir().resolve() != table_file.parent.resolve()
    assert own.store_dir().resolve().parent != table_file.parent.resolve()


def test_the_page_is_in_the_navigation(client):
    js = client.get("/common.js").text
    assert '["own.html", "Your data"]' in js and js.index("predict.html") < js.index("own.html")
    assert client.get("/own.html").status_code == 200 and client.get("/own.js").status_code == 200
