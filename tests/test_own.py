"""The user's own samples (own.py) and their API (routes_own.py): reading tables, the automatic assignment of the
columns, the check (refused rows, discarded columns, duplicates and repeats), the store (parquet round trip, damaged
files, removing a batch, the export) and the routes; the release table is never written."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from excorr_workbench import files, own, routes_own
from excorr_workbench.modeling import predict
from excorr_workbench.server import create_app

H = {"X-ExCorr": "1"}
BTA = "c1ccc2[nH]nnc2c1"


@pytest.fixture(autouse=True)
def folders(config_dir, monkeypatch):
    """Every test with its own data folder (and so its own store); no test reaches a mail program or a window."""
    from excorr_workbench import mailer

    def never(*a, **k):
        raise AssertionError("a test reached a real call of the operating system")
    for name in ("_spawn", "_open_url", "_reveal", "_which"):
        monkeypatch.setattr(mailer, name, never)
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
    assert a["added"] == 2 and a["state"] == {"samples": 2, "batches": 1, "kept": []}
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


# =============================================================================================== files held, damaged or changed underneath
def test_a_store_file_held_by_another_program_is_never_taken_for_damaged(client, dataset, monkeypatch):
    t = table(["SMILES", "IE"], [[BTA, "92"], ["NC(N)=S", "50"]])
    own.add(t, {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    p = own.samples_path()
    before = p.read_bytes()
    monkeypatch.setattr(own, "READ_WAIT", 0.0)
    real = own.pathlib.Path.read_bytes
    fails = {"n": 0}

    def busy(self):
        if self.name == "samples.parquet" and fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        return real(self)
    monkeypatch.setattr(own.pathlib.Path, "read_bytes", busy)
    fails["n"] = own.READ_TRIES - 1                       # held for a moment: read again, all there
    assert len(own.samples()) == 2
    fails["n"] = 10 ** 6                                  # held for good: a clear error, nothing changed
    with pytest.raises(own.StoreUnavailable, match="cannot be read at the moment"):
        own.samples()
    with pytest.raises(own.StoreUnavailable):
        own.add(table(["SMILES", "IE"], [["CCO", "10"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    r = client.get("/api/own/state")
    assert r.status_code == 503 and "open in another program?" in r.json()["detail"]
    assert "nothing was changed" in client.get("/api/own/batches").json()["detail"]
    fails["n"] = 0
    assert p.read_bytes() == before and not list(own.store_dir().glob("*.damaged-*"))
    assert len(own.samples()) == 2 and own.state()["kept"] == []


def test_kept_copies_of_damaged_files_are_reported(client, dataset):
    d = own.store_dir()
    d.mkdir(parents=True)
    own.samples_path().write_bytes(b"not parquet")        # reads, but does not parse: damaged
    own.add(table(["SMILES", "IE"], [[BTA, "92"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    st = client.get("/api/own/state").json()
    assert [k["name"][:16] for k in st["kept"]] == ["samples.damaged-"] and st["kept"][0]["date"][:2] == "20"
    assert client.get("/api/own/batches").json()["kept"] == st["kept"]


def test_invalid_entries_of_batches_json_are_kept_in_a_copy(dataset):
    d = own.store_dir()
    d.mkdir(parents=True)
    own.batches_path().write_text(json.dumps({"format": 1, "batches": [{"id": "x1", "label": "ok"}, {"label": "no id"},
                                                                         "junk"]}), encoding="utf-8")
    own.add(table(["SMILES", "IE"], [[BTA, "92"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    copies = list(d.glob("batches.damaged-*.json"))
    assert len(copies) == 1 and "no id" in copies[0].read_text(encoding="utf-8")
    assert [b["id"] for b in json.loads(own.batches_path().read_text(encoding="utf-8"))["batches"]][0] == "x1"


def one_column(header, values=("1", "2")):
    return own.propose(table([header], [[v] for v in values]))["columns"][0]


def test_units_in_headers_unknown_ones_are_guesses_known_ones_converted(dataset):
    for h in ("Time (months)", "Temperature (°R)", "IE (fraction)", "Inhibitor concentration (furlongs)"):
        c = one_column(h)
        assert c["how"] == "guess" and "not understood" in c["reason"] and h.split("(")[1][:-1] in c["reason"], h
    cases = [("Time (min.)", "60", 1), ("t (mins)", "120", 2), ("Time (minutes)", "30", 0.5), ("time (sec)", "3600", 1),
             ("time (s)", "7200", 2), ("Time (d)", "1", 24), ("Time (days)", "2", 48), ("Time (weeks)", "1", 168),
             ("Time (w)", "1", 168), ("Temperature (°K)", "298.15", 25), ("Temperature (K)", "300", 26.85),
             ("Temperature (°F)", "212", 100)]
    for h, v, want in cases:
        c = one_column(h, (v,))
        assert c["how"] == "name", h
        t = table(["SMILES", "IE", h], [[BTA, "90", v], [BTA, "80", v]])
        m = {"isomeric_SMILES": 0, "IE": 1, c["target"]: 2}
        prep = own.Prepared(t, m, dataset.df)
        assert round(float(prep.q[c["target"]].iloc[0]), 2) == want, h
        notes = own.check(t, m, dataset.df, own_rows=own.empty())["notes"]
        unit = h.split("(")[1][:-1]
        assert any(f"{v} {unit} read as" in n and "(2 rows)" in n for n in notes), (h, notes)


def test_a_comma_followed_by_three_digits_is_read_as_its_column_reads(dataset):
    m = {"isomeric_SMILES": 0, "IE": 1, "duration_h": 2}

    def run(times, ies=("90", "80", "70")):
        t = table(["SMILES", "IE", "time (h)"], [[s, i, x] for s, i, x in zip([BTA, "NC(N)=S", "CCO"], ies, times)])
        c = own.check(t, m, dataset.df, own_rows=own.empty())
        return t, own.Prepared(t, m, dataset.df).q["duration_h"].tolist(), c["hints"]
    _, q, hints = run(["1,000", "2,5", "3"])              # a decimal comma elsewhere in the column
    assert q[0] == 1.0 and q[1] == 2.5
    assert any("1,000 as 1 (row 2)" in h and "decimal comma" in h and "this column" in h for h in hints), hints
    t, q, hints = run(["1,000", "2.5", "12,500"])         # a decimal point elsewhere: thousands
    assert q[0] == 1000 and q[2] == 12500
    assert any("1,000 as 1000 (row 2)" in h and "12,500 as 12500 (row 4)" in h for h in hints), hints
    own.add(t, m, dataset.df)                             # add reads them as the check does
    assert sorted(own.samples()["duration_h"].tolist()) == [2.5, 1000, 12500]
    _, q, hints = run(["1,000", "", ""], ies=("92,5", "80", "70"))     # nothing in the column: the file decides
    assert q[0] == 1.0 and any("other numbers of the file use a decimal comma" in h for h in hints)
    _, q, hints = run(["5", "6", "7"])
    assert not any("comma" in h for h in hints)


def test_utf16_and_byte_order_marks(tmp_path):
    text = "Inhibitor\tSMILES\tTemperatur [°C]\tIE (%)\nBTA\tc1ccc2[nH]nnc2c1\t25\t92,5\n"
    for name, data in [("le_bom.txt", b"\xff\xfe" + text.encode("utf-16-le")),
                       ("be_bom.txt", b"\xfe\xff" + text.encode("utf-16-be")),
                       ("le_nobom.txt", text.encode("utf-16-le")), ("be_nobom.txt", text.encode("utf-16-be")),
                       ("u8bom.csv", b"\xef\xbb\xbf" + text.encode("utf-8"))]:
        (tmp_path / name).write_bytes(data)
        t = own.read_table(tmp_path / name)
        assert t.columns == ["Inhibitor", "SMILES", "Temperatur [°C]", "IE (%)"], name
        assert t.frame.values.tolist() == [["BTA", BTA, "25", "92,5"]], name


MATCHED = {"Inhibitor (mM)": ("conc_mM", "name"), "Inhibitor conc.": ("conc_value", "name"),
           "c(inhibitor) [ppm]": ("conc_value", "name"), "Measurement (%)": (None, None),
           "Conc. HCl (M)": ("medium_conc_M", "name"), "HCl concentration (M)": ("medium_conc_M", "name"),
           "Concentration of NaCl (wt%)": ("medium_conc_M", "guess"), "c(H2SO4)": ("medium_conc_M", "guess"),
           "acid concentration": ("medium_conc_M", "name"), "Medium (M)": ("medium_conc_M", "name"),
           # right before, and still
           "Inhibitor": ("IUPAC", "name"), "Konzentration (mM)": ("conc_mM", "name"), "c (ppm)": ("conc_value", "name"),
           "inhibitor concentration [mM]": ("conc_mM", "name"), "T/K": ("Temperatue_Celsius", "name"),
           "T (°C)": ("Temperatue_Celsius", "name"), "time (min)": ("duration_h", "name"),
           "Zeit (h)": ("duration_h", "name"), "Medium": ("AggressiveComponent", "name"),
           "Methode": ("Method", "name"), "IE (%)": ("IE", "name"),
           "Composition (wt%)": ("material_composition", "name"),
           "medium_conc_M": ("medium_conc_M", "name"), "Temperatur [°C]": ("Temperatue_Celsius", "name")}


def test_the_unit_and_the_wording_decide_before_a_bare_alias():
    for h, want in MATCHED.items():
        c = one_column(h, ("x1", "x2"))
        assert (c["target"], c["how"]) == want, (h, c)
    assert "medium" in one_column("Concentration of NaCl (wt%)")["reason"]


def test_several_value_columns_are_not_assigned(dataset):
    t = table(["SMILES", "IE EIS (%)", "IE PDP (%)", "IE WL (%)", "metal"],
              [[BTA, "90", "88", "85", "Cu"], ["NC(N)=S", "70", "72", "60", "Fe"]])
    p = own.propose(t, dataset.df)
    assert "IE" not in p["mapping"] and "Method" not in p["mapping"]
    assert all(c["target"] is None and "one row holds one value" in c["reason"] for c in p["columns"][1:4])
    c = own.check(t, {**p["mapping"], "IE": 2}, dataset.df, own_rows=own.empty())
    assert sum("one row can hold one value" in h and "once per method" in h for h in c["hints"]) == 1
    one = table(["SMILES", "IE EIS (%)"], [[BTA, "90"]])
    assert own.propose(one)["mapping"].get("IE") == 1    # a single one is the value


def test_the_header_row_is_found_and_can_be_chosen(tmp_path, client):
    f = tmp_path / "titled.csv"
    f.write_text("Results of the screening 2026\n\nSMILES;IE (%);metal\nc1ccc2[nH]nnc2c1;92;Cu\nNC(N)=S;70;Fe\n",
                 encoding="utf-8")
    t = own.read_table(f)
    assert t.header_row == 3 and t.columns == ["SMILES", "IE (%)", "metal"] and t.lines == [4, 5]
    t1 = own.read_table(f, header_row=1)
    assert t1.header_row == 1 and t1.columns[0] == "Results of the screening 2026" and t1.lines == [3, 4, 5]
    with pytest.raises(ValueError, match="Row 2 of the file is empty"):
        own.read_table(f, header_row=2)
    with pytest.raises(ValueError, match="no row 9"):
        own.read_table(f, header_row=9)
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Corrosion tests, copper, 2026"])
    ws.merge_cells("A1:C1")
    ws.append(["SMILES", "IE", "Year"])
    ws.append(["CCO", 92.5, 2020])
    wb.save(tmp_path / "m.xlsx")
    x = own.read_table(tmp_path / "m.xlsx")
    assert x.header_row == 2 and x.columns == ["SMILES", "IE", "Year"] and x.lines == [3]
    assert own.read_table(tmp_path / "m.xlsx", header_row=1).columns[0] == "Corrosion tests, copper, 2026"
    r = client.post("/api/own/read", json={"path": chosen(f)}, headers=H).json()
    assert r["header_row"] == 3 and r["mapping"]["isomeric_SMILES"] == 0
    r1 = client.post("/api/own/read", json={"path": str(f), "header_row": 1}, headers=H).json()
    assert r1["header_row"] == 1 and r1["rows"] == 3
    # the same file read again replaces its earlier table in memory
    assert client.post("/api/own/check", json={"token": r["token"], "mapping": {}}, headers=H).status_code == 410
    assert client.post("/api/own/check", json={"token": r1["token"], "mapping": {}}, headers=H).status_code == 200
    assert client.post("/api/own/read", json={"path": str(f), "header_row": 0}, headers=H).status_code == 422


def test_a_hidden_first_sheet_is_not_the_default(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "lookup"
    ws.append(["a", "b"])
    ws.append(["1", "2"])
    ws.sheet_state = "hidden"
    wb.create_sheet("data").append(["SMILES", "IE"])
    wb["data"].append(["CCO", 50])
    wb.save(tmp_path / "h.xlsx")
    t = own.read_table(tmp_path / "h.xlsx")
    assert t.sheet == "data" and t.sheets == ["lookup", "data"] and t.columns == ["SMILES", "IE"]
    assert own.read_table(tmp_path / "h.xlsx", sheet="lookup").columns == ["a", "b"]


def test_tables_in_memory_are_bounded_by_cells():
    small = table(["a", "b"], [["1", "2"]] * 30)          # 60 cells
    tabs = own.Tables(size=4, cells=100)
    a = tabs.put(small)
    b = tabs.put(small)
    assert tabs.get(a) is None and tabs.get(b) is not None          # 120 cells > 100: the older one goes
    big = table(["a"] * 5, [["1"] * 5] * 40)                        # 200 cells: kept alone
    c = tabs.put(big)
    assert tabs.get(b) is None and tabs.get(c) is not None
    k1 = tabs.put(small, key="f")
    k2 = tabs.put(small, key="f")
    assert tabs.get(k1) is None and tabs.get(k2) is not None
    assert own.CACHE_CELLS == 5_000_000 and routes_own.TABLES.cells == own.CACHE_CELLS


def test_export_writes_exactly_the_chosen_path_or_refuses(dataset, tmp_path):
    own.add(table(["SMILES", "IE"], [[BTA, "92"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    tmp_path = tmp_path / "out"
    tmp_path.mkdir()
    (tmp_path / "exp.csv").write_text("keep me", encoding="utf-8")
    for name in ("exp.txt", "exp", "exp.xls"):
        with pytest.raises(ValueError, match="nothing was written"):
            own.export(tmp_path / name)
    assert (tmp_path / "exp.csv").read_text(encoding="utf-8") == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["exp.csv"]
    p = own.export(tmp_path / "Exp.CSV")
    assert p == tmp_path / "Exp.CSV" and pd.read_csv(p)["IE"].tolist() == [92.0]


def test_the_cache_of_harmonised_rows_follows_the_release(dataset, monkeypatch):
    t = table(["SMILES", "IE"], [[BTA, "92"]])
    m = {"isomeric_SMILES": 0, "IE": 1}
    calls = []
    real = own.harmonise
    monkeypatch.setattr(own, "harmonise", lambda items, rows=None: calls.append(1) or real(items, rows))
    cache = {}
    own.Prepared(t, m, dataset.df, cache, release_key="sha-a")
    own.Prepared(t, m, dataset.df, cache, release_key="sha-a")
    assert len(calls) == 1
    own.Prepared(t, m, dataset.df, cache, release_key="sha-b")     # another data file: harmonised again
    assert len(calls) == 2
    other = dataset.df.copy()
    own.Prepared(t, m, other, cache)                                # no key: the frame itself decides
    own.Prepared(t, m, other, cache)
    assert len(calls) == 3
    own.Prepared(t, m, other.copy(), cache)
    assert len(calls) == 4


def test_the_ie_tolerance_and_the_significant_figures_boundaries(dataset):
    # the release row 0001-00: BTA on Cu, NaCl 0.6 M, 1 mM, 25 C, 24 h, impedance, IE 92
    def kinds(r):
        t = table(COLS, [r])
        c = own.check(t, own.propose(t, dataset.df)["mapping"], dataset.df, own_rows=own.empty())
        return c["duplicates"]["release"]["count"], c["repeats"]["release"]["count"]
    assert kinds(row("92.5")) == (1, 0)                  # 0.5 points apart: the same value
    assert kinds(row("91.5")) == (1, 0)
    assert kinds(row("92.6")) == (0, 1)                  # 0.6 points: another value, a repeat
    assert kinds(row("92", conc="1.004")) == (1, 0)      # 1.004 -> 1.00 (3 significant figures): the same
    assert kinds(row("92", conc="1.006")) == (0, 0)      # 1.006 -> 1.01: another concentration


def test_adding_20000_rows_takes_seconds(dataset):
    """Speed guard (generous: about 1.3 s here, 18.6 s before the fix of the quadratic step in add)."""
    import time
    n = own.MAX_ROWS
    smi = [BTA, "NC(N)=S", "CCO", "CCN", "c1ccccc1O"]
    rows = [[smi[i % 5], f"{(i * 7) % 1000 / 10:.1f}", "Cu", "NaCl", "0.6", str(1 + i % 3), "25", "24", "impedance"]
            for i in range(n)]
    t = table(["SMILES", "IE", "metal", "medium_family", "medium_conc_M", "conc_mM", "T", "h", "method"], rows)
    m = {"isomeric_SMILES": 0, "IE": 1, "BaseMaterial": 2, "medium_family": 3, "medium_conc_M": 4, "conc_mM": 5,
         "Temperatue_Celsius": 6, "duration_h": 7, "Method": 8}
    cache = {}
    own.check(t, m, dataset.df, cache=cache)
    t0 = time.perf_counter()
    a = own.add(t, m, dataset.df, skip_duplicates=False, cache=cache)
    assert a["added"] == n and time.perf_counter() - t0 < 10


def test_the_medium_family_comes_from_a_strength_header_that_names_it(dataset):
    rows = [[BTA, "92", "Cu", "1"], ["NC(N)=S", "70", "Fe", "0.5"], ["CCO", "50", "Fe", "1"], ["CCN", "40", "Fe", ""]]
    t = table(["SMILES", "IE", "metal", "Conc. HCl (M)"], rows)
    m = {"isomeric_SMILES": 0, "IE": 1, "BaseMaterial": 2, "medium_conc_M": 3}
    c = own.check(t, m, dataset.df, own_rows=own.empty())
    assert "medium family HCl taken from the header 'Conc. HCl (M)' (3 rows)" in c["notes"]
    assert not any(g["text"] == "no medium given" and g["count"] > 1 for g in c["messages"])
    own.add(t, m, dataset.df)
    assert own.samples()["medium_family"].tolist() == ["HCl", "HCl", "HCl", ""]
    # an assigned medium column wins; a header naming two electrolytes gives nothing
    t2 = table(["SMILES", "IE", "Conc. HCl (M)", "medium"], [[BTA, "92", "1", "0.5 M H2SO4"]])
    m2 = {"isomeric_SMILES": 0, "IE": 1, "medium_conc_M": 2, "AggressiveComponent": 3}
    assert own.Prepared(t2, m2, dataset.df).q["medium_family"].tolist() == ["H2SO4"]
    assert not own.check(t2, m2, dataset.df, own_rows=own.empty())["notes"]
    t3 = table(["SMILES", "IE", "HCl + NaCl (M)"], [[BTA, "92", "1"]])
    assert not own.check(t3, {"isomeric_SMILES": 0, "IE": 1, "medium_conc_M": 2}, dataset.df,
                         own_rows=own.empty())["notes"]


def test_values_above_100_are_stored_with_a_hint(dataset):
    t = table(["SMILES", "IE"], [[BTA, "120"], ["CCO", "50"]])
    hints = own.check(t, {"isomeric_SMILES": 0, "IE": 1}, dataset.df, own_rows=own.empty())["hints"]
    assert any("stored, but the models do not train on" in h and "wrong column or unit" in h for h in hints)
    assert own.add(t, {"isomeric_SMILES": 0, "IE": 1}, dataset.df)["added"] == 2


def test_a_metal_symbol_in_the_material_column_is_the_base_metal(dataset):
    """A column "Material" (matched to the alloy) that holds a bare metal symbol gives the base metal, also for a
    metal the release does not hold; an alloy string stays an alloy."""
    t = table(["SMILES", "IE", "Material"], [[BTA, "70", "Pt"], ["CCO", "50", "cu"], ["CCN", "40", "brass"]])
    m = {"isomeric_SMILES": 0, "IE": 1, "Alloy": 2}
    c = own.check(t, m, dataset.df, own_rows=own.empty())
    assert "material 'Pt' read as the base metal, no alloy given (1 row)" in c["notes"]
    new = [g for g in c["messages"] if "no rows on the base metal 'Pt'" in g["text"]]
    assert new and new[0]["kind"] == "note" and new[0]["text"].startswith("new to the data, kept as given")
    own.add(t, m, dataset.df)
    s = own.samples()
    assert s["BaseMaterial"].tolist()[:2] == ["Pt", "Cu"] and s["Alloy"].tolist()[:2] == ["", ""]
    assert s["Alloy"].tolist()[2] == "brass"
    # abbreviations are not symbols: "CS" and "cs" (carbon steel) never become caesium, "CR" and "PT" stay alloys;
    # a metal of the training rows is read in any case, as on the page Predict
    for text, metal in (("CS", "Cs"), ("cs", "Cs"), ("Cs", "Cs"), ("CR", "Cr"), ("PT", "Pt"), ("Na", "Na"), ("As", "As")):
        q = own.Prepared(table(["SMILES", "IE", "Material"], [[BTA, "70", text]]), m, dataset.df).q
        assert q["BaseMaterial"].tolist() != [metal], text
        assert q["Alloy"].tolist() == [text], text
    known = sorted(predict.vocabulary(dataset.df)["metals"])[0]
    q = own.Prepared(table(["SMILES", "IE", "Material"], [[BTA, "70", known.upper()]]), m, dataset.df).q
    assert q["BaseMaterial"].tolist() == [known] and q["Alloy"].tolist() == [""]
    # an assigned base-metal column wins
    t2 = table(["SMILES", "IE", "Material", "metal"], [[BTA, "70", "Pt", "Fe"]])
    q = own.Prepared(t2, {"isomeric_SMILES": 0, "IE": 1, "Alloy": 2, "BaseMaterial": 3}, dataset.df).q
    assert q["BaseMaterial"].tolist() == ["Fe"] and q["Alloy"].tolist() == ["Pt"]


# =============================================================================================== sending to the authors
@pytest.fixture()
def no_mail(monkeypatch):
    """Nothing may reach the operating system; open_mail is replaced by a recorder."""
    from excorr_workbench import mailer

    def never(*a, **k):
        raise AssertionError("a test reached a real call of the operating system")
    for name in ("_spawn", "_open_url", "_reveal", "_which"):
        monkeypatch.setattr(mailer, name, never)
    calls = []

    def fake(to, name, subject, body, attachment):
        calls.append({"to": to, "name": name, "subject": subject, "body": body, "attachment": attachment})
        return {"method": "mapi", "attached": True, "shortened": False, "tried": [], "message": "shown"}
    monkeypatch.setattr(mailer, "open_mail", fake)
    return calls


def test_sending_prepares_the_attachment_and_opens_the_mail(client, dataset, no_mail):
    t = table(["SMILES", "IE", "name"], [[BTA, "92", "=cmd"], ["NC(N)=S", "70", "TU"], ["CCO", "50", "eth"]],
              name="lab.csv")
    a = own.add(t, {"isomeric_SMILES": 0, "IE": 1, "IUPAC": 2}, dataset.df, label="my screening")
    s = own.samples()
    s.loc[s["isomeric_SMILES"] == "CCO", "IE"] = np.nan                # a stored sample without a value: left out
    own._write_samples(s)
    r = client.post("/api/own/send/prepare", json={"batches": None, "anonymous": False}, headers=H)
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["samples"] == 2 and p["selected"] == 3 and p["left_out"] == [{"reason": "no finite IE value", "count": 1}]
    assert p["to"] == own.CONTACT_EMAIL == "matthias.busch@tuhh.de"
    assert p["subject"] == "Data for ExCorr: 2 measurements"
    assert "attached are 2 measurements of inhibition efficiency in the column names of ExCorr 2.0" in p["body"]
    assert "CC BY 4.0: yes / no" in p["body"] and "unpublished" in p["body"]
    f = own.outbox_dir() / p["file"]
    assert f.is_file() and own.OUTBOX_NAME.fullmatch(p["file"]) and p["folder"] == str(own.outbox_dir())
    x = pd.read_excel(f, dtype=str, keep_default_na=False)
    assert "isomeric_SMILES" in x.columns and "Temperatue_Celsius" in x.columns and len(x) == 2
    assert set(x["batch_label"]) == {"my screening"} and set(x["file"]) == {"lab.csv"}
    assert x["IUPAC"].tolist()[0] == "'=cmd"                         # the formula guard
    assert p["columns"] == list(x.columns) and len(p["rows"]) == 2
    an = client.post("/api/own/send/prepare", json={"anonymous": True, "batches": [a["batch"]["id"]]}, headers=H).json()
    xa = pd.read_excel(own.outbox_dir() / an["file"], dtype=str, keep_default_na=False)
    assert set(xa["batch_label"]) == {""} and set(xa["file"]) == {""} and an["file"] != p["file"]
    assert client.post("/api/own/send/prepare", json={"batches": ["nope"]}, headers=H).status_code == 404
    # opening: the address is never the client's, the file only by its name in the outbox
    o = client.post("/api/own/send/open", json={"file": p["file"], "subject": "S \"ä\" & %", "body": "B\nx",
                                                "to": "evil@example.com"}, headers=H)
    assert o.status_code == 200 and o.json()["method"] == "mapi"
    assert no_mail == [{"to": "matthias.busch@tuhh.de", "name": own.CONTACT_NAME, "subject": "S \"ä\" & %",
                        "body": "B\nx", "attachment": f}]
    for bad in ("../samples.parquet", str(f), "excorr2_samples_x.xlsx", "samples.parquet"):
        assert client.post("/api/own/send/open", json={"file": bad, "subject": "", "body": ""},
                           headers=H).status_code == 400, bad
    assert client.post("/api/own/send/open", json={"file": "excorr2_samples_20000101-000000.xlsx", "subject": "",
                                                    "body": ""}, headers=H).status_code == 404
    assert client.post("/api/own/send/open", json={"file": p["file"], "subject": "", "body": ""}).status_code == 403
    assert len(no_mail) == 1
    # the outbox: listed, deleted one by one
    ob = client.get("/api/own/outbox").json()
    assert {x_["name"] for x_ in ob["files"]} == {p["file"], an["file"]} and ob["folder"] == str(own.outbox_dir())
    assert client.delete(f"/api/own/outbox/{an['file']}").status_code == 403
    assert client.delete(f"/api/own/outbox/{an['file']}", headers=H).json()["files"][0]["name"] == p["file"]
    assert client.delete("/api/own/outbox/..%5Csamples.parquet", headers=H).status_code in (400, 404)
    assert own.samples_path().is_file()


def test_the_outbox_keeps_the_newest(dataset, monkeypatch):
    import os
    own.add(table(["SMILES", "IE"], [[BTA, "92"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    monkeypatch.setattr(own, "OUTBOX_KEEP", 2)
    # the same second and the same random part twice: the name is never reused, the file returned always exists
    parts = iter(["aaaaaa", "aaaaaa", "bbbbbb", "aaaaaa", "cccccc", "dddddd", "eeeeee"])
    monkeypatch.setattr(own.secrets, "token_hex", lambda n: next(parts))
    real = own.datetime.datetime

    class Frozen(real):                                   # every file in the same second
        @classmethod
        def now(cls, tz=None):
            return real(2026, 12, 16, 10, 0, 0)
    import types
    monkeypatch.setattr(own, "datetime", types.SimpleNamespace(datetime=Frozen, date=own.datetime.date,
                                                                time=own.datetime.time))
    names = []
    for i in range(4):
        p = own.prepare_send()
        assert (own.outbox_dir() / p["file"]).is_file() and p["file"] not in names
        os.utime(own.outbox_dir() / p["file"], (1_700_000_000 + i, 1_700_000_000 + i))   # distinct times
        names.append(p["file"])
    assert [x["name"] for x in own.outbox()] == names[::-1][:2]
    # the file just written stays even when older files carry later times
    for x in own.outbox():
        os.utime(own.outbox_dir() / x["name"], (1_900_000_000, 1_900_000_000))
    new = own.prepare_send()["file"]
    assert new in [x["name"] for x in own.outbox()] and len(own.outbox()) == 2
    with pytest.raises(ValueError, match="no sample to send"):
        own.prepare_send(batch_ids=[])



def test_one_rule_for_usable_samples_when_sending(dataset, no_mail):
    from excorr_workbench import training
    t = table(["SMILES", "IE"], [[BTA, "92"], ["NC(N)=S", "120"], ["CCO", "50"]])
    own.add(t, {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    s = own.samples()
    s.loc[s["isomeric_SMILES"] == "CCO", "IE"] = np.nan
    own._write_samples(s)
    p = own.prepare_send()
    # a value above 100 % is attached as stored (the authors sort such values out); the models do not train on it
    assert own.ABOVE_100 in training._reasons(own.samples())
    assert p["samples"] == 2 and p["above_100"] == 1 and int(training.usable(own.samples()).sum()) == 1
    assert [(x["reason"], x["count"]) for x in p["left_out"]] == [("no finite IE value", 1)]
    x = pd.read_excel(own.outbox_dir() / p["file"], dtype=str, keep_default_na=False)
    assert x["isomeric_SMILES"].tolist() == [BTA, "NC(N)=S"] and [float(v) for v in x["IE"]] == [92.0, 120.0]


def test_leaving_out_the_labels_empties_the_messages_too(dataset, no_mail):
    t = table(["SMILES", "IE", "metal", "conc"], [[BTA, "92", "Kupfer-Lab Mueller", "weird conc Secret"]],
              name="Mueller_lab.csv")
    own.add(t, {"isomeric_SMILES": 0, "IE": 1, "BaseMaterial": 2, "conc_value": 3}, dataset.df, label="Lab Mueller")
    assert "Secret" in own.samples()["messages"].iloc[0] or "Mueller" in own.samples()["messages"].iloc[0]
    p = own.prepare_send(anonymous=True)
    assert p["emptied"] == ["batch_label", "file", "messages"]
    x = pd.read_excel(own.outbox_dir() / p["file"], dtype=str, keep_default_na=False)
    for c in p["emptied"]:
        assert set(x[c]) == {""}
        assert {r[p["columns"].index(c)] for r in p["rows"]} <= {"", None}
    js = (own.pathlib.Path(own.__file__).parent / "web" / "own.js").read_text(encoding="utf-8")
    assert "r.emptied" in js


def test_outbox_names_and_the_subject_are_checked(client, dataset, no_mail):
    own.add(table(["SMILES", "IE"], [[BTA, "92"]]), {"isomeric_SMILES": 0, "IE": 1}, dataset.df)
    p = own.prepare_send()
    with pytest.raises(ValueError):
        own.outbox_file(p["file"] + "\n")
    assert not own.OUTBOX_NAME.fullmatch(p["file"] + "\n")
    r = client.post("/api/own/send/open", json={"file": p["file"], "subject": "x" * 201, "body": ""}, headers=H)
    assert r.status_code == 422 and no_mail == []
    assert client.post("/api/own/send/open", json={"file": p["file"], "subject": "x" * 200, "body": ""},
                       headers=H).status_code == 200


def test_the_panel_locks_while_a_mail_is_opened(client):
    """own.js: Cancel, the switch and the text are locked while /send/open runs, a file whose open was started is
    never deleted by the panel, and after a success the main button stays disabled ("open it again" asks for a
    second draft). Checked in the source: the page itself is tried by hand."""
    js = client.get("/own.js").text
    i = js.index("function openMail(")
    body = js[i:js.index("\n  }\n", i)]
    assert body.index("SEND.attempted = true") < body.index('call("own/send/open"')
    assert "setSendBusy(true)" in body and "open it again" in body
    assert 'document.getElementById("s-open").disabled = true' in body
    lock = js[js.index("function setSendBusy("):]
    assert all(x in lock[:400] for x in ('"s-cancel"', '"s-anon"', '"s-subject"', '"s-body"'))
    close = js[js.index("function closeSend("):]
    assert "if (sendBusy) return;" in close[:200]


def test_leaving_out_the_labels_drops_a_campaigns_name_only_where_the_app_wrote_it(dataset, no_mail):
    m = {"isomeric_SMILES": 0, "IE": 1, "other_condition": 2}
    own.add(table(["SMILES", "IE", "notes"], [[BTA, "92", "active-learning campaign Secret project Alpha"],
                                              ["NC(N)=S", "60", "pH adjusted"]]),
            m, dataset.df, label="Secret project Alpha", origin="campaign:c1")
    own.add(table(["SMILES", "IE", "notes"], [["CCO", "50", "active-learning campaign my own words"]]),
            m, dataset.df, label="mine")
    p = own.prepare_send(anonymous=True)
    x = pd.read_excel(own.outbox_dir() / p["file"], dtype=str, keep_default_na=False).set_index("isomeric_SMILES")
    assert x.loc[BTA, "other_condition"] == "active-learning campaign"            # the name is gone
    assert x.loc["NC(N)=S", "other_condition"] == "pH adjusted"                  # the user's text stays
    assert x.loc["CCO", "other_condition"] == "active-learning campaign my own words"   # not from a campaign
    assert x.loc[BTA, "origin"] == "campaign:c1" and x.loc[BTA, "own_id"]          # ids and origin stay
    col = p["columns"].index("other_condition")
    assert not any("Secret" in str(r[col]) for r in p["rows"])
    assert "name of a campaign" in p["anonymous_text"]["emptied"] and "origin" in p["anonymous_text"]["kept"]
    plain = own.prepare_send(anonymous=False)
    xp = pd.read_excel(own.outbox_dir() / plain["file"], dtype=str, keep_default_na=False)
    assert "active-learning campaign Secret project Alpha" in set(xp["other_condition"])


def test_a_failed_open_returns_the_panel_to_idle(client):
    """own.js: three states (idle, opening, opened); a failure goes back to idle with every control unlocked and the
    file kept; the button's click event is never taken for the "open it again" argument (checked in the source)."""
    js = client.get("/own.js").text
    i = js.index("function openMail(")
    body = js[i:js.index("\n  }\n", i)]
    fail = body[body.index(".catch("):]
    assert 'SEND.state = "idle"' in fail and "setSendBusy(false)" in fail and "dropFile" not in fail
    assert 'SEND.state = "opening"' in body and 'SEND.state = "opened"' in body and "SEND.attempted = true" in body
    assert 'getElementById("s-open").onclick = openMail;' not in js and "openMail(false)" in js
    assert "SEND.opened" not in js
    assert js.index('if (SEND.state !== "idle") { this.checked') > 0
