"""The user's samples in the data view and on the map (ownview.py): without them (switch off, or an empty store)
every answer is the one of the release alone, byte for byte; with them they are rows among the release rows, found,
sorted and counted like those, marked as the user's; the view follows the store without a restart; the release
object, its file and the files of the map stay the release alone."""
import hashlib
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem

from excorr_workbench import data, own, ownview, space
from excorr_workbench.server import create_app

H = {"X-ExCorr": "1"}
BTA = "c1ccc2[nH]nnc2c1"
BTA_KEY = Chem.MolToInchiKey(Chem.MolFromSmiles(BTA))
OCTYL = "CCCCCCCCn1ccnc1"                          # in no row of the synthetic release
OCTYL_KEY = Chem.MolToInchiKey(Chem.MolFromSmiles(OCTYL))
COLS = ["name", "SMILES", "metal", "medium", "IE"]
MAP = {"IUPAC": 0, "isomeric_SMILES": 1, "BaseMaterial": 2, "medium_family": 3, "IE": 4}
ROWS = [["my triazole", BTA, "Cu", "NaCl", "97"],              # shared structure, highest IP of all
        ["octylimidazole", OCTYL, "Fe", "HCl", "80"],          # a structure only the user's samples hold
        ["ethanol", "CCO", "Fe", "HCl", "150"]]                # above 100 %: not usable
QUERIES = [{"filters": {}}, {"filters": {"df": "on"}, "sort": "IP", "desc": True},
           {"filters": {"facets": {"BaseMaterial": ["Fe", "Cu"]}}, "sort": "IUPAC"},
           {"filters": {"text": "benzo", "ip": [0, 3]}, "sort": "Year", "desc": True, "size": 2, "page": 1},
           {"filters": {"df": "off"}, "sort": "DOI"}, {"filters": {"sid": "M00"}, "sort": "conc_mM"}]


@pytest.fixture(autouse=True)
def folders(config_dir):
    """Every test with its own data folder (and so its own store)."""
    yield config_dir


def table(rows=ROWS, name="mine.csv"):
    frame = pd.DataFrame([list(r) for r in rows], columns=range(len(COLS)), dtype=object)
    return own.Table(COLS, frame, list(range(2, 2 + len(rows))), file=name)


def add(ds, rows=ROWS, label="lab book 7"):
    return own.add(table(rows), MAP, ds.df, label=label, skip_duplicates=False)


def wait_ready(c, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        if c.get("/api/map/status").json()["state"] != "computing":
            return
        time.sleep(0.05)
    raise AssertionError("layout not ready in time")


def answers(c, own_flag=None):
    """The bytes of the answers of the data view and the map for QUERIES (own_flag: the key `own` sent or not)."""
    out = []
    for q in QUERIES:
        body = dict(q) if own_flag is None else dict(q, own=own_flag)
        out.append(c.post("/api/query", json=body, headers=H).content)
        mq = {"filters": q["filters"]} if own_flag is None else {"filters": q["filters"], "own": own_flag}
        out.append(c.post("/api/map/points", json=mq, headers=H).content)
        out.append(c.post("/api/map/structure", json=dict(mq, inchikey=BTA_KEY), headers=H).content)
    out.append(c.get("/api/meta").content)
    for sid in ("0001-00", "CD00001", "M0003-1"):
        out.append(c.get(f"/api/row/{sid}").content)
    return out


def digest(paths):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


# ---------------------------------------------------------------------------------------------- identical without
def test_without_own_samples_every_answer_is_the_release_alone(client, dataset, table_file):
    file_hash = hashlib.sha256(table_file.read_bytes()).hexdigest()
    wait_ready(client)
    before = answers(client)
    assert answers(client, True) == before                     # switch on, empty store
    assert answers(client, False) == before
    assert client.get("/api/view/own").json() == {"samples": 0, "usable": 0, "structures": 0, "error": None,
                                                  "label": "your samples"}
    add(dataset)
    assert answers(client) == before and answers(client, False) == before         # switch off, three samples
    assert answers(client, True) != before
    own.remove_batch(own.batches()[0]["id"])                   # the store empty again
    assert answers(client, True) == before
    assert hashlib.sha256(table_file.read_bytes()).hexdigest() == file_hash


def test_the_first_rows_of_the_view_are_the_release(dataset):
    add(dataset)
    view = ownview.OwnView(dataset, own.samples(), ownview.labels())
    n = dataset.n
    assert view.n == n + 3 and view.n_release == n and view.own.sum() == 3 and not view.own[:n].any()
    for c in dataset.df.columns:
        assert view.df[c].dtype == dataset.df[c].dtype, c
        pd.testing.assert_series_equal(view.df[c].iloc[:n], dataset.df[c], check_names=True)
    assert list(view.df.columns) == list(dataset.df.columns) + ["own"] and view.df["own"].iloc[n:].all()
    # the derived arrays of the release part are the release's
    assert (view.mask({"df": "on"})[:n] == dataset.mask({"df": "on"})).all()
    assert (view.order(np.arange(n), "IP", True) == dataset.order(np.arange(n), "IP", True)).all()
    ids = view.df["sample_id"].astype(str)
    assert ids.is_unique and ids.iloc[n:].str.startswith(ownview.PREFIX).all()
    assert not ids.iloc[:n].str.startswith(ownview.PREFIX).any()
    mine = view.df.iloc[n:]
    assert set(mine["source_block"]) == {"own"} and list(mine["default_filter"]) == [True, True, False]
    assert list(mine["value_ok"]) == [True, True, False] and (mine["DOI"].fillna("") == "").all()
    assert mine["compound_key"].iloc[0] == BTA_KEY.split("-")[0]
    assert mine["IP"].iloc[0] == pytest.approx(-np.log10(0.03))


def test_categorical_columns_get_new_categories_only(dataset):
    df = dataset.df.copy()
    df["BaseMaterial"] = df["BaseMaterial"].astype("category")
    dataset.df = df
    dataset._prepare()
    add(dataset, ROWS + [["zinc thing", "CCN", "Zn", "NaCl", "40"]])
    view = ownview.OwnView(dataset, own.samples(), {})
    col = view.df["BaseMaterial"]
    assert isinstance(col.dtype, pd.CategoricalDtype) and "Zn" in col.cat.categories
    assert list(col.cat.categories[:len(df["BaseMaterial"].cat.categories)]) == list(df["BaseMaterial"].cat.categories)
    assert col.iloc[:dataset.n].astype(str).tolist() == df["BaseMaterial"].astype(str).tolist()
    assert view.query({"facets": {"BaseMaterial": ["Zn"]}})["counts"]["own"]["samples"] == 1


# ---------------------------------------------------------------------------------------------- the data view
def test_own_rows_are_found_sorted_and_counted(client, dataset):
    add(dataset)
    q = lambda **k: client.post("/api/query", json={"own": True, **k}, headers=H).json()
    alone = client.post("/api/query", json={}, headers=H).json()
    r = q()
    assert r["counts"]["values"] == alone["counts"]["values"] == 6                   # the release's numbers kept
    assert {k: r["counts"][k] for k in alone["counts"]} == alone["counts"]
    assert r["counts"]["own"] == {"samples": 3, "usable": 2, "structures": 3}
    assert ["own", 3] in r["facets"]["source_block"] and ["own", 3] not in alone["facets"]["source_block"]
    assert dict(map(tuple, r["facets"]["BaseMaterial"]))["Fe"] == 4                  # 2 of the release + 2 own
    assert dict(map(tuple, alone["facets"]["BaseMaterial"]))["Fe"] == 2
    ids = [x["sample_id"] for x in r["rows"]]
    assert len(ids) == 9 and all(i.startswith("own:") for i in ids[6:])              # own ids sort after the others
    mine = q(filters={"facets": {"source_block": ["own"]}})
    assert mine["counts"]["values"] == 0 and mine["counts"]["own"]["samples"] == 3
    assert all(x["own"] and x["own_label"] == "lab book 7" for x in mine["rows"])
    assert all("own" not in x for x in alone["rows"])
    fe = q(filters={"facets": {"BaseMaterial": ["Fe"]}})
    assert sorted(x["IUPAC"] for x in fe["rows"]) == ["2-mercaptobenzothiazole", "ethanol", "octylimidazole", "thiourea"]
    assert [x["IUPAC"] for x in q(filters={"text": "octylimid"})["rows"]] == ["octylimidazole"]
    top = q(sort="IP", desc=True)["rows"]
    assert top[0]["IUPAC"] == "ethanol" and top[1]["IUPAC"] == "my triazole"        # 150 % (IP capped), 97 %
    assert [x["IUPAC"] for x in q(filters={"ip": [1.4, 1.6]})["rows"]] == ["my triazole"]       # IP 1.52
    assert q(filters={"sid": "own:"})["counts"]["own"]["samples"] == 3
    paged = q(size=4, page=2)
    assert paged["pages"] == 3 and len(paged["rows"]) == 1


def test_an_unusable_own_row_is_outside_the_default_filter(client, dataset):
    add(dataset)
    on = client.post("/api/query", json={"own": True, "filters": {"df": "on"}}, headers=H).json()
    off = client.post("/api/query", json={"own": True, "filters": {"df": "off"}}, headers=H).json()
    assert on["counts"]["own"] == {"samples": 2, "usable": 2, "structures": 2}
    assert [x["IUPAC"] for x in off["rows"] if x.get("own")] == ["ethanol"]
    eth = next(x for x in off["rows"] if x.get("own"))
    assert eth["default_filter"] is False
    d = client.get(f"/api/row/{eth['sample_id']}").json()
    o = d["own_sample"]
    assert d["value_ok"] is False and o["usable"] is False and o["reason"] == "IE above 100 %"
    assert (o["label"], o["file"], o["row"]) == ("lab book 7", "mine.csv", 4) and o["added_at"]
    assert isinstance(o["messages"], list) and d["own"] is True and d["source_block"] == "own"
    assert client.get("/api/row/own:nothing").status_code == 404
    assert "own_sample" not in client.get("/api/row/0001-00").json()


def test_the_view_follows_the_store_and_is_reused_otherwise(client, dataset):
    q = lambda: client.post("/api/query", json={"own": True}, headers=H).json()
    assert "own" not in q()["counts"]
    views = ownview.views(client.app)
    assert views.builds == 0
    add(dataset, ROWS[:1])
    assert q()["counts"]["own"]["samples"] == 1 and views.builds == 1
    q(); client.get("/api/view/own"); q()
    assert views.builds == 1                                    # nothing changed: nothing rebuilt
    add(dataset, ROWS[1:], label="second")
    assert q()["counts"]["own"]["samples"] == 3 and views.builds == 2
    assert client.get("/api/view/own").json()["samples"] == 3
    first = [b for b in own.batches() if b["label"] == "lab book 7"][0]
    client.delete(f"/api/own/batches/{first['id']}", headers=H)
    assert q()["counts"]["own"]["samples"] == 2 and views.builds == 3
    assert client.app.state.dataset is dataset and dataset.n == 6 and len(dataset.df) == 6
    assert "own" not in dataset.df.columns


def test_a_store_that_cannot_be_read_gives_the_release_and_a_notice(client, dataset, monkeypatch):
    add(dataset)
    wait_ready(client)
    alone = client.post("/api/query", json={}, headers=H).json()
    alone_points = client.post("/api/map/points", json={}, headers=H).json()

    def busy():
        raise own.StoreUnavailable(own.BUSY_READ)
    with monkeypatch.context() as mp:
        mp.setattr(own, "samples", busy)
        r = client.post("/api/query", json={"own": True}, headers=H)
        assert r.status_code == 200 and "cannot be read" in r.json().pop("own_error") and r.json() != alone
        body = r.json()
        del body["own_error"]
        assert body == alone
        p = client.post("/api/map/points", json={"own": True}, headers=H).json()
        assert "cannot be read" in p.pop("own_error") and p == alone_points
        assert "cannot be read" in client.get("/api/view/own").json()["error"]
        assert client.get("/api/row/own:x").status_code == 503
    assert client.post("/api/query", json={"own": True}, headers=H).json()["counts"]["own"]["samples"] == 3


def test_the_duplicate_check_sees_the_release_and_the_store_once_each(client, dataset):
    same = [["benzotriazole", BTA, "Cu", "NaCl", "92"]]
    t = table(same)
    assert sum(own.check(t, MAP, dataset.df)["duplicates"][k]["count"] for k in ("file", "own", "release")) == 0
    add(dataset, same)
    before = own.check(t, MAP, dataset.df)
    client.post("/api/query", json={"own": True}, headers=H)     # the view is built
    assert client.post("/api/query", json={"own": True}, headers=H).json()["counts"]["own"]["samples"] == 1
    after = own.check(t, MAP, dataset.df)
    assert after == before and after["duplicates"]["own"]["count"] == 1
    assert sum(after["duplicates"][k]["count"] for k in ("file", "own", "release")) == 1
    assert after["add_skipping"] == 0


# ---------------------------------------------------------------------------------------------- the map
def test_own_samples_on_the_map(client, dataset, config_dir):
    from excorr_workbench import config
    wait_ready(client)
    cache = config.cache_dir()
    files_before = digest(sorted(cache.iterdir()))
    alone = client.post("/api/map/points", json={}, headers=H).json()
    add(dataset)
    p = client.post("/api/map/points", json={"own": True}, headers=H).json()
    c = p["columns"]
    assert p["build"] == alone["build"] and p["own"]["rows"] == 3 and p["own"]["own_only"] == 2
    i = c["inchikey"].index(OCTYL_KEY)
    assert c["own_rows"][i] == 1 and c["own_only"][i] and c["umap_placed"][i] and c["pca_placed"][i]
    assert c["umap_x"][i] is not None and c["IE_median"][i] == 80.0
    b, a = c["inchikey"].index(BTA_KEY), alone["columns"]["inchikey"].index(BTA_KEY)
    assert c["own_rows"][b] == 1 and not c["own_only"][b] and not c["umap_placed"][b]
    assert [c[k][b] for k in space.COORDS] == [alone["columns"][k][a] for k in space.COORDS]   # release position
    assert c["n_values"][b] == 3 and c["IE_max"][b] == 97.0                       # the own row counts like any row
    assert all(c["own_rows"][j] == 0 for j, k in enumerate(c["inchikey"]) if k in alone["columns"]["inchikey"]
               and k != BTA_KEY)
    sh = client.post("/api/map/points", json={"own": True, "share": {"scale": "IE", "at": 95}}, headers=H).json()
    assert sh["columns"]["share"][sh["columns"]["inchikey"].index(BTA_KEY)] == pytest.approx(100 / 3, abs=0.01)
    # the filter of the data view chooses own rows as well
    cu = client.post("/api/map/points", json={"own": True, "filters": {"facets": {"BaseMaterial": ["Fe"]}}},
                     headers=H).json()
    assert OCTYL_KEY in cu["columns"]["inchikey"] and BTA_KEY not in cu["columns"]["inchikey"]
    d = client.post("/api/map/structure", json={"own": True, "inchikey": BTA_KEY}, headers=H).json()
    assert (d["own_rows"], d["own_rows_all"], d["own_only"], d["n_rows"]) == (1, 1, False, 3)
    assert d["rows"][0]["own"] and d["rows"][0]["own_label"] == "lab book 7" and d["rows"][0]["IE"] == 97.0
    assert all("own" not in r for r in d["rows"][1:])
    o = client.post("/api/map/structure", json={"own": True, "inchikey": OCTYL_KEY}, headers=H).json()
    assert o["own_only"] and o["n_rows"] == 1
    assert client.post("/api/map/structure", json={"inchikey": OCTYL_KEY}, headers=H).status_code == 404
    # nothing of the user's samples went into the files of the map, and the release stays the release
    assert digest(sorted(cache.iterdir())) == files_before
    assert client.app.state.dataset is dataset and client.app.state.map_data.space.ds is dataset
    assert OCTYL_KEY not in client.app.state.map_data.placed.index
    # placed once per view and layout, not at every request
    views = ownview.views(client.app)
    hit = views._map
    client.post("/api/map/points", json={"own": True}, headers=H)
    assert views._map is hit


# ---------------------------------------------------------------------------------------------- release
def test_the_view_on_the_release(release, config_dir):
    """The view over the real release: the release rows unchanged, and how long it takes to build."""
    add(release, ROWS + [["anything", "CCCCCCCCCCCCCCCCn1ccnc1", "Fe", "HCl", "88"]])
    t = time.time()
    view = ownview.OwnView(release, own.samples(), ownview.labels())
    built = time.time() - t
    print(f"\nview of the release with 4 samples: {built:.2f} s")
    n = release.n
    for c in data.TABLE + [k for k, _ in data.FACETS] + ["inchikey", "value_ok", "compound_key", "locator"]:
        assert view.df[c].dtype == release.df[c].dtype, c
        pd.testing.assert_series_equal(view.df[c].iloc[:n], release.df[c])
    r = view.query({"df": "on"})
    assert {k: v for k, v in r["counts"].items() if k != "own"} == release.query({"df": "on"})["counts"]
    assert r["counts"]["own"]["samples"] == 3
    assert built < 5
