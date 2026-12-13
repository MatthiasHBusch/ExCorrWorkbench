"""The chemical space map: per-structure table, layout (fallback, cache, background state), placing, the API, and the
`structures` filter of the data view that a selection on the map becomes."""
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem

from excorr_workbench import space
from excorr_workbench.server import create_app

H = {"X-ExCorr": "1"}
BTA = Chem.MolToInchiKey(Chem.MolFromSmiles("c1ccc2[nH]nnc2c1"))
NITRATE = Chem.MolToInchiKey(Chem.MolFromSmiles("O=[N+]([O-])[O-].[Na+]"))
SALICYLATE = Chem.MolToInchiKey(Chem.MolFromSmiles("O=C([O-])c1ccccc1O.[Na+]"))


def wait_ready(md_or_client, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        st = (md_or_client.get("/api/map/status").json() if isinstance(md_or_client, TestClient)
              else md_or_client.status())
        if st["state"] != "computing":
            return st
        time.sleep(0.05)
    raise AssertionError("layout not ready in time")


# ---------------------------------------------------------------------------------------------- data view filter

def test_structures_filter(dataset):
    assert dataset.query({"structures": [BTA]})["counts"]["values"] == 2
    assert dataset.query({"structures": [BTA, NITRATE], "df": "on"})["counts"]["values"] == 2
    assert dataset.query({"structures": BTA})["counts"]["values"] == 2            # one key as a plain string
    assert dataset.query({"structures": ["XXXXXXXXXXXXXX-UHFFFAOYSA-N"]})["counts"]["values"] == 0
    assert dataset.query({"structures": []})["counts"]["values"] == 6            # empty list: no filter


# ---------------------------------------------------------------------------------------------- per-structure table

def test_summary(dataset):
    sp = space.Space(dataset)
    s = sp.summary(np.ones(dataset.n, bool))
    assert len(s) == 5 and list(s.index) == sorted(s.index)
    b = s.loc[BTA]
    assert (b["n_values"], b["n_papers"], b["main_metal"], b["metals"]) == (2, 1, "Cu", "Cu")
    assert (b["IE_median"], b["IE_max"], b["IE_min"]) == (90.25, 92.0, 88.5)
    assert "share" not in s.columns                                            # no threshold unless asked
    assert b["name"] == "benzotriazole" and b["smiles"] == "c1ccc2[nH]nnc2c1" and b["compound_key"] == BTA[:14]
    # the nitrate's only row is outside value_ok (a duplicate): counted as a structure, no efficiency summarised
    assert s.loc[NITRATE, "n_values"] == 0 and np.isnan(s.loc[NITRATE, "IE_min"])
    assert s.loc[SALICYLATE, "n_papers"] == 0                                   # no DOI and no reference
    on = sp.summary(dataset.mask({"df": "on"}))
    assert len(on) == 4 and NITRATE not in on.index
    assert len(sp.summary(np.zeros(dataset.n, bool))) == 0
    # the layout covers the structures of the valid rows (the nitrate row is not value_ok)
    assert list(sp.layout_structures().index) == sorted(set(s.index) - {NITRATE})


def test_share_is_optional_with_a_chosen_threshold(dataset):
    sp = space.Space(dataset)
    everything = np.ones(dataset.n, bool)
    ie90 = sp.summary(everything, {"scale": "IE", "at": 90})
    assert ie90.loc[BTA, "share"] == 50.0 and np.isnan(ie90.loc[NITRATE, "share"])  # 92 and 88.5 %; no valid value
    ip1 = sp.summary(everything, {"scale": "IP", "at": 1})                          # IP 1 = IE 90 %
    assert ip1["share"].equals(ie90["share"])
    acc = sp.summary(everything, {"scale": "IP", "at": -1})                         # a threshold below zero works
    assert acc.loc[BTA, "share"] == 100.0
    with pytest.raises(ValueError, match="scale"):
        sp.summary(everything, {"scale": "pct", "at": 1})
    with pytest.raises(ValueError, match="finite"):
        sp.summary(everything, {"scale": "IP", "at": float("nan")})
    prop = space.share_property({"scale": "IP", "at": 1.0})
    assert prop["key"] == "share" and prop["label"] == "share of values with IP ≥ 1 (IE ≥ 90 %)"
    assert space.share_property({"scale": "IE", "at": 80})["label"] == "share of values with IE ≥ 80 % (IP ≥ 0.699)"
    d = sp.detail(BTA, everything, share={"scale": "IE", "at": 90})
    assert d["summary"]["share"] == 50.0 and "share" not in sp.detail(BTA, everything)["summary"]


def test_detail(dataset):
    sp = space.Space(dataset)
    d = sp.detail(BTA, np.ones(dataset.n, bool))
    assert d["name"] == "benzotriazole" and d["n_rows"] == d["n_rows_all"] == 2 and not d["truncated"]
    assert [r["IE"] for r in d["rows"]] == [92.0, 88.5]                        # sorted by IE, highest first
    assert d["rows"][0]["locator"] == "Table 2, row BTA" and d["rows"][0]["DOI"] == "10.1/a"
    assert d["counts"]["Method"] == [["impedance", 1], ["weight loss", 1]]
    assert d["summary"]["IE_median"] == 90.25
    none = sp.detail(BTA, dataset.mask({"facets": {"BaseMaterial": ["Fe"]}}))
    assert none["n_rows"] == 0 and none["rows"] == [] and none["summary"] is None and none["name"] == "benzotriazole"
    assert sp.detail("nope", np.ones(dataset.n, bool)) is None
    assert len(sp.detail(BTA, np.ones(dataset.n, bool), limit=1)["rows"]) == 1


# ---------------------------------------------------------------------------------------------- layout and placing

def test_layout_fallback_on_tiny_data(dataset):
    sp = space.Space(dataset)
    structures = pd.concat([sp.layout_structures(), pd.Series({"BROKEN": "C1CC"})])
    lay = space.compute_layout(structures, dataset.sha256)
    assert lay.meta["umap"]["method"] == "pca" and "fewer than" in lay.meta["umap"]["reason"]
    assert lay.meta["unparsable"] == 1 and lay.meta["structures"] == 5
    f = lay.frame
    assert f.loc["BROKEN", space.COORDS].isna().all()
    ok = f.drop("BROKEN")
    assert np.isfinite(ok[space.COORDS].to_numpy()).all()
    assert (ok["umap_x"] == ok["pca_x"]).all()
    # one structure, and none: no crash
    one = space.compute_layout(structures.iloc[:1], dataset.sha256)
    assert one.frame[space.COORDS].iloc[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert len(space.compute_layout(structures.iloc[:0], dataset.sha256).frame) == 0


def test_place_fallback_layout(dataset):
    sp = space.Space(dataset)
    lay = space.compute_layout(sp.layout_structures(), dataset.sha256)
    r = lay.place(["c1ccc2[nH]nnc2c1", "Cc1ccc2[nH]nnc2c1", "not a smiles"])
    assert r[0]["in_layout"] and r[0]["umap"] == pytest.approx(lay.frame.loc[BTA, ["umap_x", "umap_y"]].tolist())
    assert r[0]["pca"] == pytest.approx(lay.frame.loc[BTA, ["pca_x", "pca_y"]].tolist())   # projection = fit
    assert not r[1]["in_layout"] and r[1]["umap"] == r[1]["pca"]                # fallback: UMAP coordinates are PCA
    assert r[1]["neighbours"][0]["inchikey"] == BTA
    assert "error" in r[2] and "umap" not in r[2]


def test_place_by_neighbours(dataset):
    """With a UMAP layout a new molecule sits at the mean position of its most similar structures."""
    sp = space.Space(dataset)
    base = space.compute_layout(sp.layout_structures(), dataset.sha256)
    frame = base.frame.copy()
    frame["umap_x"] = np.arange(len(frame), dtype=float)
    frame["umap_y"] = 10.0 * np.arange(len(frame), dtype=float)
    meta = dict(base.meta, umap={"method": "umap"})
    lay = space.Layout(frame, meta)
    r = lay.place(["Cc1ccc2[nH]nnc2c1", "[Ce+3]"])[0]
    near = [n["inchikey"] for n in r["neighbours"]]
    assert near[0] == BTA and len(near) <= space.K_PLACE
    assert r["umap"] == pytest.approx(frame.loc[near, ["umap_x", "umap_y"]].mean().tolist())
    ce = lay.place(["[Ce+3]"])[0]                       # shares no fingerprint bit with any structure
    assert ce["umap"] is None and "error" in ce and ce["pca"] is not None


def test_place_tells_chain_lengths_apart():
    """On bits octyl- and hexadecylimidazole are identical; the count fingerprints break the tie."""
    smiles = ["CCCCCCCCn1ccnc1", "CCCCCCCCCCCCCCCCn1ccnc1", "c1ccccc1O"]
    keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in smiles]
    lay = space.compute_layout(pd.Series(smiles, index=keys), "x" * 64)
    r = lay.place(["CCCCCCCCCCCCCCn1ccnc1"])[0]          # tetradecyl: nearer to C16 than to C8
    bits = {n["inchikey"]: n["similarity"] for n in r["neighbours"]}
    counts = {n["inchikey"]: n["similarity_counts"] for n in r["neighbours"]}
    assert bits[keys[0]] == bits[keys[1]]                 # a tie on bits
    assert r["neighbours"][0]["inchikey"] == keys[1] and counts[keys[0]] < counts[keys[1]] < 1.0


def test_place_missing(dataset):
    """Structures without a fitted position (here the nitrate, found only outside value_ok) are placed."""
    sp = space.Space(dataset)
    lay = space.compute_layout(sp.layout_structures(), dataset.sha256)
    placed, meta = space.place_missing(sp, lay)
    assert list(placed.index) == [NITRATE] and meta["structures"] == 1 and meta["build"] == dataset.sha256
    assert np.isfinite(placed.loc[NITRATE, space.COORDS].to_numpy(float)).all()
    pts = space.points(sp, lay, np.ones(dataset.n, bool), placed)
    i = pts["columns"]["inchikey"].index(NITRATE)
    assert pts["columns"]["umap_placed"][i] and pts["columns"]["pca_placed"][i]
    assert pts["placed"] == {"umap": 1, "pca": 1} and pts["unplaced"] == {"umap": 0, "pca": 0}
    assert sum(pts["columns"]["pca_placed"]) == 1                 # the fitted structures are not flagged
    without = space.points(sp, lay, np.ones(dataset.n, bool))
    assert NITRATE not in without["columns"]["inchikey"] and without["unplaced"]["umap"] == 1


def test_cache_and_background_state(dataset, tmp_path, monkeypatch):
    md = space.MapData(dataset, tmp_path)
    assert md.status()["state"] == "idle"
    md.start()
    st = wait_ready(md)
    assert st["state"] == "ready" and not st["cached"] and md.cache.is_file() and md.placed_cache.is_file()
    assert st["placed"] == 1
    again = space.MapData(dataset, tmp_path)
    again.start()                                       # from the files, without a thread
    assert again.status()["state"] == "ready" and again.status()["cached"]
    pd.testing.assert_frame_equal(again.layout.frame, md.layout.frame)
    pd.testing.assert_frame_equal(again.placed, md.placed)
    with pytest.raises(ValueError):
        space.Layout.load(md.cache, "0" * 64)

    # placements missing: they are made again, the stored layout is kept as it is
    stamp = md.cache.stat().st_mtime_ns
    md.placed_cache.unlink()
    with monkeypatch.context() as mp:
        mp.setattr(space, "compute_layout", lambda *a: 1 / 0)       # would fail if it were called
        third = space.MapData(dataset, tmp_path)
        third.start()
        st = wait_ready(third)
    assert st["state"] == "ready" and md.placed_cache.is_file() and md.cache.stat().st_mtime_ns == stamp
    pd.testing.assert_frame_equal(third.layout.frame, md.layout.frame)

    # a computation that fails is reported, not raised
    monkeypatch.setattr(space, "compute_layout", lambda *a: 1 / 0)
    bad = space.MapData(dataset, tmp_path / "other")
    bad.start()
    st = wait_ready(bad)
    assert st["state"] == "error" and "ZeroDivisionError" in st["message"]


def test_umap_layout_on_synthetic_structures():
    """The UMAP branch without the release: 60 small molecules, enough for UMAP_MIN."""
    smiles = sorted({"C" * n + g for n in range(1, 13) for g in ("O", "N", "C(=O)O", "S", "c1ccccc1")})
    keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in smiles]
    lay = space.compute_layout(pd.Series(smiles, index=keys), "x" * 64)
    assert lay.meta["umap"]["method"] == "umap" and lay.meta["umap"]["metric"] == "jaccard"
    assert np.isfinite(lay.frame[space.COORDS].to_numpy()).all()
    r = lay.place(["CCCCCCCCCCCCCO", smiles[0]])
    assert not r[0]["in_layout"] and r[0]["umap"] is not None and r[1]["in_layout"]


# ---------------------------------------------------------------------------------------------- API

def test_api_points_structure_place(client):
    st = wait_ready(client)
    assert st["state"] == "ready" and st["structures"] == 4
    p = client.post("/api/map/points", json={"filters": {}}, headers=H).json()
    assert (p["rows"], p["structures"], p["points"], p["unplaced"]) == (6, 5, 5, {"umap": 0, "pca": 0})
    assert p["placed"] == {"umap": 1, "pca": 1}
    cols = p["columns"]
    assert all(len(v) == 5 for v in cols.values())
    i = cols["inchikey"].index(BTA)
    assert cols["IE_median"][i] == 90.25 and cols["n_values"][i] == 2 and cols["name"][i] == "benzotriazole"
    assert not cols["umap_placed"][i] and cols["umap_placed"][cols["inchikey"].index(NITRATE)]
    assert {pr["key"] for pr in p["properties"]} >= {"IE_median", "n_values", "main_metal"}
    assert "share" not in cols and "share" not in {pr["key"] for pr in p["properties"]}
    sh = client.post("/api/map/points", json={"filters": {}, "share": {"scale": "IE", "at": 90}}, headers=H).json()
    assert sh["columns"]["share"][sh["columns"]["inchikey"].index(BTA)] == 50.0
    keys = [pr["key"] for pr in sh["properties"]]
    assert keys.index("share") == keys.index("IE_min") + 1
    bad = client.post("/api/map/points", json={"filters": {}, "share": {"scale": "IE", "at": "x"}}, headers=H)
    assert bad.status_code == 422
    assert p["layouts"]["umap"]["fallback"] and p["bounds"]["pca"] is not None
    on = client.post("/api/map/points", json={"filters": {"df": "on"}}, headers=H).json()
    assert on["placed"] == {"umap": 0, "pca": 0} and on["points"] == 4

    mg = client.post("/api/map/points", json={"filters": {"facets": {"BaseMaterial": ["Mg"]}}}, headers=H).json()
    assert (mg["structures"], mg["points"], set(mg["columns"]["inchikey"])) == (2, 2, {SALICYLATE, NITRATE})
    sel = client.post("/api/map/points", json={"filters": {"structures": [BTA]}}, headers=H).json()
    assert sel["columns"]["inchikey"] == [BTA]

    d = client.post("/api/map/structure", json={"inchikey": BTA, "filters": {"df": "on"}}, headers=H).json()
    assert d["n_rows"] == 2 and d["rows"][0]["sample_id"] == "0001-00" and d["rows"][0]["material"] == "Cu"
    assert client.post("/api/map/structure", json={"inchikey": "nope"}, headers=H).status_code == 404

    pl = client.post("/api/map/place", json={"smiles": ["c1ccc2[nH]nnc2c1", "xx"]}, headers=H).json()
    assert pl["results"][0]["in_layout"] and "error" in pl["results"][1]
    assert client.post("/api/map/points", json={}).status_code == 403            # the guard of every POST


def test_api_while_computing(client, monkeypatch):
    gate = threading.Event()
    real = space.compute_layout

    def slow(*a):
        gate.wait(10)
        return real(*a)

    monkeypatch.setattr(space, "compute_layout", slow)
    st = client.get("/api/map/status").json()
    assert st["state"] == "computing" and "once" in st["message"]
    busy = client.post("/api/map/points", json={}, headers=H)
    assert busy.status_code == 409 and "Computing" in busy.json()["detail"]
    # the detail of a structure does not need the layout
    assert client.post("/api/map/structure", json={"inchikey": BTA}, headers=H).status_code == 200
    gate.set()
    assert wait_ready(client)["state"] == "ready"
    assert client.post("/api/map/points", json={}, headers=H).status_code == 200


def test_map_page_is_served(client):
    page = client.get("/map.html")
    assert page.status_code == 200 and "map.js" in page.text and "vendor/plotly.min.js" in page.text
    assert client.get("/vendor/plotly.min.js").status_code == 200
    assert '"map.html"' in client.get("/common.js").text


def test_api_without_map_columns(tmp_path, config_dir):
    from conftest import synthetic_table
    from excorr_workbench.data import Dataset
    synthetic_table().drop(columns=["inchikey"]).to_parquet(tmp_path / "old.parquet")
    c = TestClient(create_app(Dataset(tmp_path / "old.parquet")), base_url="http://127.0.0.1")
    r = c.get("/api/map/status")
    assert r.status_code == 409 and "inchikey" in r.json()["detail"]


# ---------------------------------------------------------------------------------------------- release

@pytest.fixture(scope="session")
def release_map(release, tmp_path_factory):
    md = space.MapData(release, tmp_path_factory.mktemp("map_cache"))
    t = time.time()
    md.start()
    wait_ready(md, timeout=900)
    print(f"\nlayout of the release: {time.time() - t:.1f} s")
    return md


def test_release_layout_and_points(release, release_map):
    md = release_map
    assert md.state == "ready", md.error
    m = md.layout.meta
    assert m["umap"]["method"] == "umap" and m["structures"] == len(md.structures) and m["unparsable"] == 0
    ok = release.df[release.df["value_ok"] & release.df["inchikey"].fillna("").ne("")]
    assert m["structures"] == ok["inchikey"].nunique()
    t = time.time()
    p = space.points(md.space, md.layout, release.mask({"df": "on"}), md.placed)
    print(f"points of the default filter: {time.time() - t:.2f} s, {p['points']:,} points")
    in_df = release.df[release.df["default_filter"] & release.df["inchikey"].fillna("").ne("")]
    assert p["structures"] == in_df["inchikey"].nunique()
    assert p["points"] == p["structures"] - min(p["unplaced"].values())
    # every structure outside the layout is placed, except those that share no fingerprint bit with any other
    every = space.points(md.space, md.layout, np.ones(release.n, bool), md.placed)
    outside = every["structures"] - m["structures"]
    print(f"placed: {every['placed']}, still without position: {every['unplaced']}")
    assert every["placed"]["pca"] == outside and every["placed"]["umap"] >= outside - every["unplaced"]["umap"]
    assert every["unplaced"]["umap"] <= 5 and every["unplaced"]["pca"] == 0
    again = space.MapData(release, md.cache.parent)
    t = time.time()
    again.start()
    assert again.state == "ready" and again.cached
    print(f"layout from the cache: {time.time() - t:.2f} s")
    r = md.layout.place(["c1ccc2[nH]nnc2c1", "CCCCCCCCCCCCCCCCn1ccnc1"])
    assert r[0]["in_layout"] and r[1]["umap"] is not None and r[1]["neighbours"]


def test_release_placement_leave_one_out(release_map):
    """Every tenth structure of the layout, left out of its own neighbours, is placed near its UMAP position (the
    module text of space.py gives the numbers for all structures)."""
    from rdkit import DataStructs
    lay = release_map.layout
    keys, bits, counts = lay._layout_fps()
    xy = lay.frame.loc[keys, ["umap_x", "umap_y"]].to_numpy(float)
    err = []
    for i in range(0, len(bits), 10):
        s = np.array(DataStructs.BulkTanimotoSimilarity(bits[i], bits))
        tie = np.array(DataStructs.BulkTanimotoSimilarity(counts[i], counts))
        s[i] = -1
        near = np.lexsort((-tie, -s))[:space.K_PLACE]     # as Layout.place: bits first, counts break ties
        near = near[s[near] > 0]
        if len(near):
            err.append(np.linalg.norm(xy[near].mean(axis=0) - xy[i]))
    med, p90 = float(np.median(err)), float(np.quantile(err, 0.9))
    print(f"leave-one-out on {len(err)} structures: median {med:.3f}, 90 % {p90:.3f}")
    assert med < 0.5 and p90 < 3.0


def test_failed_layout_can_be_retried(dataset, tmp_path, monkeypatch):
    md = space.MapData(dataset, tmp_path)
    md.state, md.message = "error", "The layout of the map could not be computed: boom"
    started = []
    monkeypatch.setattr(md, "start", lambda: started.append(md.state))
    md.retry()
    assert started == ["idle"]


def test_malformed_filters_are_400(client):
    for bad in ({"facets": []}, {"year": 5}, {"structures": 5}, {"text": 5}, {"df": "maybe"}):
        r = client.post("/api/query", json={"filters": bad}, headers=H)
        assert r.status_code == 400 and r.json()["detail"].startswith("Filter:"), bad
