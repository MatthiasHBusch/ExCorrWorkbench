"""Active-learning campaigns (campaigns.py) and their API (routes_campaigns.py): storage (autosave, damaged files,
trash), the pool from three sources, the measured-already flag, the strategies, batches with placeholders (never
data), results, the transfer to the own store, the export, the uncertainty check, jobs, the map's layers and the
routes."""
import hashlib
import json
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from excorr_workbench import campaigns, files, own, training
from excorr_workbench.data import Dataset
from excorr_workbench.modeling import rows
from excorr_workbench.server import create_app
from test_modeling import synthetic_release

H = {"X-ExCorr": "1"}
NEW1 = "CCCCCCCCCCCCCCCCN"
NEW2 = "CCCCCCCCCCCCCCCCCN"
NEW3 = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O"
TARGET = {"material": "Cu", "medium": "0.6 M NaCl", "conc": "5", "conc_unit": "mM", "temperature_C": "30",
          "duration_h": "24", "method": "impedance"}


@pytest.fixture(autouse=True)
def folders(config_dir):
    yield config_dir
    files._CHOSEN.clear()
    campaigns._QCACHE.clear()
    for j in list(campaigns._JOBS.values()):
        j.cancel.set()
        if j.thread:
            j.thread.join(30)
    campaigns._JOBS.clear()


def release_table() -> pd.DataFrame:
    t = synthetic_release()
    t["IUPAC"] = ["compound " + s[:6] for s in t["isomeric_SMILES"]]
    t["Year"] = pd.array([2000 + int(s[1:4]) % 20 if s.startswith("S") else 2001 for s in t["sample_id"]],
                         dtype="Int64")
    t["verdict"] = "confirmed"
    from rdkit import Chem
    t["inchikey"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in t["isomeric_SMILES"]]
    return t


@pytest.fixture(scope="module")
def rel_file(tmp_path_factory):
    f = tmp_path_factory.mktemp("rel") / "excorr_v2_0.parquet"
    release_table().to_parquet(f)
    return f


@pytest.fixture(scope="module")
def ds(rel_file):
    return Dataset(rel_file)


@pytest.fixture(scope="module")
def d(rel_file):
    return rows.load(rel_file)


@pytest.fixture()
def data(ds, d):
    return campaigns.Data(ds, d)


def table(cols, rows_, name="pool.csv"):
    frame = pd.DataFrame([list(r) for r in rows_], columns=range(len(cols)), dtype=object)
    return own.Table(cols, frame, list(range(2, 2 + len(rows_))), file=name)


# ------------------------------------------------------------------------------------------------ a stub ranking model
class Stub:
    """Ranking model for exact orders: mean and sd per SMILES; placing candidate i multiplies the sd of its
    neighbours (NEIGH: smiles -> {smiles: factor}). Records the placeholders it was given."""
    MEAN, SD, NEIGH = {}, {}, {}
    seen = []
    method = "stub"

    def __init__(self, training_, ph, progress=None):
        Stub.seen.append({"ph": [p["smiles"] for p in ph], "results": [r["smiles"] for r in training_.results],
                          "rows": len(training_.ts.frame)})

    def start(self, q):
        self.smi = q["input_smiles"].tolist()
        self.mean = np.array([Stub.MEAN.get(s, 0.0) for s in self.smi])
        self.sd = np.array([Stub.SD.get(s, 0.1) for s in self.smi])
        return self.mean, self.sd

    def place(self, i, value):
        for j, s in enumerate(self.smi):
            self.sd[j] *= Stub.NEIGH.get(self.smi[i], {}).get(s, 1.0)
        return self.mean, self.sd


@pytest.fixture()
def stub(monkeypatch):
    monkeypatch.setitem(campaigns.RANKERS, "stub", Stub)
    Stub.MEAN, Stub.SD, Stub.NEIGH, Stub.seen = {}, {}, {}, []
    return Stub


def new(data, pool_smiles=(NEW1, NEW2, NEW3, "CCO"), settings=None, **kw):
    c = campaigns.create("test", target=TARGET, settings={**(settings or {}), **kw} or None)
    if pool_smiles:
        t = table(["SMILES", "name"], [[s, f"n{i}"] for i, s in enumerate(pool_smiles)])
        campaigns.set_pool(c["id"], data, "table", table=t, mapping={"isomeric_SMILES": 0, "IUPAC": 1})
    return c["id"]


# =============================================================================================== storage
def test_autosave_after_every_change_and_the_folder(data, stub):
    cid = new(data, settings={"model": "stub"})
    p = campaigns.folder(cid) / "campaign.json"
    assert p.parent.parent == campaigns.root() and campaigns.root().parent == campaigns.config.data_dir()
    seen = [p.read_bytes()]

    def changed():
        now = p.read_bytes()
        assert now != seen[-1]
        seen.append(now)
        return json.loads(now)
    campaigns.update(cid, name="renamed")
    assert changed()["name"] == "renamed"
    campaigns.update(cid, settings={"strategy": "exploration", "k": 2})
    assert changed()["settings"]["strategy"] == "exploration"
    r = campaigns.rank(cid, data)
    assert len(changed()["proposals"]) == 4 and r["round"] == 1          # batch 5, pool 4
    campaigns.add_result(cid, 80, "IE", proposal="p1-1")
    assert changed()["results"][0]["IE"] == 80
    campaigns.edit_result(cid, "r1", 1.5, "IP")
    assert changed()["results"][0]["IP"] == 1.5
    campaigns.mark_not_measured(cid, "p1-2")
    assert changed()["proposals"][1]["state"] == "not_measured"
    campaigns.remove_result(cid, "r1")
    assert changed()["results"] == []
    assert (campaigns.folder(cid) / "campaign.prev.json").is_file()
    lst = campaigns.list_campaigns()
    assert [x["id"] for x in lst["campaigns"]] == [cid] and lst["folder"] == str(campaigns.root())


def test_a_damaged_file_is_kept_reported_and_restorable(data):
    cid = new(data, pool_smiles=())
    campaigns.update(cid, name="second state")
    p = campaigns.folder(cid) / "campaign.json"
    p.write_text("{damaged", encoding="utf-8")
    with pytest.raises(campaigns.Damaged, match="kept as campaign.damaged-"):
        campaigns.get(cid)
    with pytest.raises(campaigns.Damaged):
        campaigns.update(cid, name="x")                                  # never written over
    assert p.read_text(encoding="utf-8") == "{damaged"
    kept = list(p.parent.glob("campaign.damaged-*.json"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{damaged"
    lst = campaigns.list_campaigns()
    assert lst["campaigns"] == [] and lst["damaged"][0]["id"] == cid and lst["damaged"][0]["restorable"]
    assert campaigns.restore(cid)["name"] == "test"                      # the state before the last change
    assert len(list(p.parent.glob("campaign.damaged-*.json"))) == 1
    # a damaged pool file: kept, reported, read as empty
    pp = campaigns.folder(cid) / "pool.parquet"
    pp.write_bytes(b"not parquet")
    assert len(campaigns.read_pool(cid)) == 0
    assert list(p.parent.glob("pool.damaged-*.parquet")) and "kept as" in campaigns.get(cid)["pool"]["damaged"]


def test_delete_moves_to_the_trash(data):
    cid = new(data, pool_smiles=())
    out = campaigns.delete(cid)
    assert not campaigns.folder(cid).exists()
    moved = campaigns.root() / ".trash"
    assert [p.name.startswith(cid) for p in moved.iterdir()] == [True] and out["moved_to"].startswith(str(moved))
    assert (moved / next(moved.iterdir()).name / "campaign.json").is_file()
    assert campaigns.list_campaigns()["campaigns"] == []


# =============================================================================================== the pool
def test_pool_from_the_three_sources(data, d, ds, monkeypatch):
    cid = new(data, pool_smiles=())
    r = campaigns.set_pool(cid, data, "excorr")
    pool = campaigns.read_pool(cid)
    assert len(pool) == d["isomeric_SMILES"].nunique() == r["campaign"]["pool"]["size"]
    assert set(pool["smiles"]) == set(d["isomeric_SMILES"]) and (pool["name"] != "").all()
    campaigns.set_pool(cid, data, "subset", filters={"facets": {"BaseMaterial": ["Mg"]}})
    pool = campaigns.read_pool(cid)
    assert set(pool["smiles"]) == set(ds.df.loc[ds.df.BaseMaterial == "Mg", "isomeric_SMILES"])
    assert campaigns.get(cid)["pool"]["filters"] == {"facets": {"BaseMaterial": ["Mg"]}}
    with pytest.raises(campaigns.CampaignError, match="Filter"):
        campaigns.set_pool(cid, data, "subset", filters={"nonsense": 1})
    t = table(["SMILES", "name", "CAS"], [[NEW1, "hexadecylamine", "143-27-1"], ["not a smiles", "x", ""],
                                          [NEW1, "again", ""], ["", "", ""], ["C" * 2001, "big", ""]])
    out = campaigns.set_pool(cid, data, "table", table=t, mapping={"isomeric_SMILES": 0, "IUPAC": 1, "CAS": 2})
    pool = campaigns.read_pool(cid)
    assert pool["smiles"].tolist() == [NEW1] and pool["cas"].tolist() == ["143-27-1"]
    c = out["campaign"]
    assert c["pool"]["left_out_count"] == 2 and [x["row"] for x in c["pool"]["left_out"]] == [3, 6]
    assert "2 left out" in out["message"]
    monkeypatch.setattr(campaigns, "POOL_MAX", 3)
    with pytest.raises(campaigns.CampaignError, match="at most 3"):
        campaigns.set_pool(cid, data, "excorr")


def test_measured_already_flag(data, d):
    rows_ = d[(d.DOI == "10.1/p03") & (d.conc_mM == 5.0)]
    measured = sorted(set(rows_["isomeric_SMILES"]))
    assert measured
    cid = new(data, pool_smiles=measured[:2] + [NEW1, NEW2])
    pool = campaigns.read_pool(cid).set_index("smiles")
    for s in measured[:2]:
        assert pool.at[s, "measured_where"] == "ExCorr 2.0" and pool.at[s, "measured_n"] >= 1
        ie = d[(d.DOI.isin(["10.1/p03", "10.1/p21"])) & (d.conc_mM == 5.0) & (d.isomeric_SMILES == s)]["IE"]
        assert pool.at[s, "measured_IP"] == pytest.approx(float(np.mean(campaigns.scale.ip_of(ie))))
    assert pd.isna(pool.at[NEW1, "measured_IP"])
    # one of the user's samples under the same conditions
    t = table(["SMILES", "metal", "medium", "conc_mM", "T", "time", "method", "IE"],
              [[NEW1, "Cu", "0.6 M NaCl", "5", "30", "24", "impedance", "70"]])
    own.add(t, {"isomeric_SMILES": 0, "BaseMaterial": 1, "AggressiveComponent": 2, "conc_mM": 3,
                "Temperatue_Celsius": 4, "duration_h": 5, "Method": 6, "IE": 7}, None)
    campaigns.refresh_measured(cid, data)
    pool = campaigns.read_pool(cid).set_index("smiles")
    assert pool.at[NEW1, "measured_where"] == "your samples"
    assert pool.at[NEW1, "measured_IP"] == pytest.approx(float(campaigns.scale.ip_of(70)))
    # other target conditions: no match (another temperature)
    campaigns.update(cid, target={**TARGET, "temperature_C": "60"}, data=data)
    assert campaigns.read_pool(cid)["measured_IP"].isna().all()


# =============================================================================================== strategies
def test_the_three_strategies_exact_order(stub):
    mean = np.array([1.0, 2.0, 0.5, 1.5])
    sd = np.array([0.30, 0.10, 0.50, 0.20])
    order = lambda s: list(np.lexsort((np.arange(4), -s)))                     # noqa: E731
    assert order(campaigns.score(mean, sd, "exploration")) == [2, 0, 3, 1]
    assert order(campaigns.score(mean, sd, "exploitation")) == [1, 3, 0, 2]
    assert order(campaigns.score(mean, sd, "exploitation", goal="accelerator")) == [2, 0, 3, 1]
    assert order(campaigns.score(mean, sd, "balanced", k=1)) == [1, 3, 0, 2]          # 2.1 1.7 1.3 1.0
    assert order(campaigns.score(mean, sd, "balanced", k=3)) == [1, 3, 2, 0]          # 1.9 2.3 2.0 2.1
    assert order(campaigns.score(mean, sd, "balanced", k=1, goal="accelerator")) == [2, 0, 3, 1]  # 0 -.7 -1.3 -1.9
    assert np.allclose(campaigns.score(mean, sd, "balanced", k=0), mean)


def test_strategies_through_rank(data, stub):
    stub.MEAN = {NEW1: 1.0, NEW2: 2.0, NEW3: 0.5, "CCO": 1.5}
    stub.SD = {NEW1: 0.3, NEW2: 0.1, NEW3: 0.5, "CCO": 0.2}
    want = {("exploration", "inhibitor"): [NEW3, NEW1, "CCO", NEW2],
            ("exploitation", "inhibitor"): [NEW2, "CCO", NEW1, NEW3],
            ("exploitation", "accelerator"): [NEW3, NEW1, "CCO", NEW2]}
    for (strategy, goal), order in want.items():
        cid = new(data, settings={"model": "stub", "strategy": strategy, "batch_size": 4, "similarity": 1})
        campaigns.update(cid, goal=goal)
        r = campaigns.rank(cid, data)
        assert [p["smiles"] for p in r["proposals"]] == order, (strategy, goal)
        assert [p["rank"] for p in r["proposals"]] == [1, 2, 3, 4]
        page = campaigns.pool_page(cid, sort="rank")
        assert [x["smiles"] for x in page["rows"]] == order and all(x["state"] == "proposed" for x in page["rows"])


# =============================================================================================== batches
def test_placeholders_spread_a_batch_and_leave_after_the_result(data, stub):
    # NEW1 and NEW2 are near-identical; NEW3 is far and a little less uncertain than NEW2
    stub.SD = {NEW1: 0.50, NEW2: 0.48, NEW3: 0.40, "CCO": 0.10}
    stub.NEIGH = {NEW1: {NEW1: 0.2, NEW2: 0.5}, NEW2: {NEW2: 0.2, NEW1: 0.5}}
    pool6 = (NEW1, NEW2, NEW3, "CCO", "CCCO", "CCCCO")
    cid = new(data, pool6, settings={"model": "stub", "strategy": "exploration", "batch_size": 2})
    r = campaigns.rank(cid, data)
    assert [p["smiles"] for p in r["proposals"]] == [NEW1, NEW3]           # not the nearest neighbour of the first
    assert all(p["placeholder"] is True and p["state"] == "open" for p in r["proposals"])
    assert r["proposals"][1]["predicted_sd"] == 0.40
    # without the placeholder step the batch would be the two near-identical ones
    stub.NEIGH = {}
    cid2 = new(data, settings={"model": "stub", "strategy": "exploration", "batch_size": 2})
    assert [p["smiles"] for p in campaigns.rank(cid2, data)["proposals"]] == [NEW1, NEW2]
    # the open proposals of round 1 are placeholders of round 2; after a result they are not
    stub.seen.clear()
    campaigns.rank(cid, data)
    assert stub.seen[-1]["ph"] == [NEW1, NEW3] and stub.seen[-1]["results"] == []
    campaigns.add_result(cid, 70, "IE", proposal="p1-1")
    campaigns.mark_not_measured(cid, "p1-2")
    c = campaigns._read(cid)
    assert [p["placeholder"] for p in c["proposals"][:2]] == [False, False]
    stub.seen.clear()
    r3 = campaigns.rank(cid, data)
    assert NEW1 not in stub.seen[-1]["ph"] and NEW3 not in stub.seen[-1]["ph"]
    assert stub.seen[-1]["results"] == [NEW1]
    assert not {NEW1, NEW3} & {p["smiles"] for p in r3["proposals"]}       # measured or marked: not proposed again
    # placeholders never reach the own store or the training set of Predict
    assert len(own.samples()) == 0
    assert training.build(data.d, training.settings()).frame is data.d


def test_the_gp_ranker_spreads_a_batch_on_real_fits(data):
    """The GP with placeholders: a second pick is not the nearest neighbour of the first when a more distant
    uncertain candidate exists (the precondition is checked: without placeholders it would be)."""
    f5 = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O"
    pool = [NEW3, f5, NEW1, "O=C1CCCCC1"]                 # NEW3 and f5: perfluoro sulfonic acids, one CF2 apart
    cid = new(data, pool_smiles=pool, model="gp", strategy="exploration", batch_size=2)
    c = campaigns._read(cid)
    tr = campaigns.Training(c, data)
    q = campaigns.queries(c, campaigns.read_pool(cid), data.d)
    r = campaigns.GPRanker(tr, [])
    mean, sd = r.start(q)
    mean, sd = mean.copy(), sd.copy()
    order = list(np.argsort(-sd, kind="stable"))
    first, nearest = order[0], order[1]
    assert {pool[first], pool[nearest]} == {NEW3, f5}, sd                   # the precondition
    m2, sd2 = r.place(first, float(mean[first]))
    assert sd2[nearest] < sd[nearest] * 0.9 and r.state.reached < len(pool)
    out = campaigns.rank(cid, data)
    assert [p["smiles"] for p in out["proposals"]] == [f5, "O=C1CCCCC1"]
    assert out["campaign"]["rounds"][0]["training"]["label"] == "ExCorr 2.0"


# =============================================================================================== results
def test_results_entry_correction_and_validation(data, stub):
    cid = new(data, settings={"model": "stub", "batch_size": 2})
    campaigns.rank(cid, data)
    r = campaigns.add_result(cid, "90,5", "IE", proposal="p1-1")["result"]
    assert r["IE"] == 90.5 and r["IP"] == pytest.approx(-np.log10(0.095)) and r["round"] == 1
    assert r["predicted_IP"] is not None and r["proposal"] == "p1-1" and "IP" in r and "predicted_IP" in r
    with pytest.raises(campaigns.CampaignError, match="has a result already"):
        campaigns.add_result(cid, 50, "IE", proposal="p1-1")
    for bad, sc in ((150, "IE"), (5, "IP"), ("x", "IE"), ("", "IE"), (50, "%")):
        with pytest.raises(campaigns.CampaignError):
            campaigns.add_result(cid, bad, sc, smiles="CCO")
    # a structure not proposed, by SMILES: an open proposal of the same structure is taken as measured
    p2 = campaigns._read(cid)["proposals"][1]
    r2 = campaigns.add_result(cid, 1.2, "IP", smiles=p2["smiles"])["result"]
    assert r2["proposal"] == "p1-2" and r2["IE"] == pytest.approx(100 * (1 - 10 ** -1.2))
    r3 = campaigns.add_result(cid, -20, "IE", smiles="c1ccccc1O", name="phenol")["result"]
    assert r3["proposal"] is None and r3["predicted_IP"] is None and r3["IP"] < 0
    with pytest.raises(campaigns.CampaignError, match="cannot be used"):
        campaigns.add_result(cid, 10, "IE", smiles="not a smiles")
    campaigns.edit_result(cid, r2["id"], 60, "IE")
    c = campaigns.get(cid)
    assert next(x for x in c["results"] if x["id"] == r2["id"])["IE"] == 60
    campaigns.remove_result(cid, r2["id"])
    assert campaigns._read(cid)["proposals"][1]["state"] == "open"
    assert campaigns.get(cid)["best"]["result"] == "r1"
    # results from a table, IP or IE
    t = table(["SMILES", "value", "name"], [[NEW3, "0.8", "x"], ["bad", "1", ""], ["CCO", "", ""]])
    out = campaigns.results_from_table(cid, t, {"isomeric_SMILES": 0, "IE": 1, "IUPAC": 2}, "IP")
    assert out["added"] == 1 and out["refused_count"] == 2
    v = campaigns.get(cid)
    assert v["history"][0]["best_so_far"]["result"] == "r1" and len(v["chart"]) >= 1


def test_campaign_results_enter_the_ranking_training_weighted(data, stub):
    cid = new(data, settings={"model": "stub", "weight": 7})
    campaigns.add_result(cid, 80, "IE", smiles=NEW1)
    tr = campaigns.Training(campaigns._read(cid), data)
    f = tr.ts.frame
    assert len(f) == len(data.d) + 1 and tr.ts.weights[-1] == 7.0 and f["own_batch"].iloc[-1] == f"campaign-{cid}"
    assert tr.describe()["campaign_results"] == 1 and "1 result of this campaign (each counts 7 times)" in \
        tr.describe()["label"]
    ph = tr.with_placeholders([{"id": "x", "smiles": NEW2, "IE": 50.0}])
    assert len(ph.frame) == len(f) + 1 and len(tr.ts.frame) == len(f)          # placeholders: a copy in memory only


# =============================================================================================== transfer and export
def test_transfer_refuses_placeholders_and_counts_once(data, stub, tmp_path):
    cid = new(data, settings={"model": "stub", "batch_size": 3})
    campaigns.rank(cid, data)
    with pytest.raises(campaigns.CampaignError, match="placeholder"):
        campaigns.transfer(cid, data, ids=["p1-1"])
    with pytest.raises(campaigns.CampaignError, match="placeholder"):
        campaigns.export(cid, tmp_path / "x.csv", ids=["p1-2"])
    with pytest.raises(campaigns.CampaignError, match="No measured result"):
        campaigns.transfer(cid, data)
    # a result carrying placeholder: true (a file edited by hand) is refused as well
    c = campaigns._read(cid)
    c["results"].append({"id": "r99", "key": "k", "smiles": "CCO", "IE": 50.0, "IP": 0.3, "placeholder": True})
    with pytest.raises(campaigns.CampaignError, match="placeholder"):
        campaigns._measurements(c)
    campaigns.add_result(cid, 75, "IE", proposal="p1-1")
    campaigns.add_result(cid, 60, "IE", smiles="CCN")
    chk = campaigns.transfer_check(cid, data)
    assert chk["usable"] == 2 and chk["results"] == ["r1", "r2"]
    out = campaigns.transfer(cid, data)
    assert out["added"] == 2
    s = own.samples()
    assert len(s) == 2 and set(s["origin"]) == {f"campaign:{cid}"} and set(s["IE"]) == {75.0, 60.0}
    assert own.batches()[0]["label"] == "test"
    assert not s["own_id"].str.contains("p1-").any()                        # no proposal, no placeholder
    c = campaigns._read(cid)
    assert all(r["transferred"]["own_id"] for r in c["results"])
    # no double counting: with the samples used they come in through them
    tr = campaigns.Training(c, data)
    assert tr.results == [] and tr.ts.own_rows == 2
    training.save_settings(use_own=False)
    tr = campaigns.Training(campaigns._read(cid), data)
    assert len(tr.results) == 2 and tr.ts.own_rows == 2                     # samples off: the campaign's own rows
    training.save_settings(use_own=True)
    with pytest.raises(campaigns.CampaignError, match="No measured result"):
        campaigns.transfer(cid, data)
    # a new result that duplicates a sample already in the store (same conditions and value)
    t = table(["SMILES", "metal", "medium", "conc_mM", "T", "time", "method", "IE"],
              [["NCCO", "Cu", "0.6 M NaCl", "5", "30", "24", "impedance", "40"]])
    own.add(t, {"isomeric_SMILES": 0, "BaseMaterial": 1, "AggressiveComponent": 2, "conc_mM": 3,
                "Temperatue_Celsius": 4, "duration_h": 5, "Method": 6, "IE": 7}, None)
    campaigns.add_result(cid, 40, "IE", smiles="NCCO")
    out = campaigns.transfer(cid, data)
    assert out["added"] == 0 and out["marked"]["r3"]["duplicate"] == "your samples"
    assert len(own.samples()) == 3
    assert campaigns.Training(campaigns._read(cid), data).results == []
    # the export: measured results only, formula guard
    campaigns.add_result(cid, 10, "IE", smiles="CCCO", name="=1+1")
    p = campaigns.export(cid, tmp_path / "out.csv")
    e = pd.read_csv(p, encoding="utf-8-sig")
    assert e["result"].tolist() == ["r1", "r2", "r3", "r4"] and "'=1+1" in e["name"].tolist()
    assert "predicted_IP_at_proposal" in e.columns and "IE" in e.columns
    with pytest.raises(campaigns.CampaignError, match=".csv or .xlsx"):
        campaigns.export(cid, tmp_path / "out.txt")


# =============================================================================================== uncertainty check
class KnownCheck:
    """mean = y + u * z with u from the temperature: the error grows with the uncertainty by construction."""

    def __init__(self, frame):
        pass

    def predict(self, X):
        rng = np.random.default_rng(len(X))
        u = 0.05 + (X["Temperatue_Celsius"].to_numpy(float) - 25) / 10 + 0.02 * np.arange(len(X)) % 0.3
        mean = X["y"].to_numpy(float) + u * rng.normal(size=len(X))
        return mean, mean - 1.645 * u, mean + 1.645 * u, u


def test_the_uncertainty_check_on_a_known_relation(data, monkeypatch):
    monkeypatch.setitem(campaigns.CHECK_MODELS, "known", KnownCheck)
    est = campaigns.check_estimate(data, {}, "known")
    assert est["rows"] == len(data.d) and est["papers"] == 30 and est["folds"] == 5 and not est["problem"]
    res = campaigns.run_check(data, {}, "known", B=200)
    assert res["rows"] == len(data.d) and res["papers"] == 30 and res["folds"] == 5
    q = res["quintiles"]
    assert [x["rows"] for x in q] == [72] * 5 and q[-1]["mae"] > 2 * q[0]["mae"]
    assert res["spearman"]["rho"] > 0.3 and res["spearman"]["lo"] > 0
    assert 0.8 < res["coverage90"] < 0.97
    assert "larger errors" in res["sentences"][0]
    assert campaigns.get_check(res["id"])["settings"]["model"] == "known"
    assert campaigns.list_checks()[0]["id"] == res["id"]
    # limits: one paper; too many rows
    one = {"doi": "10.1/p05"}
    assert "at least two papers" in campaigns.check_estimate(data, one, "known")["problem"]
    with pytest.raises(campaigns.CampaignError, match="at least two papers"):
        campaigns.run_check(data, one, "known")
    monkeypatch.setattr(campaigns, "CHECK_MAX_ROWS", 100)
    assert "at most 100" in campaigns.check_estimate(data, {}, "known")["problem"]


def test_the_uncertainty_check_with_the_gp(data):
    res = campaigns.run_check(data, {"facets": {"BaseMaterial": ["Cu"]}}, "gp", k=3, B=50)
    assert res["rows"] == 120 and res["papers"] == 10 and res["folds"] == 3
    assert res["uncertainty"].startswith("latent SD") and 0 <= res["coverage90"] <= 1
    assert len(res["sentences"]) == 3 and 0 <= res["structure_in_training"] <= res["rows"]
    assert res["spearman"]["lo"] is not None                                  # 10 papers: an interval is given


# =============================================================================================== jobs
def test_jobs_progress_cancel_and_failure(data, stub, monkeypatch):
    cid = new(data, settings={"model": "stub"})
    gate, started = threading.Event(), threading.Event()

    class Slow(Stub):
        def start(self, q):
            started.set()
            assert gate.wait(20)
            return super().start(q)
    monkeypatch.setitem(campaigns.RANKERS, "stub", Slow)
    j = campaigns.start_rank(cid, data)
    assert started.wait(20)
    info = campaigns.job_info(j["id"])
    assert info["state"] == "running" and 0 < info["progress"] < 1 and info["text"]
    with pytest.raises(campaigns.Busy):
        campaigns.start_rank(cid, data)
    campaigns.cancel_job(j["id"])
    gate.set()
    campaigns._JOBS[j["id"]].thread.join(20)
    assert campaigns.job_info(j["id"])["state"] == "cancelled"
    assert campaigns.get(cid)["rounds"] == []                               # nothing stored

    class Broken(Stub):
        def start(self, q):
            raise RuntimeError("boom")
    monkeypatch.setitem(campaigns.RANKERS, "stub", Broken)
    j = campaigns.start_rank(cid, data)
    campaigns._JOBS[j["id"]].thread.join(20)
    info = campaigns.job_info(j["id"])
    assert info["state"] == "failed" and "boom" in info["error"]
    c = campaigns.get(cid)                                                  # readable, unchanged
    assert c["rounds"] == [] and c["proposals"] == []
    monkeypatch.setitem(campaigns.RANKERS, "stub", Stub)
    j = campaigns.start_rank(cid, data)
    campaigns._JOBS[j["id"]].thread.join(20)
    assert campaigns.job_info(j["id"])["state"] == "done" and len(campaigns.get(cid)["rounds"]) == 1


# =============================================================================================== the map
class FakeLayout:
    """space.Layout's interface: frame (index InChIKey, smiles and the coordinates), meta, place, bounds."""

    def __init__(self, ds):
        keys = sorted(set(ds.df["inchikey"]))
        self.frame = pd.DataFrame({"smiles": "", "umap_x": np.arange(len(keys), dtype=float),
                                   "umap_y": np.zeros(len(keys)), "pca_x": np.zeros(len(keys)),
                                   "pca_y": np.arange(len(keys), dtype=float)}, index=keys)
        self.meta = {"build": ds.sha256}
        self.placed = []

    def place(self, smiles):
        self.placed += list(smiles)
        return [{"smiles": s, "umap": [100.0 + i, 5.0], "pca": [-1.0, -1.0 - i]} for i, s in enumerate(smiles)]

    def bounds(self, placed=None):
        return {"umap": [0, 200, 0, 5], "pca": [-30, 0, -30, 30]}


def test_the_map_layers_positions_and_order(data, ds, d, stub):
    known = sorted(set(d["isomeric_SMILES"]))[:2]
    cid = new(data, pool_smiles=known + [NEW1, NEW2, NEW3], settings={"model": "stub", "batch_size": 2,
                                                                      "strategy": "exploration"})
    stub.SD = {NEW1: 0.9, NEW2: 0.8}
    campaigns.rank(cid, data)                                              # batch: NEW1, NEW2
    campaigns.add_result(cid, 50, "IE", smiles=known[0])                   # tested, also in ExCorr 2.0
    lay = FakeLayout(ds)
    m = campaigns.map_layers(cid, lay, None, "umap", limit=2)
    assert m["pending"] == 1 and len(lay.placed) == 2                      # at most `limit` placements per call
    m = campaigns.map_layers(cid, lay, None, "umap")
    assert m["pending"] == 0 and len(lay.placed) == 3                      # the rest; the first two are kept
    m2 = campaigns.map_layers(cid, lay, None, "pca")
    assert len(lay.placed) == 3 and m2["layout"] == "pca"                   # nothing placed again
    pts = {p["smiles"]: p for p in m["points"]}
    assert pts[NEW1]["layers"] == ["batch"] and pts[NEW1]["rank"] == 1 and pts[NEW1]["predicted_sd"] == 0.9
    assert pts[known[0]]["layers"] == ["tested", "excorr"] and pts[known[0]]["IP"] == pytest.approx(0.30103, 1e-4)
    assert pts[known[1]]["layers"] == ["pool", "excorr"] and pts[NEW3]["layers"] == ["pool"]
    assert pts[NEW3]["x"] >= 100 and pts[known[1]]["x"] < 100              # placed vs. from the layout
    assert m["counts"] == {"tested": 1, "batch": 2, "pool": 2, "excorr": len(lay.frame)}
    vis = {"excorr": True, "tested": True, "batch": True, "pool": False}
    assert campaigns.drawn_in(pts[known[0]]["layers"], vis) == "tested"
    assert campaigns.drawn_in(pts[known[1]]["layers"], vis) == "excorr"
    assert campaigns.drawn_in(pts[NEW3]["layers"], vis) is None
    assert campaigns.drawn_in(["batch", "tested"], {**vis, "batch": False}) == "tested"
    assert campaigns.drawn_in(pts[known[0]]["layers"], {**vis, "tested": False}) == "excorr"
    # the visibility is a setting of the campaign, saved like everything else
    campaigns.update(cid, settings={"map": {"layers": {"pool": True}, "layout": "pca"}})
    s = campaigns.get(cid)["settings"]["map"]
    assert s["layers"] == {"excorr": True, "tested": True, "batch": True, "pool": True} and s["layout"] == "pca"
    with pytest.raises(campaigns.CampaignError):
        campaigns.update(cid, settings={"map": {"layers": {"other": True}}})


# =============================================================================================== routes
def test_the_routes(rel_file, ds, d, stub, tmp_path, monkeypatch):
    app = create_app(ds)
    from excorr_workbench import routes_campaigns
    app.dependency_overrides[routes_campaigns.data] = lambda: campaigns.Data(ds, d)
    c = TestClient(app, base_url="http://127.0.0.1")
    before = hashlib.sha256(rel_file.read_bytes()).hexdigest()
    assert c.post("/api/campaigns", json={"name": "x"}).status_code == 403             # no header
    r = c.post("/api/campaigns", json={"name": "route test", "target": TARGET, "settings": {"model": "stub"}},
               headers=H)
    assert r.status_code == 200
    cid = r.json()["id"]
    assert c.post("/api/campaigns", json={"name": "", "target": TARGET}, headers=H).status_code == 400
    assert c.post("/api/campaigns", json={"name": "y", "settings": {"k": 9}}, headers=H).status_code == 400
    assert c.get("/api/campaigns/20000101-000000-abcdef").status_code == 404
    assert c.get("/api/campaigns/abc").status_code == 404
    lst = c.get("/api/campaigns").json()
    assert lst["campaigns"][0]["id"] == cid and "options" in lst
    assert c.post(f"/api/campaigns/{cid}", json={"name": "renamed"}).status_code == 403
    assert c.post(f"/api/campaigns/{cid}", json={"name": "renamed"}, headers=H).json()["name"] == "renamed"
    ra = c.post(f"/api/campaigns/{cid}/target/read", json={}, headers=H).json()
    assert ra["metal"]["value"] == "Cu" and ra["medium"]["family"] == "NaCl"
    assert not any(m.startswith("no SMILES") for m in ra["messages"])
    # pool from a table (chosen in the dialog)
    f = tmp_path / "pool.csv"
    f.write_text("SMILES,name\n" + NEW1 + ",a\n" + NEW2 + ",b\nCCO,c\n", encoding="utf-8")
    assert c.post(f"/api/campaigns/{cid}/table", json={"path": str(f)}, headers=H).status_code == 403
    files._CHOSEN.add(files._norm(str(f)))
    t = c.post(f"/api/campaigns/{cid}/table", json={"path": str(f)}, headers=H).json()
    assert t["mapping"]["isomeric_SMILES"] == 1 - 1 and t["rows"] == 3
    p = c.post(f"/api/campaigns/{cid}/pool", json={"source": "table", "token": t["token"],
                                                   "mapping": t["mapping"]}, headers=H).json()
    assert p["campaign"]["pool"]["size"] == 3
    assert c.post(f"/api/campaigns/{cid}/pool", json={"source": "table", "token": "gone"}, headers=H).status_code == 410
    assert c.post(f"/api/campaigns/{cid}/pool", json={"source": "excorr"}, headers=H).status_code == 200
    assert c.get(f"/api/campaigns/{cid}/pool?limit=5").json()["total"] == d["isomeric_SMILES"].nunique()
    c.post(f"/api/campaigns/{cid}/pool", json={"source": "table", "token": t["token"], "mapping": t["mapping"]},
           headers=H)
    # a ranking job
    j = c.post(f"/api/campaigns/{cid}/rank", headers=H).json()
    for _ in range(200):
        info = c.get(f"/api/campaigns/jobs/{j['id']}").json()
        if info["state"] != "running":
            break
        time.sleep(0.05)
    assert info["state"] == "done", info
    v = c.get(f"/api/campaigns/{cid}").json()
    assert len(v["proposals"]) == 3 and v["jobs"][0]["state"] == "done"
    pid = v["proposals"][0]["id"]
    assert c.post(f"/api/campaigns/{cid}/results", json={"value": 80, "proposal": pid}).status_code == 403
    rr = c.post(f"/api/campaigns/{cid}/results", json={"value": 80, "proposal": pid}, headers=H).json()
    rid = rr["result"]["id"]
    assert c.post(f"/api/campaigns/{cid}/results", json={"value": 180, "smiles": "CCO"}, headers=H).status_code == 400
    assert c.post(f"/api/campaigns/{cid}/results/{rid}", json={"value": 1, "scale": "IP"}, headers=H).status_code == 200
    assert c.post(f"/api/campaigns/{cid}/proposals/{v['proposals'][1]['id']}/not-measured", json={},
                  headers=H).status_code == 200
    assert c.post(f"/api/campaigns/{cid}/transfer", json={"ids": [v["proposals"][2]["id"]]},
                  headers=H).status_code == 400
    tc = c.post(f"/api/campaigns/{cid}/transfer/check", headers=H).json()
    assert tc["usable"] == 1
    tr = c.post(f"/api/campaigns/{cid}/transfer", json={}, headers=H).json()
    assert tr["added"] == 1 and len(own.samples()) == 1
    out = tmp_path / "res.csv"
    assert c.post(f"/api/campaigns/{cid}/export", json={"path": str(out)}, headers=H).status_code == 403
    files._CHOSEN.add(files._norm(str(out)))
    assert c.post(f"/api/campaigns/{cid}/export", json={"path": str(out)}, headers=H).json()["path"] == str(out)
    assert c.delete(f"/api/campaigns/{cid}/results/{rid}").status_code == 403
    assert c.delete(f"/api/campaigns/{cid}/results/{rid}", headers=H).status_code == 200
    # the check
    monkeypatch.setitem(campaigns.CHECK_MODELS, "known", KnownCheck)
    e = c.post("/api/campaigns/checks/estimate", json={"filters": {}, "model": "known"}, headers=H).json()
    assert e["rows"] == len(d) and e["expected_seconds"] > 0
    assert c.post("/api/campaigns/checks", json={"filters": {}, "model": "known"}).status_code == 403
    j = c.post("/api/campaigns/checks", json={"filters": {}, "model": "known"}, headers=H).json()
    campaigns._JOBS[j["id"]].thread.join(60)
    info = c.get(f"/api/campaigns/jobs/{j['id']}").json()
    assert info["state"] == "done"
    assert c.get(f"/api/campaigns/checks/{info['result']['check']}").json()["rows"] == len(d)
    assert c.post("/api/campaigns/checks", json={"filters": {"doi": "10.1/p05"}}, headers=H).status_code == 400
    # deleting asks for the id
    assert c.post(f"/api/campaigns/{cid}/delete", json={"confirm": "no"}, headers=H).status_code == 400
    assert c.post(f"/api/campaigns/{cid}/delete", json={"confirm": cid}).status_code == 403
    assert "moved_to" in c.post(f"/api/campaigns/{cid}/delete", json={"confirm": cid}, headers=H).json()
    # the release file is unchanged; nothing beside it
    assert hashlib.sha256(rel_file.read_bytes()).hexdigest() == before
    assert sorted(x.name for x in rel_file.parent.iterdir()) == ["excorr_v2_0.parquet"]


def test_the_map_route_while_the_layout_is_prepared(ds, d, stub):
    from excorr_workbench import routes_campaigns

    class MD:
        layout = None

        def status(self):
            return {"state": "computing", "message": "the map is being prepared"}
    app = create_app(ds)
    app.dependency_overrides[routes_campaigns._map_data] = lambda: MD()
    c = TestClient(app, base_url="http://127.0.0.1")
    cid = campaigns.create("m", target=TARGET)["id"]
    r = c.get(f"/api/campaigns/{cid}/map").json()
    assert r["ready"] is False and r["status"]["state"] == "computing"
    md = MD()
    md.layout, md.placed = FakeLayout(ds), None
    app.dependency_overrides[routes_campaigns._map_data] = lambda: md
    r = c.get(f"/api/campaigns/{cid}/map?layout=pca").json()
    assert r["ready"] is True and r["counts"]["excorr"] == len(md.layout.frame)
    assert c.get(f"/api/campaigns/{cid}/map?layout=xyz").status_code == 400


def test_the_page_is_in_the_navigation(client):
    js = client.get("/common.js").text
    assert '["al.html", "Active learning"]' in js and js.index("own.html") < js.index("al.html")
    for f in ("/al.html", "/al.js", "/al.css"):
        assert client.get(f).status_code == 200
