"""The points of the audit of 56763e2 (wb_campaigns_audit_findings.md), one test or more each: A, B (files edited by
hand), 1 (diversity of a batch), 2 (the check with few papers), 3 (a job racing a change), 4 (transfer after the
import was removed), 5 (wrongly typed files), 7 (numbers), 8 (map speed), 9 (map layers), 10 (GETs never write),
and the later points (a job of a deleted campaign, model pruning, the compact ranker)."""
import json
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from excorr_workbench import campaigns, own
from excorr_workbench.modeling import models
from excorr_workbench.server import create_app
from test_campaigns import (H, NEW1, NEW2, NEW3, TARGET, FakeLayout, KnownCheck, Stub, data, d, ds,  # noqa: F401
                            folders, new, rel_file, stub, table)

R_ = "C[C@H](N)CCCCCCCCCC"          # an R/S pair: the same first InChIKey block
S_ = "C[C@@H](N)CCCCCCCCCC"


def raw(cid):
    return (campaigns.folder(cid) / "campaign.json").read_bytes()


def write_raw(cid, obj):
    (campaigns.folder(cid) / "campaign.json").write_text(obj if isinstance(obj, str) else json.dumps(obj),
                                                         encoding="utf-8")


def join(j):
    campaigns._JOBS[j["id"]].thread.join(30)
    return campaigns.job_info(j["id"])


# =============================================================================================== A: the placeholder flag
def test_A_a_result_flagged_placeholder_counts_nowhere(data, stub, tmp_path):
    cid = new(data, settings={"model": "stub"})
    campaigns.add_result(cid, 60, "IE", smiles="CCO")
    c = campaigns._read(cid)
    c["results"].append({"id": "r77", "key": "smiles:CCCO", "smiles": "CCCO", "IE": 99.0, "IP": 2.0,
                         "placeholder": True, "predicted_IP": 1.0, "round": 0})
    c["next_result"] = 78                                                   # else the file is damaged (C8)
    campaigns._write(c)
    c = campaigns._read(cid)
    assert [r["id"] for r in campaigns.Training(c, data).results] == ["r1"]
    assert [r["id"] for r in campaigns.counted_results(c, True, set())] == ["r1"]
    v = campaigns.get(cid)
    assert v["best"]["result"] == "r1" and all(p["result"] != "r77" for p in v["chart"])
    assert not campaigns.is_measured(c["results"][1]) and campaigns.is_measured(c["results"][0])
    with pytest.raises(campaigns.CampaignError, match="placeholder"):
        campaigns.export(cid, tmp_path / "x.csv")
    with pytest.raises(campaigns.CampaignError, match="placeholder"):
        campaigns.transfer(cid, data)
    assert len(own.samples()) == 0


# =============================================================================================== B and 5: hand-edited files
def test_B_a_file_with_another_campaigns_id_is_damaged_and_never_writes_there(data):
    a, b = new(data, pool_smiles=()), new(data, pool_smiles=())
    campaigns.update(b, name="B")
    before_b = raw(b)
    good = json.loads(raw(a))
    write_raw(a, {**good, "id": b, "name": "A with the id of B"})
    with pytest.raises(campaigns.Damaged, match=f"names the campaign '{b}'"):
        campaigns.get(a)
    with pytest.raises(campaigns.Damaged):
        campaigns.update(a, name="renamed A")
    assert raw(b) == before_b                                               # B untouched
    lst = campaigns.list_campaigns()
    assert [x["id"] for x in lst["campaigns"]] == [b] and lst["damaged"][0]["id"] == a
    assert list((campaigns.folder(a)).glob("campaign.damaged-*.json"))
    assert lst["damaged"][0]["restorable"] is False                         # a was never changed: no earlier state


@pytest.mark.parametrize("case", ["rounds_str", "proposals_strs", "results_dict", "settings_bad", "target_list",
                                  "pool_str", "deep", "result_ie_text", "proposal_state", "goal"])
def test_5_wrongly_typed_files_are_damaged_and_never_hide_the_others(data, stub, case):
    cid = new(data, settings={"model": "stub"})
    other = new(data, pool_smiles=())
    campaigns.rank(cid, data)
    campaigns.add_result(cid, 50, "IE", proposal="p1-1")
    good = json.loads(raw(cid))
    bad = {"rounds_str": {**good, "rounds": "abc"}, "proposals_strs": {**good, "proposals": ["x", "y"]},
           "results_dict": {**good, "results": {"a": 1}},
           "settings_bad": {**good, "settings": {**good["settings"], "batch_size": "x"}},
           "target_list": {**good, "target": ["a"]}, "pool_str": {**good, "pool": "x"},
           "deep": '{"format":1,"id":"%s","x":' % cid + "[" * 100000 + "]" * 100000 + "}",
           "result_ie_text": {**good, "results": [{**good["results"][0], "IE": "50"}]},
           "proposal_state": {**good, "proposals": [{**good["proposals"][0], "state": "maybe"}]},
           "goal": {**good, "goal": 3}}[case]
    write_raw(cid, bad)
    lst = campaigns.list_campaigns()                                        # never raises
    assert [x["id"] for x in lst["campaigns"]] == [other] and lst["damaged"][0]["id"] == cid
    assert lst["damaged"][0]["restorable"] is True
    with pytest.raises(campaigns.Damaged):
        campaigns.get(cid)
    c = TestClient(create_app(data.ds), base_url="http://127.0.0.1")
    assert c.get("/api/campaigns").status_code == 200
    assert c.get(f"/api/campaigns/{cid}").status_code == 409
    assert campaigns.restore(cid)["id"] == cid


# =============================================================================================== 1: diversity
def test_1_a_batch_skips_stereoisomers_of_its_picks_in_every_strategy(data, stub):
    stub.MEAN = {R_: 2.0, S_: 2.0, NEW3: 1.5, "CCO": 0.1, NEW1: 0.2}
    stub.SD = {R_: 0.9, S_: 0.9, NEW3: 0.5, "CCO": 0.4, NEW1: 0.3}
    pool = (R_, S_, NEW3, "CCO", NEW1)
    for strategy in ("exploration", "exploitation", "balanced"):
        cid = new(data, pool, settings={"model": "stub", "strategy": strategy, "batch_size": 3})
        smi = [p["smiles"] for p in campaigns.rank(cid, data)["proposals"]]
        assert smi[0] == R_ and S_ not in smi, (strategy, smi)
        # the open proposal R keeps its stereoisomer out of the next round too
        assert S_ not in [p["smiles"] for p in campaigns.rank(cid, data)["proposals"]]
        campaigns.mark_not_measured(cid, "p1-1")                            # R is no longer open
        r3 = campaigns.rank(cid, data)["proposals"]
        assert S_ in [p["smiles"] for p in r3], strategy


def test_1_exploitation_skips_near_analogues_of_its_picks_by_the_limit(data, stub):
    stub.MEAN = {NEW1: 2.0, NEW2: 1.9, NEW3: 1.0, "CCO": 0.5}
    cid = new(data, settings={"model": "stub", "strategy": "exploitation", "batch_size": 2})
    assert campaigns.get(cid)["settings"]["similarity"] == 0.7
    assert [p["smiles"] for p in campaigns.rank(cid, data)["proposals"]] == [NEW1, NEW3]   # NEW2: Tanimoto > 0.7
    cid2 = new(data, settings={"model": "stub", "strategy": "exploitation", "batch_size": 2, "similarity": 1})
    assert [p["smiles"] for p in campaigns.rank(cid2, data)["proposals"]] == [NEW1, NEW2]  # 1: no limit
    # exploration is not limited by similarity (its placeholders lower the neighbours' SD instead)
    stub.SD = {NEW1: 0.9, NEW2: 0.8, NEW3: 0.1, "CCO": 0.1}
    cid3 = new(data, settings={"model": "stub", "strategy": "exploration", "batch_size": 2})
    assert [p["smiles"] for p in campaigns.rank(cid3, data)["proposals"]] == [NEW1, NEW2]
    for bad in (-0.1, 1.5, "x"):
        with pytest.raises(campaigns.CampaignError, match="similarity"):
            campaigns.update(cid, settings={"similarity": bad})


def test_1_the_real_gp_exploitation_batch_holds_no_twin(data):
    """On real fits: exploitation with the GP on a pool with a stereo pair and a homolog takes neither twin."""
    pool = [R_, S_, "CC(N)CCCCCCCCCCC", NEW3, "O=C1CCCCC1", "c1ccccc1O"]
    cid = new(data, pool, settings={"model": "gp", "strategy": "exploitation", "batch_size": 3})
    props = campaigns.rank(cid, data)["proposals"]
    blocks = [campaigns._block(p["key"]) for p in props]
    assert len(set(blocks)) == len(blocks)
    from excorr_workbench.modeling import features as feat
    fp = feat.morgan([p["smiles"] for p in props], n_bits=2048, counts=False)
    T = feat.tanimoto(fp, fp)
    assert (T[np.triu_indices(len(props), 1)] <= 0.7).all()


# =============================================================================================== 2: the check, few papers
def test_2_few_papers_give_no_interval_and_no_claim(data, monkeypatch):
    monkeypatch.setitem(campaigns.CHECK_MODELS, "known", KnownCheck)
    orig = campaigns.check_rows

    def two(data_, f):
        rows_, n = orig(data_, f)
        g = data_.d["paper_group"].astype(str).to_numpy()
        keep = np.isin(g, sorted(set(g))[:2])
        return rows_ & keep, {"rows": int((rows_ & keep).sum()), "papers": 2, "selected_in_table": 0}
    monkeypatch.setattr(campaigns, "check_rows", two)
    r = campaigns.run_check(data, {}, "known", B=200, store=False)
    s = r["spearman"]
    assert r["papers"] == 2 and s["lo"] is None and s["hi"] is None and "2 papers are too few" in s["no_interval"]
    text = " ".join(r["sentences"])
    assert "no interval over papers is given" in text and "did not order" not in text and "random" not in text
    assert "structure in the training rows from other papers" in text
    monkeypatch.setattr(campaigns, "check_rows", orig)
    full = campaigns.run_check(data, {}, "known", B=200, store=False)      # 30 papers: an interval
    assert full["spearman"]["lo"] is not None and "random" not in " ".join(full["sentences"])
    assert campaigns.check_estimate(data, {}, "gp")["expected_seconds"] >= 5 * campaigns.CHECK_FIT_S["gp"]


# =============================================================================================== 3: a job racing a change
def gated(monkeypatch):
    gate, started = threading.Event(), threading.Event()

    class Slow(Stub):
        def start(self, q):
            started.set()
            assert gate.wait(20)
            return super().start(q)
    monkeypatch.setitem(campaigns.RANKERS, "stub", Slow)
    return gate, started


def test_3_changes_that_a_ranking_reads_are_refused_while_it_runs(data, stub, monkeypatch, ds, d):
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    gate, started = gated(monkeypatch)
    j = campaigns.start_rank(cid, data)
    assert started.wait(20)
    pool_before = campaigns._pool_path(cid).read_bytes()
    t = table(["SMILES"], [["CCCCO"], ["CCCCCO"]])
    with pytest.raises(campaigns.Busy, match="the pool"):
        campaigns.set_pool(cid, data, "table", table=t, mapping={"isomeric_SMILES": 0})
    for kw in ({"target": {**TARGET, "temperature_C": "60"}}, {"goal": "accelerator"},
               {"settings": {"strategy": "exploration"}}, {"settings": {"similarity": 0.5}}):
        with pytest.raises(campaigns.Busy):
            campaigns.update(cid, **kw)
    campaigns.update(cid, name="still allowed", settings={"map": {"layout": "pca"}})
    campaigns.add_result(cid, 42, "IE", smiles="CCCCO")                     # results may be entered meanwhile
    app = create_app(ds)
    from excorr_workbench import routes_campaigns
    app.dependency_overrides[routes_campaigns.data] = lambda: campaigns.Data(ds, d)
    cl = TestClient(app, base_url="http://127.0.0.1")
    r = cl.post(f"/api/campaigns/{cid}", json={"target": {**TARGET, "pH": "7"}}, headers=H)
    assert r.status_code == 409 and "ranking of this campaign runs" in r.json()["detail"]
    assert cl.post(f"/api/campaigns/{cid}", json={"target": TARGET}, headers=H).status_code == 200   # no change (C10)
    assert campaigns.get(cid)["ranking"] is True
    gate.set()
    info = join(j)
    assert info["state"] == "done"
    c = campaigns._read(cid)
    assert len(c["rounds"]) == 1 and c["rounds"][0]["target"] == TARGET
    assert campaigns._pool_path(cid).read_bytes() != pool_before            # its own ranking columns, same pool
    assert len(campaigns.read_pool(cid)) == 4


def test_3_a_job_whose_campaign_changed_behind_the_guard_stores_nothing(data, stub, monkeypatch):
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    gate, started = gated(monkeypatch)
    j = campaigns.start_rank(cid, data)
    assert started.wait(20)
    pool_before = campaigns._pool_path(cid).read_bytes()
    campaigns._update(cid, lambda c: c["target"].update(temperature_C="60"))   # e.g. another program
    gate.set()
    info = join(j)
    assert info["state"] == "failed" and "changed while it was ranked" in info["error"]
    c = campaigns._read(cid)
    assert c["rounds"] == [] and c["proposals"] == []
    assert campaigns._pool_path(cid).read_bytes() == pool_before


# =============================================================================================== 4: transfer after removal
def test_4_transfer_again_after_the_import_was_removed(data, stub):
    cid = new(data, settings={"model": "stub"})
    campaigns.add_result(cid, 75, "IE", smiles=NEW1)
    out = campaigns.transfer(cid, data)
    assert out["added"] == 1 and campaigns.get(cid)["to_transfer"] == 0
    assert campaigns.Training(campaigns._read(cid), data).results == []
    own.remove_batch(out["batch"]["id"])
    v = campaigns.get(cid)
    assert v["to_transfer"] == 1 and v["results"][0]["in_your_data"] is False
    assert [r["id"] for r in campaigns.Training(campaigns._read(cid), data).results] == ["r1"]
    assert campaigns.transfer_check(cid, data)["results"] == ["r1"]
    assert campaigns.transfer(cid, data)["added"] == 1 and len(own.samples()) == 1


def test_4_a_duplicate_of_excorr_is_counted_alike_on_the_page_and_in_transfer(data, d, stub):
    row = d[(d.DOI == "10.1/p03") & (d.conc_mM == 5.0)].iloc[0]
    cid = new(data, settings={"model": "stub"})
    campaigns.add_result(cid, float(row["IE"]), "IE", smiles=row["isomeric_SMILES"])
    out = campaigns.transfer(cid, data)
    assert out["added"] == 0 and "ExCorr 2.0" in out["marked"]["r1"]["duplicate"]
    v = campaigns.get(cid)
    assert v["to_transfer"] == 1 == len(campaigns.transfer_check(cid, data)["results"])     # one rule


# =============================================================================================== 7: numbers
def test_7_number_entry(data, stub):
    cid = new(data, settings={"model": "stub"})
    with pytest.raises(campaigns.CampaignError, match="decimal point"):
        campaigns.add_result(cid, "1,000", "IE", smiles="CCO")
    for v, sc in (("-1e300", "IE"), ("-10001", "IE"), ("-1000", "IP"), ("-2.1", "IP"), ("nan", "IE"), ("inf", "IE"),
                  (True, "IE"), ([1], "IE"), ({"a": 1}, "IE"), ("100.0001", "IE"), ("4.0000001", "IP"),
                  (float("nan"), "IE"), (float("-inf"), "IP")):
        with pytest.raises(campaigns.CampaignError):
            campaigns.add_result(cid, v, sc, smiles="CCO")
    assert campaigns.add_result(cid, "92,5", "IE", smiles="CCO")["result"]["IE"] == 92.5
    assert campaigns.add_result(cid, "-4834", "IE", smiles="CCCO")["result"]["IP"] == pytest.approx(-1.6929, 1e-3)
    assert campaigns.add_result(cid, "-10000", "IE", smiles="CCCCO")["result"]["IP"] == pytest.approx(
        campaigns.IP_MIN)
    assert campaigns.add_result(cid, -2.0, "IP", smiles="CCCCCO")["result"]["IE"] == pytest.approx(-9900)
    assert campaigns.parse_value("1.000") == 1.0 and campaigns.parse_value(" −3 ") == -3
    with pytest.raises(campaigns.CampaignError, match="ambiguous"):
        campaigns.parse_value("12,500")
    assert campaigns.IE_MIN == -10000 and campaigns.IP_MIN == pytest.approx(-2.0043, 1e-3)


def test_7_a_table_follows_the_import_rule_for_commas(data, stub):
    cid = new(data, settings={"model": "stub"})
    t = table(["SMILES", "value"], [["CCO", "1,000"], ["CCN", "92,5"]])    # the column uses decimal commas
    out = campaigns.results_from_table(cid, t, {"isomeric_SMILES": 0, "IE": 1}, "IE")
    assert out["added"] == 2 and sorted(r["IE"] for r in campaigns._read(cid)["results"]) == [1.0, 92.5]
    assert out["hints"] and "decimal comma" in out["hints"][0]
    cid2 = new(data, settings={"model": "stub"})
    t = table(["SMILES", "value"], [["CCO", "1,000"], ["CCN", "50.5"]])    # decimal points: 1,000 is 1000
    out = campaigns.results_from_table(cid2, t, {"isomeric_SMILES": 0, "IE": 1}, "IE")
    assert out["added"] == 1 and "above 100" in out["refused"][0]["reason"]


# =============================================================================================== 8, 9: the map
def big_pool(cid, n):
    keys = [f"KEY{i:014d}-UHFFFAOYSA-N" for i in range(n)]
    big = pd.DataFrame({"key": keys, "smiles": ["C" * (i % 30 + 1) + "O" for i in range(n)],
                        "name": [f"name {i}" for i in range(n)], "cas": "", "inchikey": keys, "skeleton": "",
                        "order": range(n)})
    for col in campaigns.POOL_COLS:
        if col not in big.columns:
            big[col] = campaigns._empty_pool()[col]
    campaigns._write_pool(cid, big)
    campaigns._update(cid, lambda c: c["pool"].update(size=n, built_at="t"))


def test_8_the_map_of_a_20000_pool_is_fast_and_sent_once(data, ds, stub):
    cid = new(data, pool_smiles=(), settings={"model": "stub"})
    big_pool(cid, 20_000)
    lay = FakeLayout(ds)
    t0 = time.perf_counter()
    m = campaigns.map_layers(cid, lay, None, "umap", limit=25_000)        # FakeLayout places at once
    t1 = time.perf_counter()
    assert m["pending"] == 0 and m["static"] and len(m["points"]) == 20_000 and m["counts"]["pool"] == 20_000
    m2 = campaigns.map_layers(cid, lay, None, "umap", have=m["static_version"])
    t2 = time.perf_counter()
    assert not m2["static"] and m2["points"] == [] and "background" not in m2
    assert len(json.dumps(m2)) < 0.05 * len(json.dumps(m))
    assert t1 - t0 < 15 and t2 - t1 < 5, (t1 - t0, t2 - t1)                 # generous: about 1 s and 0.5 s here
    m3 = campaigns.map_layers(cid, lay, None, "umap", limit=100)
    assert m3["pending"] == 0                                               # kept in map.parquet
    # placing in steps: the static part is not sent again, the new positions come as placed_now
    cid2 = new(data, pool_smiles=(), settings={"model": "stub"})
    big_pool(cid2, 600)
    first = campaigns.map_layers(cid2, lay, None, "umap", limit=250)
    assert first["static"] and first["pending"] == 350
    step = campaigns.map_layers(cid2, lay, None, "umap", limit=250, have=first["static_version"])
    assert not step["static"] and step["pending"] == 100 and len(step["placed_now"]) == 250
    assert all(p["x"] is not None for p in step["placed_now"])


def test_9_open_proposals_of_earlier_rounds_and_placed_positions(data, ds, d, stub):
    known = sorted(set(d["isomeric_SMILES"]))[:1]
    cid = new(data, pool_smiles=known + [NEW1, NEW2, NEW3],
              settings={"model": "stub", "batch_size": 1, "strategy": "exploration"})
    stub.SD = {NEW1: 0.9, NEW2: 0.8}
    campaigns.rank(cid, data)                                              # round 1: NEW1
    campaigns.rank(cid, data)                                              # round 2: NEW2
    lay = FakeLayout(ds)
    ik = campaigns.read_pool(cid).set_index("smiles").at[known[0], "key"]
    lay.frame.loc[ik, ["umap_x", "umap_y"]] = np.nan                       # no UMAP position in the layout ...
    placed = pd.DataFrame({"umap_x": [55.0], "umap_y": [7.0], "pca_x": [1.0], "pca_y": [2.0]}, index=[ik])
    m = campaigns.map_layers(cid, lay, placed, "umap")
    pts = {p["smiles"]: p for p in m["points"]}
    assert pts[NEW1]["layers"] == ["batch"] and pts[NEW1]["round"] == 1   # an open proposal of round 1
    assert pts[NEW2]["layers"] == ["batch"] and pts[NEW2]["round"] == 2
    assert m["counts"]["batch"] == 2
    assert (pts[known[0]]["x"], pts[known[0]]["y"]) == (55.0, 7.0)         # ... but a placed one: used
    assert ik not in lay.placed


# =============================================================================================== 10: GETs never write
def test_10_reading_a_damaged_pool_does_not_write_the_campaign(data):
    cid = new(data, pool_smiles=(NEW1,))
    campaigns.update(cid, name="second")
    pp = campaigns._pool_path(cid)
    pp.write_bytes(b"not parquet")
    before = raw(cid), (campaigns.folder(cid) / "campaign.prev.json").read_bytes()
    assert len(campaigns.read_pool(cid)) == 0
    v = campaigns.get(cid)
    assert "build the pool again" in v["pool"]["damaged"]
    campaigns.list_campaigns()
    campaigns.pool_page(cid)
    assert (raw(cid), (campaigns.folder(cid) / "campaign.prev.json").read_bytes()) == before


# =============================================================================================== later points
def test_a_job_of_a_deleted_campaign_ends_plainly_and_brings_nothing_back(data, stub, monkeypatch):
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    gate, started = gated(monkeypatch)
    j = campaigns.start_rank(cid, data)
    assert started.wait(20)
    campaigns.delete(cid)
    gate.set()
    info = join(j)
    assert info["state"] in ("cancelled", "failed") and "KeyError" not in str(info["error"])
    assert not campaigns.folder(cid).exists()


def test_campaign_model_files_are_pruned(data):
    cid = new(data, pool_smiles=())
    for k, ie in enumerate((10, 20, 30)):
        if k:
            campaigns.remove_result(cid, f"r{k}")
        campaigns.add_result(cid, ie, "IE", smiles=NEW1)
        campaigns.Training(campaigns._read(cid), data).model("knn")
    sets = {p.name.split("__")[0] for p in campaigns.models_dir().glob("*__knn__*.pkl.gz")}
    assert len(sets) == 2


def test_the_compact_ranker_on_a_small_fit(data, monkeypatch):
    """The paper's model ranks (mean, member SD); a pick lowers the SD of a near analogue through the GP's ratio."""
    real = campaigns.Training.model

    def small(self, name):
        if name == "compact":
            f = self.ts.frame
            return models.make("compact", members=4, lgbm={"n_estimators": 40}).fit(f, f["y"],
                                                                                   sample_weight=self.ts.weights)
        return real(self, name)
    monkeypatch.setattr(campaigns.Training, "model", small)
    f5 = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O"
    pool = [NEW3, f5, NEW1, "O=C1CCCCC1"]
    cid = new(data, pool, settings={"model": "compact", "strategy": "exploration", "batch_size": 2})
    c = campaigns._read(cid)
    tr = campaigns.Training(c, data)
    q = campaigns.queries(c, campaigns.read_pool(cid), data.d)
    r = campaigns.CompactRanker(tr, [])
    mean, sd = r.start(q)
    mean, sd = np.array(mean), np.array(sd)
    assert np.isfinite(mean).all() and (sd > 0).all() and np.allclose(sd, r.msd)     # no placeholder: member SD
    _, sd2 = r.place(0, float(mean[0]))
    assert sd2[1] < sd[1] * 0.9 and sd2[2] == pytest.approx(sd[2], rel=0.05)  # the twin falls, the far one hardly
    out = campaigns.rank(cid, data)
    assert len(out["proposals"]) == 2 and "Gaussian process" in out["campaign"]["rounds"][0]["placeholder_method"]
    # with the first batch open, the next ranking starts from the placeholders (ratio below 1 for the twins)
    r2 = campaigns.CompactRanker(campaigns.Training(campaigns._read(cid), data),
                                 [{"id": "x", "smiles": NEW3, "IE": 50.0}])
    m2, sd3 = r2.start(q)
    assert np.array(sd3)[1] < r2.msd[1]
