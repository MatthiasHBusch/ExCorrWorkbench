"""The evaluation of a campaign (campaigns.evaluation): predictions stored at proposal time against the values
measured afterwards, per round and over all rounds; its export; the interval bounds stored with new proposals."""
import numpy as np
import pandas as pd
import pytest

from excorr_workbench import campaigns, files
from test_campaigns import NEW1, NEW2, NEW3, Stub, data, d, ds, folders, new, rel_file, stub  # noqa: F401


def P(pid, rnd, rank, pred, sd=0.3, lo=None, hi=None, state="measured", result=None):
    return {"id": pid, "round": rnd, "rank": rank, "key": f"smiles:{pid}", "smiles": f"C{pid}", "name": pid,
            "cas": "", "predicted_IP": pred, "predicted_sd": sd, "predicted_lo": lo, "predicted_hi": hi,
            "score": 0.0, "strategy": "balanced", "state": state, "placeholder": state == "open", "result": result}


def R(rid, ip, proposal=None, rnd=1):
    return {"id": rid, "key": f"smiles:{proposal or rid}", "smiles": f"C{proposal or rid}", "name": rid, "cas": "",
            "proposal": proposal, "round": rnd, "IE": float(campaigns.scale.ie_of(ip)), "IP": float(ip),
            "transferred": None}


def campaign(goal="inhibitor"):
    """Round 1: four measured (two with an interval), one open, one not measured; round 2: one measured (no
    interval), one open; a result not proposed."""
    props = [P("a", 1, 1, 1.0, 0.2, 0.5, 1.5, result="r1"), P("b", 1, 2, 2.0, 0.4, 1.0, 3.0, result="r2"),
             P("c", 1, 3, 0.5, 0.3, result="r3"), P("d", 1, 4, 1.5, 0.1, result="r4"),
             P("e", 1, 5, 1.2, state="open"), P("f", 1, 6, 0.8, state="not_measured"),
             P("g", 2, 1, 1.0, 0.5, result="r5"), P("h", 2, 2, 0.7, state="open")]
    res = [R("r1", 1.2, "a"), R("r2", 3.5, "b"), R("r3", 0.1, "c"), R("r4", 1.9, "d"), R("r5", 0.4, "g", 2),
           R("r6", 3.9, None, 2)]
    rounds = [{"round": 1, "strategy": "exploration", "model": "gp"}, {"round": 2, "strategy": "balanced",
                                                                         "model": "compact"}]
    return {"goal": goal, "proposals": props, "results": res, "rounds": rounds}


def test_evaluation_numbers():
    ev = campaigns.evaluation(campaign())
    r1, r2 = ev["rounds"]
    pred, meas = np.array([1.0, 2.0, 0.5, 1.5]), np.array([1.2, 3.5, 0.1, 1.9])
    diff = meas - pred
    assert (r1["proposed"], r1["measured"], r1["open"], r1["not_measured"]) == (6, 4, 1, 1)
    assert r1["strategy"] == "exploration" and r1["model"] == "gp"
    assert r1["bias"] == pytest.approx(diff.mean()) and r1["mae"] == pytest.approx(np.abs(diff).mean())
    assert r1["rmse"] == pytest.approx(np.sqrt((diff ** 2).mean()))
    assert r1["mean_predicted"] == pytest.approx(1.25) and r1["mean_measured"] == pytest.approx(meas.mean())
    assert (r1["in_interval"], r1["with_interval"]) == (1, 2)                # a inside, b (3.5 > 3.0) outside
    from scipy.stats import spearmanr
    assert r1["spearman"] == pytest.approx(spearmanr(pred, meas)[0]) and r1["mean_sd"] == pytest.approx(0.25)
    assert r1["best"]["result"] == "r2" and r1["best_so_far"]["result"] == "r2"
    # a one-value round: the difference only, no interval, no correlation
    assert r2["measured"] == 1 and r2["difference"] == pytest.approx(-0.6) and r2["mae"] is None
    assert r2["rmse"] is None and r2["spearman"] is None and r2["in_interval"] is None and r2["with_interval"] == 0
    assert r2["best"]["result"] == "r5" and r2["best_so_far"]["result"] == "r2"
    a = ev["all"]
    assert (a["proposed"], a["measured"], a["open"], a["not_measured"]) == (8, 5, 2, 1)
    assert (a["in_interval"], a["with_interval"]) == (1, 2)
    assert a["spearman"] is not None and a["best"]["result"] == "r2"
    # the result not proposed: counted, never in the numbers (r6 has the highest IP of all)
    assert ev["not_proposed"]["count"] == 1 and ev["not_proposed"]["results"][0]["result"] == "r6"
    assert [s["result"] for s in ev["samples"]] == ["r1", "r2", "r3", "r4", "r5"]
    assert ev["samples"][4]["difference"] == pytest.approx(-0.6) and ev["samples"][2]["predicted_lo"] is None
    text = " ".join(ev["sentences"])
    assert "Over 2 rounds, 5 of 8 proposals were measured" in text and "1 of 2 lay inside" in text
    assert "not proposed" in text and "improve" not in text and "rounds 1" not in text   # no course: too few rounds


def test_accelerators_spearman_threshold_and_the_course_sentence():
    c = campaign("accelerator")
    ev = campaigns.evaluation(c)
    assert ev["rounds"][0]["best"]["result"] == "r3" and ev["rounds"][1]["best_so_far"]["result"] == "r3"
    c["proposals"][3]["state"], c["proposals"][3]["result"] = "open", None              # round 1: 3 measured
    assert campaigns.evaluation(c)["rounds"][0]["spearman"] is None
    # three rounds with three measured values each: the course is described, as numbers
    props, res, rounds = [], [], []
    for k in (1, 2, 3):
        rounds.append({"round": k, "strategy": "balanced", "model": "gp"})
        for j in range(3):
            pid = f"p{k}{j}"
            props.append(P(pid, k, j + 1, 1.0, result=f"r{k}{j}"))
            res.append(R(f"r{k}{j}", 1.0 + (0.3 / k) * (1 if j % 2 else -1), pid, k))
    ev = campaigns.evaluation({"goal": "inhibitor", "proposals": props, "results": res, "rounds": rounds})
    s = " ".join(ev["sentences"])
    assert "The mean absolute error was 0.30, 0.15, 0.10 IP in rounds 1, 2, 3" in s and "improve" not in s


def test_placeholders_and_unmeasured_never_count():
    c = campaign()
    c["results"][0]["placeholder"] = True                    # a hand-edited flag: not a measured value
    ev = campaigns.evaluation(c)
    assert "r1" not in [s["result"] for s in ev["samples"]] and ev["all"]["measured"] == 4


def test_the_export_holds_only_measured_proposals(data, stub, tmp_path):
    stub.SD = {NEW1: 0.9, NEW2: 0.5, NEW3: 0.4}
    cid = new(data, settings={"model": "stub", "strategy": "exploration", "batch_size": 3, "similarity": 1})
    campaigns.rank(cid, data)
    with pytest.raises(campaigns.CampaignError, match="nothing to export"):
        campaigns.export_evaluation(cid, tmp_path / "e.csv")
    campaigns.add_result(cid, 70, "IE", proposal="p1-1")
    campaigns.add_result(cid, 20, "IE", smiles="CCCO")                       # not proposed
    campaigns.mark_not_measured(cid, "p1-3")
    files_ = campaigns.export_evaluation(cid, tmp_path / "e.csv")
    rows = pd.read_csv(files_[0], encoding="utf-8-sig")
    assert rows["proposal"].tolist() == ["p1-1"] and rows["IP"].notna().all()
    assert [c for c in rows.columns if c.startswith("predicted")] == ["predicted_IP", "predicted_sd",
                                                                     "predicted_sd_new", "predicted_lo", "predicted_hi"]
    assert len(files_) == 1                                                   # .csv: the chosen file only
    x = campaigns.export_evaluation(cid, tmp_path / "e.xlsx")
    sheets = pd.read_excel(x[0], sheet_name=None)
    assert set(sheets) == {"proposals", "rounds"}
    rounds = sheets["rounds"]
    assert rounds["round"].astype(str).tolist() == ["1", "all"] and rounds["open"].tolist()[0] == 1
    assert "evaluation" in campaigns.get(cid)


def test_new_proposals_store_their_interval(data):
    cid = new(data, settings={"model": "gp", "strategy": "exploration", "batch_size": 2})
    props = campaigns.rank(cid, data)["proposals"]
    for p in props:
        assert p["predicted_lo"] < p["predicted_IP"] < p["predicted_hi"]
        half = (p["predicted_hi"] - p["predicted_lo"]) / 2
        assert half > 1.6 * p["predicted_sd"]                                    # latent SD plus the noise


def test_the_export_route_takes_what(ds, d, stub, tmp_path):
    from fastapi.testclient import TestClient

    from excorr_workbench import routes_campaigns
    from excorr_workbench.server import create_app
    app = create_app(ds)
    app.dependency_overrides[routes_campaigns.data] = lambda: campaigns.Data(ds, d)
    c = TestClient(app, base_url="http://127.0.0.1")
    data_ = campaigns.Data(ds, d)
    cid = new(data_, settings={"model": "stub"})
    campaigns.rank(cid, data_)
    campaigns.add_result(cid, 50, "IE", proposal="p1-1")
    out = tmp_path / "ev.xlsx"
    H = {"X-ExCorr": "1"}
    assert c.post(f"/api/campaigns/{cid}/export", json={"path": str(out), "what": "evaluation"},
                  headers=H).status_code == 403
    files._CHOSEN.add(files._norm(str(out)))
    r = c.post(f"/api/campaigns/{cid}/export", json={"path": str(out), "what": "evaluation"}, headers=H)
    assert r.status_code == 200 and r.json()["files"] == [str(out)]
    assert c.post(f"/api/campaigns/{cid}/export", json={"path": str(out), "what": "x"}, headers=H).status_code == 400
