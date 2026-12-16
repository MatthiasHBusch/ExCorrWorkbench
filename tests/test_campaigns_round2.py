"""Second audit of the campaigns (points C1-C10): what the evaluation compares (the SD expected for a new measurement;
predictions from measured data only), results entered while a ranking runs, the map's late answers, the export of
the evaluation, hand-edited files, short batches and salt forms, no-op settings during a ranking, wording."""
import json
import math
import pathlib
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from excorr_workbench import campaigns
from test_campaigns import (NEW1, NEW2, NEW3, TARGET, Stub, data, d, ds, folders, new, rel_file,  # noqa: F401
                            stub)

WEB = pathlib.Path(__file__).resolve().parents[1] / "src" / "excorr_workbench" / "web"


def P(pid, rnd, rank, pred, sd=0.3, lo=None, hi=None, state="measured", result=None, **kw):
    return {"id": pid, "round": rnd, "rank": rank, "key": f"smiles:{pid}", "smiles": f"C{pid}", "name": pid,
            "cas": "", "predicted_IP": pred, "predicted_sd": sd, "predicted_lo": lo, "predicted_hi": hi,
            "score": 0.0, "strategy": "balanced", "state": state, "placeholder": state == "open", "result": result,
            **kw}


def R(rid, ip, proposal=None, rnd=1, at=None):
    return {"id": rid, "key": f"smiles:{proposal or rid}", "smiles": f"C{proposal or rid}", "name": rid, "cas": "",
            "proposal": proposal, "round": rnd, "IE": float(campaigns.scale.ie_of(ip)), "IP": float(ip),
            "transferred": None, "measured_at": at}


def slow_stub(monkeypatch):
    gate = threading.Event()
    orig = Stub.start

    def slow(self, q):
        gate.wait(20)
        return orig(self, q)
    monkeypatch.setattr(Stub, "start", slow)
    return gate


def wait(job):
    campaigns._JOBS[job["id"]].thread.join(60)
    return campaigns.job_info(job["id"])


# ------------------------------------------------------------------------------------------- C1
def test_C1_errors_are_compared_with_the_sd_of_a_new_measurement():
    props = [P("a", 1, 1, 1.0, 0.10, predicted_sd_new=0.30, prediction_from="measured"),
             P("b", 1, 2, 2.0, 0.20, 1.5, 2.5, prediction_from="measured", result="r2"),     # SD from the interval
             P("c", 1, 3, 0.5, 0.10, result="r3", prediction_from="measured")]               # neither: left out
    props[0]["result"] = "r1"
    res = [R("r1", 1.4, "a"), R("r2", 2.1, "b"), R("r3", 1.5, "c")]
    ev = campaigns.evaluation({"goal": "inhibitor", "proposals": props, "results": res,
                               "rounds": [{"round": 1, "strategy": "balanced", "model": "gp"}]})
    a = ev["all"]
    assert a["mean_sd"] == pytest.approx((0.1 + 0.2 + 0.1) / 3)                 # the model's SD, kept as such
    assert (a["with_sd_new"], a["without_sd_new"]) == (2, 1)
    assert a["mean_sd_new"] == pytest.approx((0.30 + 1.0 / (2 * 1.6448536269514722)) / 2)
    assert a["mae_sd_new"] == pytest.approx((0.4 + 0.1) / 2)                      # the same two proposals
    text = " ".join(ev["sentences"])
    assert "expected SD of a measurement (model uncertainty plus measurement scatter)" in text
    assert "1 proposal without a stored interval is left out" in text and "stated SD" not in text


def test_C1_a_gp_proposal_stores_the_sd_of_a_new_measurement(data):
    cid = new(data, settings={"model": "gp", "strategy": "exploration", "batch_size": 2})
    for p in campaigns.rank(cid, data)["proposals"]:
        assert p["predicted_sd_new"] > p["predicted_sd"]                           # latent SD plus the noise
        half = (p["predicted_hi"] - p["predicted_lo"]) / 2
        assert half / p["predicted_sd_new"] == pytest.approx(1.6448536, rel=1e-3)


# ------------------------------------------------------------------------------------------- C2
def test_C2_the_stored_prediction_comes_from_measured_data_only(data):
    cid = new(data, settings={"model": "gp", "strategy": "exploration", "batch_size": 3})
    r1 = campaigns.rank(cid, data)
    r2 = campaigns.rank(cid, data)                             # round 1 open: placeholders of round 2
    c = campaigns._read(cid)
    tr = campaigns.Training(c, data)
    base = tr.model("gp")
    pool = campaigns.read_pool(cid)
    q = campaigns.queries(c, pool, data.d).reset_index(drop=True)
    pos = {k: i for i, k in enumerate(pool["key"])}
    moved = 0
    for p in r1["proposals"] + r2["proposals"]:
        m, lat, noise = base.predict_parts(q.iloc[[pos[p["key"]]]])
        assert p["prediction_from"] == "measured"
        assert p["predicted_IP"] == pytest.approx(float(m[0]), abs=1e-9)
        assert p["predicted_sd"] == pytest.approx(float(lat[0]), abs=1e-9)
        assert p["predicted_sd_new"] == pytest.approx(math.hypot(float(lat[0]), float(noise[0])), abs=1e-9)
        assert p["rank_IP"] is not None and p["rank_sd"] is not None and p["score"] == pytest.approx(p["rank_sd"])
        moved += abs(p["rank_sd"] - p["predicted_sd"]) > 1e-9
    assert moved >= 1                                          # the ranking values did move with the placeholders


def test_C2_old_proposals_are_marked_with_placeholders():
    props = [P("a", 1, 1, 1.0, result="r1"), P("b", 1, 2, 2.0, result="r2"), P("c", 2, 1, 1.0, result="r3")]
    res = [R("r1", 1.2, "a"), R("r2", 2.2, "b"), R("r3", 1.1, "c", 2)]
    rounds = [{"round": 1, "model": "gp", "placeholders_open": 0}, {"round": 2, "model": "gp", "placeholders_open": 1}]
    ev = campaigns.evaluation({"goal": "inhibitor", "proposals": props, "results": res, "rounds": rounds})
    assert [s["prediction_from"] for s in ev["samples"]] == ["measured data only", "with placeholders",
                                                             "with placeholders"]
    assert ev["all"]["with_placeholders"] == 2
    assert any("2 of the measured proposals were stored before" in t and "with placeholders" in t
               for t in ev["sentences"])


# ------------------------------------------------------------------------------------------- C3
def test_C3_a_result_entered_during_the_ranking_is_not_proposed(data, stub, monkeypatch):
    cid = new(data, settings={"model": "stub", "strategy": "exploitation", "batch_size": 2, "similarity": 1})
    Stub.MEAN = {NEW1: 3.0, NEW2: 2.0, NEW3: 1.0, "CCO": 0.0}
    gate = slow_stub(monkeypatch)
    j = campaigns.start_rank(cid, data)
    time.sleep(0.2)
    campaigns.add_result(cid, 40, "IE", smiles=NEW1)                       # the best candidate, measured meanwhile
    gate.set()
    info = wait(j)
    assert info["state"] == "done", info
    c = campaigns._read(cid)
    opened = [p["smiles"] for p in c["proposals"] if p["state"] == "open"]
    assert NEW1 not in opened and opened == [NEW2]
    rd = c["rounds"][-1]
    assert len(rd["dropped"]) == 1 and "result was entered" in rd["dropped"][0]["reason"]
    assert "1 pick was dropped" in info["result"]["message"]


# ------------------------------------------------------------------------------------------- C6
NODE_HARNESS = r"""
var fs = require("fs"), src = fs.readFileSync(process.argv[2], "utf8");
function grab(name) {
  var i = src.indexOf("function " + name + "("), j = src.indexOf("{", i), depth = 0, k;
  for (k = j; k < src.length; k++) { if (src[k] === "{") depth++; else if (src[k] === "}" && --depth === 0) break; }
  return src.slice(i, k + 1);
}
var C = { id: "c1", settings: { map: { layout: "umap" } } }, mapTimer = null, mapStatic = null, mapSeq = 0, mapData = null;
var pending = [];
var EXR = { api: function (url) { return new Promise(function (res) { pending.push({ url: url, res: res }); }); } };
function base() { return "campaigns/c1"; }
var note = { textContent: "" };
var document = { getElementById: function () { return note; } };
function renderLegend() {}
function drawMap() {}
eval(grab("loadMap"));
function tick() { return new Promise(function (r) { setTimeout(r, 0); }); }
function pt(k, x) { return { key: k, layers: ["pool"], x: x, y: x }; }
(async function () {
  loadMap();
  pending[0].res({ ready: true, layout: "umap", static: true, static_version: "vU", points: [pt("k1", 1)], used: [],
    background: { keys: [], x: [], y: [] }, pending: 1 });
  await tick();
  loadMap();                                      // a later UMAP call (placing more), still running
  var late = pending[1];
  C.settings.map.layout = "pca";                  // the user switches to PCA
  loadMap();
  var pca = pending[pending.length - 1];
  pca.res({ ready: true, layout: "pca", static: true, static_version: "vP", points: [pt("k1", 5)], used: [],
    background: { keys: [], x: [], y: [] }, pending: 0 });
  await tick();
  late.res({ ready: true, layout: "umap", static: false, static_version: "vU", points: [], used: [],
    placed_now: [{ key: "k1", x: 99, y: 99 }], pending: 0 });
  await tick();
  clearTimeout(mapTimer);
  console.log(JSON.stringify({ x: mapStatic.pool[0].x, version: mapStatic.version }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_C6_a_late_map_answer_of_another_layout_is_not_applied(tmp_path):
    h = tmp_path / "harness.js"
    h.write_text(NODE_HARNESS, encoding="utf-8")
    out = subprocess.run(["node", str(h), str(WEB / "al.js")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == {"x": 5, "version": "vP"}


# ------------------------------------------------------------------------------------------- C7
def test_C7_the_csv_export_writes_the_chosen_file_only(data, stub, tmp_path):
    cid = new(data, settings={"model": "stub"})
    campaigns.rank(cid, data)
    campaigns.add_result(cid, 50, "IE", proposal="p1-1")
    out = tmp_path / "export"
    out.mkdir()
    other = out / "e_rounds.csv"
    other.write_text("keep me", encoding="utf-8")
    files_ = campaigns.export_evaluation(cid, out / "e.csv")
    assert files_ == [out / "e.csv"] and other.read_text(encoding="utf-8") == "keep me"
    assert sorted(x.name for x in out.iterdir()) == ["e.csv", "e_rounds.csv"]


# ------------------------------------------------------------------------------------------- C8
def test_C8_hand_edited_nested_fields_make_the_file_damaged(data, stub):
    cid = new(data, settings={"model": "stub", "batch_size": 2})
    campaigns.rank(cid, data)
    campaigns.add_result(cid, 50, "IE", proposal="p1-1")
    p = campaigns.folder(cid) / "campaign.json"
    good = json.loads(p.read_text(encoding="utf-8"))

    def mod(f):
        g = json.loads(json.dumps(good))
        f(g)
        return g
    cases = [mod(lambda g: g["proposals"][0].update(result={})),
             mod(lambda g: g["proposals"][0].update(rank="x")),
             mod(lambda g: g["proposals"][0].update(round=True)),
             mod(lambda g: g["results"][0].update(round="x")),
             mod(lambda g: g["results"][0].update(name=["x"])),
             mod(lambda g: g["results"][0].update(proposal=5)),
             mod(lambda g: g["results"].append(dict(g["results"][0]))),
             mod(lambda g: g.update(next_result=1))]
    for obj in cases:
        p.write_text(json.dumps(obj), encoding="utf-8")
        with pytest.raises(campaigns.Damaged):
            campaigns.get(cid)
        with pytest.raises(campaigns.Damaged):
            campaigns.add_result(cid, 30, "IE", smiles="CCO")
        assert [x["id"] for x in campaigns.list_campaigns()["damaged"]] == [cid]
    p.write_text(json.dumps(good), encoding="utf-8")
    assert campaigns.get(cid)["id"] == cid


# ------------------------------------------------------------------------------------------- C9
ACID = "OC(=O)c1ccc(cc1)CCCCCC"
SALT = "[Na+].[O-]C(=O)c1ccc(cc1)CCCCCC"
ESTER = "COC(=O)c1ccc(cc1)CCCCCC"
FAR = "OCCOCCOCCO"


@pytest.mark.parametrize("strategy", ["balanced", "exploration"])
def test_C9_a_salt_and_its_acid_are_one_structure(data, stub, strategy):
    cid = new(data, pool_smiles=(ACID, SALT, ESTER, FAR),
              settings={"model": "stub", "batch_size": 3, "strategy": strategy, "skip_measured": False})
    Stub.MEAN = {ACID: 3.0, SALT: 2.9, ESTER: 2.8, FAR: 0.0}
    Stub.SD = {ACID: 0.5, SALT: 0.49, ESTER: 0.48, FAR: 0.1}
    r = campaigns.rank(cid, data)
    got = [p["smiles"] for p in r["proposals"]]
    assert ACID in got and SALT not in got and len(got) == 3
    assert "1 with the same parent structure as a pick of this batch" in r["message"]
    assert campaigns.get(cid)["rounds"][-1]["skipped"]["same_structure"] == 1
    # the open proposal of the acid blocks its salt form in the next round (the only candidate left)
    with pytest.raises(campaigns.CampaignError, match="1 candidate with the same parent structure as an open proposal"):
        campaigns.rank(cid, data)


def test_C9_a_short_batch_says_why(data, stub):
    homolog = ["C" * n + "N" for n in range(8, 20)]
    cid = new(data, pool_smiles=homolog, settings={"model": "stub", "batch_size": 5, "strategy": "exploitation",
                                                    "similarity": 0.7, "skip_measured": False})
    Stub.MEAN = {s: 1 + i / 10 for i, s in enumerate(homolog)}
    r = campaigns.rank(cid, data)
    n = len(r["proposals"])
    assert n < 5 and f"{n} proposal" in r["message"] and "of 5 asked" in r["message"]
    assert "shorter than asked" in r["message"] and "(Tanimoto) to a pick" in r["message"]
    rd = campaigns.get(cid)["rounds"][-1]
    assert rd["skipped"]["similar"] > 0 and rd["proposed"] == n
    assert "shorter than asked" in (WEB / "al.js").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------- C10
def test_C10_no_op_settings_pass_and_restore_refresh_wait_during_a_ranking(data, stub, monkeypatch):
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    campaigns.update(cid, name="before")
    gate = slow_stub(monkeypatch)
    j = campaigns.start_rank(cid, data)
    time.sleep(0.2)
    try:
        campaigns.update(cid, settings={"strategy": "balanced", "k": 1, "batch_size": 1})   # the same values
        campaigns.update(cid, goal="inhibitor", target=dict(TARGET))
        with pytest.raises(campaigns.Busy):
            campaigns.update(cid, settings={"strategy": "exploration"})
        with pytest.raises(campaigns.Busy):
            campaigns.restore(cid)
        with pytest.raises(campaigns.Busy):
            campaigns.refresh_measured(cid, data)
    finally:
        gate.set()
    assert wait(j)["state"] == "done"


def test_C10_wording_and_measured_after_a_later_round():
    props = [P("a", 1, 1, 1.0, result="r1")]
    ev = campaigns.evaluation({"goal": "inhibitor", "proposals": props, "results": [R("r1", 1.001, "a")],
                               "rounds": [{"round": 1}]})
    s = ev["sentences"][0]
    assert "1 of 1 proposal was measured" in s and "0.00 IP" not in s and "equal to the prediction" in s
    props = [P("a", 1, 1, 1.0, result="r1"), P("b", 2, 1, 1.0, result="r2")]
    rounds = [{"round": 1, "created_at": "2026-12-01T10:00:00+01:00"},
              {"round": 2, "created_at": "2026-12-02T10:00:00+01:00"},
              {"round": 3, "created_at": "2026-12-05T10:00:00+01:00"}]
    res = [R("r1", 1.2, "a", at="2026-12-03T09:00:00+01:00"), R("r2", 1.1, "b", 2, at="2026-12-02T11:00:00+01:00")]
    ev = campaigns.evaluation({"goal": "inhibitor", "proposals": props, "results": res, "rounds": rounds})
    assert [(x["round"], x["measured_after_round"]) for x in ev["samples"]] == [(1, 2), (2, None)]


def test_C10_typed_text_and_the_correct_editor_survive_a_redraw_in_the_page():
    js = (WEB / "al.js").read_text(encoding="utf-8")
    assert 'FREE_IDS = ["r-smi", "r-name", "r-val", "r-sc"]' in js and "draft[fid]" in js
    assert "function openEditor(" in js and "if (editing) {" in js
    assert "measured after round" in js and "score at the pick" in js
