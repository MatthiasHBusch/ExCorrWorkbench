"""Points of a third review: a value an agent corrected keeps its mark when it is added to your data; a pool
table that cannot be written after the round was stored does not undo the round; a measured salt keeps its acid out
of the batch (the parent structure), before and during a job; the exports say who entered and who changed a value.
(The mailer's stop is tested in test_mailer.py, the agent's file question in test_agent.py.)"""
import os
import threading

import pandas as pd

from excorr_workbench import campaigns, own
from test_campaigns import (Stub, d, data, ds, folders, new, rel_file, stub)  # noqa: F401

ACID = "CCCCCCCCCCCCCCCC(=O)O"
SALT = "CCCCCCCCCCCCCCCC(=O)[O-].[Na+]"


# ============================================================================================== an agent's correction is marked
def test_a_value_the_agent_corrected_is_marked_in_your_data(data, stub):
    """The user enters 50 %, an agent corrects it to 51 %, the user transfers: the sample and the import say so."""
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    campaigns.add_result(cid, 50, "IE", smiles="CCN")
    campaigns.edit_result(cid, "r1", 51, "IE", by="agent")
    campaigns.transfer(cid, data)
    s = own.samples()
    b = own.batches()[0]
    assert float(s["IE"].iloc[0]) == 51.0 and "value corrected by an agent" in s["messages"].iloc[0]
    assert b["by"] == "user" and b["by_agent"] == 1 and "1 of these 1 values were corrected by an agent" in b["note"]


def test_an_agent_correction_stays_marked_after_a_user_correction(data, stub):
    """The last change is the user's, an earlier one the agent's (history): still marked; entered and corrected by
    an agent: both said; a value only the user touched: no mark."""
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    campaigns.add_result(cid, 50, "IE", smiles="CCN")                      # r1: user, agent, user
    campaigns.edit_result(cid, "r1", 51, "IE", by="agent")
    campaigns.edit_result(cid, "r1", 52, "IE")
    campaigns.add_result(cid, 60, "IE", smiles="CCCN", by="agent")         # r2: agent, agent
    campaigns.edit_result(cid, "r2", 61, "IE", by="agent")
    campaigns.add_result(cid, 70, "IE", smiles="CCCCN")                    # r3: user only
    campaigns.edit_result(cid, "r3", 71, "IE")
    c = campaigns._read(cid)
    assert c["results"][0]["changed_by"] == "user"
    notes = [campaigns._agent_note(r) for r in c["results"]]
    assert notes == ["value corrected by an agent", "value entered and corrected by an agent", ""]
    campaigns.transfer(cid, data)
    s = own.samples().sort_values("IE")
    msgs = s["messages"].astype(str).tolist()
    assert "value corrected by an agent" in msgs[0] and "entered and corrected" in msgs[1] and "agent" not in msgs[2]
    b = own.batches()[0]
    assert b["by_agent"] == 2 and "2 of these 3 values were entered or corrected by an agent" in b["note"]


# ============================================================================================== a pool table that cannot be written
def test_a_pool_write_failure_after_the_round_is_stored(data, stub, monkeypatch):
    """campaign.json is written, then pool.parquet cannot be: the job is done, the round stays, the message says
    that the pool table keeps the earlier ranking; the pool table and a later ranking still work."""
    cid = new(data, settings={"model": "stub", "batch_size": 1})
    before = campaigns.read_pool(cid)
    real = os.replace

    def flaky(src, dst):
        if str(dst).endswith("pool.parquet"):
            raise PermissionError(13, "locked by another program")
        return real(src, dst)
    monkeypatch.setattr(campaigns.os, "replace", flaky)
    monkeypatch.setattr(campaigns.time, "sleep", lambda s: None)            # _retry's pauses
    job = campaigns.start_rank(cid, data)
    campaigns._JOBS[job["id"]].thread.join(60)
    info = campaigns.job_info(job["id"])
    monkeypatch.setattr(campaigns.os, "replace", real)
    c = campaigns._read(cid)
    assert info["state"] == "done", info
    msg = info["result"]["message"]
    assert "The round is stored" in msg and "pool table could not be updated" in msg and "nothing was changed" not in msg
    assert len(c["rounds"]) == 1 and len(c["proposals"]) == 1
    pool = campaigns.read_pool(cid)                                          # the earlier ranking: none
    assert pool["rank"].isna().all() and pool["ranked_round"].isna().all()
    pd.testing.assert_frame_equal(pool, before)
    page = campaigns.pool_page(cid)
    assert page["total"] == len(before)
    assert campaigns.view(c)
    r = campaigns.rank(cid, data)                                            # the next round works and writes the pool
    assert r["round"] == 2 and "could not be updated" not in r["message"]
    assert campaigns.read_pool(cid)["ranked_round"].dropna().unique().tolist() == [2]


# ============================================================================================== the parent structure of a result
def test_a_measured_salt_keeps_its_acid_out_of_the_batch(data, stub):
    """Before a job: a result for the sodium salt stops its acid (same parent structure), counted in `skipped`; the
    result is not linked to the acid's open proposal (the exact structure only)."""
    cid = new(data, pool_smiles=(ACID, SALT, "CCO"), settings={"model": "stub", "batch_size": 2,
                                                                "strategy": "exploitation"})
    Stub.MEAN = {ACID: 2.0, SALT: 1.5, "CCO": 0.1}
    campaigns.add_result(cid, 80, "IE", smiles=SALT)
    r = campaigns.rank(cid, data)
    c = campaigns._read(cid)
    assert [p["smiles"] for p in c["proposals"]] == ["CCO"]
    assert c["rounds"][-1]["skipped"]["result"] == 1 and r["skipped"]["result"] == 1
    assert "1 candidate with the same parent structure as a result" in r["message"]
    assert c["results"][0]["proposal"] is None


def test_the_link_of_a_result_stays_on_the_exact_structure(data, stub):
    """An open proposal of the acid; the salt's value is entered: it is not the acid's measurement."""
    cid = new(data, pool_smiles=(ACID, SALT, "CCO"), settings={"model": "stub", "batch_size": 1,
                                                                "strategy": "exploitation"})
    Stub.MEAN = {ACID: 2.0, SALT: 1.5, "CCO": 0.1}
    campaigns.rank(cid, data)
    c = campaigns._read(cid)
    assert [p["smiles"] for p in c["proposals"]] == [ACID]
    campaigns.add_result(cid, 80, "IE", smiles=SALT)
    c = campaigns._read(cid)
    assert c["results"][0]["proposal"] is None and c["proposals"][0]["state"] == "open"
    campaigns.add_result(cid, 70, "IE", smiles=ACID)
    c = campaigns._read(cid)
    assert c["results"][1]["proposal"] == c["proposals"][0]["id"] and c["proposals"][0]["state"] == "measured"


def test_a_salt_measured_during_the_job_drops_its_acid(data, stub, monkeypatch):
    """A result for the sodium salt of a pick, entered while the batch is built: the pick (the acid) is dropped."""
    cid = new(data, pool_smiles=(ACID, SALT, "CCO"), settings={"model": "stub", "batch_size": 1,
                                                                "strategy": "exploitation"})
    Stub.MEAN = {ACID: 2.0, SALT: 1.5, "CCO": 0.1}
    gate, started = threading.Event(), threading.Event()
    orig = Stub.start

    def slow(self, q):
        started.set()
        gate.wait(20)
        return orig(self, q)
    monkeypatch.setattr(Stub, "start", slow)
    job = campaigns.start_rank(cid, data)
    assert started.wait(20)
    campaigns.add_result(cid, 80, "IE", smiles=SALT)
    gate.set()
    campaigns._JOBS[job["id"]].thread.join(60)
    info = campaigns.job_info(job["id"])
    c = campaigns._read(cid)
    assert info["state"] == "failed" and "Every pick of this batch" in info["error"]     # the only pick: dropped
    assert c["proposals"] == [] and c["rounds"] == []


def test_a_salt_measured_during_a_longer_job_drops_only_its_acid(data, stub, monkeypatch):
    cid = new(data, pool_smiles=(ACID, SALT, "CCO"), settings={"model": "stub", "batch_size": 2,
                                                                "strategy": "exploitation"})
    Stub.MEAN = {ACID: 2.0, SALT: 1.5, "CCO": 0.1}
    gate, started = threading.Event(), threading.Event()
    orig = Stub.start

    def slow(self, q):
        started.set()
        gate.wait(20)
        return orig(self, q)
    monkeypatch.setattr(Stub, "start", slow)
    job = campaigns.start_rank(cid, data)
    assert started.wait(20)
    campaigns.add_result(cid, 80, "IE", smiles=SALT)
    gate.set()
    campaigns._JOBS[job["id"]].thread.join(60)
    info = campaigns.job_info(job["id"])
    c = campaigns._read(cid)
    assert info["state"] == "done", info
    assert [p["smiles"] for p in c["proposals"]] == ["CCO"]
    dropped = c["rounds"][-1]["dropped"]
    assert [x["smiles"] for x in dropped] == [ACID] and "same parent structure" in dropped[0]["reason"]


# ============================================================================================== who entered, who changed
def test_the_exports_say_who_entered_and_who_changed(data, stub, tmp_path):
    cid = new(data, settings={"model": "stub", "batch_size": 3, "strategy": "exploitation"})
    Stub.MEAN = {"CCCCCCCCCCCCCCCCN": 2.0, "CCCCCCCCCCCCCCCCCN": 1.5, "CCO": 1.0}
    campaigns.rank(cid, data)
    ps = campaigns._read(cid)["proposals"]
    campaigns.add_result(cid, 50, "IE", proposal=ps[0]["id"])                     # user, then agent
    campaigns.edit_result(cid, "r1", 51, "IE", by="agent")
    campaigns.add_result(cid, 60, "IE", proposal=ps[1]["id"], by="agent")         # agent, then user
    campaigns.edit_result(cid, "r2", 61, "IE")
    campaigns.add_result(cid, 70, "IE", proposal=ps[2]["id"])                     # user only
    out = campaigns.export(cid, tmp_path / "results.csv")
    first = pd.read_csv(out, encoding="utf-8-sig", keep_default_na=False)
    campaigns.edit_result(cid, "r1", 52, "IE")                                    # r1: user, agent, user again
    assert campaigns._read(cid)["results"][0]["changed_by"] == "user"             # the last change is the user's,
    again = pd.read_csv(campaigns.export(cid, tmp_path / "again.csv"), encoding="utf-8-sig", keep_default_na=False)
    assert again[["entered_by", "changed_by"]].values.tolist() == first[["entered_by", "changed_by"]].values.tolist()
    campaigns.edit_result(cid, "r1", 51, "IE")                                    # and the agent's stays said
    out = campaigns.export(cid, tmp_path / "results.csv")
    df = pd.read_csv(out, encoding="utf-8-sig", keep_default_na=False)
    assert list(df.columns) == campaigns.EXPORT_COLS
    assert df[["result", "entered_by", "changed_by"]].values.tolist() == [["r1", "", "agent"], ["r2", "agent", ""],
                                                                          ["r3", "", ""]]
    files_ = campaigns.export_evaluation(cid, tmp_path / "evaluation.csv")
    ev = pd.read_csv(files_[0], encoding="utf-8-sig", keep_default_na=False)
    assert list(ev.columns) == campaigns.EVAL_COLS
    got = {r["result"]: (r["entered_by"], r["changed_by"]) for r in ev.to_dict("records")}
    assert got == {"r1": ("", "agent"), "r2": ("agent", ""), "r3": ("", "")}
    files_ = campaigns.export_evaluation(cid, tmp_path / "evaluation.xlsx")
    x = pd.read_excel(files_[0], sheet_name=0, keep_default_na=False)
    assert {r["result"]: (r["entered_by"], r["changed_by"]) for r in x.to_dict("records")} == got
