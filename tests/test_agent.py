"""The agent beside the user (stage 4): the level (set only without the agent header), the rule of every route at every
level, the page sessions and their commands, the rule for files, the activity list, the marks in the data, every MCP
tool of agent_tools.py against the app in-process (FastAPI's TestClient), and one campaign led through the tools from
its creation to the transfer at level run, refused at the right steps at the lower levels."""
import json
import re
import threading
import time

import pytest
from fastapi.testclient import TestClient

from excorr_workbench import agent, agent_tools, campaigns, config, files, mcp_server, own, routes_campaigns, \
    routes_map, server
from excorr_workbench.data import Dataset
from excorr_workbench.mcp_server import Tools, Workbench
from excorr_workbench.modeling import rows
from test_campaigns import NEW1, NEW2, TARGET, Stub, release_table

H = {"X-ExCorr": "1"}                                       # the page
AG = {"X-ExCorr": "1", "X-ExCorr-Agent": "1", "X-ExCorr-Agent-Tool": "test"}      # the agent
NOWHERE = "http://127.0.0.1:9"
CID = "20000101-000000-abcdef"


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


@pytest.fixture(autouse=True)
def folders(config_dir, monkeypatch):
    monkeypatch.setitem(campaigns.RANKERS, "stub", Stub)
    Stub.MEAN, Stub.SD, Stub.NEIGH, Stub.seen = {NEW1: 1.0, NEW2: 0.5}, {}, {}, []
    yield config_dir
    files._CHOSEN.clear()
    campaigns._QCACHE.clear()
    for j in list(campaigns._JOBS.values()):
        j.cancel.set()
        if j.thread:
            j.thread.join(30)
    campaigns._JOBS.clear()


class FakeMap:
    """The map without its layout: nothing is computed."""
    layout = None
    placed = None

    def status(self):
        return {"state": "computing", "message": "the map is being prepared"}

    def retry(self):
        pass


class FakeService:
    """The prediction service without models: one model (knn) is ready; prepare is recorded."""

    def __init__(self, ds, d):
        self.ds, self.d, self.spec = ds, d, None
        self.prepared = []
        self.use_own, self.own_factor = False, 3.0

    def training_status(self, sn=None):
        return {"use_own": self.use_own, "own_factor": self.own_factor, "stale": False, "refit_seconds": None}

    def status(self):
        return {"build": "test", "ready_models": ["knn"], "calibrated": True, "preparing": bool(self.prepared),
                "steps": [], "models": [{"name": "knn", "ready": True}], "default_models": ["knn"],
                "training": self.training_status()}

    def prepare(self, names=None):
        self.prepared.append(list(names or []))
        return self.status()

    def ready(self, names):
        return all(n == "knn" for n in names)

    def unavailable(self, names):
        return {n: None for n in names if n != "knn"}

    def predict(self, items, names):
        if not items:
            raise ValueError("No compound given.")
        return {"records": [{"input": it, "prediction": 1.0} for it in items], "models": names,
                "not_available": [n for n in names if n != "knn"]}

    def training_changed(self):
        from excorr_workbench import training
        s = training.settings()
        self.use_own, self.own_factor = s["use_own"], s["own_factor"]

    def options(self):
        return {"ready": True}

    def check(self, items):
        return {"items": items}

    def known_metals(self):
        return {"Fe", "Cu"}

    def close(self):
        pass


@pytest.fixture()
def app(ds, d):
    a = server.create_app(ds)
    a.state.prediction = FakeService(ds, d)
    a.dependency_overrides[routes_campaigns.data] = lambda: campaigns.Data(ds, d)
    a.dependency_overrides[routes_map.map_data] = lambda: FakeMap()
    a.dependency_overrides[routes_campaigns._map_data] = lambda: FakeMap()
    return a


@pytest.fixture()
def c(app):
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture()
def t(c, ds):
    """The app tools of the MCP server, talking to the app in-process."""
    wb = Workbench(dataset=ds, web_url=NOWHERE)
    wb.app = agent_tools.ClientApp(c)
    return Tools(wb).app


def set_level(c, level):
    r = c.post("/api/agent/level", json={"level": level}, headers=H)
    assert r.status_code == 200 and r.json()["level"] == level


def refused(r) -> dict | None:
    """The refusal of an agent request, else None."""
    if r.status_code != 403:
        return None
    detail = r.json().get("detail")
    return detail if isinstance(detail, dict) and detail.get("refused") else None


class FakePage(threading.Thread):
    """A page as agent.js is to the server: polls (without the agent header), checks each command against the level
    it shows, applies it to its state and answers. `shows`: a level the page shows instead of the server's (a page
    that has not polled since the user lowered the level)."""

    def __init__(self, c, page="data", state=None, shows=None):
        super().__init__(daemon=True)
        self.c, self.page, self.state, self.shows = c, page, dict(state or {}), shows
        self.sid, self.notes, self.got = None, [], []
        self.halt = threading.Event()

    def run(self):
        while not self.halt.is_set():
            r = self.c.post("/api/agent/sessions/poll", headers=H, json={
                "sid": self.sid, "page": self.page, "title": "test page", "state": self.state,
                "words": f"{self.page}: {json.dumps(self.state, sort_keys=True)}", "focused": True, "visible": True,
                "used": time.time() * 1000}).json()
            self.sid = r["sid"]
            for cmd in r["commands"]:
                self.got.append(cmd)
                level = self.shows or r["level"]
                body = {"cid": cmd["cid"], "page": self.page}
                if agent.rank(level) < agent.rank(cmd["needs"]):
                    body.update(done=False, message=f"Refused by the page: it shows {level}.", refused=["the level"])
                elif cmd["kind"] == "note":
                    self.notes.append(cmd["text"])
                    body.update(done=True, applied=["note"])
                else:
                    if cmd["kind"] == "open":
                        self.page, self.state = cmd["page"], {}
                    self.state.update(cmd["state"])
                    body.update(done=True, applied=sorted(cmd["state"]), page=self.page, state=self.state)
                self.c.post("/api/agent/sessions/result", headers=H, json=body)
            time.sleep(0.03)

    def stop(self):
        self.halt.set()
        self.join(5)


@pytest.fixture()
def page(c):
    pages = []

    def make(**kw):
        p = FakePage(c, **kw)
        p.start()
        for _ in range(200):
            if p.sid:
                break
            time.sleep(0.01)
        pages.append(p)
        return p
    yield make
    for p in pages:
        p.stop()


# ============================================================================================== the level
def test_the_level_is_set_by_the_page_only(c, app):
    r = c.get("/api/agent/level").json()
    assert r["level"] == agent.DEFAULT == "steer" and [x["key"] for x in r["levels"]] == list(agent.LEVELS)
    assert all(x["text"] for x in r["levels"])
    bad = c.post("/api/agent/level", json={"level": "run"}, headers=AG)
    assert refused(bad) and refused(bad)["needs"] == agent.NEVER and agent.level() == "steer"
    assert c.post("/api/agent/level", json={"level": "run"}).status_code == 403            # no X-ExCorr at all
    assert c.post("/api/agent/level", json={"level": "all"}, headers=H).status_code == 400
    set_level(c, "edit")
    assert config.load()["agent_level"] == "edit" and agent.level() == "edit"
    assert c.get("/api/agent/level", headers=AG).json()["level"] == "edit"               # agents may read it
    entries = c.get("/api/agent/activity", headers=H).json()["entries"]
    assert [e["outcome"] for e in entries] == ["done", "refused"] and entries[1]["text"].startswith("Refused")


def test_every_route_has_a_rule():
    seen = {(m, r.path) for router in server.ROUTERS for r in router.routes for m in r.methods}
    assert seen == set(agent.ROUTES), (sorted(seen - set(agent.ROUTES)), sorted(set(agent.ROUTES) - seen))
    assert all(r.level in agent.LEVELS + (agent.ANY, agent.NEVER) and r.what for r in agent.ROUTES.values())
    for key in [("POST", "/api/own/send/open"), ("POST", "/api/own/send/prepare"), ("POST", "/api/files/dialog"),
                ("POST", "/api/agent/level"), ("POST", "/api/quit"), ("POST", "/api/own/export"),
                ("POST", "/api/own/read"), ("POST", "/api/data")]:
        assert agent.ROUTES[key].level == agent.NEVER, key


def _url(path):
    return re.sub(r"\{(\w+)(?::\w+)?\}", lambda m: CID if m.group(1) == "cid" else "x", path)


def test_the_level_matrix(c, app):
    """Every route at every level: refused exactly when it needs more than the level (or never for agents), with the
    level it needs, the current level and the hint to ask the user; allowed requests are sent a body of the wrong
    shape, so that they answer 422 (or 404 for the campaign that does not exist) without doing anything."""
    n = 0
    for level in agent.LEVELS:
        set_level(c, level)
        for (method, path), rule in agent.ROUTES.items():
            r = c.request(method, _url(path), headers={**AG, "Content-Type": "application/json"},
                          content=b'"x"' if method == "POST" else None)
            want = rule.level == agent.NEVER or (rule.level in agent.LEVELS and agent.rank(level) < agent.rank(rule.level))
            got = refused(r)
            assert bool(got) == want, (level, method, path, r.status_code, r.text[:200])
            if got and rule.level != agent.NEVER:
                assert (got["needs"], got["level"], got["what"]) == (rule.level, level, rule.what)
                assert "Nothing was changed" in got["message"] and "Only the user can change the level" in got["message"]
            elif got:
                assert "not open to agents at any level" in got["message"]
            n += 1
    assert n == len(agent.LEVELS) * len(agent.ROUTES)
    assert campaigns.list_campaigns()["campaigns"] == [] and len(own.samples()) == 0
    act = c.get("/api/agent/activity", headers=H).json()
    assert act["seq"] == n and len(act["entries"]) == agent.ACTIVITY_MAX           # the newest 200 are kept


def test_without_the_header_nothing_changes(c):
    """The pages (no agent header) work at every level, also off, and are not listed."""
    set_level(c, "off")
    r = c.post("/api/campaigns", json={"name": "by hand", "target": TARGET}, headers=H)
    assert r.status_code == 200 and "log" not in campaigns._read(r.json()["id"])
    assert c.get("/api/own/batches").status_code == 200
    assert c.get("/api/agent/activity", headers=H).json()["entries"] == []
    assert refused(c.get("/api/campaigns", headers=AG))["level"] == "off"


# ============================================================================================== page sessions
def test_sessions_register_publish_and_expire(c, app, page):
    st = c.get("/api/agent/state", headers=AG).json()
    assert st["pages"] == [] and st["address"] == "http://127.0.0.1/"
    p = page(page="al", state={"campaign": None})
    q = page(page="data", state={"filters": {"df": "on"}})
    pages = c.get("/api/agent/state", headers=AG).json()["pages"]
    assert {x["page"] for x in pages} == {"al", "data"} and sum(x["default"] for x in pages) == 1
    assert next(x for x in pages if x["page"] == "data")["state"] == {"filters": {"df": "on"}}
    set_level(c, "off")
    off = c.get("/api/agent/state", headers=AG).json()
    assert off["refused"] and "pages" not in off and "switched the agent off" in off["message"]
    set_level(c, "look")
    for x in (p, q):
        x.stop()
    app.state.agent.sessions.ttl = 0.2
    time.sleep(0.3)
    assert c.get("/api/agent/state", headers=AG).json()["pages"] == []
    # a page's own requests are never the agent's
    assert refused(c.post("/api/agent/sessions/poll", json={"page": "data"}, headers=AG))
    assert refused(c.post("/api/agent/sessions/result", json={"cid": "x"}, headers=AG))


def test_commands_end_in_the_page_state(c, page):
    """Steering at API level: the command reaches the page, the page applies it and answers, and what the page
    publishes then is what the agent asked for."""
    r = c.post("/api/agent/command", json={"kind": "apply", "state": {"filters": {"df": "on"}}}, headers=AG).json()
    assert r["done"] is False and r["no_page"] and "http://127.0.0.1/" in r["message"]
    p = page(page="data", state={"filters": {}})
    want = {"filters": {"df": "on", "facets": {"BaseMaterial": ["Mg"]}}, "select": "S001-01"}
    r = c.post("/api/agent/command", json={"kind": "apply", "state": want}, headers=AG).json()
    assert r["done"] and r["applied"] == ["filters", "select"] and r["state"] == want and r["session"] == p.sid
    st = c.get("/api/agent/state", headers=AG).json()["pages"][0]
    assert st["state"] == want and st["page"] == "data"
    r = c.post("/api/agent/command", json={"kind": "open", "page": "Active learning",
                                           "state": {"campaign": CID, "section": "pool"}}, headers=AG).json()
    assert r["done"] and r["page"] == "al" and p.page == "al" and p.state == {"campaign": CID, "section": "pool"}
    assert p.got[-1]["file"] == "al.html" and p.got[-1]["needs"] == "steer"
    r = c.post("/api/agent/command", json={"kind": "note", "text": "  Look at   the pool.  "}, headers=AG).json()
    assert r["done"] and p.notes == ["Look at the pool."]
    assert c.post("/api/agent/command", json={"kind": "open", "page": "nowhere"}, headers=AG).status_code == 400
    assert c.post("/api/agent/command", json={"kind": "note", "text": "x" * 501}, headers=AG).status_code == 422
    # below steer the server refuses and the page gets nothing
    set_level(c, "look")
    n = len(p.got)
    assert refused(c.post("/api/agent/command", json={"kind": "note", "text": "hi"}, headers=AG))
    time.sleep(0.1)
    assert len(p.got) == n
    texts = [e["text"] for e in c.get("/api/agent/activity", headers=H).json()["entries"]]
    assert any("opened the page Active learning" in x for x in texts) and any("no page" in x for x in texts)


def test_the_page_checks_the_level_again(c, page):
    p = page(page="data", shows="look")
    r = c.post("/api/agent/command", json={"kind": "apply", "state": {"sort": "IE"}}, headers=AG).json()
    assert r["done"] is False and "Refused by the page" in r["message"] and p.state == {}
    entry = c.get("/api/agent/activity", headers=H).json()["entries"][0]
    assert entry["outcome"] == "refused by the page"


def test_a_page_that_does_not_answer(c, app, page):
    app.state.agent.sessions.poll("quiet", "map", "a tab in the background")
    r = c.post("/api/agent/command", json={"kind": "note", "text": "hi", "session": "quiet", "wait": 0.5},
               headers=AG).json()
    assert r["done"] is False and r["pending"] and r["session"] == "quiet"
    assert c.post("/api/agent/command", json={"kind": "note", "text": "hi", "session": "gone"},
                  headers=AG).status_code == 404


# ============================================================================================== files
def test_the_rule_for_files(c, app, tmp_path, monkeypatch):
    f = tmp_path / "my samples.csv"
    f.write_text("SMILES,IE\n" + NEW1 + ",80\nCCO,10\n", encoding="utf-8")
    body = {"path": str(f)}
    assert refused(c.post("/api/agent/own/read", json=body, headers=AG))["needs"] == "edit"      # level steer
    set_level(c, "edit")
    r = c.post("/api/agent/own/read", json=body, headers=AG)
    assert r.status_code == 200 and r.json()["rows"] == 2 and r.json()["source"] == str(f)
    assert r.json()["mapping"] == {"isomeric_SMILES": 0, "IE": 1}
    assert not files.was_chosen(str(f))                    # read once: not a path chosen in a dialog
    assert c.post("/api/own/read", json=body, headers=H).status_code == 403     # the page's route still asks for one
    assert refused(c.post("/api/own/read", json=body, headers=AG))
    entry = c.get("/api/agent/activity", headers=H).json()["entries"][1]        # before the refused one
    assert str(f) in entry["text"] and entry["outcome"] == "done" and entry["request"] == "POST /api/agent/own/read"
    other = tmp_path / "notes.json"
    other.write_text("{}", encoding="utf-8")
    bad = c.post("/api/agent/own/read", json={"path": str(other)}, headers=AG)
    assert bad.status_code == 400 and "Only tables" in bad.json()["detail"]
    assert str(other) in c.get("/api/agent/activity", headers=H).json()["entries"][0]["text"]
    # rows inline, within the import's limits; the route is for the agent only
    ok = c.post("/api/agent/own/read", json={"columns": ["SMILES", "IE"], "rows": [[NEW1, 80], ["CCO", 10]]},
                headers=AG).json()
    assert ok["rows"] == 2 and ok["source"] == "rows given by the agent"
    monkeypatch.setattr(own, "MAX_ROWS", 1)
    assert c.post("/api/agent/own/read", json={"columns": ["SMILES", "IE"], "rows": [[NEW1, 80], ["CCO", 10]]},
                  headers=AG).status_code == 400
    assert c.post("/api/agent/own/read", json={"columns": ["a"], "rows": [["b"]]}, headers=H).status_code == 403
    assert c.post(f"/api/agent/campaigns/{CID}/table", json=body, headers=H).status_code == 403


# ============================================================================================== activity
def test_the_activity_list():
    a = agent.Activity(size=3)
    for i in range(5):
        a.add("t", f"GET /api/x/{i}", "done", 200, f"call {i}", "edit")
    assert [e["text"] for e in a.list()] == ["call 2", "call 3", "call 4"] and a.seq == 5 and a.edits == 5
    assert [e["seq"] for e in a.list(after=3)] == [4, 5]
    a.clear()
    assert a.list() == [] and a.seq == 5


def test_the_activity_list_in_the_app(c):
    c.get("/api/campaigns", headers=AG)
    c.post("/api/campaigns", json={"name": "x"}, headers=AG)            # needs edit: refused at steer
    c.get("/api/campaigns", headers=H)                                    # the page: not listed
    e = c.get("/api/agent/activity", headers=H).json()["entries"]
    assert [(x["outcome"], x["tool"], x["request"]) for x in e] == [("refused", "test", "POST /api/campaigns"),
                                                                    ("done", "test", "GET /api/campaigns")]
    assert refused(c.post("/api/agent/activity/clear", headers=AG))
    assert c.post("/api/agent/activity/clear", headers=H).json()["cleared"]
    assert c.get("/api/agent/activity", headers=H).json()["entries"] == []


# ============================================================================================== the MCP tools
def wait_job(t, job):
    for _ in range(400):
        j = t.job_status(job)["job"]
        if j["state"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def test_every_tool_in_the_app(c, t, page, tmp_path, app):
    """Each tool of agent_tools.py once at level run against the app in-process, with a page open."""
    called = set()

    def call(name, *a, **kw):
        out = getattr(t, name)(*a, **kw)
        called.add(name)
        assert out["done"] is True, (name, out)
        assert isinstance(out["message"], str) and out["message"], name
        json.dumps(out)
        return out
    set_level(c, "run")
    p = page(page="data")
    assert call("pages")["pages"][0]["session"] == p.sid
    assert call("open_page", "predict", {"rows": [{"smiles": "CCO"}]})["page"] == "predict"
    assert call("set_view", {"models": ["knn"]})["state"] == {"rows": [{"smiles": "CCO"}], "models": ["knn"]}
    call("show_note", "Here are the rows.")
    # your data
    pre = call("own_preview", columns=["SMILES", "IE", "metal"], rows=[[NEW1, 80, "Cu"], ["CCO", 10, "Cu"]])
    chk = call("own_check", pre["token"], pre["mapping"])
    assert chk["check"]["usable"] == 2
    add = call("own_add", pre["token"], pre["mapping"], label="from the agent")
    assert add["added"] == 2
    imports = call("own_imports")["batches"]
    assert imports[0]["by"] == "agent" and imports[0]["label"] == "from the agent"
    assert call("own_rows", imports[0]["id"])["total"] == 2
    # models
    assert call("models_status")["ready_models"] == ["knn"]
    assert call("set_training", use_own=True)["training"]["use_own"] is True
    assert call("predict", [{"smiles": "CCO"}], ["knn"])["records"][0]["prediction"] == 1.0
    call("prepare_models", ["knn"])
    assert app.state.prediction.prepared == [["knn"]]
    # campaigns (the whole campaign in test_a_campaign_through_the_tools)
    cid = call("campaign_create", "tools", target=TARGET, settings={"model": "stub", "batch_size": 1})["campaign"]["id"]
    assert call("campaign_list")["campaigns"][0]["id"] == cid
    call("campaign_pool", cid, "table", columns=["SMILES", "name"], rows=[[NEW1, "a"], [NEW2, "b"]])
    call("campaign_settings", cid, settings={"batch_size": 2})
    job = call("campaign_propose", cid)["job"]
    assert wait_job(t, job["id"])["state"] == "done" and call("job_status", job["id"])["job"]["state"] == "done"
    camp = call("campaign_get", cid)["campaign"]
    props = [x["id"] for x in camp["proposals"]]
    call("campaign_result", cid, 85, proposal=props[0])
    rid = call("campaign_get", cid)["campaign"]["results"][0]["id"]
    call("campaign_result", cid, 86, result=rid)
    call("campaign_not_measured", cid, props[1])
    call("campaign_transfer", cid, check_only=True)
    call("campaign_transfer", cid)
    call("job_cancel", job["id"])
    assert call("uncertainty_check", {}, "gp", estimate_only=True)["rows"] > 0
    call("guide", "campaign")
    call("own_remove", imports[0]["id"])
    call("campaign_delete", cid, cid)
    assert called == set(agent_tools.LEVEL_OF), sorted(set(agent_tools.LEVEL_OF) - called)


def test_tool_answers_when_refused_or_the_app_is_down(c, t, ds):
    out = t.campaign_create("x")                                   # level steer: refused
    assert out == {"done": False, "refused": True, "needs": "edit", "level": "steer", "what": "create a campaign",
                   "message": out["message"]} and "Only the user can change the level" in out["message"]
    assert campaigns.list_campaigns()["campaigns"] == []
    assert t.campaign_get(CID)["status"] == 404
    set_level(c, "off")
    assert t.pages()["refused"] and t.guide("levels")["done"]         # the guide needs no app
    down = Tools(Workbench(dataset=ds, web_url=NOWHERE)).app.campaign_list()
    assert down["done"] is False and down["app_running"] is False and NOWHERE in down["message"]


def test_workspace_state_tells_the_level(c, ds, monkeypatch):
    wb = Workbench(dataset=ds, web_url=NOWHERE)
    wb.app = agent_tools.ClientApp(c)
    tools = Tools(wb)
    assert tools.get_workspace_state()["agent"]["level"] is None            # nothing answers at NOWHERE
    monkeypatch.setattr(mcp_server, "probe_web", lambda url, timeout=0.5: {"running": True, "url": url})
    set_level(c, "off")
    st = tools.get_workspace_state()
    assert st["agent"]["level"] == "off" and st["agent_level"] == "off" and "page header" not in st["agent"]["text"]
    assert "campaign_create" in st["tools_now"] and "page Predict" in st["models"]
    text = mcp_server.campaign_walkthrough_text(tools, "find a copper inhibitor")
    assert "find a copper inhibitor" in text and "level the user set: off" in text and "campaign_propose" in text


# ============================================================================================== a whole campaign
def script(c, t):
    """A campaign led through the tools, from its creation to the transfer. Each step: (tool, level it needs, the
    agent's call, what the user does by hand when the agent is refused). Returns [(tool, refused)]."""
    s = {}
    out = []

    def step(name, needs, agent_call, by_hand=None):
        r = agent_call()
        was = bool(r.get("refused"))
        if was:
            assert r["needs"] == needs and r["done"] is False, (name, r)
            if by_hand:
                by_hand()
        else:
            assert r["done"] is True, (name, r)
        out.append((name, was))
        return r

    def hand_create():
        s["cid"] = c.post("/api/campaigns", json={"name": "copper", "target": TARGET, "settings": {"model": "stub"}},
                          headers=H).json()["id"]
    r = step("campaign_create", "edit", lambda: t.campaign_create("copper", target=TARGET, settings={"model": "stub"}),
             hand_create)
    if not r.get("refused"):
        s["cid"] = r["campaign"]["id"]
    cid = s["cid"]

    def hand_pool():
        tok = routes_campaigns.TABLES.put(own._build([(1, ["SMILES"]), (2, [NEW1]), (3, [NEW2]), (4, ["CCO"])], "x"))
        c.post(f"/api/campaigns/{cid}/pool", json={"source": "table", "token": tok, "mapping": {"isomeric_SMILES": 0}},
               headers=H)
    step("campaign_pool", "edit", lambda: t.campaign_pool(cid, "table", columns=["SMILES"],
                                                          rows=[[NEW1], [NEW2], ["CCO"]]), hand_pool)
    step("campaign_settings", "edit", lambda: t.campaign_settings(cid, settings={"batch_size": 2}),
         lambda: c.post(f"/api/campaigns/{cid}", json={"settings": {"batch_size": 2}}, headers=H))
    step("open_page", "steer", lambda: t.open_page("al", {"campaign": cid, "section": "pool"}))

    def hand_rank():
        j = c.post(f"/api/campaigns/{cid}/rank", headers=H).json()
        campaigns._JOBS[j["id"]].thread.join(60)
    r = step("campaign_propose", "run", lambda: t.campaign_propose(cid), hand_rank)
    if not r.get("refused"):
        step("job_status", "look", lambda: {"done": wait_job(t, r["job"]["id"])["state"] == "done"})
    got = step("campaign_get", "look", lambda: t.campaign_get(cid))
    props = [p["id"] for p in campaigns.get(cid)["proposals"]]
    assert len(props) == 2
    step("campaign_result", "edit", lambda: t.campaign_result(cid, 85, proposal=props[0]),
         lambda: c.post(f"/api/campaigns/{cid}/results", json={"value": 85, "proposal": props[0]}, headers=H))
    step("campaign_not_measured", "edit", lambda: t.campaign_not_measured(cid, props[1]),
         lambda: c.post(f"/api/campaigns/{cid}/proposals/{props[1]}/not-measured", json={}, headers=H))
    step("campaign_transfer check", "look", lambda: t.campaign_transfer(cid, check_only=True))
    step("campaign_transfer", "edit", lambda: t.campaign_transfer(cid),
         lambda: c.post(f"/api/campaigns/{cid}/transfer", json={}, headers=H))
    s["get"] = got
    return out, cid


NEEDS = {"campaign_create": "edit", "campaign_pool": "edit", "campaign_settings": "edit", "open_page": "steer",
         "campaign_propose": "run", "job_status": "look", "campaign_get": "look", "campaign_result": "edit",
         "campaign_not_measured": "edit", "campaign_transfer check": "look", "campaign_transfer": "edit"}


def test_a_campaign_through_the_tools(c, t, page):
    set_level(c, "run")
    p = page(page="data")
    steps, cid = script(c, t)
    assert all(not was for _, was in steps) and [n for n, _ in steps] == list(NEEDS)
    assert p.page == "al" and p.state == {"campaign": cid, "section": "pool"}
    camp = campaigns._read(cid)
    assert camp["created_by"] == "agent" and camp["results"][0]["by"] == "agent"
    assert all(e["by"] == "agent" and e["tool"] for e in camp["log"])
    assert [e["tool"] for e in camp["log"]] == ["campaign_create", "campaign_pool", "campaign_settings",
                                                "campaign_propose", "campaign_result", "campaign_not_measured",
                                                "campaign_transfer"]
    assert camp["results"][0]["transferred"]["own_id"]
    b = own.batches()
    assert len(b) == 1 and b[0]["by"] == "agent" and b[0]["origin"] == f"campaign:{cid}"
    assert len(own.samples()) == 1                      # the measured result only, never the placeholder


@pytest.mark.parametrize("level", ["off", "look", "steer", "edit"])
def test_the_same_campaign_refused_at_the_right_steps(c, t, page, level):
    """At each lower level, exactly the steps that need more are refused (the user does them by hand instead), and
    what the user did carries no mark of the agent."""
    set_level(c, level)
    page(page="data")
    steps, cid = script(c, t)
    for name, was in steps:
        assert was == (agent.rank(level) < agent.rank(NEEDS[name])), (level, name)
    camp = campaigns._read(cid)
    tools_logged = [e["tool"] for e in camp.get("log", [])]
    assert tools_logged == [n for n, was in steps if not was and NEEDS[n] in ("edit", "run")
                            and n not in ("campaign_transfer check",)]
    assert ("created_by" in camp) == (agent.rank(level) >= agent.rank("edit"))
    assert all(r.get("by") == ("agent" if level == "edit" else None) for r in camp["results"])
    assert [x.get("by") for x in own.batches()] == (["agent"] if level == "edit" else [None])


def test_the_tools_through_the_protocol(c, ds):
    """Two tools through the MCP protocol (the SDK's in-memory client): a refusal is an answer, not an error."""
    import anyio
    from mcp import Client

    wb = Workbench(dataset=ds, web_url=NOWHERE)
    wb.app = agent_tools.ClientApp(c)
    srv = mcp_server.build_server(wb)

    async def session():
        async with Client(srv) as cl:
            r = await cl.call_tool("campaign_list", {})
            assert not r.is_error and json.loads(r.content[0].text)["done"] is True
            r = await cl.call_tool("campaign_create", {"name": "x"})
            out = json.loads(r.content[0].text)
            assert not r.is_error and out["refused"] and out["needs"] == "edit"
            p = await cl.get_prompt("campaign_walkthrough", {"goal": "steel in HCl"})
            assert "steel in HCl" in p.messages[0].content.text
    anyio.run(session)
