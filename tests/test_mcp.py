"""The MCP server: the tool functions in-process on a synthetic table, the output caps, the data file handling, and one
run through the protocol with the SDK's in-memory client. With EXCORR2_DATA set, a smoke test of every tool on the
release prints sizes and timings."""
import http.server
import json
import threading
import time

import anyio
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from excorr_workbench import config, evidence, mcp_server
from excorr_workbench.data import Dataset
from excorr_workbench.mcp_server import NoData, Tools, Workbench, render

BTA = Chem.MolToInchiKey(Chem.MolFromSmiles("c1ccc2[nH]nnc2c1"))
MBT = Chem.MolToInchiKey(Chem.MolFromSmiles("S=c1[nH]c2ccccc2s1"))
NOWHERE = "http://127.0.0.1:9"          # nothing answers there: the web app counts as not running


def evidence_table() -> pd.DataFrame:
    """The synthetic table plus rows that make cells: in paper 10.1/b benzotriazole (two immersion times) and
    thiourea beside 2-mercaptobenzothiazole (M0002-1); in a new paper 10.1/d benzotriazole below thiourea on copper."""
    from conftest import synthetic_table
    df = synthetic_table()
    base = df[df.sample_id == "M0002-1"].iloc[0]
    new = []
    for sid, name, smi, ie, dur, loc in [("M0002-3", "benzotriazole", "c1ccc2[nH]nnc2c1", 80.0, 0.5, "Table 1, BTA"),
                                         ("M0002-4", "thiourea", "NC(N)=S", 60.0, 0.5, "Table 1, TU"),
                                         ("M0002-5", "benzotriazole", "c1ccc2[nH]nnc2c1", 84.0, 2.0, "Table 2, BTA")]:
        new.append(base.to_dict() | {"sample_id": sid, "IUPAC": name, "isomeric_SMILES": smi, "IE": ie,
                                  "duration_h": dur, "locator": loc})
    cu = df[df.sample_id == "0001-00"].iloc[0]
    for sid, name, smi, ie in [("M0004-1", "benzotriazole", "c1ccc2[nH]nnc2c1", 70.0),
                               ("M0004-2", "thiourea", "NC(N)=S", 75.0)]:
        new.append(cu.to_dict() | {"sample_id": sid, "IUPAC": name, "isomeric_SMILES": smi, "IE": ie, "DOI": "10.1/d",
                                "source_block": "mined", "verdict": "mined_checked", "conc_value": "1",
                                "conc_unit": "mM", "locator": f"Table 5, {name}", "Year": 2020})
    df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
    df["inchikey"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in df["isomeric_SMILES"]]
    df["compound_key"] = df["inchikey"].str.split("-").str[0]
    df["Year"] = df["Year"].astype("Int64")
    return df


@pytest.fixture()
def ds(tmp_path) -> Dataset:
    f = tmp_path / "excorr_cells.parquet"
    evidence_table().to_parquet(f)
    return Dataset(f)


@pytest.fixture()
def tools(ds, config_dir) -> Tools:
    return Tools(Workbench(dataset=ds, web_url=NOWHERE))


def as_dicts(table: dict) -> list[dict]:
    return [dict(zip(table["columns"], r)) for r in table["rows"]]


def page_through(tools, filters, limit=500):
    """sample_ids of every page, following the offsets the answers give; checks each answer against the cap."""
    seen, offset, calls = [], 0, 0
    while True:
        out = tools.query_measurements(filters, sort="sample_id", desc=False, limit=limit, offset=offset)
        text = render(out, mcp_server.MAX_CHARS)
        assert len(text) <= mcp_server.MAX_CHARS and text == mcp_server._dumps(out)      # nothing cut after counting
        rows = as_dicts(out)
        assert out["returned"] == len(rows) and out["offset"] == offset
        seen += [r["sample_id"] for r in rows]
        calls += 1
        if not out["more"]:
            return seen, calls
        assert f"call again with offset {offset + len(rows)}" in " ".join(out["notes"])
        offset += len(rows)


def test_paging_with_the_cap_returns_every_row_once(tools, ds, monkeypatch):
    """With a limit whose rows do not fit the cap, the answer was cut after `returned`, `more` and the offset of the
    note were computed: an agent following the note skipped rows. A small cap shows it on the synthetic table."""
    three = len(json.dumps(tools.query_measurements({"df": "all"}, sort="sample_id", desc=False, limit=3),
                           ensure_ascii=False, default=str))
    monkeypatch.setattr(mcp_server, "MAX_CHARS", three + 600)
    seen, calls = page_through(tools, {"df": "all"})
    assert sorted(seen) == sorted(ds.df["sample_id"]) and len(seen) == len(set(seen)) and calls > 1

def test_every_listing_tool_lowers_its_count_to_the_cap(tools, monkeypatch):
    """All four tools that list items, each with a cap between its answer for one item and for two: the count is
    lowered to 1 before counting, nothing is cut by render, what the answer reports matches what it holds, and the
    advice says how to get the rest without "raise" (a higher count would not fit); only query_measurements, which
    has an offset, speaks of one."""
    def text(o):
        return json.dumps({k: o.get(k) for k in ("notes", "cut")}, ensure_ascii=False)

    calls = {
        "get_compound": (lambda n: tools.get_compound("benzotriazole", max_rows=n, scope="all"),
                         lambda o: o["rows_shown"]["shown"] == len(o["rows_shown"]["rows"]) == 1
                         and o["rows_shown"]["of"] > 1 and "use query_measurements" in text(o)),
        "search_compounds": (lambda n: tools.search_compounds("c1ccccc1", kind="substructure", top=n, scope="all"),
                             lambda o: o["shown"] == len(o["results"]) == 1 and o["matched"] > 1
                             and "narrow the query" in text(o)),
        "compare_in_cells": (lambda n: tools.compare_in_cells(filters={"df": "all"}, max_cells=n),
                             lambda o: o["shown"] == len(o["cells"]) == 1 and o["cells_found"] > 1
                             and o["cut"].startswith(f"{o['cells_found'] - 1} further cells")
                             and "narrow the selection" in text(o)),
        "query_measurements": (lambda n: tools.query_measurements({"df": "all"}, limit=n),
                               lambda o: o["returned"] == len(o["rows"]) == 1 and o["more"] > 0
                               and "call again with offset 1" in text(o)),
    }
    lowered = []
    for name, (call, consistent) in calls.items():
        monkeypatch.setattr(mcp_server, "MAX_CHARS", 10 ** 6)
        one, two = (len(mcp_server._dumps(call(n))) for n in (1, 2))
        assert two > one, name                             # two items are there, and they need more room
        monkeypatch.setattr(mcp_server, "MAX_CHARS", (one + two) // 2 + 600)
        out = call(100)
        assert render(out, mcp_server.MAX_CHARS) == mcp_server._dumps(out), name     # nothing cut after counting
        assert consistent(out), (name, text(out))
        assert any("1 instead of" in n for n in out["notes"]), name
        assert "raise" not in text(out), (name, text(out))
        assert ("offset" in text(out)) == (name == "query_measurements"), (name, text(out))
        lowered.append(name)
    assert lowered == list(calls)                          # no tool skipped


def test_release_paging_returns_every_row_once(release, config_dir):
    t = Tools(Workbench(dataset=release, web_url=NOWHERE))
    f = {"facets": {"BaseMaterial": ["Mg"]}}
    first = t.query_measurements(f, limit=500)
    assert 100 < first["returned"] < 500 and first["more"] == first["counts"]["values"] - first["returned"]
    print(f"rows of one answer: {first['returned']} (default filter, Mg)")
    seen, calls = page_through(t, f)
    want = release.df.loc[release.mask({"df": "on", **f}), "sample_id"]
    assert sorted(seen) == sorted(want) and len(seen) == len(set(seen))


# ---------------------------------------------------------------------- tools
def test_overview(tools):
    o = tools.dataset_overview()
    assert o["build"]["rows"] == 11 and o["build"]["default_filter"] == 10 and o["build"]["valid_values"] == 10
    assert o["build"]["structure_column"] == "isomeric_SMILES"
    blocks = {r[0]: r[1:4] for r in o["blocks"]["rows"]}
    assert blocks["mined"] == [8, 7, 7] and blocks["cordata"] == [1, 1, 1]
    assert dict(map(tuple, o["counts_in_default_filter"]["base_metal"])) == {"Fe": 5, "Cu": 4, "Mg": 1}
    assert any("language models" in c for c in o["caveats"])
    assert any("one paper only" in c for c in o["caveats"])
    assert tools.dataset_overview() is o                  # computed once per data file


def test_search_tool(tools):
    r = tools.search_compounds("benzotriazole")
    assert r["results"][0]["inchikey"] == BTA and r["results"][0]["values"] == 5
    assert "scope 'default'" in r["fields"]
    sim = tools.search_compounds("Cc1ccc2[nH]nnc2c1", kind="similarity", threshold=0.3)
    assert sim["results"][0]["inchikey"] == BTA


def test_get_compound(tools):
    for q in ("benzotriazole", BTA, "C1=CC=C2NN=NC2=C1", BTA[:14]):
        r = tools.get_compound(q)
        assert r["compound"]["inchikey"] == BTA, q
    r = tools.get_compound("benzotriazole")
    assert r["rows"] == {"all_rows": 5, "valid": 5, "default_filter": 5, "in_this_selection": 5,
                         "papers_in_selection": 3}
    assert dict((x[0], x[1]) for x in r["by_base_metal"]) == {"Cu": 3, "Fe": 2}
    rows = as_dicts(r["rows_shown"])
    assert [x["IE"] for x in rows] == [92.0, 88.5, 84.0, 80.0, 70.0]       # highest first
    assert all(x["DOI"] and x["locator"] for x in rows)
    narrow = tools.get_compound("benzotriazole", base_metal="cu", method="Impedance")
    assert narrow["rows"]["in_this_selection"] == 2 and narrow["selection"]["BaseMaterial"] == "cu"
    few = tools.get_compound("benzotriazole", max_rows=2)
    assert few["rows_shown"]["shown"] == 2 and any("3 more rows" in n for n in few["notes"])
    # flags travel with the row
    sal = as_dicts(tools.get_compound("sodium salicylate")["rows_shown"])[0]
    assert "value_from_figure" in sal["flags"] and sal["DOI"] == "no source given" and sal["conc"] == "5 mM"
    # a part of several names: candidates; nothing: a hint
    several = tools.get_compound("benzo")
    assert several["found"] == 2 and "candidates" in several
    assert tools.get_compound("unobtainium")["found"] == 0
    with pytest.raises(ValueError):
        tools.get_compound("benzotriazole", scope="x")


def test_get_compound_scope_and_flags(tools):
    nitrate = tools.get_compound("sodium nitrate")
    assert nitrate["rows"]["in_this_selection"] == 0
    full = tools.get_compound("sodium nitrate", scope="all")
    row = as_dicts(full["rows_shown"])[0]
    assert row["flags"].startswith("NOT A VALID VALUE (verdict duplicate)") and row["IE"] == -35.0


def test_query_measurements(tools):
    r = tools.query_measurements()
    assert r["counts"] == {"values": 10, "papers": 4, "structures": 4}
    assert r["filters_applied"]["df"] == "on" and any("default filter is on" in n for n in r["notes"])
    assert r["returned"] == 10 and r["rows"][0][r["columns"].index("IE")] == 95.1
    cu = tools.query_measurements({"facets": {"BaseMaterial": "cu"}})          # one value, any case
    assert cu["counts"]["values"] == 4 and cu["filters_applied"]["facets"] == {"BaseMaterial": ["Cu"]}
    page = tools.query_measurements({"df": "all"}, sort="sample_id", desc=False, limit=3, offset=3)
    assert page["returned"] == 3 and page["more"] == 5 and page["rows"][0][0] == "M0002-1"
    by_key = tools.query_measurements(inchikey=BTA)
    assert by_key["counts"]["values"] == 5 and by_key["filters_applied"]["inchikey"] == BTA
    assert tools.query_measurements({"ie": [None, 0], "df": "all"})["counts"]["values"] == 1
    assert tools.query_measurements({"ip": [None, 0], "df": "all"})["counts"]["values"] == 1
    assert tools.query_measurements({"ip": [1, None]})["counts"]["values"] ==         tools.query_measurements({"ie": [90, None]})["counts"]["values"]
    assert dict(map(tuple, r["facets_of_selection"]["BaseMaterial"])) == {"Fe": 5, "Cu": 4, "Mg": 1}
    empty = tools.query_measurements({"text": "nothing like this"})
    assert empty["counts"]["values"] == 0 and any("No rows" in n for n in empty["notes"])


@pytest.mark.parametrize("filters, message", [
    ({"metal": ["Fe"]}, "Unknown filter keys"),
    ({"facets": {"Metal": ["Fe"]}}, "Unknown facet column"),
    ({"facets": {"alloy_family": ["mild stel"]}}, "close: \\['mild steel'\\]"),
    ({"df": "yes"}, "df must be"),
    ({"ie": 50}, "pair"),
])
def test_query_measurements_rejects(tools, filters, message):
    with pytest.raises(ValueError, match=message):
        tools.query_measurements(filters)


def test_query_measurements_sort_key(tools):
    with pytest.raises(ValueError, match="sort must be"):
        tools.query_measurements(sort="colour")


def test_cells_follow_the_paper(ds):
    """A cell: same paper, alloy, family, medium and strength, method, temperature, concentration; the immersion time
    does not split a cell; rows without a concentration are in no cell."""
    fr = evidence.frame(ds)
    cell = dict(zip(ds.df.sample_id, fr.cell))
    assert cell["M0002-1"] == cell["M0002-3"] == cell["M0002-4"] == cell["M0002-5"] >= 0
    assert cell["M0002-2"] == -1                          # no concentration
    assert cell["0001-00"] != cell["M0004-1"]             # another paper
    assert cell["0001-00"] != cell["0001-01"]             # another method
    assert cell["M0004-1"] == cell["M0004-2"]


def test_compare_in_cells_by_paper(tools):
    r = tools.compare_in_cells(doi="https://doi.org/10.1/B")
    assert r["cells_found"] == 1 and r["papers"] == 1 and "why" in r
    cell = r["cells"][0]
    assert cell["source"] == "10.1/b" and cell["method"] == "impedance" and cell["conc"] == "0.5 mM"
    ranking = [dict(zip(r["ranking_columns"], x)) for x in cell["ranking"]]
    assert [x["compound"] for x in ranking] == ["2-mercaptobenzothiazole", "benzotriazole", "thiourea"]
    # ranked on the mean IP of its two rows (0.699 and 0.796), the IE values as printed
    assert ranking[1]["IP"] == 0.747 and ranking[1]["IE"] == "80, 84" and ranking[1]["n_rows"] == 2
    assert ranking[0]["locator"] == "Table 1" and ranking[0]["rank"] == 1
    assert tools.compare_in_cells(doi="10.1/a")["cells_found"] == 0   # one compound per condition


def test_compare_in_cells_by_compound(tools):
    r = tools.compare_in_cells(compound="benzotriazole")
    assert r["compound"]["inchikey"] == BTA and r["cells_found"] == 2 and r["papers"] == 2
    s = r["focus_summary"]
    assert (s["cells"], s["ranked_first"], s["ranked_last"]) == (2, 0, 1)
    assert (s["compounds_below_it"], s["compounds_above_it"]) == (1, 2)
    assert [c["source"] for c in r["cells"]] == ["10.1/b", "10.1/d"]     # larger cell first
    one = tools.compare_in_cells(compound="benzotriazole", max_cells=1)
    assert one["shown"] == 1 and "1 further cells" in one["cut"] and one["focus_summary"]["cells"] == 2
    mg = tools.compare_in_cells(filters={"facets": {"BaseMaterial": ["Mg"]}})
    assert mg["cells_found"] == 0 and any("No cell" in n for n in mg["notes"])
    with pytest.raises(ValueError, match="Give a doi"):
        tools.compare_in_cells()


def test_focus_compound_is_shown_even_when_ranked_low(ds):
    fr = evidence.frame(ds)
    thiourea = Chem.MolToInchiKey(Chem.MolFromSmiles("NC(N)=S"))[:14]
    res = evidence.compare_in_cells(ds, fr.in_df, focus={thiourea}, max_per_cell=1)
    assert res["cells_found"] == 2
    for cell in res["cells"]:
        assert "thiourea" in [x[1] for x in cell["ranking"]]


# ---------------------------------------------------------------------- state, docs, caps
class _FakeApp(http.server.BaseHTTPRequestHandler):
    sha = ""

    def do_GET(self):  # noqa: N802 (name given by BaseHTTPRequestHandler)
        body = json.dumps({"version": "0.1.0.dev0", "data": {"sha256": self.sha}, "data_error": None}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_workspace_state(tools, ds):
    st = tools.get_workspace_state()
    assert st["data"]["loaded"] and st["data"]["rows"] == 11 and st["data"]["sha256"] == ds.sha256[:12]
    assert st["web_app"]["running"] is False and "excorr-workbench" in st["web_app"]["how_to_start"]
    assert "page Predict" in st["models"] and "not in this version" in st["campaigns"]
    _FakeApp.sha = ds.sha256
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeApp)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        tools.wb.web_url = f"http://127.0.0.1:{srv.server_address[1]}"
        web = tools.get_workspace_state()["web_app"]
        assert web["running"] and web["same_data"] and web["version"] == "0.1.0.dev0"
    finally:
        srv.shutdown()


def test_without_data(config_dir, table_file):
    wb = Workbench(web_url=NOWHERE)
    t = Tools(wb)
    with pytest.raises(NoData, match="No data file"):
        t.dataset_overview()
    st = t.get_workspace_state()
    assert st["data"]["loaded"] is False and st["data"]["how_to_set"]
    assert "Settings" in t.read_docs("agent")                       # the docs work without data
    # the file chosen in the web app is picked up at the next call, without a restart
    config.save({"data": str(table_file)})
    assert t.dataset_overview()["build"]["rows"] == 6
    assert wb.data_state()["path_from"].startswith("the file chosen in the web app")


def test_bad_file_and_placeholder(config_dir, tmp_path):
    (tmp_path / "bad.parquet").write_text("no parquet")
    with pytest.raises(NoData, match="not a readable parquet"):
        Workbench(str(tmp_path / "bad.parquet"), web_url=NOWHERE).dataset()
    # a host that leaves its placeholder unexpanded passes no file
    assert Workbench("${user_config.data_file}").data_arg is None
    assert Workbench('"  "').data_arg is None


def test_docs(tools):
    pages = tools.list_docs()["pages"]
    assert [p["topic"] for p in pages] == ["overview", "data", "limits", "workflows", "agent"]
    assert all(p["title"] and p["summary"] for p in pages)
    data = tools.read_docs("data")
    assert "isomeric_SMILES" in data and "23.3" in data
    limits = tools.read_docs("LIMITS")
    assert "0.16 [0.00, 0.28]" in limits and "57 %" in limits and "no valid value" in limits
    # the overview's caveat quotes the same paper numbers as the page limits, and the models exist (page Predict)
    caveat = next(c for c in tools.dataset_overview()["caveats"] if c.startswith("Models predict weakly"))
    assert "0.16 [0.00, 0.28]" in caveat and "57 %" in caveat and "later version" not in caveat
    old = mcp_server.DOC_CHARS
    try:
        mcp_server.DOC_CHARS = 1000
        part = tools.read_docs("data")
        assert "read_docs('data', offset=1000)" in part
        assert tools.read_docs("data", offset=1000).startswith(data[1000:1100])
    finally:
        mcp_server.DOC_CHARS = old
    with pytest.raises(ValueError, match="Pages: overview"):
        tools.read_docs("nope")


def test_render_caps_and_says_so():
    big = {"query": "x", "columns": ["a", "b"], "rows": [[i, "y" * 50] for i in range(2000)], "small": [1, 2]}
    text = render(big, budget=5000)
    assert len(text) <= 5000
    out = json.loads(text)
    assert list(out)[0] == "cut" and "rows:" in out["cut"][0] and out["small"] == [1, 2]
    assert 0 < len(out["rows"]) < 2000 and len(big["rows"]) == 2000      # the original is untouched
    assert render({"a": 1}) == '{"a": 1}'


def test_next_step_prompt(tools):
    text = mcp_server.next_step_text(tools, "find a magnesium inhibitor")
    assert "find a magnesium inhibitor" in text and '"loaded": true' in text and "U5" in text
    assert len(text) <= mcp_server.MAX_CHARS


# ---------------------------------------------------------------------- protocol
def test_protocol_in_memory(ds, config_dir):
    from mcp import Client

    server = mcp_server.build_server(Workbench(dataset=ds, web_url=NOWHERE))

    async def session():
        async with Client(server, mode="legacy") as c:     # the initialize handshake, as Claude Desktop does it
            tools = {t.name: t for t in (await c.list_tools()).tools}
            data_tools = {"dataset_overview", "search_compounds", "get_compound", "query_measurements",
                          "compare_in_cells", "get_workspace_state", "list_docs", "read_docs"}
            # stage 4: the tools in the running web app (agent_tools.py; test_agent.py tests them), each with the
            # level it needs in its description; read-only exactly those of the level look (and the guide)
            app_tools = {"pages", "open_page", "set_view", "show_note", "own_preview", "own_check", "own_add",
                         "own_imports", "own_rows", "own_remove", "models_status", "set_training", "predict",
                         "prepare_models", "campaign_list", "campaign_create", "campaign_get", "campaign_pool",
                         "campaign_settings", "campaign_propose", "job_status", "job_cancel", "campaign_result",
                         "campaign_not_measured", "campaign_transfer", "uncertainty_check", "campaign_delete", "guide"}
            assert set(tools) == data_tools | app_tools
            assert all(tools[t].annotations.read_only_hint for t in data_tools)
            from excorr_workbench import agent_tools
            for name in app_tools:
                level = agent_tools.LEVEL_OF[name]
                assert tools[name].annotations.read_only_hint == (level in ("look", "any")), name
                assert (f"Level {level}" in tools[name].description or level == "any"), name
            assert "locator" in tools["get_compound"].description
            assert "filters" in tools["query_measurements"].input_schema["properties"]

            r = await c.call_tool("dataset_overview", {})
            assert not r.is_error and r.structured_content is None
            assert json.loads(r.content[0].text)["build"]["rows"] == 11

            r = await c.call_tool("search_compounds", {"query": "benzotriazole"})
            assert json.loads(r.content[0].text)["results"][0]["inchikey"] == BTA

            r = await c.call_tool("query_measurements", {"filters": {"facets": {"Colour": ["red"]}}})
            assert r.is_error and "Unknown facet column" in r.content[0].text

            uris = {str(x.uri) for x in (await c.list_resources()).resources}
            assert uris == {"excorr://state"} | {f"excorr://docs/{t}" for t in
                                                 ("overview", "data", "limits", "workflows", "agent")}
            page = await c.read_resource("excorr://docs/limits")
            assert "compare inside papers" in page.contents[0].text
            state = json.loads((await c.read_resource("excorr://state")).contents[0].text)
            assert state["data"]["loaded"]

            p = await c.get_prompt("next_step", {"goal": "rank inhibitors on AZ31"})
            assert "rank inhibitors on AZ31" in p.messages[0].content.text

    anyio.run(session)


def test_protocol_without_data(config_dir):
    from mcp import Client

    server = mcp_server.build_server(Workbench(web_url=NOWHERE))

    async def session():
        async with Client(server) as c:
            r = await c.call_tool("get_compound", {"query": "benzotriazole"})
            out = json.loads(r.content[0].text)
            assert not r.is_error and "No data file" in out["no_data"] and out["how_to_set_the_data_file"]

    anyio.run(session)


def test_stdio_subprocess(table_file, tmp_path):
    """The real entry point over stdio, as Claude Desktop starts it: python -m excorr_workbench.mcp_server --data ...
    Also proves that nothing but protocol messages reaches stdout."""
    import os
    import pathlib
    import sys

    from mcp import Client, StdioServerParameters

    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    env = {k: v for k, v in os.environ.items() if k not in ("EXCORR2_DATA",)}
    env |= {"PYTHONPATH": str(src), "EXCORR_WORKBENCH_CONFIG": str(tmp_path / "cfg"),
            "EXCORR_WORKBENCH_CACHE": str(tmp_path / "cache")}
    params = StdioServerParameters(command=sys.executable, env=env,
                                   args=["-m", "excorr_workbench.mcp_server", "--data", str(table_file),
                                         "--web-url", NOWHERE])

    async def session():
        async with Client(params, mode="legacy", read_timeout_seconds=60) as c:
            r = await c.call_tool("search_compounds", {"query": "thiourea"})
            assert json.loads(r.content[0].text)["results"][0]["name"] == "thiourea"
            r = await c.call_tool("get_workspace_state", {})
            assert json.loads(r.content[0].text)["data"]["path_from"].startswith("command line")

    anyio.run(session)


# ---------------------------------------------------------------------- the release
def test_release_smoke(release, capsys):
    """Every tool on the release: answers within the cap and within seconds. Prints size and time of each."""
    tools = Tools(Workbench(dataset=release, web_url=NOWHERE))
    calls = [
        ("dataset_overview", {}),
        ("search_compounds", {"query": "benzotriazole"}),
        ("search_compounds", {"query": "[#7]1~[#7]~[#7]~[#6]~[#6]~1", "kind": "substructure"}),
        ("search_compounds", {"query": "CC1=NN=C(S)N1N", "kind": "similarity", "threshold": 0.4}),
        ("get_compound", {"query": "benzotriazole"}),
        ("get_compound", {"query": "benzotriazole", "base_metal": "Cu", "medium_family": "NaCl"}),
        ("query_measurements", {"filters": {"facets": {"alloy_family": ["Mg AZ31"], "medium_family": ["NaCl"]}}}),
        ("query_measurements", {"filters": {"facets": {"BaseMaterial": ["Mg"]}}, "limit": 500}),
        ("compare_in_cells", {"filters": {"facets": {"alloy_family": ["Mg AZ31"], "medium_family": ["NaCl"]}}}),
        ("compare_in_cells", {"compound": "benzotriazole"}),
        ("compare_in_cells", {"doi": "10.1016/j.corsci.2025.112903"}),
        ("get_workspace_state", {}),
        ("list_docs", {}),
        ("read_docs", {"topic": "data"}),
    ]
    report = []
    for name, kw in calls:
        t0 = time.perf_counter()
        out = getattr(tools, name)(**kw)
        text = out if isinstance(out, str) else render(out)
        dt = time.perf_counter() - t0
        report.append(f"{name:20s} {json.dumps(kw)[:70]:70s} {dt:6.3f} s {len(text):7,d} chars"
                      + ("  (cut)" if text.startswith('{"cut"') else ""))
        assert len(text) <= mcp_server.MAX_CHARS + 100
        assert dt < 30
    o = tools.dataset_overview()
    assert o["build"]["rows"] == release.n
    bta = tools.get_compound("benzotriazole")
    assert bta["compound"]["inchikey"] == "QRUDEWIWKLJBPS-UHFFFAOYSA-N" and bta["rows"]["default_filter"] > 500
    with capsys.disabled():
        print("\n" + "\n".join(report))
