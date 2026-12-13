import json

from fastapi.testclient import TestClient

from excorr_workbench.server import create_app

H = {"X-ExCorr": "1"}


def test_meta_query_row_structure(client):
    m = client.get("/api/meta").json()
    assert m["data"]["rows"] == 6 and [f["key"] for f in m["facets"]][0] == "source_block"
    r = client.post("/api/query", json={"filters": {"df": "on"}, "sort": "IE", "desc": True}, headers=H).json()
    assert r["counts"]["values"] == 5 and r["rows"][0]["sample_id"] == "M0002-1"
    assert client.get("/api/row/CD00001").json()["IUPAC"] == "sodium salicylate"
    assert client.get("/api/row/none").status_code == 404
    s = client.get("/api/structure.svg", params={"smiles": "c1ccccc1"})
    assert s.status_code == 200 and s.headers["content-type"].startswith("image/svg+xml") and "<svg" in s.text
    assert client.get("/api/structure.svg", params={"smiles": "not a smiles"}).status_code == 404
    page = client.get("/")
    assert page.status_code == 200 and "ExCorr Workbench" in page.text


def test_nan_and_infinity_in_a_body_give_422_with_a_message(client):
    """Python's JSON reader accepts NaN and Infinity; the validation error then held them and its own answer failed
    with 500."""
    hj = {**H, "Content-Type": "application/json"}
    for path, body in (("/api/query", '{"size": NaN}'), ("/api/query", '{"page": Infinity}'),
                       ("/api/query", '{"size": 1e400}'), ("/api/map/points", '{"share": {"scale": "IP", "at": NaN}}'),
                       ("/api/map/points", '{"share": {"scale": "IE", "at": -Infinity}}')):
        r = client.post(path, content=body, headers=hj)
        assert r.status_code == 422, (path, body, r.status_code)
        d = r.json()
        assert isinstance(d["detail"], str) and d["detail"].startswith("Invalid request: ") and d["errors"]
    assert "size" in client.post("/api/query", content='{"size": NaN}', headers=hj).json()["detail"]
    assert "finite" in client.post("/api/map/points", content='{"share": {"scale": "IP", "at": NaN}}',
                                   headers=hj).json()["detail"]
    r = client.post("/api/query", json={"size": "x"}, headers=H)                 # an ordinary bad body: also text
    assert r.status_code == 422 and "size" in r.json()["detail"]


def test_unknown_filter_keys_and_facet_columns_are_refused(client):
    """They selected every row before (the agent tools refused them already). The pages send only known keys."""
    for path in ("/api/query", "/api/map/points"):
        r = client.post(path, json={"filters": {"metal": ["Fe"]}}, headers=H)
        assert r.status_code == 400 and "'metal'" in r.json()["detail"] and "unknown key" in r.json()["detail"]
        r = client.post(path, json={"filters": {"facets": {"Metal": ["Fe"]}}}, headers=H)
        assert r.status_code == 400 and "'Metal'" in r.json()["detail"] and "BaseMaterial" in r.json()["detail"]
    # what the data view sends (browse.js spec(): every key, empty ones included) and the map (map.js spec())
    page = {"df": "all", "facets": {"BaseMaterial": ["Fe"]}, "text": "", "doi": "", "sid": "", "year": ["", ""],
            "ie": ["", ""], "structures": []}
    assert client.post("/api/query", json={"filters": page}, headers=H).json()["counts"]["values"] == 2
    assert client.post("/api/query", json={"filters": {**page, "ip": [None, None]}}, headers=H).status_code == 200


def test_guards(client):
    # a write without the header, and any request under a foreign host name, are refused
    assert client.post("/api/query", json={}).status_code == 403
    assert client.get("/api/meta", headers={"Host": "evil.example:8750"}).status_code == 403
    assert TestClient(client.app, base_url="http://localhost").get("/api/meta").status_code == 200


def test_choose_data(table_file, config_dir):
    c = TestClient(create_app(None, "No data file chosen yet."), base_url="http://127.0.0.1")
    assert c.get("/api/meta").json()["data"] is None
    assert c.post("/api/query", json={}, headers=H).status_code == 409
    bad = c.post("/api/data", json={"path": str(table_file) + ".nope"}, headers=H)
    assert bad.status_code == 400 and "no file" in bad.json()["detail"]
    ok = c.post("/api/data", json={"path": f'"{table_file}"'}, headers=H)       # quotes as from "Copy as path"
    assert ok.status_code == 200 and ok.json()["rows"] == 6
    assert c.post("/api/query", json={}, headers=H).json()["counts"]["values"] == 6
    saved = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["data"] == str(table_file.resolve())
