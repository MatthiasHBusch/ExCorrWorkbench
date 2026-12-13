"""The size limit of a structure a user enters (chem.py): every route that takes a SMILES refuses one above the limit
quickly, before RDKit draws, canonicalises or fingerprints it (a chain of 2,000 carbons took over ten seconds to
draw, holding every other request; canonical SMILES of 5,000 atoms overflow the stack)."""
import time

import pytest

from excorr_workbench import chem, search, space
from excorr_workbench.mcp_server import Tools, Workbench
from excorr_workbench.modeling import predict

H = {"X-ExCorr": "1"}
CHAIN = "C" * 2000                     # 2,000 heavy atoms, 2,000 characters: passes the length check, not the atoms
LONG = "C(C)" * 600                    # 2,400 characters: refused by the length before any parse


def quick(fn, *a, limit=2.0, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    assert time.perf_counter() - t0 < limit
    return out


def test_size_problem():
    assert chem.size_problem("c1ccc2[nH]nnc2c1") is None and chem.size_problem("") is None
    assert chem.size_problem("C" * chem.MAX_HEAVY_ATOMS) is None
    assert "heavy atoms" in chem.size_problem("C" * (chem.MAX_HEAVY_ATOMS + 1))
    assert "characters" in chem.size_problem(LONG)
    assert chem.size_problem("not a smiles") is None                       # unreadable: the caller says so
    assert "atoms written out" in chem.size_problem("[2H]" * 450)
    assert "heavy atoms" in chem.size_problem("[#6]" * 300, smarts=True)


def test_drawing_is_refused_with_422(client):
    for s in (CHAIN, LONG):
        r = quick(client.get, "/api/structure.svg", params={"smiles": s})
        assert r.status_code == 422 and "at most" in r.json()["detail"]
    assert client.get("/api/structure.svg", params={"smiles": "C" * 150}).status_code == 200


def test_prediction_rows_refuse_it():
    q, msgs = quick(predict.build_queries, [{"smiles": CHAIN, "metal": "Fe"}, {"smiles": LONG, "metal": "Fe"},
                                            {"smiles": "CCO", "metal": "Fe"}])
    assert q.smiles_ok.tolist() == [False, False, True]
    assert "heavy atoms" in msgs[0][0] and "characters" in msgs[1][0]
    assert q.loc[0, "smiles_problem"] == msgs[0][0] and q.loc[2, "smiles_problem"] == ""


def test_map_placing_refuses_it(dataset):
    lay = space.compute_layout(space.Space(dataset).layout_structures(), dataset.sha256)
    r = quick(lay.place, [CHAIN, LONG, "c1ccc2[nH]nnc2c1"])
    assert "heavy atoms" in r[0]["error"] and "characters" in r[1]["error"] and r[2]["in_layout"]


def test_searches_refuse_it(dataset):
    for kind in ("auto", "smiles", "similarity", "substructure"):
        with pytest.raises(search.SearchError, match="at most"):
            quick(search.search, dataset, CHAIN, kind=kind)
        with pytest.raises(search.SearchError, match="at most"):
            quick(search.search, dataset, LONG, kind=kind)
    with pytest.raises(search.SearchError, match="heavy atoms"):
        search.search(dataset, "[#6]" * 300, kind="substructure", as_smarts=True)


def test_agent_tools_refuse_it(dataset, config_dir):
    t = Tools(Workbench(dataset=dataset, web_url="http://127.0.0.1:9"))
    for q in (CHAIN, LONG):
        with pytest.raises(ValueError, match="at most"):
            quick(t.get_compound, q)
        with pytest.raises(ValueError, match="at most"):
            quick(t.search_compounds, q, kind="similarity")
        with pytest.raises(ValueError, match="at most"):
            quick(t.compare_in_cells, compound=q)
