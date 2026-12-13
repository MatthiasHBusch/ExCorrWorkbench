"""Structure search over the synthetic table (conftest.py): six rows, five structures."""
import pytest
from rdkit import Chem

from excorr_workbench import search
from excorr_workbench.search import SearchError

BTA = Chem.MolToInchiKey(Chem.MolFromSmiles("c1ccc2[nH]nnc2c1"))


def names(res):
    return [r["name"] for r in res["results"]]


def test_index_is_built_once_per_dataset(dataset):
    idx = search.index_for(dataset)
    assert search.index_for(dataset) is idx
    assert len(idx) == 5                                  # benzotriazole has two rows, one structure
    r = idx.record(idx.pos[BTA])
    assert r["values"] == 2 and r["papers"] == 1 and r["metals"] == "Cu 2" and r["ie_median"] == 90.2
    assert r["ip_median"] == 1.02                         # median of the IPs of 92 and 88.5 %
    assert sorted(idx.rows_of(idx.pos[BTA]).tolist()) == [0, 1]


def test_by_name(dataset):
    res = search.search(dataset, "BENZO")
    assert res["kind"] == "name" and set(names(res)) == {"benzotriazole", "2-mercaptobenzothiazole"}
    assert names(search.search(dataset, "thiourea"))[0] == "thiourea"
    assert search.search(dataset, "zzz")["matched"] == 0


def test_by_exact_smiles_and_inchikey(dataset):
    res = search.search(dataset, "C1=CC=C2NN=NC2=C1")    # Kekulé form, same InChIKey
    assert res["kind"] == "smiles" and res["results"][0]["inchikey"] == BTA
    assert search.search(dataset, BTA)["results"][0]["name"] == "benzotriazole"
    assert search.search(dataset, BTA[:14])["kind"] == "inchikey"
    assert search.search(dataset, BTA[:14], kind="inchikey")["matched"] == 1
    none = search.search(dataset, "CCO")
    assert none["matched"] == 0 and any("similarity" in n for n in none["notes"])
    with pytest.raises(SearchError, match="InChIKey"):
        search.search(dataset, "benzotriazole", kind="inchikey")


def test_substructure_smiles_and_smarts(dataset):
    ring = search.search(dataset, "c1ccccc1", kind="substructure")
    assert set(names(ring)) == {"benzotriazole", "2-mercaptobenzothiazole", "sodium salicylate"}
    kekule = search.search(dataset, "C1=CC=CC=C1", kind="substructure")   # read as SMILES: matches aromatic rings
    assert set(names(kekule)) == set(names(ring))
    nnn = search.search(dataset, "[#7]~[#7]~[#7]", kind="substructure")   # SMARTS-only syntax is read as SMARTS
    assert names(nnn) == ["benzotriazole"]
    thio = search.search(dataset, "[SX1]=[#6X3]", kind="substructure")
    assert set(names(thio)) == {"thiourea", "2-mercaptobenzothiazole"}
    with pytest.raises(SearchError, match="neither"):
        search.search(dataset, "[[[", kind="substructure")


def test_similarity(dataset):
    res = search.search(dataset, "Cc1ccc2[nH]nnc2c1", kind="similarity", threshold=0.3)
    assert res["results"][0]["name"] == "benzotriazole" and 0.3 <= res["results"][0]["similarity"] < 1
    # the largest fragment decides: the salicylate anion is the sodium salt
    salt = search.search(dataset, "O=C([O-])c1ccccc1O", kind="similarity", threshold=0.99)
    assert names(salt) == ["sodium salicylate"] and salt["results"][0]["similarity"] == 1.0
    assert search.search(dataset, "CCCCCCCC", kind="similarity", threshold=0.9)["matched"] == 0
    with pytest.raises(SearchError, match="SMILES"):
        search.search(dataset, "not a smiles", kind="similarity")


def test_scopes_and_limits(dataset):
    # sodium nitrate has one row, outside the default filter and not a valid value
    assert search.search(dataset, "nitrate")["matched"] == 0
    assert any("scope" in n for n in search.search(dataset, "nitrate")["notes"])
    assert search.search(dataset, "nitrate", scope="valid")["matched"] == 0
    r = search.search(dataset, "nitrate", scope="all")["results"][0]
    assert r["rows_all"] == 1 and r["values"] == 0 and r["ie_median"] is None
    top1 = search.search(dataset, "c1ccccc1", kind="substructure", top=1)
    assert top1["shown"] == 1 and top1["matched"] == 3 and any("more matches" in n for n in top1["notes"])
    assert top1["results"][0]["name"] == "benzotriazole"   # most values first
    for bad in ({"kind": "x"}, {"scope": "x"}):
        with pytest.raises(SearchError):
            search.search(dataset, "benzo", **bad)
    with pytest.raises(SearchError, match="empty"):
        search.search(dataset, "  ")


def test_fourteen_capitals_fall_back_to_smiles(dataset):
    r = search.search(dataset, "CCCCCCCCCCCCCC")             # tetradecane: also the shape of an InChIKey block
    assert r["kind"] == "smiles" and r["matched"] == 0
