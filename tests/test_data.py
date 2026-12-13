import pandas as pd
import pytest

from excorr_workbench.data import Dataset, DataError


def test_query_counts_and_facets(dataset):
    r = dataset.query({})
    assert r["counts"] == {"values": 6, "papers": 3, "without_doi": 1, "structures": 5}
    assert dict(map(tuple, r["facets"]["BaseMaterial"])) == {"Cu": 2, "Fe": 2, "Mg": 2}

    r = dataset.query({"df": "on", "facets": {"BaseMaterial": ["Mg"]}})
    assert r["counts"]["values"] == 1
    # a facet's own counts leave that facet out, the others apply
    assert dict(map(tuple, r["facets"]["BaseMaterial"])) == {"Cu": 2, "Fe": 2, "Mg": 1}
    assert dict(map(tuple, r["facets"]["verdict"])) == {"corrected": 1}


def test_text_doi_sid_and_ranges(dataset):
    assert dataset.query({"text": "BENZO"})["counts"]["values"] == 3          # names, case-insensitive
    assert dataset.query({"text": "[nH]nn"})["counts"]["values"] == 2         # SMILES substring
    assert dataset.query({"doi": "10.1/B"})["counts"]["values"] == 2
    assert dataset.query({"sid": "m0002"})["counts"]["values"] == 2
    assert dataset.query({"ie": [80, None]})["counts"]["values"] == 3
    assert dataset.query({"ie": [None, 0]})["counts"]["values"] == 1           # accelerators
    assert dataset.query({"ip": [0.69, None]})["counts"]["values"] == 3        # IP 0.699 = IE 80 %
    assert dataset.query({"ip": [None, 0]})["counts"]["values"] == 1
    assert dataset.query({"year": [2015, 2020]})["counts"]["values"] == 2       # missing year never matches a range
    assert dataset.query({"year": ["", ""]})["counts"]["values"] == 6          # empty bounds: no filter


def test_sorting_paging_and_rows(dataset):
    r = dataset.query({}, sort="IE", desc=True, size=2)
    assert [x["sample_id"] for x in r["rows"]] == ["M0002-1", "0001-00"]
    assert r["pages"] == 3
    last = dataset.query({}, sort="IE", desc=True, size=2, page=99)          # page is clamped
    assert last["page"] == 2 and [x["IE"] for x in last["rows"]] == [60.0, -35.0]
    r = dataset.query({}, sort="Temperatue_Celsius")
    assert r["rows"][-1]["sample_id"] == "CD00001"                            # missing values last
    r = dataset.query({}, sort="Temperatue_Celsius", desc=True)
    assert r["rows"][-1]["sample_id"] == "CD00001"                            # also when descending
    assert dataset.query({}, sort="no such column")["rows"][0]["sample_id"] == "0001-00"

    row = dataset.table_row(3)
    assert row["conc"] == "" and row["IE"] == 71.0
    assert dataset.table_row(5)["conc"] == "5 mM"                              # from conc_mM when nothing printed
    full = dataset.row("CD00001")
    assert full["Year"] is None and full["pH"] is None and full["locator"] == "Fig. 4 text"
    assert dataset.row("nope") is None


def test_bad_files(tmp_path, table_file):
    with pytest.raises(DataError, match="no file"):
        Dataset(tmp_path / "missing.parquet")
    (tmp_path / "x.parquet").write_text("not parquet")
    with pytest.raises(DataError, match="not a readable parquet"):
        Dataset(tmp_path / "x.parquet")
    pd.read_parquet(table_file).drop(columns=["IE"]).to_parquet(tmp_path / "y.parquet")
    with pytest.raises(DataError, match="lacks columns.*IE"):
        Dataset(tmp_path / "y.parquet")


def test_structures_counted_by_inchikey(tmp_path):
    """Two spellings of one structure (one InChIKey) count once, as on the map and in the agent tools."""
    from conftest import synthetic_table
    df = synthetic_table()
    df.loc[df.sample_id == "0001-01", "isomeric_SMILES"] = "C1=CC=C2C(=C1)NN=N2"        # benzotriazole, Kekulé
    df.to_parquet(tmp_path / "two_spellings.parquet")
    ds = Dataset(tmp_path / "two_spellings.parquet")
    assert ds.df["isomeric_SMILES"].nunique() == 6
    assert ds.query({})["counts"]["structures"] == 5


def test_structure_column_named_canonical_smiles(tmp_path):
    """A table that names the structure column canonical_SMILES is read; the column is renamed on load."""
    from conftest import synthetic_table
    synthetic_table().rename(columns={"isomeric_SMILES": "canonical_SMILES"}).to_parquet(tmp_path / "old.parquet")
    ds = Dataset(tmp_path / "old.parquet")
    assert ds.query({"text": "[nH]nn"})["counts"]["values"] == 2
    assert ds.table_row(0)["smiles"] == "c1ccc2[nH]nnc2c1"


# counts of the release: rows, rows in the default filter (DATASET_GUIDE.md of the release, sections 2 and 4)
BUILDS = {"f51ccae9a5cf": (62858, 57040)}


def test_release_counts(release):
    build = release.sha256[:12]
    if build not in BUILDS:
        pytest.skip(f"no reference counts for build {build}")
    rows, in_df = BUILDS[build]
    assert release.n == rows
    assert release.meta()["default_filter"] == in_df
    assert release.query({"df": "on"})["counts"]["values"] == in_df
    on = release.df[release.df["default_filter"].fillna(False).astype(bool)]
    assert release.query({"df": "on"})["counts"]["structures"] == on["inchikey"].replace("", None).nunique()
