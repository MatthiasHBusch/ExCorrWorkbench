"""Fixtures: a small synthetic table with the columns of the release (no download needed), and,
when the environment variable EXCORR2_DATA names it, the real release for the tests marked `release`."""
import os
import pathlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from excorr_workbench.data import Dataset
from excorr_workbench.server import create_app


@pytest.fixture(scope="session", autouse=True)
def _private_folders(tmp_path_factory):
    """No test touches the user's settings, data folder or cache: for the whole session they point to temporary
    folders (a test that needs its own folders sets them again, e.g. config_dir). EXCORR2_DATA stays: the release
    tests read it."""
    base = tmp_path_factory.mktemp("folders")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("EXCORR_WORKBENCH_CONFIG", str(base / "config"))
        mp.setenv("EXCORR_WORKBENCH_DATA_DIR", str(base / "data"))
        mp.setenv("EXCORR_WORKBENCH_CACHE", str(base / "cache"))
        mp.delenv("EXCORR2_URL", raising=False)
        yield base


TEST_PORT = 18950                    # the default port during the tests: never 8750, where a real workbench may run


@pytest.fixture(autouse=True)
def forbidden(monkeypatch):
    """No test opens a real browser, starts a real Edge or talks to a workbench on port 8750: the ways out are
    replaced by stand-ins that refuse and record; a test that wants one of them puts its own stand-in in place (its
    monkeypatch comes later and wins). A recorded attempt fails the test, also when it happened in a thread."""
    import webbrowser

    from excorr_workbench import cli, launcher
    tried = []

    def refuse(what):
        def stub(*a, **k):
            tried.append((what, a))
            raise AssertionError(f"a test tried {what}{a!r}; put a stand-in in place")
        return stub

    class NoBrowser:
        name = "refused"
        open = open_new = open_new_tab = staticmethod(refuse("webbrowser.get().open"))

    for name in ("open", "open_new", "open_new_tab"):
        monkeypatch.setattr(webbrowser, name, refuse(f"webbrowser.{name}"))
    monkeypatch.setattr(webbrowser, "get", lambda *a, **k: NoBrowser())
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", refuse("os.startfile"))
    monkeypatch.setattr(launcher, "open_window", lambda url, edge=None: None)   # "no Edge": the fallback is taken
    real = launcher.running_workbench

    def guarded(port, timeout=0.5):
        if port == 8750:
            tried.append(("port 8750", (port,)))
            raise AssertionError("a test asked port 8750")
        return real(port, timeout)
    monkeypatch.setattr(launcher, "running_workbench", guarded)
    monkeypatch.setattr(launcher, "DEFAULT_PORT", TEST_PORT)
    monkeypatch.setattr(cli, "DEFAULT_PORT", TEST_PORT)
    yield tried
    if tried:
        pytest.fail(f"the test tried what no test may do: {tried}")


def synthetic_table() -> pd.DataFrame:
    rows = [
        # sample_id, df, IUPAC, SMILES, base, alloy_family, medium, method, verdict, block, IE, year, DOI
        ("0001-00", True, "benzotriazole", "c1ccc2[nH]nnc2c1", "Cu", "copper", "NaCl", "impedance", "confirmed", "excorr_v1", 92.0, 2010, "10.1/a"),
        ("0001-01", True, "benzotriazole", "c1ccc2[nH]nnc2c1", "Cu", "copper", "NaCl", "weight loss", "confirmed", "excorr_v1", 88.5, 2010, "10.1/a"),
        ("M0002-1", True, "2-mercaptobenzothiazole", "S=c1[nH]c2ccccc2s1", "Fe", "mild steel", "HCl", "impedance", "mined_checked", "mined", 95.1, 2018, "10.1/b"),
        ("M0002-2", True, "thiourea", "NC(N)=S", "Fe", "mild steel", "HCl", "potentiodynamic polarization", "mined_checked", "mined", 71.0, 2018, "10.1/b"),
        ("M0003-1", False, "sodium nitrate", "O=[N+]([O-])[O-].[Na+]", "Mg", "Mg AZ31", "NaCl", "H2 evolution", "duplicate", "mined", -35.0, 2021, "10.1/c"),
        ("CD00001", True, "sodium salicylate", "O=C([O-])c1ccccc1O.[Na+]", "Mg", "Mg AZ31", "NaCl", "H2 evolution", "corrected", "cordata", 60.0, None, ""),
    ]
    cols = ["sample_id", "default_filter", "IUPAC", "isomeric_SMILES", "BaseMaterial", "alloy_family", "medium_family",
            "Method", "verdict", "source_block", "IE", "Year", "DOI"]
    df = pd.DataFrame(rows, columns=cols)
    df["Year"] = df["Year"].astype("Int64")
    n = len(df)
    df["Alloy"] = ["Cu", "Cu", "C1018", "C1018", "AZ31", "AZ31"]
    df["AggressiveComponent"] = ["3.5 % NaCl", "3.5 % NaCl", "1 M HCl", "1 M HCl", "0.05 M NaCl", "0.05 M NaCl"]
    df["medium_conc_M"] = [0.6, 0.6, 1.0, 1.0, 0.05, 0.05]
    df["conc_value"] = ["1", "1", "0.5", "", "10", ""]
    df["conc_unit"] = ["mM", "mM", "mM", "", "mM", ""]
    df["conc_mM"] = [1.0, 1.0, 0.5, np.nan, 10.0, 5.0]
    df["Temperatue_Celsius"] = [25.0, 25.0, 30.0, 30.0, 23.3, np.nan]
    df["duration_h"] = [24.0, 72.0, 0.5, 0.5, 48.0, np.nan]
    df["pH"] = [np.nan] * n
    df["locator"] = ["Table 2, row BTA", "Table 3", "Table 1", "Table 1", "", "Fig. 4 text"]
    # further columns of the release that other parts use (structure identity, validity, provenance flags)
    from rdkit import Chem
    df["inchikey"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in df["isomeric_SMILES"]]
    df["compound_key"] = df["inchikey"].str.split("-").str[0]
    df["value_ok"] = [True, True, True, True, False, True]
    df["repeats_values_of"] = ["", "", "", "", "", "10.1/a"]
    df["application"] = "in_solution"
    df["substrate_kind"] = "bare_metal"
    df["scope_flags"] = ["", "", "", "", "", "value_from_figure"]
    df["value_from_figure"] = ["", "", "", "", "", "yes"]
    df["paper_inconsistent"] = ""
    df["inhibitor_class"] = ["organic", "organic", "organic", "organic", "inorganic", "organic"]
    return df


@pytest.fixture()
def table_file(tmp_path) -> pathlib.Path:
    f = tmp_path / "excorr_test.parquet"
    synthetic_table().to_parquet(f)
    return f


@pytest.fixture()
def dataset(table_file) -> Dataset:
    return Dataset(table_file)


@pytest.fixture()
def config_dir(tmp_path, monkeypatch) -> pathlib.Path:
    d = tmp_path / "config"
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(d))
    monkeypatch.setenv("EXCORR_WORKBENCH_DATA_DIR", str(tmp_path / "datadir"))     # never the real data folder
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("EXCORR2_DATA", raising=False)
    monkeypatch.delenv("EXCORR2_URL", raising=False)
    return d


@pytest.fixture()
def client(dataset, config_dir) -> TestClient:
    return TestClient(create_app(dataset), base_url="http://127.0.0.1")


@pytest.fixture(scope="session")
def release() -> Dataset:
    path = os.environ.get("EXCORR2_DATA")
    if not path:
        pytest.skip("EXCORR2_DATA does not name the release table")
    return Dataset(path)
