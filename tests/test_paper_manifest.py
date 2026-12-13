"""modeling/paper/ holds frozen copies of the paper's code and one data file. This test runs always (no data, no
paper folder needed) and fails on any change: a file edited, added or removed.

An intended change (re-vendoring a file from the experiments/ folder of the release, adding a marked data file) updates
MANIFEST in the same commit and says why. Digests are SHA-256 of the file's bytes, with CRLF read as LF for the code
and text files (the checkout may convert line endings); fs_steel_papers.csv is compared byte for byte (.gitattributes
keeps its bytes), and its digest is that of the release's file."""
import hashlib
import pathlib

import excorr_workbench.modeling as modeling

PAPER = pathlib.Path(modeling.__file__).with_name("paper")
EXACT = {"fs_steel_papers.csv"}
MANIFEST = {
    "__init__.py": "5c4b98bd33c9861c9d39d3183c0b4ac68a4bd4299903d4db404fe4bc1df1ac13",
    "alloy.py": "b275bdecb5ebff517acb125748868fbbe74bc3aa67f9a7fac10d7da01eb04f68",
    "data.py": "1609b84fb3435477d683892496fc6e4c2e8fa9647610f62429bb1c506ef078a4",
    "fam.py": "f2bf2cfad483d2157a45d60695abc59e1fe9006941dd59b542a3eb8522744849",
    "fm_fewshot.py": "f840237439d9e7d84a8e64993d2edbe5c55c5398bbf25e456430021dc54b67e0",
    "fs_steel_papers.csv": "dd9215101774b66b7345f7fcf61e9e07991b7175c90c158c1cfffccff86a3102",
    "fs_steel_papers.SOURCE.txt": "95450d19af40fd8121d0af0efe707b9836c21f756782bab1b3090414f5acc556",
    "harmonize.py": "99e697c5d4381b72faea65ef0d4945575766c6f540e811a2ac89581c2ddf5699",
    "NOTICE.txt": "aed5bceea3c9ee1a4164b290cfa2326b4dd852559d6abfc939c8d7a9ad31e2b5",     # source and licence
    "models.py":"603e3481c18510bd25dbff37b06a657fba8848cb5624c55f32e06c7c069d938f",
    "rankm.py": "48f508c412affce4f5333078471d4f27a19594ff9195a7db195a8ad4d83d7e8d",
    "sar.py": "33a601a6bc06ad1f216348b74bc2857e7243a5c9292286e3ec4384bb40e64580",
    "score.py": "1a2c9ddb626e6a7b5efc7431c368af7bcd9461dc82d3f3c6542d308a299bfc2c",
    "split.py": "1912efbd08ebaf2c0573456162071d74e29ef161ce867cb959b544f0ccc612ff",
}


def digest(path: pathlib.Path) -> str:
    b = path.read_bytes()
    if path.name not in EXACT:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def test_paper_folder_is_frozen():
    files = {f.name for f in PAPER.iterdir() if f.is_file() and f.suffix not in (".pyc", ".pyo")}
    assert files == set(MANIFEST), (f"files added: {sorted(files - set(MANIFEST))}, "
                                    f"removed: {sorted(set(MANIFEST) - files)}")
    changed = [name for name, want in MANIFEST.items() if digest(PAPER / name) != want]
    assert not changed, f"frozen copies changed: {changed} (update MANIFEST only for an intended re-vendoring)"
    assert not [d.name for d in PAPER.iterdir() if d.is_dir() and d.name != "__pycache__"], "no sub-folders expected"
