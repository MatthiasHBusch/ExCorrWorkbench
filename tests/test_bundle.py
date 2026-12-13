"""The bundle of precomputed results (bundle.py): packed from the cache, checked and unpacked, fetched with the
release (file:// addresses, no network)."""
import hashlib
import json
import time
import zipfile

import pytest

from excorr_workbench import bundle, cli, config, release


def fake_cache(ds, cache):
    """A file at every place parts() names (the bundle only packs them, it does not read them)."""
    have = bundle.parts(ds, cache)
    for i, (kind, f) in enumerate(have):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(f"{kind} {i} ".encode() * 50)
    return have


def make_zip(path, manifest, files):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for name, data in files.items():
            z.writestr(name, data)
    return path


def quiet(*_):
    pass


def test_the_bundle_ships_every_portable_model_of_the_page():
    from excorr_workbench import prediction
    from excorr_workbench.modeling import predict
    assert set(bundle.BUNDLED_MODELS) == {m for m in prediction.MODELS if m in predict.PORTABLE_MODELS}


def test_built_and_installed(dataset, tmp_path):
    have = fake_cache(dataset, tmp_path / "a")
    kinds = [k for k, _ in have]
    assert kinds[:3] == ["map layout", "map placements", "calibration"]
    z = bundle.build(dataset, tmp_path / "out" / bundle.ASSET, compute=False, cache=tmp_path / "a", log=quiet)
    m = json.loads(zipfile.ZipFile(z).read("manifest.json"))
    assert (m["format"], m["build"], m["data_sha256"]) == (bundle.FORMAT, dataset.sha256[:12], dataset.sha256)
    assert [f["kind"] for f in m["files"]] == kinds and all(f["path"].startswith("cache/") for f in m["files"])
    assert "lightgbm" in m["made_with"] and "python" in m["made_with"]

    got = bundle.install(z, build=dataset.sha256[:12], cache=tmp_path / "b")
    assert got["installed"] == kinds and got["build"] == dataset.sha256[:12]
    for _, f in have:
        assert (tmp_path / "b" / f.relative_to(tmp_path / "a")).read_bytes() == f.read_bytes()
    assert not list((tmp_path / "b").rglob("*.tmp"))


def test_a_bundle_needs_every_part(dataset, tmp_path):
    have = fake_cache(dataset, tmp_path / "a")
    have[0][1].unlink()
    with pytest.raises(bundle.BundleError, match="lacks: map layout"):
        bundle.build(dataset, tmp_path / "b.zip", compute=False, cache=tmp_path / "a", log=quiet)
    assert not (tmp_path / "b.zip").exists()


def test_install_refuses_what_does_not_fit(dataset, tmp_path):
    fake_cache(dataset, tmp_path / "a")
    z = bundle.build(dataset, tmp_path / "b.zip", compute=False, cache=tmp_path / "a", log=quiet)
    target = tmp_path / "c"
    with pytest.raises(bundle.BundleError, match="data build"):
        bundle.install(z, build="0" * 12, cache=target)

    ok = b"layout"
    x, y, z = (f"cache/layout_{'b' * 12}_v1.parquet", f"cache/placed_{'b' * 12}_v1.parquet",
               f"cache/models/portable/{'b' * 12}__compact.lgbm.json.gz")
    rec = {"path": x, "kind": "map layout", "sha256": hashlib.sha256(ok).hexdigest()}
    base = {"format": bundle.FORMAT, "build": "b" * 12}
    cases = {
        "format": ({**base, "format": 99, "files": [rec]}, {x: ok}),
        "damaged": ({**base, "files": [rec, {**rec, "path": y}]}, {x: ok, y: b"other"}),
        "missing": ({**base, "files": [rec, {**rec, "path": z}]}, {x: ok}),
        "outside": ({**base, "files": [rec, {**rec, "path": "cache/../../evil.txt"}]},
                    {x: ok, "cache/../../evil.txt": ok}),
        # only the paths build() packs: a pickle would be unpickled at the next model load; nothing else either
        "does not hold": ({**base, "files": [rec, {**rec, "path": f"cache/models/{'b' * 12}__compact__vabc.pkl.gz"}]},
                          {x: ok, f"cache/models/{'b' * 12}__compact__vabc.pkl.gz": ok}),
        "does not hold ": ({**base, "files": [rec, {**rec, "path": "cache/models/portable/x.pkl"}]},
                           {x: ok, "cache/models/portable/x.pkl": ok}),
        "does not hold  ": ({**base, "files": [rec, {**rec, "path": "cache/workbench.log"}]},
                            {x: ok, "cache/workbench.log": ok}),
        "does not hold   ": ({**base, "files": [{**rec, "path": f"cache/layout_{'c' * 12}_v1.parquet"}]},
                             {f"cache/layout_{'c' * 12}_v1.parquet": ok}),          # another build's file
        "does not hold    ": ({**base, "files": [{**rec, "path": f"cache/layout_{'b' * 12}_v١.parquet"}]},
                              {f"cache/layout_{'b' * 12}_v١.parquet": ok}),     # an Arabic-Indic digit one
        "names no data build":({**base, "build": "../x", "files": [rec]}, {x: ok}),
        "outside ": ({**base, "files": [{**rec, "path": "elsewhere/x.parquet"}]}, {"elsewhere/x.parquet": ok}),
        "outside  ": ({**base, "files": [{**rec, "path": "/cache/x.parquet"}]}, {"/cache/x.parquet": ok}),
        "outside   ": ({**base, "files": [{**rec, "path": "cache/C:/x.parquet"}]}, {"cache/C:/x.parquet": ok}),
    }
    for word, (manifest, files) in cases.items():
        with pytest.raises(bundle.BundleError, match=word.strip()):
            bundle.install(make_zip(tmp_path / "bad.zip", manifest, files), cache=target)
        assert not target.exists(), word                      # checked before anything is written
    (tmp_path / "no.zip").write_bytes(b"not a zip")
    with pytest.raises(bundle.BundleError, match="not a bundle"):
        bundle.install(tmp_path / "no.zip", cache=target)
    with zipfile.ZipFile(tmp_path / "nm.zip", "w") as zf:
        zf.writestr("cache/x.parquet", ok)
    with pytest.raises(bundle.BundleError, match="no readable manifest"):
        bundle.install(tmp_path / "nm.zip", cache=target)


def test_the_download_installs_the_bundle(config_dir, dataset, table_file, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(cache))
    have = fake_cache(dataset, tmp_path / "made")
    z = bundle.build(dataset, tmp_path / bundle.ASSET, compute=False, cache=tmp_path / "made", log=quiet)
    monkeypatch.setenv("EXCORR2_URL", table_file.as_uri())
    monkeypatch.setenv("EXCORR2_BUNDLE_URL", z.as_uri())
    phases = []
    path, note = release.fetch(progress=quiet, phase=phases.append)
    assert phases == ["data", "bundle"] and path == config.default_data_path()
    assert note["bundle"]["installed"] == [k for k, _ in have] and "error" not in note["bundle"]
    for _, f in have:
        assert (cache / f.relative_to(tmp_path / "made")).read_bytes() == f.read_bytes()
    assert not (cache / "downloads" / bundle.ASSET).exists()          # the zip is not kept
    saved = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
    assert saved["bundle"]["installed"] == note["bundle"]["installed"]

    # a bundle of another build: the data still arrive, the app computes the rest itself
    other = make_zip(tmp_path / "other.zip", {"format": bundle.FORMAT, "build": "f" * 12, "files": []}, {})
    monkeypatch.setenv("EXCORR2_BUNDLE_URL", other.as_uri())
    path, note = release.fetch()
    assert path.exists() and "data build" in note["bundle"]["error"] and "installed" not in note["bundle"]
    monkeypatch.setenv("EXCORR2_BUNDLE_URL", (tmp_path / "gone.zip").as_uri())
    assert "failed" in release.fetch()[1]["bundle"]["error"]
    monkeypatch.delenv("EXCORR2_BUNDLE_URL")
    assert release.fetch()[1]["bundle"] is None

    # in the app: the page sees the phase and what was installed
    monkeypatch.setenv("EXCORR2_BUNDLE_URL", z.as_uri())
    d = release.Download()
    assert d.start()
    t0 = time.time()
    while d.status()["state"] == "running" and time.time() - t0 < 30:
        time.sleep(0.05)
    st = d.status()
    assert st["state"] == "done" and st["phase"] == "bundle" and st["bundle"]["installed"]


def test_github_offers_the_bundle_of_the_same_release(monkeypatch):
    answers = {"https://api.github.com/repos/o/excorr/releases?per_page=30": [
        {"tag_name": "v2.1", "assets": [{"name": bundle.ASSET, "browser_download_url": "new-bundle"}]},
        {"tag_name": "v2.0", "assets": [
            {"name": "excorr_v2_0.parquet", "browser_download_url": "data", "digest": "sha256:" + "1" * 64},
            {"name": bundle.ASSET, "browser_download_url": "bundle", "digest": "sha256:" + "2" * 64, "size": 5}]}],
        "https://zenodo.org/api/records/7": {"files": [
            {"key": "excorr_v2_0.parquet", "links": {"self": "zdata"}},
            {"key": bundle.ASSET, "checksum": "md5:" + "3" * 32, "links": {"self": "zbundle"}}]}}
    monkeypatch.setattr(release, "_json", lambda url: answers[url])
    monkeypatch.setitem(release.RELEASE, "github", "o/excorr")
    info = release.resolve()
    assert info["version"] == "v2.0" and info["bundle"] == {"url": "bundle", "checksum": "sha256:" + "2" * 64,
                                                            "size": 5}
    answers["https://api.github.com/repos/o/excorr/releases?per_page=30"][1]["assets"].pop()
    assert release.resolve()["bundle"] is None                 # never the bundle of another release
    monkeypatch.setitem(release.RELEASE, "github", None)
    monkeypatch.setitem(release.RELEASE, "zenodo_record", 7)
    assert release.resolve()["bundle"]["url"] == "zbundle"


def test_the_commands(dataset, table_file, tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(cache))
    fake_cache(dataset, tmp_path / "made")
    z = bundle.build(dataset, tmp_path / bundle.ASSET, compute=False, cache=tmp_path / "made", log=quiet)
    assert cli.main(["--install-bundle", str(z), "--data", str(table_file)]) == 0
    assert "installed into" in capsys.readouterr().out and (cache / "calibration").is_dir()
    other = make_zip(tmp_path / "other.zip", {"format": bundle.FORMAT, "build": "f" * 12, "files": []}, {})
    assert cli.main(["--install-bundle", str(other), "--data", str(table_file)]) == 1
    assert "data build" in capsys.readouterr().out

    built = []
    monkeypatch.setattr(bundle, "build", lambda ds, out, **kw: built.append((ds.sha256, out)))
    assert cli.main(["--build-bundle", str(tmp_path / "new.zip"), "--data", str(table_file)]) == 0
    assert built == [(dataset.sha256, str(tmp_path / "new.zip"))]
