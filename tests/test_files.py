"""File dialogs, the default place of the data file, and the download of the release (with a file:// address)."""
import hashlib
import json
import time
import urllib.error

import pytest
from fastapi.testclient import TestClient

from excorr_workbench import cli, config, files, release
from excorr_workbench.server import create_app

H = {"X-ExCorr": "1"}


# ---------------------------------------------------------------------------------------------- dialogs
def test_ask_returns_the_chosen_path_or_none(monkeypatch):
    seen = []
    monkeypatch.setattr(files, "_run", lambda args, timeout: seen.append(args) or r"C:\x\excorr_v2_0.parquet")
    assert files.ask("open", "data", "Pick") == r"C:\x\excorr_v2_0.parquet"
    assert seen[0]["types"][0] == ["ExCorr 2.0 release table", "*.parquet"] and seen[0]["types"][-1][0] == "All files"
    monkeypatch.setattr(files, "_run", lambda args, timeout: "")
    assert files.ask("save", "export") is None
    with pytest.raises(ValueError):
        files.ask("delete")


def test_one_dialog_at_a_time(monkeypatch):
    files._LOCK.acquire()
    try:
        with pytest.raises(files.DialogError, match="already open"):
            files.ask()
    finally:
        files._LOCK.release()


def test_dialog_api(client, monkeypatch):
    monkeypatch.setattr(files, "_run", lambda args, timeout: r"C:\x\pool.csv")
    assert client.post("/api/files/dialog", json={"purpose": "table"}, headers=H).json() == {"path": r"C:\x\pool.csv"}

    def broken(args, timeout):
        raise files.DialogError("No file dialog could be opened (no display).")
    monkeypatch.setattr(files, "_run", broken)
    r = client.post("/api/files/dialog", json={}, headers=H)
    assert r.status_code == 409 and "no display" in r.json()["detail"]
    assert client.post("/api/files/dialog", json={"kind": "nope"}, headers=H).status_code == 400


# ---------------------------------------------------------------------------------------------- default place
def test_data_path_falls_back_to_the_data_folder(config_dir, table_file):
    assert config.data_path() is None
    dest = config.default_data_path()
    dest.parent.mkdir(parents=True)
    dest.write_bytes(table_file.read_bytes())
    assert config.data_path() == dest
    config.save({"data": str(table_file)})                    # a choice of one's own comes first
    assert config.data_path() == table_file


# ---------------------------------------------------------------------------------------------- download
def test_download_checks_the_checksum(config_dir, table_file, tmp_path):
    url = table_file.as_uri()
    good = hashlib.sha256(table_file.read_bytes()).hexdigest()
    steps = []
    out = release.download(url, tmp_path / "a.parquet", good, progress=lambda d, t: steps.append((d, t)))
    assert out.read_bytes() == table_file.read_bytes() and steps[-1] == (out.stat().st_size, out.stat().st_size)
    with pytest.raises(release.DownloadError, match="checksum"):
        release.download(url, tmp_path / "b.parquet", "0" * 64)
    assert not (tmp_path / "b.parquet").exists() and not (tmp_path / "b.parquet.part").exists()
    with pytest.raises(release.DownloadError, match="failed"):
        release.download((tmp_path / "missing.parquet").as_uri(), tmp_path / "c.parquet")


def test_a_broken_download_keeps_the_good_file(config_dir, table_file, tmp_path, monkeypatch, capsys):
    """An address of one's own has no checksum: a file that is no usable table (15 bytes, a parquet file without the
    columns) must not replace the release in place, neither from the command nor in the app; no .part stays."""
    import pandas as pd
    dest = config.default_data_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(table_file.read_bytes())
    good = dest.read_bytes()
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet!!")
    other = tmp_path / "other.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(other)
    for bad, why in ((broken, "not a parquet file"), (other, "lacks columns")):
        assert cli.main(["--download", "--url", bad.as_uri()]) == 1
        out = capsys.readouterr().out
        assert why in out and "was kept" in out and "done" not in out
        assert dest.read_bytes() == good and not dest.with_name(dest.name + ".part").exists()
    monkeypatch.setitem(release.RELEASE, "github", None)
    monkeypatch.setenv("EXCORR2_URL", broken.as_uri())
    app = create_app(None, "No data file found yet.")
    c = TestClient(app, base_url="http://127.0.0.1")
    c.post("/api/data/download", json={}, headers=H)
    st = wait(app.state.download)
    assert st["state"] == "failed" and "not a parquet file" in st["error"] and dest.read_bytes() == good
    assert not dest.with_name(dest.name + ".part").exists() and app.state.dataset is None
    monkeypatch.setenv("EXCORR2_URL", table_file.as_uri())                 # a good one still replaces it
    assert cli.main(["--download"]) == 0 and "done" in capsys.readouterr().out


def wait(st, timeout=20):
    t0 = time.time()
    while st.status()["state"] == "running" and time.time() - t0 < timeout:
        time.sleep(0.05)
    return st.status()


def test_first_start_downloads_and_loads(config_dir, table_file, monkeypatch):
    monkeypatch.setitem(release.RELEASE, "github", None)
    app = create_app(None, "No data file found yet.", auto_download=True)       # no address known: nothing starts
    assert app.state.download.status()["state"] == "idle"
    c = TestClient(app, base_url="http://127.0.0.1")
    assert c.post("/api/data/download", json={}, headers=H).status_code == 409

    monkeypatch.setenv("EXCORR2_URL", table_file.as_uri())
    app = create_app(None, "No data file found yet.", auto_download=True)
    st = wait(app.state.download)
    assert st["state"] == "done" and st["path"] == str(config.default_data_path())
    c = TestClient(app, base_url="http://127.0.0.1")
    m = c.get("/api/meta").json()
    assert m["data"]["rows"] == 6 and m["data_error"] is None
    assert m["release"]["sources"][0] == table_file.as_uri() and m["release"]["download"]["state"] == "done"
    note = json.loads(config.default_data_path().with_name("excorr_v2_0.parquet.json").read_text(encoding="utf-8"))
    assert note["source"] == table_file.as_uri() and not note["checksum_checked"]
    assert config.data_path() == config.default_data_path()


def test_download_api_and_command(config_dir, table_file, monkeypatch, capsys):
    monkeypatch.setitem(release.RELEASE, "github", None)
    monkeypatch.setenv("EXCORR2_URL", table_file.as_uri())
    app = create_app(None, "No data file found yet.")
    c = TestClient(app, base_url="http://127.0.0.1")
    assert c.post("/api/data/download", json={}, headers=H).json()["state"] in ("running", "done")
    assert wait(app.state.download)["state"] == "done" and c.get("/api/meta").json()["data"]["rows"] == 6
    config.default_data_path().unlink()
    assert cli.main(["--download"]) == 0 and config.default_data_path().is_file()
    monkeypatch.delenv("EXCORR2_URL")
    assert cli.main(["--download"]) == 2 and "No download address" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- GitHub, Zenodo
def test_the_release_comes_from_the_excorr_repository():
    assert release.RELEASE["github"] == "MatthiasHBusch/ExCorr2.0"


def test_github_first_then_zenodo(config_dir, table_file, monkeypatch, tmp_path):
    sha = "sha256:" + hashlib.sha256(table_file.read_bytes()).hexdigest()
    md5 = "md5:" + hashlib.md5(table_file.read_bytes()).hexdigest()
    answers = {
        "https://api.github.com/repos/o/excorr/releases?per_page=30": [
            {"tag_name": "v2.1-docs", "assets": [{"name": "manual.pdf", "browser_download_url": "x"}]},
            {"tag_name": "v2.1-rc", "prerelease": True, "assets": [
                {"name": "excorr_v2_0.parquet", "browser_download_url": "y", "digest": "sha256:" + "1" * 64}]},
            {"tag_name": "v2.0.1", "assets": [
                {"name": "other.csv", "browser_download_url": "x"},
                {"name": "excorr_v2_0.parquet", "browser_download_url": table_file.as_uri(), "digest": sha,
                 "size": 10}]}],
        "https://zenodo.org/api/records/123": {"metadata": {"version": "2.0"}, "files": [
            {"key": "excorr_v2_0.parquet", "checksum": md5, "size": 10, "links": {"self": table_file.as_uri()}}]},
    }
    asked = []

    def fake(url):
        asked.append(url)
        if url not in answers:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return answers[url]
    monkeypatch.setattr(release, "_json", fake)
    monkeypatch.setitem(release.RELEASE, "github", "o/excorr")
    monkeypatch.setitem(release.RELEASE, "zenodo_record", 123)
    assert [s["kind"] for s in release.sources()] == ["github", "zenodo"]
    info = release.resolve()
    assert (info["version"], info["checksum"], info["source"]) == ("v2.0.1", sha, "GitHub o/excorr")
    path, note = release.fetch(tmp_path / "g.parquet")
    assert note["checksum_checked"] and path.read_bytes() == table_file.read_bytes()

    monkeypatch.setitem(release.RELEASE, "github", "o/private")            # 404: not public yet -> Zenodo
    info = release.resolve()
    assert info["source"] == "Zenodo 123" and info["checksum"] == md5
    assert release.fetch(tmp_path / "z.parquet")[1]["checksum_checked"]

    answers["https://api.github.com/repos/o/excorr/releases?per_page=30"] = [
        {"tag_name": "v3", "assets": [{"name": "excorr_v2_0.parquet", "browser_download_url": table_file.as_uri(),
                                       "digest": "sha256:" + "0" * 64}]}]
    monkeypatch.setitem(release.RELEASE, "github", "o/excorr")
    with pytest.raises(release.DownloadError, match="checksum"):
        release.fetch(tmp_path / "bad.parquet")

    monkeypatch.setitem(release.RELEASE, "github", "o/private")
    monkeypatch.setitem(release.RELEASE, "zenodo_record", None)
    with pytest.raises(release.DownloadError, match="no public release"):
        release.resolve()
    monkeypatch.setitem(release.RELEASE, "github", None)
    with pytest.raises(release.DownloadError, match="No download address"):
        release.resolve()
    assert all("api.github.com" in u or "zenodo.org" in u for u in asked)


# ---------------------------------------------------------------------------------------------- where the data are
def test_a_saved_file_that_is_gone_does_not_hide_the_release(config_dir, table_file):
    config.save({"data": str(table_file) + ".gone"})
    assert config.data_source() == (config.clean_path(str(table_file) + ".gone"),
                                    "the saved setting (the file is not there any more)")
    dest = config.default_data_path()
    dest.parent.mkdir(parents=True)
    dest.write_bytes(table_file.read_bytes())
    assert config.data_source() == (dest, "the downloaded release in the data folder")


def test_the_agent_finds_the_downloaded_release(config_dir, table_file):
    from excorr_workbench.mcp_server import Workbench
    dest = config.default_data_path()
    dest.parent.mkdir(parents=True)
    dest.write_bytes(table_file.read_bytes())
    path, how = Workbench()._path()
    assert path == dest and "data folder" in how


# ---------------------------------------------------------------------------------------------- start and stop
def test_quit_and_headers(client):
    r = client.get("/index.html")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers["Cache-Control"] == "no-cache"
    assert client.post("/api/quit", json={}, headers=H).status_code == 409        # not started by the command

    class Server:
        should_exit = False
    client.app.state.server = Server()
    assert client.post("/api/quit", json={}, headers=H).json() == {"stopping": True}
    assert client.app.state.server.should_exit


def test_without_a_console_output_goes_to_a_log_file(config_dir, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    log = cli._console_or_log()
    try:
        print("hello")
        assert log.parent == config.cache_dir() and "hello" in log.read_text(encoding="utf-8")
    finally:
        sys.stdout.close()
