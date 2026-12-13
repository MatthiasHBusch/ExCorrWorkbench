from excorr_workbench import cli


def test_a_second_start_opens_the_running_workbench(monkeypatch):
    opened = []
    running = {"app": "ExCorr Workbench", "data": {"path": r"C:\data\excorr_v2_0.parquet"}}
    monkeypatch.setattr(cli, "running_workbench", lambda port, timeout=0.5: running if port == 8799 else None)
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    cli.main(["--port", "8799"])                       # returns at once: no server is started
    assert opened == ["http://127.0.0.1:8799/"]
    cli.main(["--port", "8799", "--data", r'"C:\data\excorr_v2_0.parquet"'])   # the same file, as pasted
    assert len(opened) == 2
    assert cli.same_data(running, None) and not cli.same_data(running, r"C:\otherile.parquet")


def test_nothing_answers_on_a_free_port():
    assert cli.running_workbench(cli.free_port(8790), timeout=0.2) is None


def test_meta_names_the_app(client):
    assert client.get("/api/meta").json()["app"] == "ExCorr Workbench"
