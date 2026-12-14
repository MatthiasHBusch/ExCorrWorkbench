"""The launcher of the Windows installation (launcher.py): one server however often it is clicked, a message instead
of nothing whenever the start fails, the note of the running server and who owns it. Without a display: the window is
replaced by NoWindow, the message box and the browser by lists. Never port 8750."""
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

import pytest

from excorr_workbench import cli, launcher

WIN = pytest.mark.skipif(sys.platform != "win32", reason="named mutex: Windows only")
REAL_OPEN_WINDOW = launcher.open_window      # the conftest replaces it in every test (forbidden): no real Edge


@pytest.fixture()
def mutex(monkeypatch):
    """A mutex name of this test only (a workbench running on this computer is not disturbed)."""
    name = f"ExCorrWorkbenchTest-{uuid.uuid4().hex}"
    monkeypatch.setattr(launcher, "MUTEX", name)
    yield name
    launcher.release_mutex(name)


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EXCORR_WORKBENCH_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("EXCORR_WORKBENCH_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("EXCORR_WORKBENCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("EXCORR2_DATA", raising=False)
    monkeypatch.delenv("EXCORR2_URL", raising=False)
    return tmp_path / "cache"


class Recorder(list):
    def __call__(self, x):
        self.append(x)


def fake_workbench(data_path=None):
    """A server that answers /api/meta like a workbench; (server, port)."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"app": "ExCorr Workbench", "data": {"path": data_path} if data_path else None}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, s.server_address[1]


def quit_server(port):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/quit", data=b"{}", method="POST",
                                 headers={"X-ExCorr": "1", "Content-Type": "application/json"})
    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=5).read()


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


@WIN
def test_the_mutex_tells_the_first_from_the_second(mutex):
    assert not launcher.mutex_exists()
    assert launcher.hold_mutex() is True             # the first holder keeps it
    assert launcher.mutex_exists()
    assert launcher.hold_mutex() is False            # a second start: told, and keeps no handle of its own
    assert len(launcher._HELD[mutex]) == 1
    assert launcher.hold_mutex(keep=True) is False   # a server keeps one in any case
    assert len(launcher._HELD[mutex]) == 2
    launcher.release_mutex()
    assert not launcher.mutex_exists()


@WIN
def test_two_quick_starts_start_one_server(mutex, cache, table_file):
    """Two launchers at the same moment (threads of one process, as two clicks): one server, one browser tab, the
    second launcher waits for the first and ends."""
    port = cli.free_port(18870)
    opened, told, results = Recorder(), Recorder(), {}
    args = ["--data", str(table_file), "--port", str(port)]

    def click(name):
        results[name] = launcher.main(args, launcher.NoWindow, told, opened)

    clicks = [threading.Thread(target=click, args=(name,)) for name in ("a", "b")]
    for t in clicks:
        t.start()
    for _ in range(600):
        if results:
            break
        time.sleep(0.1)
    assert list(results.values()) == [0]                         # one launcher ended once the other answered ...
    assert sum(t.is_alive() for t in clicks) == 1                # ... the other one runs the server
    assert launcher.running_workbench(port, 2) is not None
    for p in range(port + 1, port + 4):
        assert launcher.running_workbench(p, 0.3) is None        # no second server on the next ports
    for _ in range(50):                                          # the first one opens the browser once it listens
        if opened:
            break
        time.sleep(0.1)
    assert opened == [f"http://127.0.0.1:{port}/"] and told == []
    quit_server(port)
    for t in clicks:
        t.join(30)
    assert results == {"a": 0, "b": 0} and launcher.read_note() == {}


def test_the_note_is_removed_only_by_its_writer(cache):
    f = launcher.write_note(18861)
    assert launcher.read_note() == {"pid": os.getpid(), "port": 18861, "version": launcher.__version__}
    f.write_text(json.dumps({"pid": os.getpid() + 1, "port": 18862}), encoding="utf-8")   # another server since
    launcher.remove_note(f)
    assert launcher.read_note()["port"] == 18862
    f.write_text(json.dumps({"pid": os.getpid(), "port": 18861}), encoding="utf-8")
    launcher.remove_note(f)
    assert not f.exists() and launcher.read_note() == {}
    launcher.remove_note(f)                          # gone already: no error
    launcher.remove_note(None)


def test_a_second_server_leaves_the_note_of_a_running_one(cache):
    """A server started with --new while another runs must not take over the other's note (and remove it later)."""
    f = launcher.note_file()
    f.parent.mkdir(parents=True)
    other = os.getppid()                             # a process that runs: the one that started the tests
    assert launcher.alive(other) and not launcher.alive(dead_pid())
    f.write_text(json.dumps({"pid": other, "port": 18863}), encoding="utf-8")
    assert launcher.write_note(18864) is None and launcher.read_note()["port"] == 18863
    launcher.remove_note(f)                          # not ours: stays
    assert launcher.read_note()["port"] == 18863
    f.write_text(json.dumps({"pid": dead_pid(), "port": 18863}), encoding="utf-8")   # left by a crashed server
    assert launcher.write_note(18864) == f and launcher.read_note()["pid"] == os.getpid()


@pytest.mark.parametrize("error, says", [
    (SystemExit("No free port between 18750 and 18769."), "No free port between 18750 and 18769."),
    (ImportError("No module named 'rdkit'"), "missing or broken"),
    (SystemExit(1), "stopped before it listened"),
    (RuntimeError("boom"), "RuntimeError: boom"),
])
def test_a_failed_start_shows_a_message_with_the_log(cache, monkeypatch, error, says):
    def prepare(args, log):
        raise error
    monkeypatch.setattr(cli, "prepare", prepare)
    monkeypatch.setattr(launcher, "console_or_log", lambda: cache / "workbench.log")
    told, opened = Recorder(), Recorder()
    assert launcher.first(launcher.parse(["--port", "18750"]), launcher.NoWindow, told, opened) == 1
    assert len(told) == 1 and opened == []
    assert says in told[0] and "could not start" in told[0] and str(cache / "workbench.log") in told[0]


def test_a_log_that_cannot_be_written_shows_a_message(cache, monkeypatch):
    """Under pythonw the log is the only output: when it cannot be opened, the person still gets a message."""
    def no_log():
        raise PermissionError(13, "The process cannot access the file")
    monkeypatch.setattr(launcher, "console_or_log", no_log)
    started = Recorder()
    monkeypatch.setattr(launcher.Start, "run", lambda self: started.append(1))
    told = Recorder()
    assert launcher.first(launcher.parse([]), launcher.NoWindow, told, Recorder()) == 1
    assert started == [] and len(told) == 1
    assert "could not start" in told[0] and "workbench.log" in told[0] and "cannot be written" in told[0]


def test_every_other_failure_ends_in_a_message(cache, monkeypatch):
    told = Recorder()

    def broken(*a, **k):
        raise OSError("no kernel32")
    monkeypatch.setattr(launcher, "hold_mutex", broken)
    assert launcher.main([], launcher.NoWindow, told, Recorder()) == 1
    assert "could not start" in told[-1] and "no kernel32" in told[-1]
    assert launcher.main(["--port", "x"], launcher.NoWindow, told, Recorder()) == 2       # wrong options
    assert "Wrong options" in told[-1]


def test_a_start_opens_the_browser_when_it_listens_and_ends_with_quit(mutex, cache, table_file):
    port = cli.free_port(18830)
    told, opened = Recorder(), Recorder()
    result = {}
    args = launcher.parse(["--data", str(table_file), "--port", str(port)])
    t = threading.Thread(target=lambda: result.update(code=launcher.first(args, launcher.NoWindow, told, opened)))
    t.start()
    for _ in range(300):
        if opened or result:
            break
        time.sleep(0.1)
    assert opened == [f"http://127.0.0.1:{port}/"] and told == []
    assert launcher.running_workbench(port, timeout=2)["data"] is not None        # the data file was loaded
    assert launcher.read_note()["port"] == port and launcher.find_running()[0] == opened[0]
    quit_server(port)
    t.join(30)
    assert result == {"code": 0} and launcher.read_note() == {}       # the note goes with the server
    assert launcher.running_workbench(port, timeout=0.5) is None


def test_a_second_start_opens_the_running_workbench(cache):
    s, port = fake_workbench()
    try:
        launcher.write_note(port)
        opened = Recorder()
        shown = []
        r = launcher.second(launcher.parse([]), lambda text: shown.append(text) or launcher.NoWindow(), Recorder(),
                            opened)
        assert r == 0 and opened == [f"http://127.0.0.1:{port}/"] and shown == []
    finally:
        s.shutdown()


def test_a_second_start_finds_a_workbench_without_a_note_on_another_port(cache, monkeypatch):
    """No note (another cache folder) and the workbench not on the first port: the ports the server tries are
    scanned, quickly, behind the window."""
    s, port = fake_workbench()
    try:
        monkeypatch.setattr(launcher, "mutex_exists", lambda *a: True)
        opened, told = Recorder(), Recorder()
        t0 = time.monotonic()
        r = launcher.second(launcher.parse(["--port", str(port - 7)]), launcher.NoWindow, told, opened, wait=30)
        assert r == 0 and opened == [f"http://127.0.0.1:{port}/"] and told == []
        assert time.monotonic() - t0 < 5
    finally:
        s.shutdown()


def test_a_second_start_waits_for_the_first_and_leaves_it_the_browser(cache, monkeypatch):
    s, port = fake_workbench()
    try:
        monkeypatch.setattr(launcher, "mutex_exists", lambda *a: True)     # the first start holds it
        orig = launcher.find_running
        state = {"n": 0}

        def not_yet(port_, scan=False):                                    # ... and listens a moment later
            state["n"] += 1
            if state["n"] == 3:
                launcher.write_note(port)
            return orig(port_, scan) if state["n"] >= 3 else None
        monkeypatch.setattr(launcher, "find_running", not_yet)
        opened, told, shown = Recorder(), Recorder(), []
        r = launcher.second(launcher.parse(["--port", str(cli.free_port(18850))]),
                            lambda text: shown.append(text) or launcher.NoWindow(), told, opened, wait=20)
        assert r == 0 and opened == [] and told == [] and shown == [launcher.ALREADY]
    finally:
        s.shutdown()


def test_a_second_start_gives_up_with_a_message_or_starts_itself(cache, monkeypatch):
    args = launcher.parse(["--port", str(cli.free_port(18780))])
    monkeypatch.setattr(launcher, "mutex_exists", lambda *a: True)         # the other one hangs
    told = Recorder()
    t0 = time.monotonic()
    assert launcher.second(args, launcher.NoWindow, told, Recorder(), wait=0.2) == 1
    assert "still starting" in told[0] and "workbench.log" in told[0] and time.monotonic() - t0 < 10
    assert launcher.WAIT_FOR_FIRST <= 60                                    # what a person waits at most
    monkeypatch.setattr(launcher, "mutex_exists", lambda *a: False)        # the other one has ended
    assert launcher.second(args, launcher.NoWindow, Recorder(), Recorder(), wait=5) == launcher.RETRY


def test_a_second_start_with_another_data_file_starts_its_own(cache, tmp_path):
    """As on the command line (cli.same_data): --data naming another file than the running workbench's is not
    answered by opening the running one."""
    s, port = fake_workbench(str(tmp_path / "a.parquet"))
    try:
        launcher.write_note(port)
        opened = Recorder()
        assert launcher.second(launcher.parse(["--data", str(tmp_path / "b.parquet")]), launcher.NoWindow,
                               Recorder(), opened) == launcher.OWN and opened == []
        assert launcher.second(launcher.parse(["--data", str(tmp_path / "a.parquet")]), launcher.NoWindow,
                               Recorder(), opened) == 0 and len(opened) == 1
    finally:
        s.shutdown()


# ---------------------------------------------------------------------------------------------- the app window
class FakeEdge:
    """The Edge process the launcher started (only its pid and poll are used)."""
    pid = 999_999_999                             # no real process has this pid

    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True


class Profile:
    """The profile's Edge as watch_window and close_window see it: browser pids and whether a window shows."""

    def __init__(self):
        self.pids, self.window, self.closed = set(), False, 0

    def state(self):
        return set(self.pids), self.window

    def close_all(self, pids=None):                # what WM_CLOSE to every window does
        self.closed += 1
        self.pids, self.window = set(), False


class Clock:
    """A clock that a scripted state moves forward (watch_window's sleep advances it)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def scripted(clock, steps):
    """A state function: steps = [(from_time, pids, window), ...]; the last step that has begun applies."""
    def state():
        now = [s for s in steps if s[0] <= clock.t][-1]
        return set(now[1]), now[2]
    return state


class Server:
    should_exit = False


def test_edge_is_found_in_the_registry_or_the_usual_folders(tmp_path, monkeypatch):
    assert launcher.edge_path(str(tmp_path / "missing" / "msedge.exe")) is None     # a given path that is not there
    exe = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    assert launcher.edge_path(str(exe)) == exe
    monkeypatch.setattr(launcher, "APP_PATHS", r"SOFTWARE\ExCorrWorkbenchTest\NoSuchKey\msedge.exe")
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        monkeypatch.setenv(var, str(tmp_path / "nothing"))
    assert launcher.edge_path() is None
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert launcher.edge_path() == (exe if sys.platform == "win32" else None)


@WIN
def test_edge_of_this_computer_is_found_through_app_paths():
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, launcher.APP_PATHS) as k:
            registered = winreg.QueryValueEx(k, "")[0]
    except OSError:
        pytest.skip("no App Paths entry for msedge.exe on this computer")
    assert launcher.edge_path() is not None and launcher.edge_path().name.lower() == "msedge.exe"
    assert registered


def test_the_window_runs_edge_in_app_mode_with_its_own_profile(cache, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "profile_browsers", lambda *a, **k: set())
    exe = tmp_path / "msedge.exe"
    exe.write_bytes(b"")
    calls = []
    proc = REAL_OPEN_WINDOW("http://127.0.0.1:18796/", str(exe), popen=lambda cmd, **kw: calls.append(cmd) or "proc")
    assert proc == "proc" and calls[0][0] == str(exe)
    assert f"--app=http://127.0.0.1:18796/?window=1" in calls[0]
    assert f"--user-data-dir={cache / 'window'}" in calls[0] and (cache / "window").is_dir()
    assert "--no-first-run" in calls[0] and "--no-default-browser-check" in calls[0]

    def fails(cmd, **kw):
        raise OSError("cannot start")
    assert REAL_OPEN_WINDOW("http://127.0.0.1:18796/", str(exe), popen=fails) is None
    assert REAL_OPEN_WINDOW("http://127.0.0.1:18796/", str(tmp_path / "none.exe"), popen=fails) is None


def test_the_profile_is_told_not_to_translate_and_kept_small(cache, monkeypatch):
    running = set()
    monkeypatch.setattr(launcher, "profile_browsers", lambda *a, **k: running)
    prefs = cache / "window" / "Default" / "Preferences"
    prefs.parent.mkdir(parents=True)
    prefs.write_text(json.dumps({"signin": {"allowed": True, "other": 1}, "intl": {"x": "de"}}), encoding="utf-8")
    launcher.prepare_profile()
    got = json.loads(prefs.read_text(encoding="utf-8"))
    assert got["signin"] == {"allowed": True, "other": 1} and got["translate"] == {"enabled": False}
    assert got["intl"] == {"x": "de"}                                   # nothing else changes
    prefs.write_text("not json", encoding="utf-8")
    launcher.prepare_profile()
    assert json.loads(prefs.read_text(encoding="utf-8")) == launcher.PROFILE_PREFS
    for name in ("BrowserMetrics", "Default/Cache", "GrShaderCache"):
        (cache / "window" / name).mkdir(parents=True)
        (cache / "window" / name / "f").write_bytes(b"x" * 10)
    (cache / "window" / "Default" / "Local Storage").mkdir()
    running.add(1)                                                       # Edge runs: nothing is touched
    launcher.tidy_profile()
    assert (cache / "window" / "BrowserMetrics").exists()
    running.clear()
    launcher.tidy_profile()
    assert not (cache / "window" / "BrowserMetrics").exists() and not (cache / "window" / "Default" / "Cache").exists()
    assert (cache / "window" / "Default" / "Local Storage").exists() and prefs.exists()


def test_the_browser_processes_of_the_profile_are_told_by_their_command_line(tmp_path):
    p = tmp_path / "cache" / "window"
    procs = [
        (1, rf'"C:\Edge\msedge.exe" --app=http://x/ --user-data-dir={p} --no-first-run'),
        (2, rf'"C:\Edge\msedge.exe" --type=renderer --user-data-dir={p} --lang=de'),                 # a helper
        (3, rf'"C:\Edge\msedge.exe" --user-data-dir="{p}" --flag-switches-begin'),                  # quoted
        (4, rf'"C:\Edge\msedge.exe" --user-data-dir={p}2 --app=http://x/'),                         # another profile
        (5, r'"C:\Edge\msedge.exe" --profile-directory=Default'),                                    # the person's Edge
        (6, rf'"C:\Edge\msedge.exe" --user-data-dir={str(p).upper()}'),                               # case
    ]
    assert launcher.profile_browsers(p, procs) == {1, 3, 6}


@WIN
def test_the_edge_processes_of_this_computer_can_be_read():
    procs = launcher._edge_processes()          # read only; no process of the person is touched
    assert all(isinstance(pid, int) and isinstance(cmd, str) for pid, cmd in procs)
    assert launcher.profile_browsers(processes=procs) == set()       # no Edge runs with the tests' profile


def test_without_edge_or_when_asked_the_default_browser_opens(cache):
    opened, apps = Recorder(), []
    edge = FakeEdge()
    args = launcher.parse([])
    assert launcher.present("u", args, opened, lambda url, e=None: apps.append(url) or edge) is edge
    assert opened == [] and apps == ["u"]
    assert launcher.present("u", args, opened, lambda url, e=None: None) is None and opened == ["u"]   # no Edge
    assert launcher.present("u", launcher.parse(["--browser"]), opened, lambda url, e=None: 1 / 0) is None
    from excorr_workbench import config
    config.save({"window": False})                     # the setting: back to the default browser
    assert launcher.present("u", args, opened, lambda url, e=None: 1 / 0) is None and opened == ["u", "u", "u"]
    assert launcher.present("u", launcher.parse(["--window"]), opened, lambda url, e=None: edge) is edge


def test_a_window_closed_four_seconds_after_the_start_stops_the_server():
    """The reviewer's case: no rule on timing; the window was seen, then none is left."""
    c, s, opened = Clock(), Server(), Recorder()
    state = scripted(c, [(0, [], False), (0.8, [11], False), (1.5, [11], True), (4.0, [], False)])
    assert launcher.watch_window(s, "u", opened, state, c.sleep, c) == "closed"
    assert s.should_exit and opened == [] and 5.0 <= c.t <= 7.0


def test_windows_of_a_second_click_or_a_relaunched_edge_keep_the_server():
    """Whatever Edge process shows the profile's window (the first one, one that took over a second click's window,
    a relaunched one), the server lives until no window of the profile is left."""
    c, s = Clock(), Server()
    state = scripted(c, [(0, [11], True), (10, [11, 12], True), (20, [12], True), (30, [21], True), (40, [], False)])
    assert launcher.watch_window(s, "u", Recorder(), state, c.sleep, c) == "closed" and 40 <= c.t <= 43
    c, s = Clock(), Server()                       # a moment without a window (a relaunch) is not an end
    state = scripted(c, [(0, [11], True), (5, [], False), (5.5, [12], True), (20, [], False)])
    assert launcher.watch_window(s, "u", Recorder(), state, c.sleep, c) == "closed" and c.t >= 20


def test_no_window_means_the_default_browser_and_a_running_server():
    c, s, opened = Clock(), Server(), Recorder()
    state = scripted(c, [(0, [], False)])                                # Edge never shows anything
    assert launcher.watch_window(s, "u", opened, state, c.sleep, c, appear=30) == "no window"
    assert opened == ["u"] and not s.should_exit and 30 <= c.t <= 31
    c, s, opened = Clock(), Server(), Recorder()
    state = scripted(c, [(0, [11], False), (2, [], False)])               # Edge ended before showing a window
    assert launcher.watch_window(s, "u", opened, state, c.sleep, c) == "no window"
    assert opened == ["u"] and not s.should_exit and c.t < 3
    c, s = Clock(), Server()
    s.should_exit = True                                                  # 'quit' before any window
    assert launcher.watch_window(s, "u", Recorder(), scripted(c, [(0, [], False)]), c.sleep, c) == "stopped"


def first_with_window(table_file, profile, port):
    result = {}
    edge = FakeEdge()
    args = launcher.parse(["--data", str(table_file), "--port", str(port)])
    t = threading.Thread(target=lambda: result.update(code=launcher.first(
        args, launcher.NoWindow, Recorder(), Recorder(), lambda url, e=None: profile.pids.add(7) or edge)))
    t.start()
    for _ in range(300):
        if launcher.running_workbench(port, 0.3):
            break
        time.sleep(0.1)
    return t, result, edge


def test_the_server_lives_as_long_as_its_window(mutex, cache, table_file, monkeypatch):
    """First start with the app window (Edge stubbed): the window shows; the person closes it after a moment; the
    server stops and frees the note and the mutex."""
    profile = Profile()
    monkeypatch.setattr(launcher, "profile_state", profile.state)
    monkeypatch.setattr(launcher, "_post_close", profile.close_all)
    port = cli.free_port(18890)
    t, result, edge = first_with_window(table_file, profile, port)
    profile.window = True
    assert launcher.read_note()["port"] == port
    time.sleep(1.0)
    profile.close_all()                                                   # the person closes the window
    t.join(30)
    assert result == {"code": 0} and launcher.read_note() == {} and launcher.running_workbench(port, 0.5) is None
    assert profile.closed == 1                                            # only the person's close


def test_quit_closes_the_window(mutex, cache, table_file, monkeypatch):
    profile = Profile()
    monkeypatch.setattr(launcher, "profile_state", profile.state)
    monkeypatch.setattr(launcher, "_post_close", profile.close_all)
    port = cli.free_port(18895)
    t, result, edge = first_with_window(table_file, profile, port)
    profile.window = True
    quit_server(port)                                                     # the link 'quit' in the window
    t.join(30)
    assert result == {"code": 0} and profile.closed == 1 and profile.pids == set()


def test_a_second_click_opens_another_window_of_the_running_workbench(cache):
    s, port = fake_workbench()
    try:
        launcher.write_note(port)
        opened, apps = Recorder(), []
        r = launcher.second(launcher.parse([]), launcher.NoWindow, Recorder(), opened,
                            open_app=lambda url, e=None: apps.append(url) or FakeEdge())
        assert r == 0 and apps == [f"http://127.0.0.1:{port}/"] and opened == []
    finally:
        s.shutdown()


def test_links_leave_through_the_default_browser_only_for_http(client, monkeypatch):
    import webbrowser
    opened = Recorder()
    monkeypatch.setattr(webbrowser, "open", lambda u: opened.append(u) or True)
    h = {"X-ExCorr": "1"}
    r = client.post("/api/open-external", json={"url": "https://doi.org/10.1016/j.corsci.2020.108"}, headers=h)
    assert r.status_code == 200 and r.json() == {"opened": True}
    assert opened == ["https://doi.org/10.1016/j.corsci.2020.108"]
    r = client.post("/api/open-external", json={"url": "HTTPS://DOI.org/10.1002/(SICI)x%27y"}, headers=h)
    assert r.status_code == 200 and opened[-1] == "https://doi.org/10.1002/(SICI)x%27y"     # normalised
    for bad in ("file:///C:/Windows/notepad.exe", "javascript:alert(1)", "ftp://example.org/x", "https:///nohost",
                "C:\\Windows\\notepad.exe", "ms-settings:", "https://a.org/\r\nx", "https://a.org/ x",
                "https://a.org/\tx", "https://user:pw@a.org/", "https://user@a.org/", "https://a.org/'x",
                'https://a.org/"x', "https://a.org\\@b.org/", "https://a.org/<x>", "https://a.org:99999/",
                "http://127.0.0.1:8750/api/quit", "http://localhost/", "http://x.localhost/", "http://[::1]/",
                "http://10.0.0.1/", "http://192.168.1.1/", "http://169.254.1.1/", "http://0.0.0.0/",
                "https://a.org/\x7f", "https://a.org/\x00", "x" * 2001,
                # spellings a browser reads as this machine, and names of the local network
                "https://%31%32%37.0.0.1/", "http://2130706433/", "http://0x7f.0.0.1/", "http://127.1/",
                "http://intranet/", "https://exa_mple.org/", "https://a..org/"):
        assert client.post("/api/open-external", json={"url": bad}, headers=h).status_code == 400, bad
    assert client.post("/api/open-external", json={"url": "https://doi.org/x"}).status_code == 403  # no X-ExCorr
    assert len(opened) == 2
    for i in range(3):                                                    # at most five in ten seconds
        assert client.post("/api/open-external", json={"url": f"https://doi.org/{i}"}, headers=h).status_code == 200
    assert client.post("/api/open-external", json={"url": "https://doi.org/9"}, headers=h).status_code == 429
    assert len(opened) == 5


def test_no_test_can_open_a_browser_start_edge_or_reach_port_8750(forbidden):
    """The conftest's stand-ins: a real browser, a real Edge or a workbench on port 8750 are out of reach of every
    test, and an attempt is recorded (and would fail the test)."""
    import webbrowser
    for attempt in (lambda: webbrowser.open("https://example.org/"), lambda: webbrowser.open_new_tab("x"),
                    lambda: webbrowser.get().open("x"), lambda: launcher.running_workbench(8750)):
        with pytest.raises(AssertionError):
            attempt()
    assert len(forbidden) == 4
    assert launcher.open_window("http://127.0.0.1:18796/") is None          # no Edge: the fallback is taken
    assert launcher.parse([]).port != 8750 and launcher.DEFAULT_PORT != 8750 and cli.DEFAULT_PORT != 8750
    forbidden.clear()                                                        # these attempts were the test itself


def test_the_command_line_opens_the_window_only_when_asked(monkeypatch):
    opened, apps = Recorder(), []
    running = {"app": "ExCorr Workbench", "data": {"path": "x"}}
    monkeypatch.setattr(cli, "running_workbench", lambda port, timeout=0.5: running)
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    monkeypatch.setattr(launcher, "open_window", lambda url, edge=None: apps.append(url) or FakeEdge())
    cli.main(["--port", "18799"])
    assert opened == ["http://127.0.0.1:18799/"] and apps == []          # default: the browser, as before
    cli.main(["--port", "18799", "--window"])
    assert apps == ["http://127.0.0.1:18799/"] and len(opened) == 1


def test_the_mcp_server_of_an_installation_holds_its_mutex(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "MCP_MUTEX", f"ExCorrWorkbenchMCPTest-{uuid.uuid4().hex}")
    monkeypatch.setattr(launcher.sys, "prefix", str(tmp_path / "runtime"))
    assert launcher.installation_folder() is None and launcher.hold_installation_mutex() is False
    (tmp_path / launcher.MARKER).write_text("installation", encoding="utf-8")
    try:
        assert launcher.installation_folder() == tmp_path.resolve() and launcher.hold_installation_mutex()
        assert launcher.mutex_exists(launcher.MCP_MUTEX) == (sys.platform == "win32")
    finally:
        launcher.release_mutex(launcher.MCP_MUTEX)
