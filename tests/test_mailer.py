"""The mail prepared in the user's own mail program (mailer.py): the order of the ways (MAPI, xdg-email, mailto),
their arguments, the quoting of odd characters and the length of a mailto: link, and the layout of the Simple MAPI
structures. Nothing here opens a mail program, a browser or a file manager: every call of the operating system is
replaced (and the guard below fails a test that would reach one)."""
import ctypes
import json
import pathlib
import sys
import threading
import urllib.parse

import pytest

from excorr_workbench import mailer

TO, NAME = "matthias.busch@tuhh.de", "Matthias Busch, authors of ExCorr 2.0"
SUBJECT = 'Data for ExCorr: "Prüfung" & 100 % — test'
BODY = 'Dear authors,\n\nline with "quotes", Umlaute äöüß, & and 50 % and a\ttab.\nSource: 10.1016/x&y?z=1#a\n'


def _never(*a, **k):
    raise AssertionError("a test reached a real call of the operating system")


@pytest.fixture(autouse=True)
def no_real_calls(monkeypatch):
    monkeypatch.delenv("EXCORR_WORKBENCH_NO_MAIL", raising=False)
    for name in ("_spawn", "_open_url", "_reveal", "_which"):
        monkeypatch.setattr(mailer, name, _never)
    monkeypatch.setattr(mailer, "MAPI_START", 2.0)
    monkeypatch.setattr(mailer, "MAPI_SETTLE", 0.2)


class FakeStdin:
    def __init__(self, proc, broken=False):
        self.proc, self.broken, self.text, self.closed = proc, broken, "", False

    def write(self, t):
        if self.broken or self.closed:
            raise BrokenPipeError(32, "The pipe has been ended")
        self.text += t
        if t == "go\n":
            self.proc.go.set()

    def flush(self):
        pass

    def close(self):
        self.closed = True
        self.proc.stopped.set()


class FakeProc:
    """A child process. lines: its output; "<go>" waits for the line "go" on stdin (no "go" before stdin closes:
    the child ends without calling, as the real one); block=True keeps the output open at the end (the MAPI call
    still blocks)."""

    def __init__(self, lines, block=False, rc=0, broken=False):
        self.go, self.stopped, self.release = threading.Event(), threading.Event(), threading.Event()
        self._lines, self._block, self.rc = lines, block, rc
        self.stdin = FakeStdin(self, broken)
        self.killed = False
        self.after_go = []
        self.stdout = self._out()

    def _out(self):
        for x in self._lines:
            if x == "<go>":
                while not self.go.is_set() and not self.stopped.is_set() and not self.killed:
                    self.go.wait(0.01)
                if not self.go.is_set():
                    return
                continue
            if self.go.is_set():
                self.after_go.append(x)
            yield x + "\n"
        if self._block:
            self.release.wait(5)

    def wait(self, timeout=None):
        return self.rc

    def kill(self):
        self.killed = True
        self.release.set()


@pytest.fixture()
def att(tmp_path):
    d = tmp_path / "out box & ä"
    d.mkdir()
    p = d / "excorr2_samples_20261216-101500.xlsx"
    p.write_bytes(b"x")
    return p


def record(monkeypatch, platform, spawn=None, which=None, open_ok=True):
    calls = []
    monkeypatch.setattr(mailer, "_platform", lambda: platform)
    if spawn is not None:
        monkeypatch.setattr(mailer, "_spawn", lambda args: calls.append(("spawn", args)) or spawn(args))
    monkeypatch.setattr(mailer, "_which", lambda n: which)
    monkeypatch.setattr(mailer, "_open_url", lambda url: calls.append(("url", url)) or open_ok)
    monkeypatch.setattr(mailer, "_reveal", lambda p: calls.append(("reveal", p)))
    return calls


def test_windows_mapi_opened_while_the_call_blocks(monkeypatch, att):
    procs = []

    def spawn(args):
        procs.append(FakeProc(['ready "Microsoft Outlook"', "<go>", "calling"], block=True))
        return procs[-1]
    calls = record(monkeypatch, "win32", spawn=spawn)
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    procs[0].release.set()
    assert r["method"] == "mapi" and r["attached"] and r["tried"] == [] and att.name in r["message"]
    (kind, args), = calls
    assert kind == "spawn" and args[:3] == [sys.executable, "-I", "-c"] and args[3] == mailer.CHILD and len(args) == 4
    first, go = procs[0].stdin.text.split("\n")[:2]
    assert json.loads(first) == {"to": TO, "name": NAME, "subject": SUBJECT, "body": BODY, "attachment": str(att)}
    assert go == "go" and procs[0].stdin.closed


@pytest.mark.parametrize("lines,ok", [(["ready X", "<go>", "calling", "result 0"], True),
                                      (["ready X", "<go>", "calling", "result 1"], True),
                                      (["ready X", "<go>", "calling", "result 26"], False), (["no provider"], False),
                                      ([], False), (["ready X", "<go>", "calling", "result"], False)])
def test_mapi_results(monkeypatch, att, lines, ok):
    calls = record(monkeypatch, "win32", spawn=lambda a: FakeProc(lines))
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert (r["method"] == "mapi") is ok
    if not ok:                                    # MAPI failed; xdg-email is no Windows way; the mailto link
        assert r["method"] == "mailto" and [c[0] for c in calls] == ["spawn", "url", "reveal"]
        assert r["tried"][0].startswith("MAPI: ") and r["tried"][1].startswith("xdg-email: ")


def test_mapi_that_never_reaches_the_call_is_a_failure(monkeypatch, att):
    monkeypatch.setattr(mailer, "MAPI_START", 0.1)
    procs = []

    def spawn(args):
        procs.append(FakeProc([], block=True))
        return procs[-1]
    record(monkeypatch, "win32", spawn=spawn)
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    procs[0].release.set()
    assert r["method"] == "mailto" and "in time" in r["tried"][0]


def test_xdg_email_on_linux_then_mailto(monkeypatch, att):
    calls = record(monkeypatch, "linux", spawn=lambda a: FakeProc([], rc=0), which="/usr/bin/xdg-email")
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert r["method"] == "xdg-email" and r["attached"]
    assert calls == [("spawn", ["xdg-email", "--subject", SUBJECT, "--body", BODY, "--attach", str(att), TO])]
    calls = record(monkeypatch, "linux", spawn=lambda a: FakeProc([], rc=3), which="/usr/bin/xdg-email")
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert r["method"] == "mailto" and [c[0] for c in calls] == ["spawn", "url", "reveal"]
    calls = record(monkeypatch, "darwin", which=None)            # no xdg-email: straight to the link
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert r["method"] == "mailto" and [c[0] for c in calls] == ["url", "reveal"] and calls[1][1] == att


def test_the_mailto_fallback_says_that_the_file_must_be_attached(monkeypatch, att):
    calls = record(monkeypatch, "darwin", which=None)
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert not r["attached"] and f"drag the file {att.name}" in r["message"]
    url = calls[0][1]
    u = urllib.parse.urlsplit(url)
    assert u.scheme == "mailto" and urllib.parse.unquote(u.path) == TO
    q = urllib.parse.parse_qs(u.query)
    assert q["subject"] == [SUBJECT]
    body = q["body"][0].replace("\r\n", "\n")
    assert body == f"Please attach the file {att.name} from the folder that has just been opened.\n\n" + BODY
    assert " " not in url and "\n" not in url and '"' not in url


def test_nothing_works(monkeypatch, att):
    record(monkeypatch, "win32", spawn=lambda a: FakeProc(["no provider"]), open_ok=False)
    with pytest.raises(mailer.MailError, match="No mail program could be opened") as e:
        mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert att.name in str(e.value)


def test_a_long_text_is_shortened_for_a_mailto_link():
    body = "\n".join(f"line {i}: äöü & % \"x\"" for i in range(400))
    url, short = mailer.mailto_url(TO, SUBJECT, body)
    assert short and len(url) < mailer.MAILTO_MAX
    got = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["body"][0]
    assert got.endswith(mailer.SHORTENED.replace("\n", "\r\n")) and got.startswith("line 0:")
    url2, short2 = mailer.mailto_url(TO, SUBJECT, "short")
    assert not short2 and url2.endswith("body=short")


def test_switched_off_for_previews(monkeypatch, att):
    monkeypatch.setenv("EXCORR_WORKBENCH_NO_MAIL", "1")
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert r["method"] == "none" and not r["attached"]


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason="the layout is checked for 64 bit")
def test_the_layout_of_the_simple_mapi_structures():
    def layout(cls):
        return [(name, getattr(cls, name).offset) for name, _ in cls._fields_]
    assert ctypes.sizeof(mailer.MapiRecipDescW) == 40 and layout(mailer.MapiRecipDescW) == [
        ("ulReserved", 0), ("ulRecipClass", 4), ("lpszName", 8), ("lpszAddress", 16), ("ulEIDSize", 24),
        ("lpEntryID", 32)]
    assert ctypes.sizeof(mailer.MapiFileDescW) == 40 and layout(mailer.MapiFileDescW) == [
        ("ulReserved", 0), ("flFlags", 4), ("nPosition", 8), ("lpszPathName", 16), ("lpszFileName", 24),
        ("lpFileType", 32)]
    assert ctypes.sizeof(mailer.MapiMessageW) == 96 and layout(mailer.MapiMessageW) == [
        ("ulReserved", 0), ("lpszSubject", 8), ("lpszNoteText", 16), ("lpszMessageType", 24),
        ("lpszDateReceived", 32), ("lpszConversationID", 40), ("flFlags", 48), ("lpOriginator", 56),
        ("nRecipCount", 64), ("lpRecips", 72), ("nFileCount", 80), ("lpFiles", 88)]
    msg, keep = mailer.mapi_message(TO, NAME, SUBJECT, BODY, pathlib.Path("C:/x/a & b.xlsx"))
    assert msg.nRecipCount == 1 and msg.lpRecips[0].lpszAddress == "SMTP:" + TO and msg.lpRecips[0].ulRecipClass == 1
    assert msg.nFileCount == 1 and msg.lpFiles[0].lpszFileName == "a & b.xlsx"
    assert msg.lpFiles[0].nPosition == 0xFFFFFFFF
    assert msg.lpszSubject == SUBJECT and msg.lpszNoteText == BODY
    assert mailer.MAPI_DIALOG | mailer.MAPI_LOGON_UI == 0x9


def test_the_child_is_isolated_and_needs_only_the_standard_library():
    args = mailer.mapi_args()
    assert args[:3] == [sys.executable, "-I", "-c"] and len(args) == 4
    assert "excorr_workbench" not in mailer.CHILD
    compile(mailer.CHILD, "<child>", "exec")                       # compiled only, never run
    imports = [x.split()[1:] for x in mailer.CHILD.splitlines() if x.strip().startswith(("import ", "from "))]
    assert {m.strip(",") for x in imports for m in x} <= {"ctypes", "json", "sys", "winreg"}


@pytest.mark.parametrize("body", ["ä" * 20000, '"' * 15000, "\n".join(["x" * 100] * 190)])
def test_a_long_text_goes_through_stdin_not_the_command_line(monkeypatch, att, body):
    procs = []

    def spawn(args):
        assert sum(len(a) for a in args) < 8000                    # the command line never holds the mail
        procs.append(FakeProc(["ready X", "<go>", "calling", "result 0"]))
        return procs[-1]
    record(monkeypatch, "win32", spawn=spawn)
    r = mailer.open_mail(TO, NAME, SUBJECT, body, att)
    assert r["method"] == "mapi" and json.loads(procs[0].stdin.text.split("\n")[0])["body"] == body


def test_a_fault_of_ours_is_said_so(monkeypatch, att):
    record(monkeypatch, "win32", spawn=lambda a: FakeProc(["ready X"], broken=True))
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert r["method"] == "mailto" and "The workbench could not hand the mail" in r["message"] and r["fault"]
    record(monkeypatch, "win32", spawn=lambda a: (_ for _ in ()).throw(OSError(206, "The filename is too long")))
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert "could not start" in r["fault"] and "no mail program" not in r["fault"]
    record(monkeypatch, "win32", spawn=lambda a: FakeProc(["no provider"]))
    assert mailer.open_mail(TO, NAME, SUBJECT, BODY, att)["fault"] == ""


def test_a_slow_child_is_stopped_before_it_can_call(monkeypatch, att):
    monkeypatch.setattr(mailer, "MAPI_START", 0.1)
    procs = []
    started = threading.Event()

    class Slow(FakeProc):
        def _out(self):
            started.wait(0.5)                          # "ready" only after the parent gave up
            self.release.wait(0.3)
            yield from super()._out()

    def spawn(args):
        procs.append(Slow(["ready X", "<go>", "calling", "result 0"]))
        return procs[-1]
    record(monkeypatch, "win32", spawn=spawn)
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    started.set()
    import time
    time.sleep(0.4)
    p = procs[0]
    assert r["method"] == "mailto" and p.killed and p.stdin.closed and not p.go.is_set()
    assert "go" not in p.stdin.text.split("\n")[1:] and p.after_go == []


def test_a_long_subject_is_cut_too():
    for subject in ("S" * 3000, "😀" * 500, "ä%&\"" * 400):
        url, short = mailer.mailto_url(TO, subject, "body " * 400)
        assert short and len(url) < mailer.MAILTO_MAX, (subject[:5], len(url))
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        assert q["subject"][0].endswith("…") and subject.startswith(q["subject"][0][:-1])
        raw = url.split("subject=")[1].split("&")[0]
        assert urllib.parse.unquote(raw, errors="strict") == q["subject"][0]     # no broken percent escape


def test_a_child_that_does_not_read_is_stopped(monkeypatch, att):
    monkeypatch.setattr(mailer, "MAPI_WRITE", 0.2)
    procs = []

    class Stuck(FakeStdin):
        def write(self, t):                           # a full pipe: the write blocks until the child is killed
            self.proc.release.wait(5)
            raise BrokenPipeError(32, "killed")

    def spawn(args):
        p = FakeProc([], block=True)
        p.stdin = Stuck(p)
        procs.append(p)
        return p
    record(monkeypatch, "win32", spawn=spawn)
    import time
    t0 = time.monotonic()
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    assert time.monotonic() - t0 < 3 and procs[0].killed and not procs[0].go.is_set()
    assert r["method"] == "mailto" and "did not take the mail in time" in r["fault"]


_REAL_SPAWN = mailer._spawn          # kept before the guard replaces it; used only with a plain sleeper below


def test_a_real_child_that_does_not_read_is_killed_in_time(monkeypatch):
    """A real child that never reads its stdin (a plain Python sleeper, no mail program) and a line far above the
    pipe's buffer: the blocked write is released by the kill, the step ends within MAPI_WRITE plus a small margin,
    the child is dead and the message says it did not take the mail in time."""
    import subprocess
    import time
    monkeypatch.setattr(mailer, "MAPI_WRITE", 1.0)
    proc = _REAL_SPAWN([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    try:
        line = json.dumps({"body": "x" * 200_000}) + "\n"
        t0 = time.monotonic()
        with pytest.raises(mailer.MailError) as e:
            mailer._send_line(proc, line)
        took = time.monotonic() - t0
        assert took < mailer.MAPI_WRITE + mailer.STOP_WAIT + 1.5, took
        assert proc.wait(timeout=5) is not None                      # dead (killed, not ended by itself)
        assert "did not take the mail in time" in str(e.value)
    finally:
        if proc.poll() is None:
            proc.kill()
