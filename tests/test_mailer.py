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


class FakeProc:
    """A child process: its output lines; block=True keeps the output open (the MAPI call still blocks)."""

    def __init__(self, lines, block=False, rc=0):
        self.release = threading.Event()
        self._lines, self._block, self.rc = lines, block, rc
        self.stdout = self._out()

    def _out(self):
        for x in self._lines:
            yield x + "\n"
        if self._block:
            self.release.wait(5)

    def wait(self, timeout=None):
        return self.rc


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
        procs.append(FakeProc(["calling Microsoft Outlook"], block=True))
        return procs[-1]
    calls = record(monkeypatch, "win32", spawn=spawn)
    r = mailer.open_mail(TO, NAME, SUBJECT, BODY, att)
    procs[0].release.set()
    assert r["method"] == "mapi" and r["attached"] and r["tried"] == [] and att.name in r["message"]
    (kind, args), = calls
    assert kind == "spawn" and args[0] == sys.executable and args[1] == "-c" and "_mapi_main" in args[2]
    a = json.loads(args[3])
    assert a == {"to": TO, "name": NAME, "subject": SUBJECT, "body": BODY, "attachment": str(att)}


@pytest.mark.parametrize("lines,ok", [(["calling X", "result 0"], True), (["calling X", "result 1"], True),
                                      (["calling X", "result 26"], False), (["no provider"], False), ([], False),
                                      (["calling X", "result"], False)])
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
