"""A mail prepared in the user's own mail program, with one file attached: the page "Your data" uses it to send the
user's samples to the authors of ExCorr 2.0. Nothing is sent from here: the mail program shows the mail, and the user
sends it or closes it.

    open_mail(to, name, subject, body, attachment) -> {"method", "attached", "shortened", "fault", "message"}

The one function the routes call (looked up as mailer.open_mail, so tests and a preview can replace it). It tries,
each step only if the one before is not available or fails:
    1. Windows: Simple MAPI (mapi32.dll, MAPISendMailW with MAPI_DIALOG | MAPI_LOGON_UI: recipient, subject, body,
       the attachment) in a short-lived child process: the app's own interpreter with -I (isolated: no working
       folder, PYTHONPATH or user site on its path) running CHILD, a script of the standard library only (it does not
       import the workbench), without a console window (CREATE_NO_WINDOW, as files._run). The arguments go to the
       child as one line of JSON on its stdin (never on the command line, whose length Windows limits). The
       protocol, one line each on stdout:
           child: "no provider"  (no mail program registered for MAPI under HKCU / HKLM Software\\Clients\\Mail,
                                  or no MAPISendMailW): ends at once
           child: "ready <name>" (a provider and MAPISendMailW found); then it waits for a line "go" on stdin and
                                  ends without calling when stdin closes first
           parent: "go"          only when "ready" came within MAPI_START seconds; otherwise it closes stdin and
                                  kills the child, so a slow child can never open a mail after the parent gave up
           child: "calling", then the blocking MAPISendMailW, then "result <code>"
       After "go" the parent waits at most MAPI_SETTLE seconds: result 0 (sent), MAPI_USER_ABORT (closed) or no result
       yet (the mail window is open, the call still blocks) count as opened; any other result is a failure.
       A failure on our side (the child cannot start, the arguments cannot be handed over, the child ends without
       the protocol) is reported as such in the answer ("fault"), not as a missing mail program.
    2. Other systems with xdg-email on PATH: xdg-email --subject ... --body ... --attach <file> <address>.
    3. Everywhere: a mailto: link (recipient, subject, body; cannot carry a file, so the body starts with a line that
       asks to attach it; subject and body are shortened to keep the whole link under MAILTO_MAX characters), opened
       by the system's default handler (webbrowser.open, as the links of the workbench), and the folder of the file
       shown in the file manager with the file selected (Windows explorer /select, macOS open -R, else xdg-open).
Every call of the operating system goes through _spawn, _open_url, _reveal and _which (module attributes the tests
replace). With the environment variable EXCORR_WORKBENCH_NO_MAIL set, open_mail opens nothing and says so.
"""
import ctypes
import json
import os
import pathlib
import queue
import shutil
import subprocess
import sys
import threading
import urllib.parse

MAPI_START = 15.0            # seconds for the child to find the provider (loading a mail program's MAPI DLL)
MAPI_SETTLE = 3.0            # seconds after "go" in which an immediate failure would be reported
MAPI_WRITE = 5.0             # seconds to hand a line to the child's stdin
STOP_WAIT = 1.0              # seconds a stopped child's pending write may take to fail before stdin is left open
XDG_WAIT = 15.0
MAILTO_MAX = 1800            # characters of a mailto: link at most (some mail programs cut longer ones)
MAPI_LOGON_UI, MAPI_DIALOG, MAPI_TO = 0x1, 0x8, 1
SUCCESS_SUCCESS, MAPI_USER_ABORT = 0, 1


class MailError(RuntimeError):
    """A step could not open the mail; the message says why. ours=True: a fault of the workbench, not of the
    mail program or the system."""

    def __init__(self, message: str, ours: bool = False):
        super().__init__(message)
        self.ours = ours


# ---- the Simple MAPI structures (mapi.h, Unicode variants): one source for this module (the tests check their
# layout) and for the child process, which alone calls MAPISendMailW
_STRUCTS = '''
class MapiRecipDescW(ctypes.Structure):
    _fields_ = [("ulReserved", ctypes.c_ulong), ("ulRecipClass", ctypes.c_ulong), ("lpszName", ctypes.c_wchar_p),
                ("lpszAddress", ctypes.c_wchar_p), ("ulEIDSize", ctypes.c_ulong), ("lpEntryID", ctypes.c_void_p)]


class MapiFileDescW(ctypes.Structure):
    _fields_ = [("ulReserved", ctypes.c_ulong), ("flFlags", ctypes.c_ulong), ("nPosition", ctypes.c_ulong),
                ("lpszPathName", ctypes.c_wchar_p), ("lpszFileName", ctypes.c_wchar_p),
                ("lpFileType", ctypes.c_void_p)]


class MapiMessageW(ctypes.Structure):
    _fields_ = [("ulReserved", ctypes.c_ulong), ("lpszSubject", ctypes.c_wchar_p),
                ("lpszNoteText", ctypes.c_wchar_p), ("lpszMessageType", ctypes.c_wchar_p),
                ("lpszDateReceived", ctypes.c_wchar_p), ("lpszConversationID", ctypes.c_wchar_p),
                ("flFlags", ctypes.c_ulong), ("lpOriginator", ctypes.POINTER(MapiRecipDescW)),
                ("nRecipCount", ctypes.c_ulong), ("lpRecips", ctypes.POINTER(MapiRecipDescW)),
                ("nFileCount", ctypes.c_ulong), ("lpFiles", ctypes.POINTER(MapiFileDescW))]


def mapi_message(to, name, subject, body, attachment):
    """(message, keep): the MapiMessageW of the mail; keep holds the parts it points to."""
    recip = MapiRecipDescW(0, 1, name or to, "SMTP:" + to, 0, None)
    f = MapiFileDescW(0, 0, 0xFFFFFFFF, str(attachment), str(attachment).replace("/", "\\\\").split("\\\\")[-1],
                      None)
    msg = MapiMessageW(0, subject, body, None, None, None, 0, None, 1, ctypes.pointer(recip), 1, ctypes.pointer(f))
    return msg, (recip, f)
'''
exec(_STRUCTS)               # noqa: S102 - MapiRecipDescW, MapiFileDescW, MapiMessageW, mapi_message here

# the child process (run with -I -c CHILD); standard library only
CHILD = "import ctypes, json, sys\n" + _STRUCTS + '''

def provider():
    import winreg
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, r"Software\\Clients\\Mail") as k:
                v = winreg.QueryValueEx(k, "")[0]
                if v:
                    return str(v)
        except OSError:
            continue
    return ""


def main():
    a = json.loads(sys.stdin.readline())
    try:
        prov = provider()
        send = ctypes.WinDLL("mapi32.dll").MAPISendMailW if prov else None
    except (OSError, AttributeError):
        prov, send = "", None
    if not prov or send is None:
        print("no provider", flush=True)
        sys.exit(3)
    send.restype = ctypes.c_ulong
    send.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(MapiMessageW), ctypes.c_ulong, ctypes.c_ulong]
    msg, keep = mapi_message(a["to"], a["name"], a["subject"], a["body"], a["attachment"])
    print("ready " + json.dumps(prov), flush=True)
    if sys.stdin.readline().strip() != "go":
        sys.exit(5)
    print("calling", flush=True)
    rc = send(0, 0, ctypes.byref(msg), 0x9, 0)
    print("result %d" % rc, flush=True)
    sys.exit(0 if rc in (0, 1) else 4)


main()
'''


# ---- the calls of the operating system (replaced in the tests)
def _platform() -> str:
    return sys.platform


def _spawn(args: list[str]):
    """A child process with pipes for stdin and stdout, without a console window."""
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _open_url(url: str) -> bool:
    import webbrowser
    return bool(webbrowser.open(url))


def _reveal(path: pathlib.Path) -> None:
    """Shows the folder of the file in the file manager, the file selected where the system can."""
    plat = _platform()
    if plat == "win32":
        subprocess.Popen(["explorer", f"/select,{path}"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    elif plat == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


def _which(name: str):
    return shutil.which(name)


# ---- the steps
def mapi_args() -> list[str]:
    """The command of the MAPI child: this interpreter, isolated (-I), running CHILD; the mail comes on stdin."""
    return [sys.executable, "-I", "-c", CHILD]


def mapi_input(to, name, subject, body, attachment) -> str:
    """The line of JSON the child reads from stdin (ASCII only: the pipe's encoding does not matter)."""
    return json.dumps({"to": to, "name": name, "subject": subject, "body": body, "attachment": str(attachment)}) + "\n"


def _lines(proc):
    """A queue that receives the child's output lines (None at the end), read by a daemon thread that also reaps
    the child when the mail window is closed."""
    q: queue.Queue = queue.Queue()

    def read():
        try:
            for line in proc.stdout:
                q.put(line.strip())
        except (OSError, ValueError):
            pass
        q.put(None)
        try:
            proc.wait()
        except OSError:
            pass
    threading.Thread(target=read, name="excorr-mapi", daemon=True).start()
    return q


def _stop(proc, writer: threading.Thread | None = None) -> None:
    """Kill the child, then close its stdin. Kill comes first: a write blocked on a full pipe holds the lock of the
    stdin buffer, and close() would wait for that lock until the child reads or ends; the kill makes the pending
    write fail and frees the lock. writer: the thread of such a write; stdin is closed only once it has ended (at
    most STOP_WAIT seconds), else it is left to be collected."""
    try:
        proc.kill()
    except (OSError, ValueError, AttributeError):
        pass
    if writer is not None:
        writer.join(STOP_WAIT)
        if writer.is_alive():
            return
    try:
        proc.stdin.close()
    except (OSError, ValueError, AttributeError):
        pass


def _send_line(proc, text: str) -> None:
    """Writes a line to the child's stdin, waiting at most MAPI_WRITE seconds (a child that started but does not
    read would otherwise hold the request): on a timeout or an error the child is stopped (_stop) and the step
    fails for a reason of ours."""
    err = []

    def write():
        try:
            proc.stdin.write(text)
            proc.stdin.flush()
        except (OSError, ValueError, AttributeError) as e:
            err.append(e)
    t = threading.Thread(target=write, name="excorr-mapi-write", daemon=True)
    t.start()
    t.join(MAPI_WRITE)
    late = t.is_alive()
    if late or err:
        _stop(proc, t)
        why = "in time" if late else f"({type(err[0]).__name__})"
        raise MailError(f"the MAPI helper of the workbench did not take the mail {why}", ours=True)


def _mapi(to, name, subject, body, attachment) -> None:
    if _platform() != "win32":
        raise MailError("Simple MAPI exists on Windows only")
    try:
        proc = _spawn(mapi_args())
    except OSError as e:
        raise MailError(f"the MAPI helper of the workbench could not start ({e})", ours=True) from None
    q = _lines(proc)
    _send_line(proc, mapi_input(to, name, subject, body, attachment))
    ready = False
    wait = MAPI_START
    while True:
        try:
            line = q.get(timeout=wait)
        except queue.Empty:
            if ready:
                return                                # the call blocks: the mail window is open
            _stop(proc)                               # it can never call now: no "go" will come
            raise MailError("no mail program answered through MAPI in time")
        if line is None:
            _stop(proc)
            if ready:
                raise MailError("the MAPI helper ended without a result", ours=True)
            raise MailError("the MAPI helper of the workbench ended without an answer", ours=True)
        if line.startswith("no provider"):
            raise MailError("no mail program is registered for MAPI")
        if line.startswith("ready") and not ready:
            _send_line(proc, "go\n")
            try:
                proc.stdin.close()
            except (OSError, ValueError, AttributeError):
                pass
            ready, wait = True, MAPI_SETTLE
        elif line.startswith("result"):
            try:
                rc = int(line.split()[1])
            except (IndexError, ValueError):
                rc = -1
            if rc in (SUCCESS_SUCCESS, MAPI_USER_ABORT):
                return
            raise MailError(f"the mail program answered through MAPI with code {rc}")


def xdg_args(to, subject, body, attachment) -> list[str]:
    return ["xdg-email", "--subject", subject, "--body", body, "--attach", str(attachment), to]


def _xdg(to, subject, body, attachment) -> None:
    if _platform() == "win32" or not _which("xdg-email"):
        raise MailError("xdg-email is not available")
    try:
        proc = _spawn(xdg_args(to, subject, body, attachment))
        try:
            proc.stdin.close()
        except (OSError, ValueError, AttributeError):
            pass
        rc = proc.wait(timeout=XDG_WAIT)
    except subprocess.TimeoutExpired:
        return                                        # still running: the mail program is starting
    except OSError as e:
        raise MailError(f"xdg-email could not start ({e})") from None
    if rc != 0:
        raise MailError(f"xdg-email ended with code {rc}")


SHORTENED = "\n[The text was shortened: it was too long for this way of opening the mail.]"


def _q(text: str) -> str:
    return urllib.parse.quote(text, safe="")


def _fit(text: str, budget: int, tail: str = "") -> str:
    """The longest start of text (whole characters, so never part of a percent escape) whose quoted form with tail
    fits in budget characters; cut at a line end or a blank where that keeps at least half."""
    if len(_q(text + tail)) <= budget:
        return text + tail
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(_q(text[:mid] + tail)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo]
    for sep in ("\n", " "):
        k = cut.rfind(sep)
        if k > lo // 2:
            cut = cut[:k]
            break
    return cut.rstrip() + tail if len(_q(cut.rstrip() + tail)) <= budget else ""


def mailto_url(to: str, subject: str, body: str, limit: int = MAILTO_MAX) -> tuple[str, bool]:
    """(mailto: link, shortened): every part quoted with urllib.parse.quote (blanks as %20, line ends as %0D%0A);
    the whole link stays under `limit` characters: the subject is cut to at most half of the room, then the body
    (whole characters only, with a note that it was shortened)."""
    body = body.replace("\r\n", "\n").replace("\n", "\r\n")
    head = f"mailto:{urllib.parse.quote(to, safe='@')}?subject="
    url = head + _q(subject) + "&body=" + _q(body)
    if len(url) < limit:
        return url, False
    room = limit - 1 - len(head) - len("&body=")
    subj = subject if len(_q(subject)) <= room // 2 else _fit(subject, room // 2, "…")
    note = SHORTENED.replace("\n", "\r\n")
    rest = room - len(_q(subj))
    b = body if len(_q(body)) <= rest else _fit(body, rest, note)
    url = head + _q(subj) + "&body=" + _q(b)
    return url, True


def _mailto(to, subject, body, attachment) -> bool:
    """Opens the mailto: link and shows the file; returns whether the text was shortened."""
    att = pathlib.Path(attachment)
    first = f"Please attach the file {att.name} from the folder that has just been opened.\n\n"
    url, short = mailto_url(to, subject, first + body)
    try:
        ok = _open_url(url)
    except Exception as e:                            # noqa: BLE001 - any failure of the system's handler
        raise MailError(f"the mail link could not be opened ({e})") from None
    if not ok:
        raise MailError("no program is set up for mail links on this computer")
    try:
        _reveal(att)
    except Exception:                                 # noqa: BLE001 - the mail is open; the folder is shown in the page
        pass
    return short


def open_mail(to: str, name: str, subject: str, body: str, attachment) -> dict:
    """Opens the mail in the user's mail program (see the module docstring). MailError when no way worked."""
    att = pathlib.Path(attachment)
    if os.environ.get("EXCORR_WORKBENCH_NO_MAIL"):
        return {"method": "none", "attached": False, "shortened": False, "tried": [], "fault": "",
                "message": "Opening a mail is switched off here (EXCORR_WORKBENCH_NO_MAIL); nothing was opened."}
    tried, fault = [], ""
    shown = (f"Your mail program shows the mail with the file {att.name} attached: check it and send it there (or "
             "close it).")
    try:
        _mapi(to, name, subject, body, att)
        return {"method": "mapi", "attached": True, "shortened": False, "tried": tried, "fault": "", "message": shown}
    except MailError as e:
        tried.append(f"MAPI: {e}")
        if e.ours:
            fault = f"The workbench could not hand the mail to your mail program through MAPI: {e}."
    try:
        _xdg(to, subject, body, att)
        return {"method": "xdg-email", "attached": True, "shortened": False, "tried": tried, "fault": fault,
                "message": shown}
    except MailError as e:
        tried.append(f"xdg-email: {e}")
    try:
        short = _mailto(to, subject, body, att)
    except MailError as e:
        tried.append(f"mailto: {e}")
        raise MailError(((fault + " ") if fault else "") + "No mail program could be opened (" + "; ".join(tried) +
                        f"). Write the mail yourself and attach the file {att.name} from the folder {att.parent}.",
                        ours=bool(fault)) from None
    return {"method": "mailto", "attached": False, "shortened": short, "tried": tried, "fault": fault,
            "message": ((fault + " ") if fault else "") +
                       f"Your mail program was opened without the attachment: drag the file {att.name} from the "
                       "folder that was opened into the mail." +
                       (" The text of the mail was shortened for this way of opening it; add the rest there." if short
                        else "")}
