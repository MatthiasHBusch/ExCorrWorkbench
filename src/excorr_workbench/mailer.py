"""A mail prepared in the user's own mail program, with one file attached: the page "Your data" uses it to send the
user's samples to the authors of ExCorr 2.0. Nothing is sent from here: the mail program shows the mail, and the user
sends it or closes it.

    open_mail(to, name, subject, body, attachment) -> {"method", "attached", "shortened", "message"}

The one function the routes call (looked up as mailer.open_mail, so tests and a preview can replace it). It tries,
each step only if the one before is not available or fails:
    1. Windows: Simple MAPI (mapi32.dll, MAPISendMailW with MAPI_DIALOG | MAPI_LOGON_UI: recipient, subject, body,
       the attachment) in a short-lived child process of the app's own interpreter (a faulty MAPI provider cannot take
       the server down; CREATE_NO_WINDOW as files._run). The child first looks for a mail program registered for MAPI
       (HKCU / HKLM Software\\Clients\\Mail); without one it ends at once ("no provider"). With one it prints
       "calling" before the blocking MAPISendMailW and "result <code>" after it. The parent waits at most
       MAPI_START seconds for "calling" and then at most MAPI_SETTLE seconds for a result: a result 0 (sent) or
       MAPI_USER_ABORT (closed) or no result yet (the mail window is open and the call still blocks) count as opened;
       any other result, an exit without "calling", or no "calling" in time is a failure, and the next step is tried.
    2. Other systems with xdg-email on PATH: xdg-email --subject ... --body ... --attach <file> <address>.
    3. Everywhere: a mailto: link (recipient, subject, body; cannot carry a file, so the body starts with a line that
       asks to attach it, and is shortened to keep the link under MAILTO_MAX characters), opened by the system's
       default handler (webbrowser.open, as the links of the workbench), and the folder of the file shown in the file
       manager with the file selected (Windows explorer /select, macOS open -R, else xdg-open on the folder).
Every call of the operating system goes through _spawn, _open_url and _reveal (module attributes the tests replace).
With the environment variable EXCORR_WORKBENCH_NO_MAIL set, open_mail opens nothing and says so (for previews).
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

MAPI_START = 15.0            # seconds to wait for the child to reach the call (loading a mail program's MAPI DLL)
MAPI_SETTLE = 3.0            # seconds after "calling" in which an immediate failure would be reported
XDG_WAIT = 15.0
MAILTO_MAX = 1800            # characters of a mailto: link at most (some mail programs cut longer ones)
MAPI_LOGON_UI, MAPI_DIALOG, MAPI_TO = 0x1, 0x8, 1
SUCCESS_SUCCESS, MAPI_USER_ABORT = 0, 1


class MailError(RuntimeError):
    """A step could not open the mail; the message says why."""


# ---- the Simple MAPI structures (mapi.h, Unicode variants); only the child process calls MAPISendMailW
class MapiRecipDescW(ctypes.Structure):
    _fields_ = [("ulReserved", ctypes.c_ulong), ("ulRecipClass", ctypes.c_ulong), ("lpszName", ctypes.c_wchar_p),
                ("lpszAddress", ctypes.c_wchar_p), ("ulEIDSize", ctypes.c_ulong), ("lpEntryID", ctypes.c_void_p)]


class MapiFileDescW(ctypes.Structure):
    _fields_ = [("ulReserved", ctypes.c_ulong), ("flFlags", ctypes.c_ulong), ("nPosition", ctypes.c_ulong),
                ("lpszPathName", ctypes.c_wchar_p), ("lpszFileName", ctypes.c_wchar_p), ("lpFileType", ctypes.c_void_p)]


class MapiMessageW(ctypes.Structure):
    _fields_ = [("ulReserved", ctypes.c_ulong), ("lpszSubject", ctypes.c_wchar_p), ("lpszNoteText", ctypes.c_wchar_p),
                ("lpszMessageType", ctypes.c_wchar_p), ("lpszDateReceived", ctypes.c_wchar_p),
                ("lpszConversationID", ctypes.c_wchar_p), ("flFlags", ctypes.c_ulong),
                ("lpOriginator", ctypes.POINTER(MapiRecipDescW)), ("nRecipCount", ctypes.c_ulong),
                ("lpRecips", ctypes.POINTER(MapiRecipDescW)), ("nFileCount", ctypes.c_ulong),
                ("lpFiles", ctypes.POINTER(MapiFileDescW))]


def mapi_message(to: str, name: str, subject: str, body: str, attachment: str):
    """(message, keep): the MapiMessageW of the mail; keep holds the parts it points to."""
    recip = MapiRecipDescW(0, MAPI_TO, name or to, "SMTP:" + to, 0, None)
    f = MapiFileDescW(0, 0, 0xFFFFFFFF, str(attachment), pathlib.Path(attachment).name, None)
    msg = MapiMessageW(0, subject, body, None, None, None, 0, None, 1, ctypes.pointer(recip), 1, ctypes.pointer(f))
    return msg, (recip, f)


def _provider() -> str:
    """The mail program registered for Simple MAPI ("" if none)."""
    import winreg
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, r"Software\Clients\Mail") as k:
                v = winreg.QueryValueEx(k, "")[0]
                if v:
                    return str(v)
        except OSError:
            continue
    return ""


def _mapi_main() -> None:                                  # pragma: no cover - runs only in the child, on Windows
    """The child process: arguments as JSON in argv[1]; prints "no provider", "calling", "result <code>"."""
    a = json.loads(sys.argv[1])
    try:
        prov = _provider()
    except Exception as e:                                  # noqa: BLE001
        print(f"no provider ({type(e).__name__})", flush=True)
        sys.exit(3)
    if not prov:
        print("no provider", flush=True)
        sys.exit(3)
    try:
        send = ctypes.WinDLL("mapi32.dll").MAPISendMailW
    except (OSError, AttributeError) as e:
        print(f"no provider (mapi32: {e})", flush=True)
        sys.exit(3)
    send.restype = ctypes.c_ulong
    send.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(MapiMessageW), ctypes.c_ulong, ctypes.c_ulong]
    msg, keep = mapi_message(a["to"], a["name"], a["subject"], a["body"], a["attachment"])
    print(f"calling {prov}", flush=True)
    rc = send(0, 0, ctypes.byref(msg), MAPI_DIALOG | MAPI_LOGON_UI, 0)
    print(f"result {rc}", flush=True)
    sys.exit(0 if rc in (SUCCESS_SUCCESS, MAPI_USER_ABORT) else 4)


# ---- the calls of the operating system (replaced in the tests)
def _platform() -> str:
    return sys.platform


def _spawn(args: list[str]):
    """A child process with its output in a pipe, without a console window."""
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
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
def mapi_args(to, name, subject, body, attachment) -> list[str]:
    """The command of the MAPI child: this interpreter, the package's folder on the path, mailer._mapi_main."""
    root = str(pathlib.Path(__file__).resolve().parents[1])
    code = f"import sys; sys.path.insert(0, {root!r}); from excorr_workbench.mailer import _mapi_main; _mapi_main()"
    return [sys.executable, "-c", code, json.dumps({"to": to, "name": name, "subject": subject, "body": body,
                                                     "attachment": str(attachment)})]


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


def _mapi(to, name, subject, body, attachment) -> None:
    if _platform() != "win32":
        raise MailError("Simple MAPI exists on Windows only")
    try:
        proc = _spawn(mapi_args(to, name, subject, body, attachment))
    except OSError as e:
        raise MailError(f"the MAPI helper could not start ({e})") from None
    q = _lines(proc)
    called = False
    wait = MAPI_START
    while True:
        try:
            line = q.get(timeout=wait)
        except queue.Empty:
            if called:
                return                                # the call blocks: the mail window is open
            raise MailError("no mail program answered through MAPI in time")
        if line is None:
            raise MailError("no mail program for MAPI" if not called else "MAPI ended without a result")
        if line.startswith("no provider"):
            raise MailError("no mail program is registered for MAPI")
        if line.startswith("calling"):
            called, wait = True, MAPI_SETTLE
        elif line.startswith("result"):
            try:
                rc = int(line.split()[1])
            except (IndexError, ValueError):
                rc = -1
            if rc in (SUCCESS_SUCCESS, MAPI_USER_ABORT):
                return
            raise MailError(f"MAPI answered with code {rc}")


def xdg_args(to, subject, body, attachment) -> list[str]:
    return ["xdg-email", "--subject", subject, "--body", body, "--attach", str(attachment), to]


def _xdg(to, subject, body, attachment) -> None:
    if _platform() == "win32" or not _which("xdg-email"):
        raise MailError("xdg-email is not available")
    try:
        proc = _spawn(xdg_args(to, subject, body, attachment))
        rc = proc.wait(timeout=XDG_WAIT)
    except subprocess.TimeoutExpired:
        return                                        # still running: the mail program is starting
    except OSError as e:
        raise MailError(f"xdg-email could not start ({e})") from None
    if rc != 0:
        raise MailError(f"xdg-email ended with code {rc}")


SHORTENED = "\n[The text was shortened: it was too long for this way of opening the mail.]"


def mailto_url(to: str, subject: str, body: str, limit: int = MAILTO_MAX) -> tuple[str, bool]:
    """(mailto: link, shortened): every part quoted with urllib.parse.quote (blanks as %20, line ends as %0D%0A);
    the body cut at a line end or word where needed to keep the link under `limit` characters."""
    def build(b):
        b = b.replace("\r\n", "\n").replace("\n", "\r\n")
        return (f"mailto:{urllib.parse.quote(to, safe='@')}?subject={urllib.parse.quote(subject, safe='')}"
                f"&body={urllib.parse.quote(b, safe='')}")
    url = build(body)
    if len(url) < limit:
        return url, False
    lo, hi = 0, len(body)
    while lo < hi:                                    # the longest start of the body that fits with the note
        mid = (lo + hi + 1) // 2
        if len(build(body[:mid] + SHORTENED)) < limit:
            lo = mid
        else:
            hi = mid - 1
    cut = body[:lo]
    for sep in ("\n", " "):
        k = cut.rfind(sep)
        if k > lo // 2:
            cut = cut[:k]
            break
    return build(cut.rstrip() + SHORTENED), True


def _mailto(to, subject, body, attachment) -> bool:
    """Opens the mailto: link and shows the file; returns whether the body was shortened."""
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
        return {"method": "none", "attached": False, "shortened": False, "tried": [],
                "message": "Opening a mail is switched off here (EXCORR_WORKBENCH_NO_MAIL); nothing was opened."}
    tried = []
    try:
        _mapi(to, name, subject, body, att)
        return {"method": "mapi", "attached": True, "shortened": False, "tried": tried,
                "message": f"Your mail program shows the mail with the file {att.name} attached: check it and send "
                           "it there (or close it)."}
    except MailError as e:
        tried.append(f"MAPI: {e}")
    try:
        _xdg(to, subject, body, att)
        return {"method": "xdg-email", "attached": True, "shortened": False, "tried": tried,
                "message": f"Your mail program shows the mail with the file {att.name} attached: check it and send "
                           "it there (or close it)."}
    except MailError as e:
        tried.append(f"xdg-email: {e}")
    try:
        short = _mailto(to, subject, body, att)
    except MailError as e:
        tried.append(f"mailto: {e}")
        raise MailError("No mail program could be opened (" + "; ".join(tried) + "). Write the mail yourself and "
                        f"attach the file {att.name} from the folder {att.parent}.") from None
    return {"method": "mailto", "attached": False, "shortened": short, "tried": tried,
            "message": f"Your mail program was opened without the attachment: drag the file {att.name} from the "
                       "folder that was opened into the mail." +
                       (" The text of the mail was shortened for this way of opening it; add the rest there." if short
                        else "")}
