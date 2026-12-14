"""Start of the workbench for people who click: the start menu entry and the desktop icon of the Windows
installation (installer/) run

    pythonw -I -m excorr_workbench.launcher

The server is the same as the command `excorr-workbench` starts (cli.prepare, cli.serve); what differs is what a
person sees:

- a small window "ExCorr Workbench is starting" appears at once (before the slow imports) and stays until the
  server listens; then the browser opens;
- a second click while the workbench starts or runs starts no second server. While a workbench runs (started here
  or by the command), its process holds the named mutex MUTEX and has left a note with its port in the cache folder
  (NOTE). A launcher that finds the mutex opens the running workbench (the note's port, else the first of the ports
  the server tries that answers), or, while the first one still starts, shows the same window until it answers and
  leaves the browser to the first one. Creating the mutex is atomic, so two quick clicks cannot both start a server;
- every failure ends in a message box with the reason and the log file (no free port, a missing package, the server
  stops before it listens, the log cannot be written, anything else). Started by pythonw there is no console:
  everything printed goes to the log in the cache folder (console_or_log).

The installer asks the person to quit the workbench before it installs over it or removes it, by the same mutex
(AppMutex in installer/excorr_workbench.iss); an MCP server started from an installation holds MCP_MUTEX for the
same purpose (hold_installation_mutex). This module imports nothing heavy at the top: the window must show within
a fraction of a second, while the server's imports take a few seconds.

Options: --data, --port as for `excorr-workbench` (a running workbench with another data file is not reused, as on
the command line); --no-browser; --new starts a server even when one runs.
"""
import argparse
import json
import os
import pathlib
import sys
import threading
import time
import traceback
import webbrowser

from . import __version__, config

MUTEX = "ExCorrWorkbench"            # also AppMutex in installer/excorr_workbench.iss
MCP_MUTEX = "ExCorrWorkbenchMCP"     # held by an MCP server running from an installation (AppMutex as well)
MARKER = "excorr-workbench-installation.txt"   # in the installation folder, next to runtime/ (the installer's)
APP_ID = "MatthiasHBusch.ExCorrWorkbench"   # AppUserModelID of the shortcuts (installer/excorr_workbench.iss)
NOTE = "running.json"                # in the cache folder: pid, port and version of the running server
ICON = pathlib.Path(__file__).resolve().parent / "web" / "excorr.ico"
DEFAULT_PORT = 8750                  # the default of cli.main
PORTS = 20                           # cli.free_port tries this many ports from the first one
WAIT_FOR_FIRST = 45                  # seconds a second launcher waits for the first one to answer
ERROR_ALREADY_EXISTS = 183
SYNCHRONIZE = 0x00100000

_HELD: dict = {}                     # name -> handles of the mutex this process holds (until it ends)


# ---------------------------------------------------------------------------------------------- the named mutexes
def _kernel32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = wintypes.HANDLE
    k.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    k.OpenMutexW.restype = wintypes.HANDLE
    k.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    return k, ctypes


def hold_mutex(name: str | None = None, keep: bool = False) -> bool:
    """Creates the named mutex and keeps it until this process ends. True when it did not exist before (no other
    workbench runs or starts), False when it did; then this process does not keep a handle unless `keep` (a server
    keeps it in any case, so that the installer sees it running). Outside Windows there is no mutex: always True."""
    if sys.platform != "win32":
        return True
    name = name or MUTEX
    k, ctypes = _kernel32()
    h = k.CreateMutexW(None, False, name)
    existed = ctypes.get_last_error() == ERROR_ALREADY_EXISTS
    if not h:                                   # cannot tell: behave as without the mutex
        return True
    if existed and not keep:
        k.CloseHandle(h)
        return False
    _HELD.setdefault(name, []).append(h)
    return not existed


def release_mutex(name: str | None = None) -> None:
    """Closes this process's handles of the mutex (the mutex is gone when no process holds it any more)."""
    if sys.platform != "win32":
        return
    k, _ = _kernel32()
    for h in _HELD.pop(name or MUTEX, []):
        k.CloseHandle(h)


def mutex_exists(name: str | None = None) -> bool:
    """Does any process hold the named mutex? Outside Windows: False."""
    if sys.platform != "win32":
        return False
    k, _ = _kernel32()
    h = k.OpenMutexW(SYNCHRONIZE, False, name or MUTEX)
    if not h:
        return False
    k.CloseHandle(h)
    return True


def installation_folder() -> pathlib.Path | None:
    """The folder of the Windows installation this Python belongs to (it holds MARKER next to runtime/), else None."""
    folder = pathlib.Path(sys.prefix).resolve().parent
    return folder if (folder / MARKER).is_file() else None


def hold_installation_mutex() -> bool:
    """An MCP server started from an installation holds MCP_MUTEX, so that the installer does not replace or remove
    the files it runs from (Claude Desktop starts it in the background). True when held."""
    if installation_folder() is None:
        return False
    hold_mutex(MCP_MUTEX, keep=True)
    return True


def alive(pid: int) -> bool:
    """Does the process run? (Windows: OpenProcess; never a signal, which would end it there.)"""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except PermissionError:
            return True
        except OSError:
            return False
        return True
    k, ctypes = _kernel32()
    from ctypes import wintypes
    h = k.OpenProcess(0x1000, False, pid)           # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ctypes.get_last_error() == 5         # access denied: it exists
    code = wintypes.DWORD()
    try:
        return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
    finally:
        k.CloseHandle(h)


# ---------------------------------------------------------------------------------------------- the note and the log
def note_file() -> pathlib.Path:
    return config.cache_dir() / NOTE


def write_note(port: int) -> pathlib.Path | None:
    """The note of the running server (pid, port, version). None when it is not written: the note of another
    server that still runs stays (that server owns it; a launcher finds this one through the ports), or the cache
    folder is not writable (the server runs anyway)."""
    other = read_note().get("pid")
    if other not in (None, os.getpid()) and alive(other):
        return None
    f = note_file()
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "port": port, "version": __version__}), encoding="utf-8")
        os.replace(tmp, f)
    except OSError:
        return None
    return f


def read_note() -> dict:
    try:
        note = json.loads(note_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return note if isinstance(note, dict) else {}


def remove_note(f: pathlib.Path | None) -> None:
    """Removes the note when it is still this process's own (another server may have written it since)."""
    if f is None:
        return
    try:
        if json.loads(f.read_text(encoding="utf-8")).get("pid") == os.getpid():
            f.unlink()
    except (OSError, ValueError, AttributeError):
        pass


def console_or_log() -> pathlib.Path | None:
    """Started without a console (pythonw): print and log into a file in the cache folder, because uvicorn's logging
    and print fail without stdout. Returns the log file, or None with a console. Raises OSError when the log cannot
    be written."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    log = log_file()
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() and log.stat().st_size > 2_000_000:          # keep it small: start a new one
        log.replace(log.with_suffix(".old.log"))
    f = open(log, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = f
    return log


def log_file() -> pathlib.Path:
    return config.cache_dir() / "workbench.log"


def running_workbench(port: int, timeout: float = 0.5) -> dict | None:
    """The /api/meta of an ExCorr Workbench answering on this port of this machine, else None (no proxy: local
    requests stay local)."""
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/meta", timeout=timeout) as r:
            meta = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    return meta if isinstance(meta, dict) and meta.get("app") == "ExCorr Workbench" else None


def same_data(meta: dict, data: str | None) -> bool:
    """Does the running workbench use the data file asked for (no file asked for: any)?"""
    if not data:
        return True
    running = (meta.get("data") or {}).get("path")
    if not running:
        return False
    try:
        return pathlib.Path(running).resolve() == config.clean_path(data).resolve()
    except OSError:
        return False


def find_running(port: int | None = None, scan: bool = False) -> tuple[str, dict] | None:
    """(address, /api/meta) of a workbench that answers: the port of the note, then `port`, then (scan) the other
    ports the server tries from `port` on, asked side by side (a closed port can take the whole timeout)."""
    first = [p for p in (read_note().get("port"), port) if isinstance(p, int)]
    for p in dict.fromkeys(first):
        meta = running_workbench(p)
        if meta:
            return f"http://127.0.0.1:{p}/", meta
    if not (scan and isinstance(port, int)):
        return None
    found = {}
    rest = [p for p in range(port, port + PORTS) if p not in first]
    threads = [threading.Thread(target=lambda p=p: found.__setitem__(p, running_workbench(p)), daemon=True)
               for p in rest]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2)
    for p in rest:
        if found.get(p):
            return f"http://127.0.0.1:{p}/", found[p]
    return None


# ---------------------------------------------------------------------------------------------- what the person sees
class Window:
    """The small window shown while the workbench starts (Tk, in the main thread)."""

    def __init__(self, text: str):
        import tkinter as tk
        root = self.root = tk.Tk()
        root.title("ExCorr Workbench")
        root.resizable(False, False)
        try:
            root.iconbitmap(default=str(ICON))
        except tk.TclError:
            pass
        tk.Label(root, text=text, justify="left", padx=28, pady=22, font=("Segoe UI", 11)).pack()
        root.update_idletasks()
        w, h = root.winfo_reqwidth(), root.winfo_reqheight()
        root.geometry(f"+{(root.winfo_screenwidth() - w) // 2}+{(root.winfo_screenheight() - h) // 3}")
        root.protocol("WM_DELETE_WINDOW", root.withdraw)     # closing it only hides it; the start goes on
        root.attributes("-topmost", True)
        root.update()

    def wait(self, done, every: float = 0.2) -> None:
        """Keeps the window alive until done() returns True."""
        def tick():
            if done():
                self.root.quit()
            else:
                self.root.after(int(every * 1000), tick)
        self.root.after(int(every * 1000), tick)
        self.root.mainloop()

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


class NoWindow:
    """Stands in for the window where Tk cannot show one (and in the tests)."""

    def __init__(self, text: str = ""):
        self.text = text

    def wait(self, done, every: float = 0.2) -> None:
        while not done():
            time.sleep(every)

    def close(self) -> None:
        pass


def window(text: str):
    if sys.platform == "win32":                 # the taskbar shows the window under the shortcut's icon
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass
    try:
        return Window(text)
    except Exception:                           # no Tk, no display: start without the window
        return NoWindow(text)


def alert(text: str) -> None:
    """A message box (Windows); elsewhere the text goes to stderr."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "ExCorr Workbench", 0x10 | 0x10000 | 0x40000)
    elif sys.stderr is not None:
        print(text, file=sys.stderr)


# ---------------------------------------------------------------------------------------------- the app window
# The launcher shows the workbench in a window of its own: Microsoft Edge in app mode (no address bar, no tabs), with
# a profile of its own in the cache folder (PROFILE). Every Edge browser process whose command line carries this
# profile's --user-data-dir is one of ours, whatever started it (the first click, a second click that handed its
# window to the running one, a relaunch of Edge). The launcher that started the server watches them (watch_window):
# once a window of the profile has appeared, the server stops when no window of the profile is left. If none appears
# (Edge failed, or closed before showing anything), the default browser opens instead and the server stays. Pages
# opened in the window carry ?window=1 once; common.js then sends links that leave the workbench to the default
# browser (/api/open-external). Without Edge, or when it cannot start, the default browser opens as before.
# config.json "window": false, or the option --browser, keeps the default browser.
PROFILE = "window"                   # Edge's user data folder in the cache folder
EDGE_FLAGS = ["--no-first-run", "--no-default-browser-check", "--disable-sync", "--window-size=1400,900"]
# written into the profile's Default/Preferences before Edge starts (Chromium's preference name; observed to be kept
# by Edge 2026-12): no offer to translate the (English) pages. Edge signs a new profile in with the Windows account
# (implicit sign-in); the preference signin.allowed does not stop that (Edge sets it back), and the documented switch,
# the policy ImplicitSignInEnabled, applies to every Edge profile of the user, so it is not set. --disable-sync keeps
# the profile from syncing anything.
PROFILE_PREFS = {"translate": {"enabled": False}}
# what Edge rebuilds by itself; removed after a session, so that the profile stays small
PROFILE_TRANSIENT = ["BrowserMetrics", "DeferredBrowserMetrics", "GrShaderCache", "GraphiteDawnCache", "ShaderCache",
                     "Crashpad", "component_crx_cache", "Default/Cache", "Default/Code Cache", "Default/GPUCache",
                     "Default/DawnGraphiteCache", "Default/DawnWebGPUCache"]
APPEAR = 30.0                        # seconds to wait for the first window of the profile
GONE = 2.0                           # seconds without any window of the profile before the server stops
APP_PATHS = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe"


def edge_path(given: str | None = None) -> pathlib.Path | None:
    """msedge.exe: `given` (tests; a missing path means no Edge), else the App Paths entry of the registry (user,
    then machine), else the usual install folders. None when there is none."""
    if given is not None:
        p = pathlib.Path(given)
        return p if p.is_file() else None
    if sys.platform != "win32":
        return None
    found = []
    try:
        import winreg
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(root, APP_PATHS) as k:
                    found.append(winreg.QueryValueEx(k, "")[0])
            except OSError:
                pass
    except ImportError:
        pass
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if os.environ.get(var):
            found.append(str(pathlib.Path(os.environ[var]) / "Microsoft" / "Edge" / "Application" / "msedge.exe"))
    for c in found:
        p = pathlib.Path(str(c).strip().strip('"'))
        if p.is_file():
            return p
    return None


def profile_dir() -> pathlib.Path:
    return config.cache_dir() / PROFILE


def window_url(url: str) -> str:
    return url.rstrip("/") + "/?window=1"


def edge_command(edge: pathlib.Path, url: str) -> list:
    return [str(edge), f"--app={window_url(url)}", f"--user-data-dir={profile_dir()}", *EDGE_FLAGS]


def _merge(into: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            _merge(into[k], v)
        else:
            into[k] = v
    return into


def prepare_profile() -> None:
    """Writes PROFILE_PREFS into the profile's preferences, unless an Edge of the profile runs (it would overwrite
    them). A file Edge cannot read is replaced; nothing else in it changes."""
    if profile_browsers():
        return
    f = profile_dir() / "Default" / "Preferences"
    try:
        prefs = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if not isinstance(prefs, dict):
            prefs = {}
    except (OSError, ValueError):
        prefs = {}
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name("Preferences.excorr.tmp")
        tmp.write_text(json.dumps(_merge(prefs, PROFILE_PREFS)), encoding="utf-8")
        os.replace(tmp, f)
    except OSError:
        pass


def tidy_profile() -> None:
    """Removes what Edge rebuilds by itself (metrics, shader and page caches) once no Edge of the profile runs."""
    import shutil
    if profile_browsers():
        return
    for name in PROFILE_TRANSIENT:
        shutil.rmtree(profile_dir() / name, ignore_errors=True)


def open_window(url: str, edge: str | None = None, popen=None):
    """Opens the workbench in an Edge app window; the Edge process, or None when there is no Edge or it cannot start
    (then the caller opens the default browser)."""
    import subprocess
    exe = edge_path(edge)
    if exe is None:
        return None
    try:
        profile_dir().mkdir(parents=True, exist_ok=True)
        prepare_profile()
        return (popen or subprocess.Popen)(edge_command(exe, url), stdin=subprocess.DEVNULL,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        print(f"Edge could not start ({e}); opening the default browser.", file=sys.stderr or sys.__stderr__)
        return None


def use_window(args) -> bool:
    """The app window unless --browser or config.json "window": false (--window forces it)."""
    if getattr(args, "browser", False):
        return False
    if getattr(args, "window", False):
        return True
    return config.load().get("window", True) is not False


def present(url: str, args, open_url=None, open_app=None):
    """Shows the workbench: the app window if wanted and possible (returns its Edge process), else the default
    browser (returns None)."""
    open_app = open_window if open_app is None else open_app
    open_url = webbrowser.open if open_url is None else open_url          # looked up now: the tests replace it
    proc = open_app(url, getattr(args, "edge", None)) if use_window(args) else None
    if proc is None:
        open_url(url)
    return proc


# ---- the Edge processes of the profile (Windows API through ctypes; no third-party package)
def _command_line_of(ctypes, h) -> str | None:
    """The command line of the process behind an open handle (NtQueryInformationProcess, class 60; Windows 8.1 and
    later; the handle needs PROCESS_QUERY_LIMITED_INFORMATION)."""
    from ctypes import wintypes
    ntdll = ctypes.WinDLL("ntdll")
    size = wintypes.ULONG(0)
    ntdll.NtQueryInformationProcess(wintypes.HANDLE(h), 60, None, 0, ctypes.byref(size))
    if not size.value:
        return None
    buf = ctypes.create_string_buffer(size.value)
    if ntdll.NtQueryInformationProcess(wintypes.HANDLE(h), 60, buf, size, ctypes.byref(size)) != 0:
        return None

    class UNICODE_STRING(ctypes.Structure):
        _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT),
                    ("Buffer", ctypes.c_void_p)]
    us = UNICODE_STRING.from_buffer(buf)
    return ctypes.wstring_at(us.Buffer, us.Length // 2) if us.Buffer else ""


def _process_command_line(k, ctypes, pid: int) -> str | None:
    """The command line of a process, None when it cannot be read."""
    h = k.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        return _command_line_of(ctypes, h)
    finally:
        k.CloseHandle(h)


def _edge_processes() -> list:
    """(pid, command line) of every running msedge.exe this user can query."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes
    k, _ = _kernel32()

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    snap = k.CreateToolhelp32Snapshot(0x2, 0)               # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    out = []
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.szExeFile.lower() == "msedge.exe":
                cmd = _process_command_line(k, ctypes, e.th32ProcessID)
                if cmd:
                    out.append((e.th32ProcessID, cmd))
            ok = k.Process32NextW(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    return out


def profile_browsers(profile: pathlib.Path | None = None, processes=None) -> set:
    """Pids of the Edge browser processes of the profile: msedge.exe with this --user-data-dir and no --type=
    (those are its helper processes)."""
    want = str(profile or profile_dir()).lower().rstrip("\\/")
    found = set()
    for pid, cmd in (_edge_processes() if processes is None else processes):
        low = cmd.lower()
        if "--type=" in low:
            continue
        for marker in (f"--user-data-dir={want}", f'--user-data-dir="{want}'):
            i = low.find(marker)
            if i >= 0 and low[i + len(marker):i + len(marker) + 1] in ("", " ", '"', "\\", "/"):
                found.add(pid)
                break
    return found


def windows_of(pids: set) -> list:
    """Visible top-level windows (handles) of these processes."""
    if not pids or sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    user32.EnumWindows(each, 0)
    return found


def profile_state() -> tuple:
    """(pids of the profile's Edge browser processes, whether any of them shows a window)."""
    pids = profile_browsers()
    return pids, bool(windows_of(pids))


def close_window(proc=None, wait: float = 5.0, state=None) -> None:
    """Closes every window of the profile's Edge (as the close button does) and ends its processes if they do not
    go. Only processes that carry this profile's --user-data-dir are touched."""
    state = profile_state if state is None else state
    pids = state()[0]
    if not pids:
        if proc is not None and getattr(proc, "poll", lambda: 0)() is None:
            proc.terminate()
        return
    _post_close(pids)
    end = time.monotonic() + wait
    while time.monotonic() < end and state()[0]:
        time.sleep(0.2)
    left = state()[0]
    if left and sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k, _ = _kernel32()
        k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        for pid in left:
            # the process is checked again through the handle that ends it: between the listing and this call the
            # pid could have gone to another process
            h = k.OpenProcess(0x0001 | 0x1000, False, pid)    # PROCESS_TERMINATE, PROCESS_QUERY_LIMITED_INFORMATION
            if h:
                try:
                    cmd = _command_line_of(ctypes, h)
                    if cmd and profile_browsers(processes=[(pid, cmd)]):
                        k.TerminateProcess(h, 0)
                finally:
                    k.CloseHandle(h)
    if proc is not None and getattr(proc, "poll", lambda: 0)() is None:
        proc.terminate()


def _post_close(pids: set) -> None:
    """WM_CLOSE to every visible window of these processes (what the close button sends)."""
    if sys.platform == "win32":
        import ctypes
        for hwnd in windows_of(pids):
            ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)


def watch_window(server, url: str, open_url=None, state=None, sleep=time.sleep,
                 clock=time.monotonic, appear: float | None = None, gone: float | None = None) -> str:
    """Watches the windows of the profile's Edge for the server this launcher started.
    'closed': a window appeared and later none was left for `gone` seconds: the server is told to stop.
    'no window': none appeared within `appear` seconds, or Edge ended before one did: the default browser opens,
    the server stays.
    'stopped': the server stopped first (the link 'quit')."""
    state = profile_state if state is None else state
    open_url = webbrowser.open if open_url is None else open_url
    appear = APPEAR if appear is None else appear
    gone = GONE if gone is None else gone
    start = clock()
    seen = False
    while True:
        pids, shown = state()
        if shown:
            break
        if getattr(server, "should_exit", False):
            return "stopped"
        seen = seen or bool(pids)
        if (seen and not pids) or clock() - start > appear:      # Edge ended, or never showed a window
            print("No window of the workbench appeared in Edge: opening the default browser.")
            open_url(url)
            return "no window"
        sleep(0.25)
    missing = None
    while not getattr(server, "should_exit", False):
        if state()[1]:
            missing = None
        elif missing is None:
            missing = clock()
        elif clock() - missing >= gone:
            print("The last window of the workbench was closed: stopping the workbench.")
            server.should_exit = True
            return "closed"
        sleep(0.5)
    return "stopped"


# ---------------------------------------------------------------------------------------------- starting
STARTING = "ExCorr Workbench is starting.\nIt opens in a moment."
ALREADY = "ExCorr Workbench is already starting.\nIt opens in a moment."


class Start:
    """The server, prepared and run in a thread, so that the window stays in the main thread."""

    def __init__(self, args, log):
        self.args, self.log = args, log
        self.server = self.url = self.error = None
        self.done = False

    def run(self) -> None:
        try:
            from . import cli
            self.server, self.url = cli.prepare(self.args, self.log)
            cli.serve(self.server)
        except BaseException as e:              # SystemExit too: no free port, uvicorn could not listen
            self.error = e
            if sys.stderr is not None:
                traceback.print_exc()
        finally:
            self.done = True

    def listening(self) -> bool:
        return self.server is not None and bool(getattr(self.server, "started", False))


def why(start: Start) -> str:
    """The reason of a failed start, in words for the person."""
    e = start.error
    if isinstance(e, SystemExit) and isinstance(e.code, str):
        return e.code                            # cli.free_port: no free port
    if isinstance(e, SystemExit) or e is None:
        port = getattr(getattr(start.server, "config", None), "port", None)
        return "The server stopped before it listened" + (f" on port {port}." if port else ".")
    if isinstance(e, ImportError):
        return f"A part of the installation is missing or broken ({e}). Installing it again may help."
    return f"{type(e).__name__}: {e}"


def failed_text(reason: str, log: pathlib.Path | None) -> str:
    where = f"\n\nThe log file has the details:\n{log}" if log else ""
    return f"ExCorr Workbench could not start.\n\n{reason}{where}"


def first(args, show=window, tell=alert, open_url=None, open_app=None) -> int:
    """This process starts the server: the small window until it listens, then the app window (or the browser); a
    message if it fails. Closing every app window stops the server; when the server stops (the link 'quit'), the
    app window is closed."""
    ui = show(STARTING)
    try:
        try:
            log = console_or_log()
        except OSError as e:                     # cache folder not writable, log held by another program
            ui.close()
            tell(failed_text(f"The log file {log_file()} cannot be written ({e}).", None))
            return 1
        start = Start(args, log)
        t = threading.Thread(target=start.run, name="excorr-server")
        t.start()
        ui.wait(lambda: start.done or start.listening())
    except BaseException as e:                   # anything else before the server listens
        ui.close()
        tell(failed_text(f"{type(e).__name__}: {e}", None))
        return 1
    ui.close()
    if not start.listening():
        t.join()
        tell(failed_text(why(start), start.log))
        return 1
    proc = None
    if not args.no_browser:
        proc = present(start.url, args, open_url, open_app)
        if proc is not None:
            threading.Thread(target=watch_window, args=(start.server, start.url, open_url), name="excorr-window",
                             daemon=True).start()
    t.join()                                     # until the page's 'quit' or the closed window stops the server
    if proc is not None:
        close_window(proc)                       # 'quit': the window does not stay behind on a dead page
        tidy_profile()
    return 0


RETRY = "retry"          # the other start ended without answering: start here
OWN = "own"              # the running workbench has another data file: start here, as the command line does


def second(args, show=window, tell=alert, open_url=None, wait: float = WAIT_FOR_FIRST, open_app=None):
    """Another workbench runs or starts: open it, or wait for the first start to answer (its process opens the
    browser). RETRY when the other one ended without answering (quit meanwhile); OWN when the running one uses
    another data file than --data asks for."""
    got = find_running(args.port)                # the note's port and the first port: fast
    if got:
        if not same_data(got[1], args.data):
            return OWN
        if not args.no_browser:
            present(got[0], args, open_url, open_app)    # a second window in the running Edge, or a tab
        return 0
    ui = show(ALREADY)
    end = time.monotonic() + wait
    state = {"scans": 0}

    def done():
        found = find_running(args.port, scan=state["scans"] == 0)   # all ports once, behind the window
        state["scans"] += 1
        if found and state["scans"] == 1 and not found[0].endswith(f":{read_note().get('port')}/"):
            state["open"] = found[0]             # it ran already, without a note here: open it from here
        if found:                                # the first one answers
            state["found"] = found
            return True
        if not mutex_exists():                   # the first one has ended
            state["gone"] = True
            return True
        if time.monotonic() > end:
            state["found"] = find_running(args.port, scan=True)   # a last look over all ports
            return True
        return False

    ui.wait(done, every=0.5)
    ui.close()
    if state.get("found"):
        if not same_data(state["found"][1], args.data):
            return OWN
        if state.get("open") and not args.no_browser:
            present(state["open"], args, open_url, open_app)
        return 0
    if state.get("gone"):
        return RETRY
    tell("ExCorr Workbench is still starting or does not answer.\n\n"
         "If it does not open, wait a minute and click again, or restart the computer. "
         f"The log file:\n{log_file()}")
    return 1


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="excorr_workbench.launcher",
                                 description="Start the ExCorr Workbench with a window while it starts "
                                             "(the start menu entry of the Windows installation).")
    ap.add_argument("--data", help="the release table (remembered for the next start)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"first port to try (default {DEFAULT_PORT})")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--new", action="store_true", help="start a server even when a workbench runs")
    ap.add_argument("--browser", action="store_true", help="the default browser instead of the app window")
    ap.add_argument("--window", action="store_true", help="the app window even if config.json says \"window\": false")
    ap.add_argument("--edge", help="msedge.exe to use (tests; a missing path means: no Edge)")
    return ap.parse_args(argv)


def main(argv=None, show=window, tell=alert, open_url=None, open_app=None) -> int:
    try:
        args = parse(argv)
        for _ in range(3):
            if hold_mutex() or args.new:
                return first(args, show, tell, open_url, open_app)
            r = second(args, show, tell, open_url, open_app=open_app)
            if r == OWN:
                return first(args, show, tell, open_url, open_app)
            if r != RETRY:
                return r
        tell(f"ExCorr Workbench could not start: other starts kept ending. The log file:\n{log_file()}")
        return 1
    except SystemExit as e:                       # argparse: wrong options
        if e.code in (0, None):
            return 0
        tell(failed_text(f"Wrong options: {' '.join(argv if argv is not None else sys.argv[1:])}", None))
        return 2
    except BaseException as e:
        tell(failed_text(f"{type(e).__name__}: {e}", None))
        return 1


if __name__ == "__main__":
    sys.exit(main())
