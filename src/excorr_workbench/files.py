"""Native file dialogs for every file the workbench reads or writes (the data file, tables of compounds,
exports), so that nobody has to type or paste a path.

The server runs on the user's own machine, so it can open the operating system's dialog (Tk's, which is the native one
on Windows and macOS) when the page asks for it. Each dialog runs in a short-lived child process: Tk wants its own
main thread, and a dialog that is closed or crashes cannot take the server with it. One dialog at a time.

Reading a table and writing an export accept only paths that a dialog of this session returned (was_chosen): another
program on the computer that talks to the local API cannot make the workbench read or overwrite other files.
"""
import json
import os
import subprocess
import sys
import threading

KINDS = ("open", "save", "folder")
TYPES = {                      # file types per purpose: [label, pattern]; the last entry is always "all files"
    "data": [["ExCorr 2.0 release table", "*.parquet"]],
    "table": [["Tables", "*.csv *.tsv *.txt *.xlsx *.xlsm *.parquet"], ["CSV", "*.csv"], ["Excel", "*.xlsx *.xlsm"]],
    "smiles": [["SMILES lists and tables", "*.smi *.txt *.csv *.xlsx"]],
    "export": [["CSV", "*.csv"], ["Excel", "*.xlsx"]],
}
_LOCK = threading.Lock()
_CHOSEN: set = set()             # normalised paths the dialogs returned in this session
_OPENED: set = set()             # of those, the paths an OPEN dialog returned (not a save target, not a folder)


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(str(path).strip().strip('"')))


def was_chosen(path) -> bool:
    """Did a dialog of this session return this path?"""
    return bool(path) and _norm(path) in _CHOSEN


def was_opened(path) -> bool:
    """Did an open dialog of this session return this path? (What lets an agent read a file without asking: a save
    target the user chose, e.g. of an export, does not count.)"""
    return bool(path) and _norm(path) in _OPENED

# the child process: shows one dialog in front of every window and prints {"path": ...} ("" = cancelled)
_SCRIPT = r"""
import json, sys
a = json.loads(sys.argv[1])
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
kw = {"parent": root, "title": a["title"]}
if a.get("initialdir"):
    kw["initialdir"] = a["initialdir"]
if a["kind"] == "folder":
    path = filedialog.askdirectory(mustexist=True, **kw)
else:
    kw["filetypes"] = [tuple(t) for t in a["types"]]
    if a["kind"] == "open":
        path = filedialog.askopenfilename(**kw)
    else:
        if a.get("initialfile"):
            kw["initialfile"] = a["initialfile"]
        kw["defaultextension"] = a.get("extension") or ""
        path = filedialog.asksaveasfilename(**kw)
root.destroy()
print(json.dumps({"path": path or ""}))
"""


class DialogError(RuntimeError):
    """No dialog could be shown; the message says why, in words for the user."""


def _run(args: dict, timeout: float) -> str:
    """Path chosen in the dialog, '' when cancelled."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)          # no console window flashes up on Windows
    try:
        p = subprocess.run([sys.executable, "-c", _SCRIPT, json.dumps(args)], capture_output=True, text=True,
                           timeout=timeout, creationflags=flags)
    except subprocess.TimeoutExpired:
        raise DialogError("The file dialog was open too long and was closed.") from None
    lines = [x for x in p.stdout.splitlines() if x.strip().startswith("{")]
    if p.returncode != 0 or not lines:
        err = (p.stderr.strip().splitlines() or ["unknown error"])[-1]
        raise DialogError(f"No file dialog could be opened ({err}).")
    return json.loads(lines[-1])["path"]


def ask(kind: str = "open", purpose: str = "data", title: str | None = None, initialdir: str | None = None,
        initialfile: str | None = None, timeout: float = 1800) -> str | None:
    """Show a dialog and return the chosen path, or None when the user cancelled."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    types = TYPES.get(purpose, []) + [["All files", "*.*"]]
    args = {"kind": kind, "title": title or {"open": "Open", "save": "Save as", "folder": "Choose a folder"}[kind],
            "types": types, "initialdir": initialdir, "initialfile": initialfile,
            "extension": types[0][1].split()[0].lstrip("*") if kind == "save" and types[0][1] != "*.*" else ""}
    if not _LOCK.acquire(blocking=False):
        raise DialogError("A file dialog is already open; it may be hidden behind another window.")
    try:
        path = _run(args, timeout)
    finally:
        _LOCK.release()
    if path:
        _CHOSEN.add(_norm(path))
        if kind == "open":
            _OPENED.add(_norm(path))
    return path or None
