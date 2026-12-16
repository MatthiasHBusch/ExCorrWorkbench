"""Settings that outlive a session: where the data file is. Kept as JSON in the user's configuration folder
(Windows: %APPDATA%\\ExCorrWorkbench, macOS: ~/Library/Application Support/ExCorrWorkbench, else ~/.config/...).
The environment variable EXCORR_WORKBENCH_CONFIG points to another folder (tests, several set-ups side by side).

The data file itself has a default place, the data folder (Windows: %LOCALAPPDATA%\\ExCorrWorkbench\\data, macOS:
~/Library/Application Support/ExCorrWorkbench/data, else ~/.local/share/ExCorrWorkbench); the installation downloads
the release there (release.py), so that nobody has to choose it. EXCORR_WORKBENCH_DATA_DIR points elsewhere.

Things computed from the data (map layouts, structure features, fitted models, up to a few hundred MB) go to the
cache folder (Windows: %LOCALAPPDATA%\\ExCorrWorkbench\\cache, macOS: ~/Library/Caches/ExCorrWorkbench, else
~/.cache/ExCorrWorkbench), not to the settings: %APPDATA% (Roaming) is copied to the server at every logoff where
profiles roam. They can be deleted at any time and are computed again. EXCORR_WORKBENCH_CACHE points elsewhere."""
import json
import os
import pathlib
import sys
import threading
import time

APP = "ExCorrWorkbench"


def config_dir() -> pathlib.Path:
    if os.environ.get("EXCORR_WORKBENCH_CONFIG"):
        return pathlib.Path(os.environ["EXCORR_WORKBENCH_CONFIG"])
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return pathlib.Path(os.environ["APPDATA"]) / APP
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Application Support" / APP
    return pathlib.Path(os.environ.get("XDG_CONFIG_HOME", pathlib.Path.home() / ".config")) / APP


# config.json is read while it may be replaced (os.replace by another thread or process): on Windows such a read, or
# the replace itself, fails for a moment with PermissionError. Reads and replaces are tried again TRIES times with
# short waits, and LOCK keeps the load-modify-save of this process from interleaving (update()).
LOCK = threading.RLock()
TRIES, WAIT = 12, 0.01             # waits 0.01, 0.02, ... 0.12 s: about 0.8 s in all


class ConfigUnavailable(OSError):
    """config.json exists but could not be read (or written) even after the retries: held by another program."""


def _retry(fn, what: str):
    for k in range(TRIES):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except OSError as e:
            if k == TRIES - 1:
                raise ConfigUnavailable(f"The settings file config.json cannot be {what} at the moment "
                                        f"({type(e).__name__}: {e}); try again in a moment.") from None
            time.sleep(WAIT * (k + 1))


def load(strict: bool = False) -> dict:
    """The settings as stored: {} for a missing file or one that is not valid JSON. A file that exists but cannot be
    read is tried again for about a second; then {} (strict=False, as always for the callers that only look up a
    value) or ConfigUnavailable (strict=True: for a read that is written back, or whose failure must not count as
    "no settings")."""
    f = config_dir() / "config.json"
    with LOCK:                     # never while this process replaces the file
        try:
            text = _retry(lambda: f.read_text(encoding="utf-8"), "read")
        except FileNotFoundError:
            return {}
        except ConfigUnavailable:
            if strict:
                raise
            return {}
    try:
        return json.loads(text)
    except ValueError:
        return {}


def save(cfg: dict) -> None:
    """Write the settings: to a file of their own, then renamed over config.json (tried again while another reader
    holds it; ConfigUnavailable when it never frees)."""
    d = config_dir()
    with LOCK:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"config.json.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            _retry(lambda: os.replace(tmp, d / "config.json"), "written")
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def update(fn) -> dict:
    """Load (strictly), change and save config.json as one step of this process: fn(cfg) changes the dict in place
    (a file that is not a JSON object starts as {}). Returns the saved dict; ConfigUnavailable if it cannot be read
    or written now (then nothing is written)."""
    with LOCK:
        cfg = load(strict=True)
        cfg = cfg if isinstance(cfg, dict) else {}
        fn(cfg)
        save(cfg)
        return cfg


def clean_path(text: str) -> pathlib.Path:
    """A path as people paste it: Windows Explorer's "Copy as path" adds quotes."""
    return pathlib.Path(text.strip().strip('"').strip("'")).expanduser()


def data_dir() -> pathlib.Path:
    if os.environ.get("EXCORR_WORKBENCH_DATA_DIR"):
        return pathlib.Path(os.environ["EXCORR_WORKBENCH_DATA_DIR"])
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return pathlib.Path(os.environ["LOCALAPPDATA"]) / APP / "data"
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Application Support" / APP / "data"
    return pathlib.Path(os.environ.get("XDG_DATA_HOME", pathlib.Path.home() / ".local" / "share")) / APP


def cache_dir() -> pathlib.Path:
    if os.environ.get("EXCORR_WORKBENCH_CACHE"):
        return pathlib.Path(os.environ["EXCORR_WORKBENCH_CACHE"])
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return pathlib.Path(os.environ["LOCALAPPDATA"]) / APP / "cache"
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Caches" / APP
    return pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / APP


DATA_FILE = "excorr_v2_0.parquet"


def default_data_path() -> pathlib.Path:
    """Where the installation puts the release table."""
    return data_dir() / DATA_FILE


def data_source(cli_value: str | None = None) -> tuple[pathlib.Path | None, str | None]:
    """(data file, where the choice came from): command line, then the environment variable EXCORR2_DATA, then the
    saved setting (a choice of one's own) if that file still exists, then the downloaded release in the data folder,
    then a saved file that is gone (so that the error names it)."""
    if cli_value:
        return clean_path(cli_value), "command line (--data)"
    if os.environ.get("EXCORR2_DATA"):
        return clean_path(os.environ["EXCORR2_DATA"]), "environment variable EXCORR2_DATA"
    saved = load().get("data")
    if saved and clean_path(saved).is_file():
        return clean_path(saved), "the file chosen in the web app (saved setting)"
    d = default_data_path()
    if d.is_file():
        return d, "the downloaded release in the data folder"
    if saved:
        return clean_path(saved), "the saved setting (the file is not there any more)"
    return None, None


def data_path(cli_value: str | None = None) -> pathlib.Path | None:
    """The data file (see data_source)."""
    return data_source(cli_value)[0]
