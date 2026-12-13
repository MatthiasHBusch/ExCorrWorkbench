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

APP = "ExCorrWorkbench"


def config_dir() -> pathlib.Path:
    if os.environ.get("EXCORR_WORKBENCH_CONFIG"):
        return pathlib.Path(os.environ["EXCORR_WORKBENCH_CONFIG"])
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return pathlib.Path(os.environ["APPDATA"]) / APP
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Application Support" / APP
    return pathlib.Path(os.environ.get("XDG_CONFIG_HOME", pathlib.Path.home() / ".config")) / APP


def load() -> dict:
    f = config_dir() / "config.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(cfg: dict) -> None:
    d = config_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, d / "config.json")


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
