"""Command `excorr-workbench`: loads the data, starts the local server and opens the browser. When a workbench
already answers on the port (a second start), it only opens the browser there."""
import argparse
import json
import os
import pathlib
import socket
import sys
import threading
import urllib.request
import webbrowser

from . import __version__, config
from .data import Dataset, DataError


def free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SystemExit(f"No free port between {preferred} and {preferred + 19}.")


def running_workbench(port: int, timeout: float = 0.5) -> dict | None:
    """The /api/meta of an ExCorr Workbench answering on this port of this machine, else None (no proxy: local
    requests stay local)."""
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="excorr-workbench",
                                 description="Local workbench for ExCorr 2.0. Opens in the browser; stop with Ctrl+C.")
    ap.add_argument("--data", help="the release table excorr_v2_0.parquet (remembered for the next start)")
    ap.add_argument("--port", type=int, default=8750, help="first port to try (default 8750)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--new", action="store_true",
                    help="start another server even when a workbench already runs on the port")
    ap.add_argument("--download", action="store_true",
                    help="download the ExCorr 2.0 release into the data folder and exit (the installation runs this)")
    ap.add_argument("--url", help="with --download: another address of the release table")
    ap.add_argument("--build-bundle", metavar="OUT.zip",
                    help="compute what the cache lacks for the data (map, models, calibration; about five minutes) "
                         "and pack it into a bundle to publish next to the data, then exit")
    ap.add_argument("--install-bundle", metavar="ZIP",
                    help="unpack a bundle of precomputed results into the cache folder, then exit")
    ap.add_argument("--version", action="version", version=f"excorr-workbench {__version__}")
    args = ap.parse_args(argv)

    if args.download:
        return download(args.url)
    if args.build_bundle or args.install_bundle:
        return bundle_command(args)

    meta = None if (args.no_browser or args.new) else running_workbench(args.port)
    if meta and same_data(meta, args.data):
        url = f"http://127.0.0.1:{args.port}/"
        print(f"ExCorr Workbench already runs at {url}; opening it in the browser.")
        webbrowser.open(url)
        return

    log = _console_or_log()

    import uvicorn  # imported late: --help and --version stay fast

    from .server import create_app

    dataset, error = None, None
    path = config.data_path(args.data)
    if path is None:
        error = "No data file found yet."
    else:
        try:
            dataset = Dataset(path)
        except DataError as e:
            error = str(e)
        else:
            if args.data:
                cfg = config.load()
                cfg["data"] = str(dataset.path)
                config.save(cfg)

    port = free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    print(f"ExCorr Workbench {__version__} at {url}  (stop with Ctrl+C or the link 'quit' on the pages)")
    if dataset:
        print(f"data: {dataset.path} ({dataset.n:,} rows, sha256 {dataset.sha256[:12]})")
    else:
        print(f"data: {error} Choose the file in the browser.")
    if log:
        print(f"log: {log}")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    # no usable file and none asked for explicitly: download the release (if its address is known)
    auto = dataset is None and not args.data and not os.environ.get("EXCORR2_DATA")
    app = create_app(dataset, error, auto_download=auto)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    app.state.server = server                        # the page's 'quit' stops it
    server.run()


def _console_or_log() -> pathlib.Path | None:
    """Started without a console (pythonw, e.g. from a shortcut of one's own): print and log into a file in the cache folder,
    because uvicorn's logging and print fail without stdout. Returns the log file, or None with a console."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    log = config.cache_dir() / "workbench.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() and log.stat().st_size > 2_000_000:          # keep it small: start a new one
        log.replace(log.with_suffix(".old.log"))
    f = open(log, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = f
    return log


def download(url: str | None = None) -> int:
    """--download: the release into the data folder, with a progress line; exit code 0 on success."""
    from . import release
    if not (url or release.sources()):
        print("No download address of ExCorr 2.0 is set. "
              "Pass --url, set EXCORR2_URL, or choose the file in the app.")
        return 2
    dest = config.default_data_path()
    where = url or ", else ".join(s["label"] for s in release.sources())
    print(f"Downloading {release.RELEASE['name']} from {where}\n  to {dest}")

    def progress(done, total):
        mb = done / 1e6
        print(f"\r  {mb:,.1f} MB" + (f" of {total / 1e6:,.1f} MB" if total else ""), end="", flush=True)

    try:
        _, note = release.fetch(dest, progress, url)
    except release.DownloadError as e:
        print(f"\n{e}")
        return 1
    print(f"\n  done: {note['source']}" + (f", version {note['version']}" if note["version"] else "")
          + (", checksum checked" if note["checksum_checked"] else ", no checksum to check"))
    b = note.get("bundle")
    if b and b.get("installed"):
        print(f"  precomputed results installed: {', '.join(b['installed'])}")
    elif b:
        print(f"  precomputed results not installed ({b.get('error')}); the app computes them on first use")
    return 0


def bundle_command(args) -> int:
    """--build-bundle / --install-bundle, for the data file --data names (or the one the app would load)."""
    from . import bundle
    path = config.data_path(args.data)
    dataset = None
    if path is not None:
        try:
            dataset = Dataset(path)
        except DataError as e:
            print(e)
            return 1
    try:
        if args.install_bundle:
            got = bundle.install(args.install_bundle, build=dataset.sha256[:12] if dataset else None)
            print(f"installed into {config.cache_dir()}: {', '.join(got['installed'])} (build {got['build']}, "
                  f"made {got['created']})" + ("" if dataset else "; no data file found to check it against"))
            return 0
        if dataset is None:
            print("No data file found: pass --data.")
            return 2
        print(f"data: {dataset.path} (build {dataset.sha256[:12]})")
        bundle.build(dataset, args.build_bundle)
        return 0
    except bundle.BundleError as e:
        print(e)
        return 1
