"""Command `excorr-workbench`: loads the data, starts the local server and opens the browser. When a workbench
already answers on the port (a second start), it only opens the browser there."""
import argparse
import os
import pathlib
import socket
import threading
import webbrowser

from . import __version__, config
from .data import Dataset, DataError


DEFAULT_PORT = 8750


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
    requests stay local). (In launcher.py, which must not import this module before its window shows.)"""
    from .launcher import running_workbench
    return running_workbench(port, timeout)


def same_data(meta: dict, data: str | None) -> bool:
    """Does the running workbench use the data file asked for (no file asked for: any)? (In launcher.py, which
    compares the same way.)"""
    from .launcher import same_data
    return same_data(meta, data)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="excorr-workbench",
                                 description="Local workbench for ExCorr 2.0. Opens in the browser; stop with Ctrl+C.")
    ap.add_argument("--data", help="the release table excorr_v2_0.parquet (remembered for the next start)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"first port to try (default {DEFAULT_PORT})")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--new", action="store_true",
                    help="start another server even when a workbench already runs on the port")
    ap.add_argument("--window", action="store_true",
                    help="open a window of its own (Microsoft Edge in app mode) instead of a browser tab; without "
                         "Edge the browser opens. The window does not stop the server when it is closed")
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
        _show(url, args)
        return

    log = _console_or_log()
    server, url = prepare(args, log)
    if not args.no_browser:
        threading.Timer(1.0, _show, args=(url, args)).start()
    serve(server)


def _show(url: str, args) -> None:
    """The default browser, or with --window the app window of launcher.py."""
    if getattr(args, "window", False):
        from . import launcher
        launcher.present(url, args, webbrowser.open)
    else:
        webbrowser.open(url)


def prepare(args, log: pathlib.Path | None = None):
    """Loads the data, picks the port and builds the server without starting it; prints where it will run.
    (uvicorn server, its address). The launcher (launcher.py) calls this too."""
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
                try:                                   # one step with the other writers of config.json
                    config.update(lambda cfg: cfg.__setitem__("data", str(dataset.path)))
                except config.ConfigUnavailable:       # loaded; only the note for the next start is missing
                    pass

    port = free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    print(f"ExCorr Workbench {__version__} at {url}  (stop with Ctrl+C or the link 'quit' on the pages)")
    if dataset:
        print(f"data: {dataset.path} ({dataset.n:,} rows, sha256 {dataset.sha256[:12]})")
    else:
        print(f"data: {error} Choose the file in the browser.")
    if log:
        print(f"log: {log}")
    # no usable file and none asked for explicitly: download the release (if its address is known)
    auto = dataset is None and not args.data and not os.environ.get("EXCORR2_DATA")
    app = create_app(dataset, error, auto_download=auto)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    app.state.server = server                        # the page's 'quit' stops it
    return server, url


def serve(server) -> None:
    """Runs the server until it stops. While it runs, the named mutex of the workbench exists (an installer asks
    to quit the workbench first) and a note with its port lies in the cache folder (a click on the start menu entry
    opens this server instead of starting another); see launcher.py."""
    from . import launcher
    launcher.hold_mutex(keep=True)
    note = launcher.write_note(server.config.port)       # None while another server's note is valid
    try:
        server.run()
    finally:
        launcher.remove_note(note)


def _console_or_log() -> pathlib.Path | None:
    """Started without a console (pythonw, e.g. from a shortcut): print and log into a file in the cache folder,
    because uvicorn's logging and print fail without stdout. Returns the log file, or None with a console.
    (In launcher.py, which must not import this module before its window shows.)"""
    from .launcher import console_or_log
    return console_or_log()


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
