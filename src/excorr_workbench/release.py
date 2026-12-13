"""Getting the ExCorr 2.0 release table without choosing a file: the installation downloads it into the data folder
(config.default_data_path), and the app starts the same download on a first start that finds no data.

Sources, tried in this order:
    1. an address of one's own: environment variable EXCORR2_URL, or "data_url" in config.json (a local
       copy, a test); downloaded without a checksum
Whatever the source, the downloaded file replaces the one in place only when the loader can use it (data.check_file:
parquet marks, footer, the columns of ExCorr 2.0); otherwise the old file stays and the download says why.
    2. GitHub: the newest published release of RELEASE["github"] (owner/repo) that holds the file (a later release
       without it does not hide it); GitHub gives its SHA-256
    3. Zenodo: the record RELEASE["zenodo_record"] (a mirror with a DOI); Zenodo gives its MD5
GitHub and Zenodo are asked through their public APIs (api.github.com, zenodo.org/api) with the generic client name
"ExCorr-Workbench" and nothing about the user. A newer build in a newer release is picked up by itself; what was
downloaded (source, version, address, checksum, date) is written next to the file (excorr_v2_0.parquet.json).

When the same release (or record) also holds the precomputed results of the build (bundle.ASSET: map layout, models,
calibration), they are downloaded after the data and unpacked into the cache folder, so the first start computes
nothing. A missing or failing bundle is not an error: the app then computes them itself. An address of one's own for
the bundle: EXCORR2_BUNDLE_URL or "bundle_url" in config.json.

    excorr-workbench --download            the installation step (README, Install)
    excorr-workbench --download --url U    another source
"""
import datetime
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request

from . import bundle, config
from .data import check_file

RELEASE = {
    "name": "ExCorr 2.0",
    "asset": config.DATA_FILE,
    "github": "MatthiasHBusch/ExCorr2.0",     # the newest release holding the file is downloaded
    "zenodo_record": None,    # id of a Zenodo record (mirror); none in this version
    "bundle": bundle.ASSET,   # the precomputed results, a second file of the same release
}
CLIENT = {"User-Agent": "ExCorr-Workbench"}


class DownloadError(RuntimeError):
    """The download failed; the message says why."""


# ---------------------------------------------------------------------------------------------- sources
def sources() -> list[dict]:
    """The configured sources in the order they are tried; no network."""
    out = []
    own = os.environ.get("EXCORR2_URL") or config.load().get("data_url")
    if own:
        out.append({"kind": "url", "url": own, "label": own})
    if RELEASE["github"]:
        out.append({"kind": "github", "repo": RELEASE["github"],
                    "label": f"GitHub {RELEASE['github']}, newest release"})
    if RELEASE["zenodo_record"]:
        out.append({"kind": "zenodo", "record": str(RELEASE["zenodo_record"]),
                    "label": f"Zenodo record {RELEASE['zenodo_record']}"})
    return out


def _json(url: str) -> dict:
    req = urllib.request.Request(url, headers={**CLIENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _resolve_github(repo: str, asset: str) -> dict:
    """The newest published release (no draft, no pre-release) that holds the file: a later release with code or
    docs only does not hide the data."""
    try:
        releases = _json(f"https://api.github.com/repos/{repo}/releases?per_page=30")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise DownloadError(f"github.com/{repo} has no public release yet.") from None
        raise DownloadError(f"GitHub answered {e.code} for {repo}.") from None
    except Exception as e:
        raise DownloadError(f"GitHub could not be reached ({e}).") from None
    published = [r for r in releases or [] if not r.get("draft") and not r.get("prerelease")]
    if not published:
        raise DownloadError(f"github.com/{repo} has no public release yet.")
    for rel in published:                                    # newest first, as GitHub lists them
        found = {a.get("name"): a for a in rel.get("assets") or []}
        if asset in found:
            a, b = found[asset], found.get(RELEASE["bundle"])
            return {"url": a["browser_download_url"], "checksum": a.get("digest"), "size": a.get("size"),
                    "version": rel.get("tag_name"), "source": f"GitHub {repo}",
                    "bundle": {"url": b["browser_download_url"], "checksum": b.get("digest"), "size": b.get("size")}
                    if b else None}
    raise DownloadError(f"No release of github.com/{repo} holds the file {asset}.")


def _resolve_zenodo(record: str, asset: str) -> dict:
    try:
        rec = _json(f"https://zenodo.org/api/records/{record}")
    except urllib.error.HTTPError as e:
        raise DownloadError(f"Zenodo answered {e.code} for record {record}.") from None
    except Exception as e:
        raise DownloadError(f"Zenodo could not be reached ({e}).") from None
    files = rec.get("files") or []
    if isinstance(files, dict):                  # some API versions nest the list
        files = files.get("entries") or []
    found = {f.get("key"): f for f in files}
    if asset in found:
        f, b = found[asset], found.get(RELEASE["bundle"])
        return {"url": f["links"]["self"], "checksum": f.get("checksum"), "size": f.get("size"),
                "version": (rec.get("metadata") or {}).get("version"), "source": f"Zenodo {record}",
                "bundle": {"url": b["links"]["self"], "checksum": b.get("checksum"), "size": b.get("size")}
                if b else None}
    raise DownloadError(f"Zenodo record {record} has no file {asset}.")


def _own(url: str) -> dict:
    """An address of one's own: no checksum; the bundle only from an address of its own too."""
    b = os.environ.get("EXCORR2_BUNDLE_URL") or config.load().get("bundle_url")
    return {"url": url, "checksum": None, "size": None, "version": None, "source": url,
            "bundle": {"url": b, "checksum": None, "size": None} if b else None}


def resolve() -> dict:
    """Address, checksum, size and version of the release from the first source that answers."""
    errors = []
    for s in sources():
        try:
            if s["kind"] == "url":
                return _own(s["url"])
            if s["kind"] == "github":
                return _resolve_github(s["repo"], RELEASE["asset"])
            return _resolve_zenodo(s["record"], RELEASE["asset"])
        except DownloadError as e:
            errors.append(str(e))
    if not errors:
        raise DownloadError("No download address of ExCorr 2.0 is set. "
                            "Choose the file instead.")
    raise DownloadError(" ".join(errors))


# ---------------------------------------------------------------------------------------------- download
def _hasher(checksum: str | None):
    """(hash object, expected hex) of a checksum "sha256:...", "md5:..." or bare SHA-256 hex; (None, None) if none."""
    if not checksum:
        return None, None
    algo, _, hexd = checksum.partition(":") if ":" in checksum else ("sha256", "", checksum)
    if algo.lower() not in ("sha256", "md5"):
        return None, None
    return hashlib.new(algo.lower()), hexd.lower()


def download(url: str, dest=None, checksum: str | None = None, progress=None, chunk: int = 1 << 20, verify=None):
    """Downloads url into dest (default: the data folder) through a .part file, checks the checksum when given and
    the file with verify(part) when given (raises on a file that is not usable), then moves the file into place.
    A file already at dest is only replaced by one that passed both; no .part file is left behind.
    progress(done_bytes, total_bytes or None) after every chunk. Uses the system's proxy settings (an institute proxy
    may be needed to reach the internet)."""
    dest = config.default_data_path() if dest is None else dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    kept = f" The file already at {dest} was kept." if dest.exists() else ""
    h, expected = _hasher(checksum)
    done = 0
    moved = False
    try:
        try:
            req = urllib.request.Request(url, headers=CLIENT) if url.startswith("http") else url
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                total = r.headers.get("Content-Length")
                total = int(total) if total and str(total).isdigit() else None
                while True:
                    block = r.read(chunk)
                    if not block:
                        break
                    f.write(block)
                    if h:
                        h.update(block)
                    done += len(block)
                    if progress:
                        progress(done, total)
        except Exception as e:
            raise DownloadError(f"The download from {url} failed: {e}{kept}") from None
        if h and h.hexdigest() != expected:
            raise DownloadError(f"The downloaded file does not match the published checksum; it was not kept.{kept}")
        if verify:
            try:
                verify(part)
            except Exception as e:                # the check's own message says what is wrong
                raise DownloadError(f"The file downloaded from {url} is not usable: {e} It was not kept.{kept}") \
                    from None
        os.replace(part, dest)
        moved = True
    finally:
        if not moved:                             # also on Ctrl+C: no half file stays next to the data
            part.unlink(missing_ok=True)
    return dest


def fetch(dest=None, progress=None, url: str | None = None, phase=None) -> tuple:
    """Resolve the release (or take `url`), download it, then the precomputed results of the same release if it has
    them (see fetch_bundle), and note what was downloaded next to the file. phase(name) is called with "data", then
    "bundle"; progress restarts at 0 for the bundle. (path, info)"""
    info = _own(url) if url else resolve()
    if phase:
        phase("data")
    # the new file replaces the one in place only if the loader can use it (parquet marks, footer, columns)
    path = download(info["url"], dest, info["checksum"], progress, verify=check_file)
    note = {**info, "checksum_checked": bool(_hasher(info["checksum"])[0]),
            "downloaded": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    if info.get("bundle"):
        if phase:
            phase("bundle")
        note["bundle"] = fetch_bundle(info["bundle"], path, progress)
    path.with_name(path.name + ".json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    return path, note


def fetch_bundle(b: dict, data_path, progress=None) -> dict:
    """Download the bundle described by b (url, checksum, size) and unpack it into the cache folder, checked against
    the data file it belongs to. Never raises: a failure only means the app computes the results itself."""
    z = config.cache_dir() / "downloads" / RELEASE["bundle"]
    out = {"url": b["url"], "checksum_checked": bool(_hasher(b.get("checksum"))[0])}
    try:
        download(b["url"], z, b.get("checksum"), progress)
        got = bundle.install(z, build=bundle._sha256(data_path)[:12])
        out.update(installed=got["installed"], made_with=got["made_with"])
    except (DownloadError, bundle.BundleError, OSError) as e:
        out["error"] = str(e)
    finally:
        z.unlink(missing_ok=True)
    return out


class Download:
    """One download in a background thread, with its state for the page: idle, running, done or failed."""

    def __init__(self):
        self.state, self.done, self.total, self.error, self.path, self.info = "idle", 0, None, None, None, None
        self.phase = None                     # "data", then "bundle" (the precomputed results)
        self._lock = threading.Lock()
        self._t0 = None

    def status(self) -> dict:
        info = self.info or {}
        return {"state": self.state, "phase": self.phase, "done_bytes": self.done, "total_bytes": self.total,
                "error": self.error, "bundle": info.get("bundle"),
                "path": str(self.path) if self.path else None, "source": info.get("source"),
                "version": info.get("version"), "checksum_checked": info.get("checksum_checked"),
                "seconds": round(time.monotonic() - self._t0, 1) if self._t0 else None}

    def start(self, dest=None, on_done=None) -> bool:
        """Starts the download unless one runs; on_done(path) runs in the thread after success."""
        with self._lock:
            if self.state == "running":
                return False
            self.state, self.done, self.total, self.error, self.info, self.phase = "running", 0, None, None, None, None
            self._t0 = time.monotonic()

        def run():
            try:
                path, self.info = fetch(dest, progress=self._progress, phase=self._phase)
                if on_done:
                    on_done(path)
            except Exception as e:                # DownloadError, or the file does not load
                self.state, self.error = "failed", str(e)
                return
            self.state, self.path = "done", path

        threading.Thread(target=run, name="excorr-download", daemon=True).start()
        return True

    def _progress(self, done, total):
        self.done, self.total = done, total

    def _phase(self, name):
        self.phase, self.done, self.total = name, 0, None
