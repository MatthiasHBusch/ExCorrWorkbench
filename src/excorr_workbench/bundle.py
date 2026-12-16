"""The precomputed results of one data build, shipped next to the data so that a first start does not compute them
(about five minutes on a fast PC): the map layout and its placements, the calibration of the expected error, and the
LightGBM models of the page Predict (compact, lgbm_fp) in their portable format. Not shipped, because they take seconds: knn and gp,
and the compact description of the structures (about 10 s; the cache file also holds structures entered for a
prediction, which stay on the PC).

The bundle is a zip, `excorr_v2_0_workbench.zip`, published as a second file of the same release as the data (it is
derived from the data and goes public with them). Inside, every file sits at its path relative to the cache folder
(`cache/...`), next to `manifest.json` (format, data build, SHA-256 of every file, the library versions it was made
with, for information). Nothing in it is a pickle: tables (parquet), JSON, and LightGBM's own text format, so it
loads under any library versions; the app still checks the data build of every part, and what does not fit is
computed locally as without a bundle. install() writes only these kinds of files (ALLOWED); a bundle that names
anything else, a pickle in particular, is refused as a whole.

    excorr-workbench --build-bundle OUT.zip     the maintainer: compute what is missing, then pack
    excorr-workbench --install-bundle ZIP       unpack into the cache folder (the download does this by itself)
"""
import datetime
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import zipfile

from . import __version__, config

FORMAT = 1
ASSET = "excorr_v2_0_workbench.zip"
BUNDLED_MODELS = ("compact", "lgbm_fp")     # the models of prediction.MODELS that have a portable form
# the only paths install() writes (what parts() names, for the bundle's build {b}; the version numbers and the
# calibration's code key may be those of another workbench version, whose files are then not used): tables, JSON and
# LightGBM's text models. A pickle (models/*.pkl.gz is unpickled by modeling.predict.load) or any other path is refused.
ALLOWED = (r"cache/layout_{b}_v[0-9]+\.parquet", r"cache/placed_{b}_v[0-9]+\.parquet",     # ASCII digits only
           r"cache/calibration/{b}__compact__kfold5__[0-9a-f]{{8}}\.json",
           r"cache/models/portable/{b}__(?:compact|lgbm_fp)\.lgbm\.json\.gz")


class BundleError(ValueError):
    """The bundle cannot be built or installed; the message says why."""


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parts(ds, cache=None) -> list[tuple[str, pathlib.Path]]:
    """(kind, file) of everything the bundle of this build holds, at its place in the cache folder (present or not)."""
    from . import prediction, space
    from .modeling import predict
    cache = pathlib.Path(cache) if cache else config.cache_dir()
    b = ds.sha256[:12]
    out = [("map layout", cache / f"layout_{b}_v{space.VERSION}.parquet"),
           ("map placements", cache / f"placed_{b}_v{space.VERSION}.parquet"),
           ("calibration", prediction.calibration_file(b, cache))]
    for name in BUNDLED_MODELS:
        out.append((f"model {name}", predict.portable_file(name, b, folder=cache / "models")))
    return out


def _wait(pred, timeout, what):
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise BundleError(f"{what} did not finish within {timeout / 60:.0f} minutes")
        time.sleep(0.5)


def build(ds, out, compute=True, cache=None, log=print) -> pathlib.Path:
    """Pack the bundle of the loaded build into `out`; with compute, first compute what the cache lacks (the map
    layout, the models and their portable files, the calibration: about five minutes the first time)."""
    from . import prediction, space, training
    from .modeling import predict
    cache = pathlib.Path(cache) if cache else config.cache_dir()
    if compute:
        md = space.MapData(ds, cache)
        md.start()
        log("map layout: " + ("from the cache" if md.state == "ready" else "computing (a minute or two)"))
        _wait(lambda: md.state in ("ready", "error"), 1800, "the map layout")
        if md.state == "error":
            raise BundleError(f"the map layout failed: {md.error}")
        svc = prediction.Service(ds, cache=cache, spec=training.RELEASE)     # ExCorr 2.0 alone, never own samples
        svc.prepare(list(BUNDLED_MODELS))
        log("models and calibration: preparing (about four minutes the first time)")
        _wait(lambda: not svc.status()["preparing"], 3600, "the models and the calibration")
        failed = [s for s in svc.status()["steps"] if s["state"] == "failed"]
        if failed:
            raise BundleError("preparing failed: " + "; ".join(f"{s['step']}: {s['error']}" for s in failed))
        for name in BUNDLED_MODELS:               # a model read from the pickle has no portable file yet
            if name not in svc.models:
                raise BundleError(f"the model {name} was not prepared")
            f = predict.portable_file(name, ds.sha256[:12], folder=cache / "models")
            if not f.exists():
                predict.save_portable(svc.models[name], f)
    have = parts(ds, cache)
    missing = [f"{kind} ({f.name})" for kind, f in have if not f.exists()]
    if missing:
        raise BundleError("the cache lacks: " + ", ".join(missing))
    files = []
    for kind, f in have:
        rel = f.relative_to(cache).as_posix()
        files.append({"path": "cache/" + rel, "kind": kind, "size": f.stat().st_size, "sha256": _sha256(f)})
    manifest = {"format": FORMAT, "build": ds.sha256[:12], "data_sha256": ds.sha256, "workbench": __version__,
                "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "made_with": _versions(), "files": files}
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=1))
        for (kind, f), rec in zip(have, files):
            packed = f.suffix in (".parquet", ".gz")                 # already compressed
            z.write(f, rec["path"], compress_type=zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED)
    os.replace(tmp, out)
    log(f"bundle: {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files, build {ds.sha256[:12]})")
    return out


def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for mod in ("rdkit", "lightgbm", "sklearn", "numpy", "pandas", "scipy", "umap"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                 # not installed or no version: for information only
            pass
    return out


def install(path, build: str | None = None, cache=None) -> dict:
    """Unpack a bundle into the cache folder after checking it: its format, the data build (when given: the first
    12 hex digits of the data file's SHA-256), and the SHA-256 of every file. Returns what was installed."""
    cache = pathlib.Path(cache) if cache else config.cache_dir()
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        raise BundleError(f"{path} is not a bundle of the workbench ({e})") from None
    with z:
        try:
            manifest = json.loads(z.read("manifest.json").decode("utf-8"))
        except (KeyError, ValueError) as e:
            raise BundleError(f"{path} has no readable manifest ({e})") from None
        if manifest.get("format") != FORMAT:
            raise BundleError(f"the bundle has format {manifest.get('format')}, this workbench reads {FORMAT}")
        if build and manifest.get("build") != build:
            raise BundleError(f"the bundle belongs to data build {manifest.get('build')}, the data are build {build}")
        b = str(manifest.get("build", ""))
        if not re.fullmatch(r"[0-9a-f]{12}", b):
            raise BundleError(f"the bundle names no data build ({b!r})")
        allowed = [re.compile(x.format(b=b), re.ASCII) for x in ALLOWED]
        checked = []                      # everything is checked before anything is written
        for rec in manifest.get("files", []):
            name = str(rec.get("path", ""))
            p = pathlib.PurePosixPath(name)
            if p.parts[:1] != ("cache",) or len(p.parts) < 2 or ".." in p.parts or ":" in name or "\\" in name:
                raise BundleError(f"the bundle names a file outside the cache folder: {name}")
            if not any(a.fullmatch(name) for a in allowed):
                # only what build() packs: a pickle or any other file could be read later as code or as a result
                raise BundleError(f"the bundle names a file that a bundle does not hold: {name}; nothing was "
                                  "installed")
            try:
                data = z.read(name)
            except KeyError:
                raise BundleError(f"{name} is missing from the bundle") from None
            if hashlib.sha256(data).hexdigest() != rec.get("sha256"):
                raise BundleError(f"{name} in the bundle is damaged (checksum)")
            checked.append((cache.joinpath(*p.parts[1:]), data, rec.get("kind", p.name)))
    done = []
    for target, data, kind in checked:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        done.append(kind)
    return {"build": manifest["build"], "installed": done, "made_with": manifest.get("made_with", {}),
            "created": manifest.get("created")}
