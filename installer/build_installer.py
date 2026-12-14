"""Build the Windows installer of the ExCorr Workbench: one Setup.exe that holds Python and every package, for people
without Python. Standard library only; runs with any Python 3.11 or later on 64-bit Windows:

    python installer/build_installer.py [--iscc PATH]      # -> dist/ExCorrWorkbench-Setup-<version>.exe

Needs Inno Setup 6 (ISCC.exe), found by --iscc, the environment variable ISCC, the PATH, or the usual install
folders, git (to name the commit), and the internet (the Python runtime from GitHub, the packages from PyPI).
Everything it downloads and stages stays under build/installer/ (git-ignored); a second run reuses the downloads.
It refuses a working tree with uncommitted changes (git status --porcelain), unless --allow-dirty is given; the
installation's BUILD_INFO.txt says which commit it was built from, or that it had uncommitted changes.

Steps:
 1. Python: the relocatable CPython of python-build-standalone pinned in PYTHON (with Tcl/Tk and pip), checked
    against the SHA-256 published in the release's SHA256SUMS, unpacked into build/installer/stage/runtime.
 2. The workbench wheel, built from this checkout in a separate build environment (build/installer/buildenv, a
    venv of the staged Python) whose tools (hatchling and what it needs) come from installer/build-requirements.lock,
    every file checked by its SHA-256 (pip --require-hashes).
 3. The packages: installer/requirements.lock (every dependency with its version and the SHA-256 of its Windows
    wheel), installed with --require-hashes --no-deps; then the workbench wheel with --no-deps; then `pip check`.
 4. Clean-up: no console-script shims (Scripts/ embeds the build machine's interpreter path; the shortcuts start
    everything with `pythonw -I -m ...`), no direct_url.json (it names the wheel's local path), no debug symbols;
    msvcp140.dll and vcomp140.dll (from scikit-learn's copy) next to python.exe, where every module finds them
    (LightGBM and numba need them and do not ship them); every module compiled ahead (unchecked-hash .pyc with
    relative file names); then every staged file is searched for this machine's build and home paths, and the build
    stops when one is found.
 5. Check: the staged interpreter imports the workbench, RDKit, LightGBM, UMAP, scikit-learn, pyarrow and tkinter
    (with a Tcl interpreter) and reports the workbench's version.
 6. Licences: THIRD_PARTY_LICENSES.txt from Python's licence file, the curated texts of installer/third_party_native.txt
    (native libraries whose licences the packages' metadata lacks) and the metadata and licence files of every
    installed distribution. Every .dll of the stage must match NATIVE_COVERAGE, else the build stops: a new native
    library needs its licence checked and added to third_party_native.txt first. The wizard's licence page is the
    MIT licence plus a note on these components. Also LICENSE.txt, BUILD_INFO.txt, the icon and the marker file
    excorr-workbench-installation.txt (with the AppId; the installer recognises its own folders by it).
 7. ISCC compiles installer/excorr_workbench.iss with the version of the package.

Options: --stage-only (steps 1-6), --skip-stage (only step 7, on an existing stage), --allow-dirty (see above),
--lock (write the two lock files anew and stop, see below).

Updating:
- A new Python runtime: a new PYTHON entry (URL and the SHA-256 from the release's SHA256SUMS file).
- New package versions: change installer/constraints.txt (the versions of a tested environment, pip freeze without
  test and build tools) or installer/build-constraints.txt (hatchling and its dependencies), then
      python installer/build_installer.py --lock --allow-dirty
  which resolves them with the staged Python (binary wheels only) and writes installer/requirements.lock and
  installer/build-requirements.lock with the SHA-256 that PyPI publishes for each file. Review the difference,
  check installer/third_party_native.txt against what the new wheels bundle, and commit.
The installer is not signed: Windows SmartScreen warns for every newly downloaded copy (README, Install).
"""
import argparse
import email.parser
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / "build" / "installer"
STAGE = WORK / "stage"
RUNTIME = STAGE / "runtime"
BUILDENV = WORK / "buildenv"
DOWNLOADS = WORK / "downloads"
DIST = ROOT / "dist"
ISS = HERE / "excorr_workbench.iss"
CONSTRAINTS = HERE / "constraints.txt"
BUILD_CONSTRAINTS = HERE / "build-constraints.txt"
LOCK = HERE / "requirements.lock"
BUILD_LOCK = HERE / "build-requirements.lock"
NATIVE = HERE / "third_party_native.txt"
APP_ID = "BB115DAB-AC7C-4974-A39E-B3C90BE9C286"          # AppIdPlain in excorr_workbench.iss
MARKER = "excorr-workbench-installation.txt"             # launcher.MARKER, Marker in excorr_workbench.iss

# python-build-standalone (github.com/astral-sh/python-build-standalone), release 20261211, CPython 3.11.18; the
# SHA-256 is the release's own (its SHA256SUMS file), not one computed from a download
PYTHON = {
    "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20261211/"
           "cpython-3.11.18%2B20261211-x86_64-pc-windows-msvc-install_only.tar.gz",
    "file": "cpython-3.11.18+20261211-x86_64-pc-windows-msvc-install_only.tar.gz",
    "sha256": "8b5c2975a210b47741382af0ed9d9308e7bb019600132b9eb6486d261f3fdd13",
    "version": "3.11.18",
    "release": "20261211",
}
# imported by the staged interpreter before packing (step 5)
CHECK_IMPORTS = ["excorr_workbench", "excorr_workbench.launcher", "excorr_workbench.server",
                 "excorr_workbench.mcp_server", "rdkit.Chem", "lightgbm", "umap", "sklearn", "scipy", "pyarrow",
                 "pandas", "numba", "openpyxl", "tkinter"]
LICENCE_NAMES = re.compile(r"^(licen[cs]e|copying|notice|authors|copyright)", re.I)
# every .dll of the stage, by path relative to the runtime (lower case; "<h>" stands for the 32 hex digits a wheel
# repair tool puts into the name), with where its licence is (third_party_native.txt lists the same). A .dll that is
# not in this list stops the build: a new native library needs its licence checked first. .pyd files are the
# extension modules of a distribution and must be listed in its RECORD (their licence is the distribution's).
RDKIT_MODULES = [
    "Abbreviations", "Alignment", "AvalonLib", "avalon_clib", "Catalogs", "ChemDraw", "ChemicalFeatures",
    "ChemReactions", "ChemTransforms", "CIPLabeler", "coordgen", "DataStructs", "Depictor", "Deprotect", "Descriptors",
    "DetermineBonds", "DistGeometry", "DistGeomHelpers", "EHTLib", "EigenSolvers", "EnumerateStereoisomers",
    "FileParsers", "FilterCatalog", "Fingerprints", "FMCS", "ForceField", "ForceFieldHelpers", "FragCatalog",
    "FreeSASALib", "freesasa_clib", "ga", "GaussianShape", "GeneralizedSubstruct", "GenericGroups", "GraphMol", "hc",
    "Inchi", "InfoTheory", "maeparser", "MarvinParser", "MMPA", "MolAlign", "MolCatalog", "MolChemicalFeatures",
    "MolDraw2D", "MolEnumerator", "MolHash", "MolInteractionFields", "MolInterchange", "MolProcessing",
    "MolStandardize", "MolTransforms", "O3AAlign", "PartialCharges", "PubChemShape", "pubchem_align3d", "RascalMCES",
    "RDBoost", "RDChemDrawLib", "RDChemDrawReactionLib", "RDGeneral", "RDGeometryLib", "RDInchiLib", "RDStreams",
    "ReducedGraphs", "RGroupDecomposition", "RingDecomposerLib", "ScaffoldNetwork", "ShapeHelpers", "SimDivPickers",
    "SLNParse", "SmilesParse", "Subgraphs", "SubstructLibrary", "SubstructMatch", "SynthonSpaceSearch", "TautomerQuery",
    "Trajectory"]
SP = "lib\\site-packages\\"
NATIVE_COVERAGE = {
    **{f"{n}.dll": "Python (runtime/LICENSE.txt)" for n in ("python3", "python311")},
    **{f"{n}.dll": "Microsoft Visual C++ runtime" for n in ("vcruntime140", "vcruntime140_1", "msvcp140", "vcomp140")},
    **{f"dlls\\{n}.dll": "libraries compiled into Python"
       for n in ("libcrypto-3-x64", "libffi-8", "libssl-3-x64", "sqlite3", "tcl86t", "tk86t", "zlib1")},
    **{f"tcl\\{n}": "Tcl/Tk (runtime/LICENSE.txt)"
       for n in ("dde1.4\\tcldde14.dll", "reg1.3\\tclreg13.dll", "tix8.4.3\\tix84.dll")},
    **{f"{SP}rdkit.libs\\rdkit{n.lower()}-<h>.dll": "RDKit (and the externals named in third_party_native.txt)"
       for n in RDKIT_MODULES},
    **{f"{SP}rdkit.libs\\{n}-<h>.dll": "rdkit.libs (third_party_native.txt)"
       for n in ("boost_iostreams", "boost_numpy311", "boost_python311", "boost_serialization", "brotlicommon",
                 "brotlidec", "bz2", "cairo-2", "fontconfig-1", "freetype", "libexpat", "libpng16", "libz", "msvcp140",
                 "pixman-1-0")},
    f"{SP}numpy.libs\\libscipy_openblas64_-<h>.dll": "OpenBLAS (numpy's licence files)",
    f"{SP}numpy.libs\\msvcp140-<h>.dll": "Microsoft Visual C++ runtime",
    f"{SP}scipy.libs\\libscipy_openblas-<h>.dll": "OpenBLAS (scipy's licence files)",
    f"{SP}pandas.libs\\msvcp140-<h>.dll": "Microsoft Visual C++ runtime",
    f"{SP}llvmlite.libs\\msvcp140-<h>.dll": "Microsoft Visual C++ runtime",
    f"{SP}pyarrow.libs\\msvcp140-<h>.dll": "Microsoft Visual C++ runtime",
    f"{SP}pyarrow.libs\\msvcp140_atomic_wait-<h>.dll": "Microsoft Visual C++ runtime",
    **{f"{SP}pyarrow\\{n}.dll": "Arrow (pyarrow's LICENSE.txt and NOTICE.txt)"
       for n in ("arrow", "arrow_acero", "arrow_compute", "arrow_dataset", "arrow_flight", "arrow_python",
                 "arrow_python_flight", "arrow_python_parquet_encryption", "arrow_s3", "arrow_substrait", "parquet")},
    f"{SP}lightgbm\\bin\\lib_lightgbm.dll": "LightGBM and what it vendors (third_party_native.txt)",
    f"{SP}llvmlite\\binding\\llvmlite.dll": "LLVM (llvmlite's LICENSE.thirdparty)",
    f"{SP}sklearn\\.libs\\msvcp140.dll": "Microsoft Visual C++ runtime",
    f"{SP}sklearn\\.libs\\vcomp140.dll": "Microsoft Visual C++ runtime",
    **{f"{SP}{n}": "pywin32's licence files"
       for n in ("isapi\\pyisapi_loader.dll", "pythonwin\\scintilla.dll", "pywin32_system32\\pythoncom311.dll",
                 "pywin32_system32\\pywintypes311.dll", "win32\\perfmondata.dll")},
}
VC_RUNTIME = re.compile(r"^(msvcp140|vcomp140|vcruntime140|concrt140)", re.I)

def say(text: str) -> None:
    print(text, flush=True)


def version() -> str:
    text = (ROOT / "src" / "excorr_workbench" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def numeric(v: str) -> str:
    """PEP 440 to the four numbers Windows wants in a file version: 0.1.0.dev0 -> 0.1.0.0, 1.2 -> 1.2.0.0."""
    nums = re.match(r"\d+(?:\.\d+)*", v).group(0).split(".")[:4]
    return ".".join((nums + ["0"] * 4)[:4])


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- the source
def source_state() -> dict:
    """The commit of the checkout and whether the working tree has changes (None: not a git checkout)."""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True,
                                check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "changes": []}
    changes = [x for x in status.splitlines() if x.strip()]
    return {"commit": commit, "dirty": bool(changes), "changes": changes}


def check_source(allow_dirty: bool) -> dict:
    s = source_state()
    if s["commit"] is None and not allow_dirty:
        raise SystemExit("Not a git checkout (or git is missing): the build cannot name its source. "
                         "Pass --allow-dirty to build anyway.")
    if s["dirty"] and not allow_dirty:
        raise SystemExit("The working tree has uncommitted changes (git status --porcelain):\n  "
                         + "\n  ".join(s["changes"][:20]) + "\nCommit them, or pass --allow-dirty for a test build.")
    if s["dirty"]:
        say(f"Building from commit {s['commit'][:12]} WITH {len(s['changes'])} uncommitted change(s) (--allow-dirty)")
    return s


# ---------------------------------------------------------------------------------------------- 1. Python
def fetch_python() -> pathlib.Path:
    """The pinned archive in build/installer/downloads, downloaded once and checked against the pinned SHA-256."""
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    f = DOWNLOADS / PYTHON["file"]
    if f.exists() and sha256(f) == PYTHON["sha256"]:
        say(f"Python runtime: {f.name} (downloaded before, SHA-256 checked)")
        return f
    part = f.with_name(f.name + ".part")
    say(f"Python runtime: downloading {PYTHON['url']}")
    req = urllib.request.Request(PYTHON["url"], headers={"User-Agent": "build-installer"})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as out:
        shutil.copyfileobj(r, out, 1 << 20)
    got = sha256(part)
    if got != PYTHON["sha256"]:
        part.unlink()
        raise SystemExit(f"The downloaded runtime has SHA-256 {got}, the release publishes {PYTHON['sha256']}.")
    os.replace(part, f)
    say(f"  {f.stat().st_size:,} bytes, SHA-256 {got} (as published)")
    return f


def unpack_python(archive: pathlib.Path) -> None:
    """The archive's folder python/ becomes stage/runtime. Members that would land outside are refused."""
    for d in (STAGE, BUILDENV, WORK / "unpack"):
        if d.exists():
            shutil.rmtree(d)
    tmp = WORK / "unpack"
    tmp.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(tmp, filter="data")
        else:                                    # Python before 3.11.4: check the names by hand
            base = tmp.resolve()
            for m in t.getmembers():
                if not (m.isfile() or m.isdir()) or not (tmp / m.name).resolve().is_relative_to(base):
                    raise SystemExit(f"Unexpected member in the runtime archive: {m.name}")
            t.extractall(tmp)
    STAGE.mkdir(parents=True)
    os.replace(tmp / "python", RUNTIME)
    shutil.rmtree(tmp)
    if not (RUNTIME / "python.exe").exists() or not (RUNTIME / "pythonw.exe").exists():
        raise SystemExit("The runtime archive has no python.exe / pythonw.exe at the expected place.")


# ---------------------------------------------------------------------------------------------- 2./3. packages
def clean_env() -> dict:
    """The environment for the staged interpreter: no PYTHON* or PIP* setting of this machine, pip's cache and
    temporary files under build/installer."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "PIP_", "VIRTUAL_ENV",
                                                                              "CONDA", "NUMBA_"))}
    tmp = WORK / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_CACHE_DIR=str(WORK / "pip-cache"), PIP_NO_INPUT="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", TMP=str(tmp), TEMP=str(tmp),
               NUMBA_CACHE_DIR=str(tmp / "numba"))
    return env


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    say("  > " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env=clean_env(), **kw)


def py(*args) -> list:
    """A command of the staged interpreter, isolated from this machine's Python settings (-I)."""
    return [RUNTIME / "python.exe", "-I", *args]


def bpy(*args) -> list:
    """A command of the build environment (a venv of the staged interpreter)."""
    return [BUILDENV / "Scripts" / "python.exe", "-I", *args]


def build_wheel() -> pathlib.Path:
    """The workbench wheel, built without build isolation in the build environment, whose tools come from the
    build lock (hashes checked)."""
    say("Build environment (hatchling from build-requirements.lock, hashes checked)")
    if BUILDENV.exists():
        shutil.rmtree(BUILDENV)
    run(py("-m", "venv", BUILDENV))
    run(bpy("-m", "pip", "install", "--require-hashes", "--no-deps", "--only-binary=:all:", "-r", BUILD_LOCK))
    wheels = WORK / "wheels"
    if wheels.exists():
        shutil.rmtree(wheels)
    say("Workbench wheel from the checkout")
    run(bpy("-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "--wheel-dir", wheels, ROOT))
    found = sorted(wheels.glob("excorr_workbench-*.whl"))
    if len(found) != 1 or f"-{version()}-" not in found[0].name:
        raise SystemExit(f"Expected one wheel of version {version()} in {wheels}, found {[f.name for f in found]}.")
    return found[0]


def install_packages(wheel: pathlib.Path) -> None:
    say("Packages from requirements.lock (binary wheels from PyPI, every file checked by its SHA-256)")
    run(py("-m", "pip", "install", "--require-hashes", "--no-deps", "--only-binary=:all:", "--no-compile",
           "--no-warn-script-location", "-r", LOCK))
    say("The workbench wheel (no dependencies of its own: they are all in the lock)")
    run(py("-m", "pip", "install", "--no-deps", "--no-compile", "--no-warn-script-location", wheel))
    run(py("-m", "pip", "check"))


def lock_from_report(report: pathlib.Path, skip=("excorr-workbench",)) -> list:
    """Lines 'name==version --hash=sha256:...' of what pip's --report resolved (the local wheel left out)."""
    items = json.loads(report.read_text(encoding="utf-8"))["install"]
    lines = []
    for it in sorted(items, key=lambda i: i["metadata"]["name"].lower()):
        name, ver = it["metadata"]["name"], it["metadata"]["version"]
        if re.sub(r"[-_.]+", "-", name).lower() in skip:
            continue
        info = it.get("download_info") or {}
        hashes = (info.get("archive_info") or {}).get("hashes") or {}
        h = hashes.get("sha256") or ((info.get("archive_info") or {}).get("hash") or "").partition("sha256=")[2]
        if not h or not info.get("url", "").startswith("https://"):
            raise SystemExit(f"pip's report gives no SHA-256 or no PyPI address for {name} {ver}.")
        lines.append(f"{name}=={ver} --hash=sha256:{h}")
    return lines


def write_lock(path: pathlib.Path, lines: list, source: pathlib.Path) -> None:
    head = (f"# Generated by `python installer/build_installer.py --lock` from installer/{source.name}: every file\n"
            f"# with the SHA-256 PyPI publishes for it (binary wheels for CPython {PYTHON['version']}, Windows x64).\n"
            "# Do not edit by hand; installed with pip --require-hashes --no-deps.\n")
    path.write_text(head + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    say(f"  {path.name}: {len(lines)} distributions")


def make_locks() -> None:
    """--lock: resolve build-constraints.txt (hatchling) and, with a wheel built by those tools, constraints.txt,
    and write both lock files."""
    unpack_python(fetch_python())
    tmp = WORK / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    say("Resolving the build tools")
    run(py("-m", "pip", "install", "--dry-run", "--ignore-installed", "--only-binary=:all:", "-c", BUILD_CONSTRAINTS,
           "--report", tmp / "build-report.json", "hatchling"))
    write_lock(BUILD_LOCK, lock_from_report(tmp / "build-report.json"), BUILD_CONSTRAINTS)
    wheel = build_wheel()
    say("Resolving the workbench's dependencies")
    run(py("-m", "pip", "install", "--dry-run", "--ignore-installed", "--only-binary=:all:", "-c", CONSTRAINTS,
           "--report", tmp / "report.json", wheel))
    write_lock(LOCK, lock_from_report(tmp / "report.json"), CONSTRAINTS)


# ---------------------------------------------------------------------------------------------- 4. clean-up
def clean_tree() -> None:
    scripts = RUNTIME / "Scripts"
    if scripts.exists():                          # shims with the build interpreter's path; nothing uses them
        shutil.rmtree(scripts)
    for f in (RUNTIME / "Lib" / "site-packages").glob("*.dist-info/direct_url.json"):
        record = f.parent / "RECORD"
        if record.exists():
            lines = [x for x in record.read_text(encoding="utf-8").splitlines()
                     if not x.startswith(f"{f.parent.name}/direct_url.json,")]
            record.write_text("\n".join(lines) + "\n", encoding="utf-8")
        f.unlink()
    for f in RUNTIME.rglob("*.pdb"):              # debug symbols of the runtime (about 80 MB), not needed to run
        f.unlink()
    for name in ("msvcp140.dll", "vcomp140.dll"):  # next to python.exe: the loader looks there for every module
        shutil.copy2(RUNTIME / "Lib" / "site-packages" / "sklearn" / ".libs" / name, RUNTIME / name)
    for d in list(RUNTIME.rglob("__pycache__")):
        shutil.rmtree(d)
    say("Compiling every module (unchecked-hash .pyc, file names relative to the runtime)")
    # -B: the compiling interpreter writes no .pyc of its own imports (they would carry absolute paths); -f: every
    # file is compiled anew
    r = subprocess.run([str(c) for c in py("-B", "-m", "compileall", "-q", "-f", "-j", "0", "--invalidation-mode",
                                           "unchecked-hash", "-s", RUNTIME, "-x", r"[\\/]lib2to3[\\/]tests[\\/]",
                                           RUNTIME / "Lib")],
                       env=clean_env(), capture_output=True, text=True)
    failed = [x for x in r.stdout.splitlines() if x.startswith("*** Error compiling")]
    say(f"  compileall exit code {r.returncode}; {len(failed)} file(s) not compiled" +
        "".join(f"\n    {x}" for x in failed[:10]))


def find_build_paths() -> list:
    """Staged files that contain this machine's build folder, checkout or home folder (UTF-8 or UTF-16, either
    slash, any case)."""
    needles = set()
    for p in {str(ROOT), str(WORK), str(pathlib.Path.home())}:
        for v in {p, p.replace("\\", "/"), p.replace("\\", "\\\\")}:
            needles.add(re.escape(v.encode("utf-8")))
            needles.add(re.escape(v.encode("utf-16-le")))
    pattern = re.compile(b"|".join(sorted(needles)), re.I)
    hits = []
    for f in STAGE.rglob("*"):
        if f.is_file() and pattern.search(f.read_bytes()):
            hits.append(f.relative_to(STAGE))
    return hits


# ---------------------------------------------------------------------------------------------- 5. check
def check_runtime() -> str:
    code = ("import importlib, sys, tkinter\n"
            f"for m in {CHECK_IMPORTS!r}:\n"
            "    importlib.import_module(m)\n"
            "tkinter.Tcl().eval('info patchlevel')\n"
            "import excorr_workbench\n"
            "print(sys.version.split()[0], tkinter.TclVersion, excorr_workbench.__version__)\n")
    out = subprocess.run([str(c) for c in py("-B", "-c", code)], env=clean_env(), capture_output=True,
                         text=True, cwd=WORK)
    if out.returncode != 0:
        raise SystemExit(f"The staged runtime fails the import check:\n{out.stderr}")
    pyv, tcl, wb = out.stdout.split()
    say(f"  Python {pyv}, Tcl/Tk {tcl}, excorr_workbench {wb}: all of {', '.join(CHECK_IMPORTS)} import")
    if wb != version():
        raise SystemExit(f"The staged workbench reports version {wb}, the checkout {version()}.")
    return wb


# ---------------------------------------------------------------------------------------------- 6. licences
def distributions() -> list:
    out = []
    for d in sorted((RUNTIME / "Lib" / "site-packages").glob("*.dist-info")):
        meta = email.parser.Parser().parsestr((d / "METADATA").read_text(encoding="utf-8", errors="replace"))
        out.append({"name": meta["Name"], "version": meta["Version"], "meta": meta, "dir": d})
    return out


def unlocked() -> list:
    """Installed distributions that are not in requirements.lock (pip and setuptools come with the runtime, the
    workbench is the checkout)."""
    pinned = {re.sub(r"[-_.]+", "-", line.split("==")[0]).lower(): line.split("==")[1].split()[0]
              for line in LOCK.read_text(encoding="utf-8").splitlines() if "==" in line and not line.startswith("#")}
    return [f"{d['name']} {d['version']}" for d in distributions()
            if pinned.get(re.sub(r"[-_.]+", "-", d["name"]).lower()) != d["version"]
            and re.sub(r"[-_.]+", "-", d["name"]).lower() not in {"pip", "setuptools", "excorr-workbench"}]


def native_key(f: pathlib.Path) -> str:
    return re.sub(r"-[0-9a-f]{32}\.dll$", "-<h>.dll", str(f.relative_to(RUNTIME)).lower())


def uncovered_native() -> tuple:
    """(DLLs that NATIVE_COVERAGE does not list, listed DLLs that are missing, .pyd files in no RECORD)."""
    found = {native_key(f) for f in RUNTIME.rglob("*.dll")}
    recorded = set()
    for rec in (RUNTIME / "Lib" / "site-packages").glob("*.dist-info/RECORD"):
        for line in rec.read_text(encoding="utf-8").splitlines():
            recorded.add(line.split(",")[0].replace("/", "\\").lower())
    stray = [str(f.relative_to(RUNTIME)) for f in RUNTIME.rglob("*.pyd")
             if not str(f.relative_to(RUNTIME)).lower().startswith("dlls\\")
             and str(f.relative_to(RUNTIME / "Lib" / "site-packages")).lower() not in recorded]
    return sorted(found - NATIVE_COVERAGE.keys()), sorted(NATIVE_COVERAGE.keys() - found), stray


def pe_imports(path: pathlib.Path) -> list:
    """Names of the DLLs a PE file imports (import table and delay-load table)."""
    import struct
    b = path.read_bytes()
    if b[:2] != b"MZ":
        return []
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    nsec, optsize = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    dd = opt + (112 if struct.unpack_from("<H", b, opt)[0] == 0x20B else 96)
    secs = [(struct.unpack_from("<I", b, opt + optsize + i * 40 + 12)[0],
             max(struct.unpack_from("<I", b, opt + optsize + i * 40 + 8)[0],
                 struct.unpack_from("<I", b, opt + optsize + i * 40 + 16)[0]),
             struct.unpack_from("<I", b, opt + optsize + i * 40 + 20)[0]) for i in range(nsec)]

    def off(rva):
        for va, size, raw in secs:
            if va <= rva < va + size:
                return rva - va + raw
        return None
    names = []
    for idx, step, field in ((1, 20, 12), (13, 32, 4)):
        o = off(struct.unpack_from("<I", b, dd + idx * 8)[0] or 0) if struct.unpack_from("<I", b, dd + idx * 8)[0] else None
        while o is not None and o + step <= len(b):
            rva = struct.unpack_from("<I", b, o + field)[0]
            no = off(rva) if rva else None
            if no is None:
                break
            names.append(b[no:b.index(b"\0", no)].decode("ascii", "replace"))
            o += step
    return names


def vc_runtime_gaps() -> list:
    """Bundled binaries that import a Visual C++ runtime DLL found neither in their own folder, nor next to
    python.exe (where the loader looks for every module), nor, for a name with a hash, among the stage's copies that
    the packages load themselves. The build machine's System32 would hide such a gap."""
    names = {}
    for f in RUNTIME.rglob("*"):
        if f.suffix.lower() in (".dll", ".pyd", ".exe"):
            names.setdefault(f.name.lower(), []).append(f.parent)
    gaps = []
    for f in RUNTIME.rglob("*"):
        if f.suffix.lower() not in (".dll", ".pyd", ".exe"):
            continue
        for imp in pe_imports(f):
            low = imp.lower()
            if not VC_RUNTIME.match(low):
                continue
            here = (f.parent / low).exists() or (RUNTIME / low).exists()
            hashed = re.search(r"-[0-9a-f]{32}\.dll$", low) and low in names
            if not (here or hashed):
                gaps.append(f"{f.relative_to(RUNTIME)} imports {imp}")
    return gaps


def vc_versions() -> str:
    """File versions of the Microsoft runtime files next to python.exe (Windows' version resource)."""
    out = []
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "vcomp140.dll"):
        b = (RUNTIME / name).read_bytes()
        i = b.find(b"\xbd\x04\xef\xfe")                    # VS_FIXEDFILEINFO signature
        if i < 0:
            out.append(f"{name} ?")
            continue
        ms, ls = int.from_bytes(b[i + 8:i + 12], "little"), int.from_bytes(b[i + 12:i + 16], "little")
        out.append(f"{name} {ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}")
    return ", ".join(out)

def licence_of(meta) -> str:
    if meta["License-Expression"]:
        return meta["License-Expression"].strip()
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    text = (meta["License"] or "").strip()
    short = text.splitlines()[0][:100] if text and len(text) < 200 else ""
    return "; ".join(x for x in [short, *classifiers] if x) or "see the licence text below"


def licence_files(d: pathlib.Path, meta) -> list:
    files = []
    for name in meta.get_all("License-File") or []:
        for f in (d / "licenses" / name, d / name):
            if f.is_file() and f not in files:
                files.append(f)
    for f in sorted(d.rglob("*")):
        if f.is_file() and LICENCE_NAMES.match(f.name) and f not in files:
            files.append(f)
    return files


def write_licences(out: pathlib.Path, v: str) -> int:
    rule = "=" * 100
    python_licence = RUNTIME / "LICENSE.txt"
    if not python_licence.is_file():
        raise SystemExit(f"No licence file of Python in the runtime ({python_licence}).")
    ptext = python_licence.read_text(encoding="utf-8", errors="replace")
    for word in ("PYTHON SOFTWARE FOUNDATION LICENSE", "Tcl/Tk", "Tix", "bzip2", "Microsoft Distributable Code"):
        if word not in ptext:
            raise SystemExit(f"Python's LICENSE.txt no longer mentions {word!r}: check the licence notes.")
    index = [f"Python {PYTHON['version']} (python-build-standalone {PYTHON['release']})  PSF-2.0; with Tcl/Tk, Tix, "
             "bzip2 and Microsoft's conditions for its runtime files",
             "Libraries compiled into Python, the Microsoft runtime files, RDKit's and LightGBM's bundled libraries  "
             "see the second part"]
    parts = [f"{rule}\nPython {PYTHON['version']}, built by python-build-standalone "
             f"(github.com/astral-sh/python-build-standalone, release {PYTHON['release']})\n{rule}\n"
             "The licence file the runtime ships (runtime/LICENSE.txt): the PSF licence and Python's history, the terms of "
             "Tcl/Tk, Tix and bzip2, and Microsoft's conditions for its runtime files. The other libraries compiled into "
             "Python (OpenSSL, libffi, expat, libmpdec, zlib and more) follow in the second part.\n\n" + ptext,
             f"{rule}\nSecond part: native libraries (installer/third_party_native.txt of the source)\n{rule}\n"
             + NATIVE.read_text(encoding="utf-8")]
    n = 0
    for d in distributions():
        n += 1
        meta = d["meta"]
        lic = licence_of(meta)
        urls = [meta["Home-page"]] + [u.split(",", 1)[-1].strip() for u in meta.get_all("Project-URL") or []]
        url = next((u for u in urls if u), "")
        index.append(f"{d['name']} {d['version']}  {lic}")
        head = f"{rule}\n{d['name']} {d['version']}\nLicence: {lic}" + (f"\nHome: {url}" if url else "") + f"\n{rule}\n"
        files = licence_files(d["dir"], meta)
        body = "\n\n".join(f"--- {f.relative_to(d['dir'])} ---\n" + f.read_text(encoding="utf-8", errors="replace")
                           for f in files)
        if not files:
            body = (meta["License"] or "").strip() or "(No licence text is included in the distribution; see its home page.)"
        parts.append(head + body)
    header = (f"ExCorr Workbench {v} for Windows: third-party software\n\n"
              "The installation contains the following software besides the workbench itself (whose licence is in "
              "LICENSE.txt).\nEach part keeps its own licence; the texts follow the list: first Python, then the native "
              "libraries that\nthe packages' own metadata does not cover, then every Python distribution with the "
              "licence files it ships.\nGenerated when the installer was built.\n\n"
              + "\n".join(f"  {x}" for x in index) + "\n\n")
    text = header + "\n\n".join(p.rstrip() for p in parts) + "\n"
    out.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\r\n")
    return n


def write_notes(v: str, src: dict) -> None:
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    (STAGE / "LICENSE.txt").write_text(licence, encoding="utf-8", newline="\r\n")
    (WORK / "LICENSE_PAGE.txt").write_text(
        licence.rstrip() + "\n\n" + "-" * 70 + "\n\nThe installation also contains third-party components (Python, "
        "RDKit, LightGBM, scikit-learn, pandas, pyarrow and others, with the native libraries they bring) under their "
        "own licences. They are listed, with their licence texts, in THIRD_PARTY_LICENSES.txt in the installation "
        "folder.\n", encoding="utf-8", newline="\r\n")
    shutil.copy2(ROOT / "src" / "excorr_workbench" / "web" / "excorr.ico", STAGE / "excorr.ico")
    (STAGE / MARKER).write_text(
        f"This folder is an installation of ExCorr Workbench (AppId {APP_ID}).\n"
        "Its installer and uninstaller recognise the folder by this file; they replace and remove only the folder "
        "runtime and the files they installed.\n", encoding="utf-8", newline="\r\n")
    if src["commit"] is None:
        source = "unknown (not built from a git checkout)"
    else:
        source = f"commit {src['commit']}" + (" with uncommitted changes" if src["dirty"] else "")
    (STAGE / "BUILD_INFO.txt").write_text(
        f"ExCorr Workbench {v}\n"
        f"Source: github.com/MatthiasHBusch/ExCorrWorkbench, {source}\n"
        f"Python: CPython {PYTHON['version']}, python-build-standalone release {PYTHON['release']} "
        f"({PYTHON['file']}, SHA-256 {PYTHON['sha256']})\n"
        f"Packages: installer/requirements.lock, SHA-256 {sha256(LOCK)}\n", encoding="utf-8", newline="\r\n")


def stage(src: dict) -> None:
    v = version()
    unpack_python(fetch_python())
    wheel = build_wheel()
    install_packages(wheel)
    clean_tree()
    say("Checking the staged runtime")
    check_runtime()
    extra = unlocked()
    if extra:
        raise SystemExit("Installed distributions not fixed by requirements.lock: " + ", ".join(extra))
    say("  every distribution as in requirements.lock")
    new, missing, stray = uncovered_native()
    if new or stray:
        raise SystemExit("Native code without a checked licence (NATIVE_COVERAGE, third_party_native.txt):\n  "
                         + "\n  ".join(new + [f"{p} (in no RECORD)" for p in stray]))
    n_pyd = len(list(RUNTIME.rglob("*.pyd")))
    say(f"  every .dll of the runtime is one of the {len(NATIVE_COVERAGE)} listed in NATIVE_COVERAGE"
        + (" (listed but not present: " + ", ".join(missing) + ")" if missing else "")
        + f"; the {n_pyd} .pyd files are extension modules of Python (DLLs\\) or of a distribution whose RECORD lists"
          " them, covered by that distribution's licence files")
    gaps = vc_runtime_gaps()
    if gaps:
        raise SystemExit("Binaries import a Visual C++ runtime DLL that is not in the stage:\n  " + "\n  ".join(gaps))
    say("  every import of a Visual C++ runtime DLL resolves inside the stage (own folder, next to python.exe, or a"
        " hashed copy)")
    say(f"  Microsoft runtime next to python.exe: {vc_versions()}. vcruntime140 comes with Python; msvcp140 and"
        " vcomp140 are scikit-learn's copies, the only vcomp140 in the pinned wheels (no consistent set of one"
        " version is available in them)")
    write_notes(v, src)
    n = write_licences(STAGE / "THIRD_PARTY_LICENSES.txt", v)
    say(f"THIRD_PARTY_LICENSES.txt: Python, the native libraries and {n} distributions")
    hits = find_build_paths()
    if hits:
        raise SystemExit("Staged files contain a path of this machine:\n  " + "\n  ".join(map(str, hits[:50])))
    files = [f for f in STAGE.rglob("*") if f.is_file()]
    say(f"Staged: {len(files):,} files, {sum(f.stat().st_size for f in files) / 1e6:,.0f} MB, no path of this "
        f"machine in them")


# ---------------------------------------------------------------------------------------------- 7. Inno Setup
def find_iscc(given: str | None) -> pathlib.Path:
    candidates = [given, os.environ.get("ISCC"), shutil.which("ISCC"), shutil.which("iscc")]
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:
            sub = "Programs/Inno Setup 6" if var == "LOCALAPPDATA" else "Inno Setup 6"
            candidates.append(str(pathlib.Path(base) / sub / "ISCC.exe"))
    for c in candidates:
        if c and pathlib.Path(c).is_file():
            return pathlib.Path(c)
    raise SystemExit("ISCC.exe (Inno Setup 6) not found: pass --iscc, set ISCC, or put it on the PATH.")


def compile_installer(iscc: pathlib.Path) -> pathlib.Path:
    v = version()
    DIST.mkdir(exist_ok=True)
    target = DIST / f"ExCorrWorkbench-Setup-{v}.exe"
    say(f"Compiling the installer with {iscc} (several minutes)")
    subprocess.run([str(iscc), "/Qp", f"/DAppVersion={v}", f"/DVersionNumeric={numeric(v)}",
                    f"/DStageDir={STAGE}", f"/DRepoDir={ROOT}", f"/DOutputDir={DIST}", str(ISS)], check=True)
    if not target.exists():
        raise SystemExit(f"ISCC finished but {target} is missing.")
    say(f"Installer: {target}\n  {target.stat().st_size:,} bytes, SHA-256 {sha256(target)}")
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build dist/ExCorrWorkbench-Setup-<version>.exe (see the docstring).")
    ap.add_argument("--iscc", help="path of ISCC.exe (Inno Setup 6); else ISCC, the PATH, the usual folders")
    ap.add_argument("--stage-only", action="store_true", help="stage build/installer/stage and stop")
    ap.add_argument("--skip-stage", action="store_true", help="compile the installer from the existing stage")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="build from a working tree with uncommitted changes (BUILD_INFO.txt says so)")
    ap.add_argument("--lock", action="store_true",
                    help="write requirements.lock and build-requirements.lock anew from the constraints, then stop")
    args = ap.parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit("The installer is built on Windows.")
    if args.lock:
        make_locks()
        return
    src = check_source(args.allow_dirty)
    iscc = None if args.stage_only else find_iscc(args.iscc)     # fail early, before the long steps
    if not args.skip_stage:
        stage(src)
    elif not (RUNTIME / "pythonw.exe").exists():
        raise SystemExit(f"No stage in {STAGE}: run without --skip-stage first.")
    if not args.stage_only:
        compile_installer(iscc)


if __name__ == "__main__":
    main()
