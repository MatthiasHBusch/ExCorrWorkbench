"""Build the Claude Desktop bundle (.mcpb) of the ExCorr Workbench MCP server.

    python mcpb/build.py                 # stage into build/mcpb/, then pack to dist/excorr-workbench-<version>.mcpb
    python mcpb/build.py --stage-only    # only stage (to inspect, or to pack by hand)

Staging copies the manifest, the bundle's pyproject.toml, .python-version and .mcpbignore from mcpb/, the LICENSE of
the repository, the entry point
mcpb/server.py as src/server.py, and the package src/excorr_workbench (without the web pages and caches, which the MCP
server does not use) as src/excorr_workbench. The version of the package is written into the staged manifest
(as semver) and pyproject.toml. Packing runs the official CLI through npx (no global install):

    npx --yes @anthropic-ai/mcpb pack build/mcpb dist/excorr-workbench-<version>.mcpb

The data file is never staged: the user chooses it in the extension's settings.
"""
import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PACKAGE = ROOT / "src" / "excorr_workbench"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "web", "*.parquet")


def version() -> str:
    text = (PACKAGE / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def semver(v: str) -> str:
    """PEP 440 to semver, as the manifest wants it: 0.1.0.dev0 -> 0.1.0-dev.0, 0.2.0rc1 -> 0.2.0-rc.1."""
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:\.?(dev|a|b|rc)(\d+))?", v)
    if not m:
        raise SystemExit(f"Cannot turn version {v!r} into semver.")
    base, tag, n = m.groups()
    return base if not tag else f"{base}-{tag}.{n}"


def stage(out: pathlib.Path) -> pathlib.Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    v = version()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    manifest["version"] = semver(v)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    py = (HERE / "pyproject.toml").read_text(encoding="utf-8")
    py = re.sub(r'(?m)^version = ".*"$', f'version = "{v}"', py)
    (out / "pyproject.toml").write_text(py, encoding="utf-8")
    for name in (".python-version", ".mcpbignore"):
        shutil.copy2(HERE / name, out / name)
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    shutil.copy2(HERE / "server.py", out / "src" / "server.py")
    shutil.copytree(PACKAGE, out / "src" / "excorr_workbench", ignore=SKIP)
    return out


def pack(staged: pathlib.Path, target: pathlib.Path) -> None:
    npx = shutil.which("npx")
    cmd = ["npx", "--yes", "@anthropic-ai/mcpb", "pack", str(staged), str(target)]
    if npx is None:
        raise SystemExit("npx (Node.js) is not on the PATH. Install Node.js, or run by hand:\n  " + " ".join(cmd))
    target.parent.mkdir(parents=True, exist_ok=True)
    # npx is a .cmd script on Windows; the shell finds and runs it there
    subprocess.run(cmd, check=True, shell=sys.platform == "win32")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the .mcpb bundle of the ExCorr Workbench MCP server.")
    ap.add_argument("--stage-only", action="store_true", help="stage into build/mcpb and stop")
    ap.add_argument("--out", default=str(ROOT / "build" / "mcpb"), help="staging folder (default build/mcpb)")
    args = ap.parse_args(argv)
    staged = stage(pathlib.Path(args.out))
    print(f"staged in {staged}")
    if args.stage_only:
        return
    target = ROOT / "dist" / f"excorr-workbench-{semver(version())}.mcpb"
    pack(staged, target)
    print(f"bundle: {target}")


if __name__ == "__main__":
    main()
