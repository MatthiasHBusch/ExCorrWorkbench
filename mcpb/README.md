# Claude Desktop bundle (.mcpb)

The MCP server of the workbench as an MCP bundle: a double click installs it in Claude Desktop. The bundle uses
`server.type = "uv"`: it holds no Python packages, only the source and a `pyproject.toml`; Claude Desktop installs
Python and the dependencies with uv on the first start and then runs

```
uv run --directory <bundle> src/server.py --data=<file chosen in the extension's settings>
```

## Build

Needs Node.js (for `npx`, no global install) and, the first time, the internet to fetch the official CLI
`@anthropic-ai/mcpb`.

```
python mcpb/build.py
```

stages the bundle in `build/mcpb/` and packs it to `dist/excorr-workbench-<version>.mcpb` (about 190 kB, 56 files). By hand:

```
python mcpb/build.py --stage-only
npx --yes @anthropic-ai/mcpb validate build/mcpb/manifest.json
npx --yes @anthropic-ai/mcpb pack build/mcpb dist/excorr-workbench-0.1.0-dev.0.mcpb
```

## What is in it

| file (in the bundle) | from | what |
|---|---|---|
| `manifest.json` | `mcpb/manifest.json` | name, version (written from the package's `__version__` as semver), the uv server, the setting `data_file`, the tools |
| `pyproject.toml` | `mcpb/pyproject.toml` | the dependencies (mcp, numpy, pandas, pyarrow, rdkit); no build system, so uv installs only these |
| `.python-version` | `mcpb/.python-version` | Python 3.12, which uv fetches if it is missing (RDKit has wheels for it) |
| `src/server.py` | `mcpb/server.py` | the entry point: starts `excorr_workbench.mcp_server` from the copy next to it |
| `src/excorr_workbench/` | `src/excorr_workbench/` | the package with its `docs/`, without the web pages |

The data file is never in the bundle (`.mcpbignore` also excludes `*.parquet`). The setting `data_file` is optional:
left empty, the server takes the environment variable `EXCORR2_DATA`, else the file chosen in the web app if it
still exists, else the release downloaded into the data folder (`excorr-workbench --download`).

## Try it without Claude Desktop

With uv: `uv run --directory build/mcpb src/server.py --data=C:\path\to\excorr_v2_0.parquet` (it waits for MCP
messages on stdin). With the development environment instead of uv:
`.venv\Scripts\python build\mcpb\src\server.py --data=...`. The MCP Inspector
(`npx @modelcontextprotocol/inspector <command> <args>`) lists the tools and calls them.

## Known limitations

- Tested: staging, `validate` and `pack` with the official CLI, and the staged entry point over stdio with the
  development environment's Python. Not tested: the start through uv and the installation in Claude Desktop. Claude
  Desktop must support bundles of type `uv` (manifest 0.4).
- No `uv.lock` is shipped, so the dependencies are resolved on the first start. To pin them, run `uv lock` in
  `build/mcpb` before packing and add `uv.lock` to the staged files.
