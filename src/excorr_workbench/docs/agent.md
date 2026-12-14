# Working with the agent (Claude Desktop)

The workbench has an agent link: Claude Desktop can read ExCorr 2.0 through it, search structures, compare compounds
inside papers and read these pages. You need no API key: the agent is your own Claude Desktop. In this version the
agent only reads; it cannot change anything.

## How to ask

Ask as you would ask a colleague who has the database open:

- "What is known about benzotriazole on copper in NaCl?"
- "Which compounds did best on AZ31 in NaCl? Compare only inside papers."
- "Has anything like this molecule been measured on magnesium? CC1=NN=C(S)N1N"
- "Show me the triazoles tested on mild steel in 1 M HCl at 25 C."
- "What should I do next?"

Good habits:

- Name the metal or alloy and the medium; the data differ a lot between systems.
- Ask for the sources. The agent is told to give DOI and locator with every value; ask again if it does not.
- Ask for comparisons inside papers ("compare in cells") rather than for the highest values: values of different
  papers are not directly comparable (page `limits`).
- The values were read by language models. A check by hand of a random sample found no wrong value, but it cannot
  exclude rare errors (page `limits`). Check a value in the paper before it decides something.

## The tools

| tool | what it returns |
|---|---|
| `dataset_overview` | the build, counts by block, metal, alloy family, medium and method, what the default filter means, the main caveats |
| `search_compounds` | structures by name, SMILES, InChIKey, substructure or similarity, with number of values, metals tested and median IP and IE |
| `get_compound` | one compound: identity, its values summarised by metal, alloy family, medium and method, and its rows with DOI, locator and flags |
| `query_measurements` | rows selected with the filters of the data view (default filter on), with counts; `limit` rows per call (default 50, at most 500); when they do not fit into the 50,000 characters of an answer, fewer are returned (on the release about 140 to 160 rows with all columns: 147 with the default filter, 140 with `df` `all`), `returned` says how many, and the note gives the `offset` that continues without a gap |
| `compare_in_cells` | for a paper, a compound or a selection: the cells (one paper, identical conditions) and the ranking of the compounds inside each |
| `get_workspace_state` | which data file is loaded, whether the web app runs, what this version offers and what it does not |
| `list_docs`, `read_docs` | these pages |

The pages are also resources (`excorr://docs/overview`, `.../data`, `.../limits`, `.../workflows`, `.../agent`), the
state is `excorr://state`, and the prompt `next_step` lets the agent suggest what to do next. Every answer is capped
(about 50,000 characters) and says when something was cut.

Not agent tools in this version: predictions (they are on the page Predict of the web app).

## Your data and the conversation

What the tools return becomes part of your conversation with Claude and is sent to Anthropic like anything else you
type. Make sure your use of Claude is allowed for the data and the questions you bring.

## Setting up Claude Desktop

### With the bundle

The installation through the bundle has not been tested in Claude Desktop (see `mcpb/README.md`, Known
limitations).

1. Install Claude Desktop and sign in.
2. Get the file `excorr-workbench-<version>.mcpb` (built from the repository, see `mcpb/README.md`).
3. Double-click it, or in Claude Desktop open Settings, then Extensions, and install the file there. (The menu names
   can differ between versions of Claude Desktop.)
4. In the settings of the extension, choose the data file `excorr_v2_0.parquet`. If you leave it empty, the server
   takes the environment variable `EXCORR2_DATA`, else the file you chose in the web app if it still exists, else the
   release downloaded into the data folder (`excorr-workbench --download`).
5. The first start takes a few minutes: Claude Desktop installs Python and the packages (RDKit, pandas, pyarrow, the
   MCP library) through uv. This needs the internet once.
6. Ask: "What is known about benzotriazole on copper?"

If the agent says that no data file is loaded, set it in the extension's settings and turn the extension off and on.

### With the Windows installer

The installation has no command `excorr-workbench-mcp`; Claude Desktop starts the server with the Python of the
installation. Add it to the configuration file of Claude Desktop (`%APPDATA%\Claude\claude_desktop_config.json`),
with your own installation folder (by default `%LOCALAPPDATA%\Programs\ExCorr Workbench`, written out in full, since
the file does not expand `%...%`), and quit and restart Claude Desktop (also from the notification area):

```json
{
  "mcpServers": {
    "excorr-workbench": {
      "command": "C:\\Users\\<you>\\AppData\\Local\\Programs\\ExCorr Workbench\\runtime\\python.exe",
      "args": ["-I", "-m", "excorr_workbench.mcp_server"]
    }
  }
}
```

Without `--data` the server takes the release the workbench downloaded into the data folder (or the file chosen in
the web app). While Claude Desktop runs this server, the installer and the uninstaller ask you to quit Claude Desktop
first, so that no file in use is replaced.

### For development: a local checkout

Add the server to the configuration file of Claude Desktop (Windows: `%APPDATA%\Claude\claude_desktop_config.json`,
macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`), with your own paths, and quit and restart
Claude Desktop (also from the tray or the menu bar):

```json
{
  "mcpServers": {
    "excorr-workbench-dev": {
      "command": "C:\\path\\to\\ExCorrWorkbench\\.venv\\Scripts\\python.exe",
      "args": ["-m", "excorr_workbench.mcp_server", "--data", "C:\\path\\to\\excorr_v2_0.parquet"],
      "env": {"PYTHONPATH": "C:\\path\\to\\ExCorrWorkbench\\src"}
    }
  }
}
```

`PYTHONPATH` lets Python find the package in `src` without installing it (also in a git worktree). With the package
installed (`pip install -e .`), `"command"` can be the script `excorr-workbench-mcp` of the environment and `"env"`
can go. Without `--data`, the server takes the environment variable `EXCORR2_DATA`, else the file chosen in the web
app if it still exists, else the release downloaded into the data folder.

To try the server without Claude Desktop, the MCP Inspector runs it and lists its tools:
`npx @modelcontextprotocol/inspector C:\path\to\.venv\Scripts\python.exe -m excorr_workbench.mcp_server --data ...`
(with `PYTHONPATH` set as above).
