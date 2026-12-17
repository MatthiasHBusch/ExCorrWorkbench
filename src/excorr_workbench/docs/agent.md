# Working with the agent (Claude Desktop)

The workbench has an agent link: Claude Desktop can read ExCorr 2.0 through it, search structures, compare compounds
inside papers and read these pages. You need no API key: the agent is your own Claude Desktop. While the web app of
the workbench runs, the agent can also work beside you in it: see what your pages show, open a page and set its
filters to show you something, add your own measurements, and lead you through an active-learning campaign. How far
it may go is your choice, in the header of every page (section "What the agent may do").

The link is an MCP server, so other MCP clients can use it as well. One of them is [CTXAgent](https://github.com/MatthiasHBusch/CTXAgent), a
desktop agent that manages its own context; the agent link is currently tried with it during development. The
section "Connecting an agent" says how to set either up.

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

The tools above read the data file and work without the web app. The tools of the next section need the running
web app.

## What the agent may do

The control **Agent: steer** in the header of every page opens a small menu with the levels and the list of what
the agent did. One level holds for the whole workbench; only you change it, there. No tool of the agent can change
it.

| level | the agent may | tools |
|---|---|---|
| off | nothing of the running app: no page, no samples of yours, no campaigns. The tools on the data of ExCorr 2.0 (above) keep working: they read the public data, not your session | `guide` |
| look | see what you see: the open pages and what they show, your samples and their imports, your campaigns, the status of the models; predictions with the models that are ready | `pages`, `own_imports`, `own_rows`, `models_status`, `predict`, `campaign_list`, `campaign_get`, `job_status`; `campaign_transfer` with `check_only`, `uncertainty_check` with `estimate_only` or a check's id |
| steer | as look, and change what you see: open a page, set the filters of the data view or the map, select a row or a structure, open a campaign and scroll to a section, fill the rows of Predict (not run them), show you a note | `open_page`, `set_view`, `show_note` |
| edit | as steer, and change your data: read a table of your measurements (rows the agent gives, or a file you name), check and add them, remove an import, create and change campaigns, set a pool, enter and correct results you give it, mark proposals, add results to your data, change the training settings. When your samples or the training settings change, the models of Predict are fitted again in the background, as when you make the change | `own_preview`, `own_check`, `own_add`, `own_remove`, `set_training`, `campaign_create`, `campaign_pool`, `campaign_settings`, `campaign_result`, `campaign_not_measured`, `campaign_transfer`, `campaign_delete` |
| run | as edit, and start computations: prepare the models, propose a batch, run an uncertainty check, cancel a job | `prepare_models`, `campaign_propose`, `uncertainty_check`, `job_cancel` |

The default is **steer**. A step above the level is refused and changes nothing; the agent is told which level it
needs and that only you can change it, and should ask you. Some things no agent can do at any level: send or prepare
the mail to the authors, open a file dialog, write a file, choose the data file, stop the workbench, change the level.

What a page does because of the agent counts as the agent's: when the agent opens a page or changes what it shows,
the page's own requests carry the agent's mark until you click or type in the page yourself. So a page the agent
opens does not start work the level does not allow: the page Predict, opened by the agent at level steer, does not
start preparing its models (that needs run); the line of the agent says what was not started. Looking (level look)
does not start the computation of the map or a refit of the models either. What the agent sets on a page is kept only
as the view (filters, the open campaign, the rows of Predict), never your choice of models.

What you see of it:

- **The activity list** behind the control: every call of the agent with the time, the tool and what it did or why
  it was refused (the last 200 since the workbench started; "clear" empties it). A file the agent read is listed
  with its full path.
- **A line** when the agent changed the view, for example "The agent opened the page Active learning with campaign,
  section", with **Undo**, which brings back what the page showed before.
- **Notes** of the agent ("The agent: …") at the top right of the page: at most five at a time (an older one goes
  when a new one comes); × closes one, "dismiss all" all of them.
- **Who changed your data**, written with the change itself: an import the agent added shows **agent** in the list of
  Your data; results the agent entered, corrected or marked show **agent** on the page Active learning (the badge's
  tooltip lists the corrections with the values before and after); each campaign has a **History** of its changes,
  yours and the agent's. When you add results the agent entered or corrected to your data, the import says how many
  of its values were entered or corrected by an agent, and so does each such sample (its messages).

Files: the agent may give the rows of a table itself, or name a file with a table ending of the import (.csv, .tsv,
.txt, .xlsx, .xlsm, .parquet), at level edit. A named file is read only when you allow it: either you chose that very
file to open in a file dialog of the workbench since it started (a file you chose to save an export to does not
count), or the page asks you ("The agent wants to read this file once", with the full path) and you click **Allow
once**. Only your own click answers; without an open page, without an answer within a minute (the question goes a
little earlier, and says so if you click after the time), or when the level is below edit by the time you answer,
the file is not read. Only full local paths are accepted (no network shares or
device paths). The pages themselves read only files you chose in their file dialog.

**What the level is, and what it is not.** It is a rule for agents that work through the workbench's MCP server: the
server sends every request of the agent with a mark, the workbench refuses a marked request above the level, and the
page checks every command again before it shows it. It is not a protection against other programs: any program on
this computer that calls the workbench directly acts as you (the workbench has no accounts), and a program could
send the mark as well. Such a program could also pose as an open page of the workbench and tell the agent what the
"page" shows (the agent reads what pages publish, at most 1,000 characters of words and 20,000 of state per page);
the agent then works from what that program says. Keep the level as low as your work allows, and look at the
activity list.

### Leading a campaign

An agent can take you through a campaign of the page Active learning step by step (the tool `guide` lists the steps;
the prompt `campaign_walkthrough` starts it). For example, at level run:

1. You: "Find me a better inhibitor for copper in 0.6 M NaCl at 30 C, 5 mM, impedance; take the triazoles of
   ExCorr 2.0 as candidates." The agent creates the campaign (`campaign_create`), opens it for you
   (`open_page` with the campaign), builds the pool from a subset of ExCorr 2.0 (`campaign_pool`, source `subset`)
   and tells you how many candidates it holds and how many were measured already.
2. It proposes a batch (`campaign_propose`, a background job, then `job_status`), shows you the proposals
   (`set_view` with the section `propose`) and says how uncertain the predictions are.
3. You measure and tell the agent the values: "benzotriazole 83 %, the second one I could not measure". It enters
   83 % for that proposal (`campaign_result`) and marks the other (`campaign_not_measured`). It never enters a
   predicted value, or a value you did not give it.
4. Next round: `campaign_propose` again. At the end, `campaign_transfer` adds the measured results to your samples
   after showing what would be added.

At level edit the same works except the steps that compute: the agent asks you to press "Propose" on the page. At
level look or steer it can explain and show, and you make the changes.

To add your own measurements, the agent reads them (`own_preview`), shows you the proposed assignment of the columns,
checks them (`own_check`) and adds them (`own_add`); `guide` with the topic `own_data` lists the steps. Sending them to
the authors stays your step on the page Your data.

## Your data and the conversation

What the tools return becomes part of your conversation with the agent and is sent to the provider of its model
(Anthropic for Claude Desktop; for another client, the provider you chose there) like anything else you type. Make
sure your use of the agent is allowed for the data and the questions you bring.

## Connecting an agent

An agent reaches the workbench through its MCP server: a program that the agent's app (the MCP client) starts on
this computer and talks to. The menu **Agent: …** in the header of every page shows the command that starts it,
under "Connect an agent". **Copy to clipboard** copies the command line; "copy as JSON for Claude Desktop" copies
the same server as an entry of Claude Desktop's configuration file.

- **Claude Desktop:** the next section.
- **[CTXAgent](https://github.com/MatthiasHBusch/CTXAgent)** (a desktop app for Windows and Linux): in its Tools tab, add an MCP server
  with the copied command, connect it there, and tick the tools you want for a chat. Its page `app/MCP_SERVERS.md`
  has the details.
- **Another MCP client:** give it the command as a server it starts itself (stdio).

A workbench that does not run from the Windows installation or from a normal installation with pip (for example
one started from a source folder) can need environment variables beside the command, such as `PYTHONPATH`; the menu
then lists them and the JSON holds them.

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

The menu **Agent: …** of the workbench copies this entry with your installation folder filled in ("copy as JSON for
Claude Desktop"). If the file has entries already, add the server `excorr-workbench` to its `mcpServers` instead of
replacing the file's content.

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
