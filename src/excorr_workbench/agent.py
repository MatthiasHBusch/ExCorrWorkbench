"""The agent beside the user (stage 4): levels, the rule of every route, the activity list and the page sessions.

An agent (Claude Desktop through the MCP server of the workbench, mcp_server.py) acts in the running web app by the
same API the pages use. Its requests carry the header X-ExCorr-Agent: 1 (and X-ExCorr-Agent-Tool: the tool's name).
What such a request may do is set by ONE level for the whole app, chosen by the user in the header of every page:

    off    nothing of the running app: no page state, no samples, no campaigns (the MCP tools on the public release
           data of ExCorr 2.0 keep working: they read the file, not the app)
    look   see what the user sees: the open pages and their state, the user's samples, campaigns, the models'
           status; predictions with models that are ready (no change)
    steer  look, and change what the user sees: open a page, set filters, select, fill the Predict rows, a note
    edit   steer, and change the user's data: samples, campaigns, results the user gives, the training settings
    run    edit, and start computations: prepare models, propose a batch, the uncertainty check, cancel a job

Default steer; stored in config.json ("agent_level"). Only a request WITHOUT the agent header may change it
(routes_agent.py), i.e. the page. Each route has its level in ROUTES (method, path as the router writes it); `guard`
(a dependency of every router, server.py) refuses an agent request above the current level, and a route that is not
in the table or is marked NEVER (the mail to the authors, file dialogs, exports to a path, quitting, choosing the data
file, the level itself, the pages' own requests) is refused to agents at every level. A refusal changes nothing and
says what was refused, the level it needs, the current level, and that only the user changes the level.

This is a rule for agents that work through the workbench's MCP server. Any program on this computer that calls the
local API directly without the header acts as the user (the app has no accounts), and a program can send the header
too: it is no security boundary.

Pages register a session (one per browser tab, its id kept in the tab's sessionStorage), publish their state about
once a second and take commands (open a page with a state, apply a state, show a note) in the answer; the page checks
each command again against the level it shows (agent.js) and answers what it applied. Sessions end SESSION_TTL
seconds after the last poll.

Every agent request that reaches the routes is listed in the activity list (the newest ACTIVITY_MAX, in memory),
with what it did or why it was refused; the page shows it behind the header control. Who changed the user's data is
written with the change itself: the routes pass by="agent" for a request with the header to the functions of own.py
and campaigns.py (the import's record and its samples' messages; a campaign's history `log`, a result's `by` and the
history of its corrections).

What a page does BECAUSE of an agent command is done as the agent: agent.js sends the page's own requests with the
header while it handles a command and after a navigation the agent caused, until the user's first own input; so the
guard decides those too (e.g. the page Predict, which prepares its models on load, cannot start that at level steer).
"""
import json
import logging
import math
import os
import pathlib
import secrets
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import HTTPException, Request
from fastapi.responses import Response

from . import config

log = logging.getLogger("excorr_workbench.agent")

HEADER = "x-excorr-agent"
TOOL_HEADER = "x-excorr-agent-tool"
LEVELS = ("off", "look", "steer", "edit", "run")
DEFAULT = "steer"
KEY = "agent_level"                 # in config.json
ANY = "any"                         # a route an agent may call at every level (it answers within the level)
NEVER = "never"                     # never for an agent
LEVEL_TEXT = {
    "off": "The agent gets nothing from the running app: no page, no samples of yours, no campaigns. Its tools on "
           "the public data of ExCorr 2.0 keep working.",
    "look": "The agent sees what you see: the open pages, your samples, your campaigns, the status of the models; it "
            "can ask the ready models for predictions. It changes nothing.",
    "steer": "As look, and the agent can change what you see: open a page, set filters, select a compound or row, open "
             "a campaign, fill the rows of Predict (without running them), show you a note.",
    "edit": "As steer, and the agent can change your data: add or remove your samples, create and change campaigns, "
            "enter results you give it, add results to your data, change the training settings. When your samples "
            "or the training settings change, the models are fitted again in the background.",
    "run": "As edit, and the agent can start computations: prepare the models, propose a batch, run an uncertainty "
           "check, cancel a job.",
}
ACTIVITY_MAX = 200
SESSION_TTL = 10.0                  # seconds after the last poll
STATE_MAX = 20_000                  # characters of a page's published state
WORDS_MAX = 1_000                   # characters of what a page says it shows (words) and of its title: 200
COMMAND_WAIT = 8.0                  # seconds the agent waits for the page's answer to a command
ASK_WAIT = 60.0                     # seconds the page asks the user whether the agent may read a file
ASK_MARGIN = 2.0                    # seconds the page's question ends before the server gives up waiting (at most
                                    # a quarter of ASK_WAIT)
PAGES = {"data": "index.html", "map": "map.html", "predict": "predict.html", "own": "own.html", "al": "al.html"}
PAGE_NAMES = {"data": "Data", "map": "Map", "predict": "Predict", "own": "Your data", "al": "Active learning"}
ASK_USER = ("Only the user can change the level, in the header of any page of the workbench (the control "
            "\"Agent: …\"). Ask the user whether this step is wanted.")


def ask_deadline(wait: float) -> float:
    """time.monotonic() by which the page must stop offering a question the server waits `wait` seconds for: the
    end of the wait less ASK_MARGIN (at most a quarter of the wait)."""
    return time.monotonic() + wait - min(ASK_MARGIN, wait / 4)


def rank(level: str) -> int:
    return LEVELS.index(level) if level in LEVELS else -1


def level() -> str:
    """The level the user set (config.json); the default when none is stored or the file cannot be read."""
    v = config.load().get(KEY)
    return v if v in LEVELS else DEFAULT


def set_level(value: str) -> str:
    if value not in LEVELS:
        raise ValueError(f"The level must be one of {', '.join(LEVELS)}.")
    config.update(lambda cfg: cfg.__setitem__(KEY, value))
    return value


# ---------------------------------------------------------------------------------------------- the MCP command
MCP_MODULE = "excorr_workbench.mcp_server"
MCP_NAME = "excorr-workbench"                    # the server's name in a client's configuration
CLIENTS = (("Claude Desktop", "https://claude.com/download"),
           ("CTXAgent", "https://github.com/MatthiasHBusch/CTXAgent"))
FOLDER_VARS = ("EXCORR_WORKBENCH_CONFIG", "EXCORR_WORKBENCH_CACHE", "EXCORR_WORKBENCH_DATA_DIR")   # config.py


def mcp_command() -> dict:
    """How an MCP client (Claude Desktop, CTXAgent) starts this workbench's MCP server: the program, its arguments
    and the environment variables it needs beside them (`env`, mostly empty). The agent menu of the pages shows
    `line` and copies it; `json` is the same as an entry of Claude Desktop's configuration file.
    The program is the Python that runs the workbench: python.exe, never pythonw.exe (the client talks to the server
    over stdin and stdout). In a Windows installation that Python is started isolated (-I), as docs/agent.md says.
    Where the package is not inside the Python's own folders (a checkout started with run_dev.py, an editable
    install, an install outside the environment), PYTHONPATH names the folder that holds it, so that the client
    starts this very code. A workbench started with its folders set by environment variables (FOLDER_VARS) hands
    them on, so that the server reads the same settings and data as the app."""
    from . import launcher
    exe = pathlib.Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").is_file():
        exe = exe.with_name("python.exe")
    args, env = ["-m", MCP_MODULE], {}
    installed = launcher.installation_folder() is not None
    if installed:
        args = ["-I"] + args
    else:
        src = pathlib.Path(__file__).resolve().parent.parent
        try:
            src.relative_to(pathlib.Path(sys.prefix).resolve())
        except ValueError:
            env = {"PYTHONPATH": str(src)}
    env.update({k: os.environ[k] for k in FOLDER_VARS if os.environ.get(k)})
    argv = [str(exe)] + args
    entry = {"command": str(exe), "args": args}
    if env:
        entry["env"] = env
    return {"command": str(exe), "args": args, "env": env, "installed": installed, "name": MCP_NAME,
            "line": subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv),
            "json": json.dumps({"mcpServers": {MCP_NAME: entry}}, indent=2),
            "clients": [{"name": n, "url": u} for n, u in CLIENTS]}


def is_agent(request: Request) -> bool:
    """A request of the agent: it carries the header X-ExCorr-Agent, with any value (also an empty one)."""
    return HEADER in request.headers


def refusal(what: str, needs: str, current: str) -> dict:
    return {"refused": True, "what": what, "needs": needs, "level": current,
            "message": f"Refused: {what} needs the agent level \"{needs}\"; the user set \"{current}\". Nothing was "
                       f"changed. {ASK_USER}"}


# ---------------------------------------------------------------------------------------------- the routes
@dataclass(frozen=True)
class Rule:
    level: str                       # a level of LEVELS, ANY or NEVER
    what: str                        # in words, for the activity list and the refusal


R = Rule
ROUTES: dict[tuple[str, str], Rule] = {
    # the data view, the map, the release (routes_data, routes_map)
    ("GET", "/api/meta"): R("look", "read the state of the app"),
    ("POST", "/api/query"): R("look", "query rows of the data view"),
    ("GET", "/api/view/own"): R("look", "read how many samples of yours the views can show"),
    ("GET", "/api/row/{sample_id}"): R("look", "read a row"),
    ("GET", "/api/structure.svg"): R("look", "draw a structure"),
    ("GET", "/api/data/download"): R("look", "read the state of the download"),
    ("POST", "/api/data"): R(NEVER, "choose the data file"),
    ("POST", "/api/data/download"): R(NEVER, "download the release"),
    ("POST", "/api/quit"): R(NEVER, "stop the workbench"),
    ("POST", "/api/open-external"): R(NEVER, "open an address in the browser"),
    ("POST", "/api/files/dialog"): R(NEVER, "open a file dialog"),
    ("GET", "/api/map/status"): R("look", "read the state of the map"),
    ("POST", "/api/map/retry"): R("run", "compute the map again"),
    ("POST", "/api/map/points"): R("look", "read the points of the map"),
    ("POST", "/api/map/structure"): R("look", "read a structure of the map"),
    ("POST", "/api/map/place"): R("look", "place structures on the map"),
    # predictions and the training set (routes_predict)
    ("GET", "/api/predict/status"): R("look", "read the status of the models"),
    ("POST", "/api/predict/prepare"): R("run", "prepare the models"),
    ("POST", "/api/predict/training"): R("edit", "change the training settings"),
    ("GET", "/api/predict/options"): R("look", "read the suggestion lists of Predict"),
    ("POST", "/api/predict/check"): R("look", "read how rows of Predict are read"),
    ("GET", "/api/predict/materials"): R("look", "read your alloys"),
    ("POST", "/api/predict/materials"): R("edit", "save an alloy of yours"),
    ("DELETE", "/api/predict/materials/{name:path}"): R("edit", "delete an alloy of yours"),
    ("POST", "/api/predict"): R("run", "predict (prepares models that are not ready)"),
    ("POST", "/api/predict/table"): R(NEVER, "read a table chosen in a file dialog"),
    ("POST", "/api/predict/export"): R(NEVER, "write predictions to a file"),
    # your data (routes_own)
    ("GET", "/api/own/state"): R("look", "read the state of your samples"),
    ("POST", "/api/own/read"): R(NEVER, "read a table chosen in a file dialog"),
    ("POST", "/api/own/check"): R("edit", "check samples before adding them"),
    ("POST", "/api/own/add"): R("edit", "add samples to your data"),
    ("GET", "/api/own/batches"): R("look", "list the imports of your samples"),
    ("GET", "/api/own/rows"): R("look", "read rows of your samples"),
    ("DELETE", "/api/own/batches/{batch_id}"): R("edit", "remove an import of your samples"),
    ("POST", "/api/own/export"): R(NEVER, "write your samples to a file"),
    ("POST", "/api/own/send/prepare"): R(NEVER, "prepare the mail to the authors"),
    ("POST", "/api/own/send/open"): R(NEVER, "open the mail to the authors"),
    ("GET", "/api/own/outbox"): R(NEVER, "list the files for the mail to the authors"),
    ("DELETE", "/api/own/outbox/{name}"): R(NEVER, "delete a file for the mail to the authors"),
    # campaigns (routes_campaigns)
    ("GET", "/api/campaigns"): R("look", "list the campaigns"),
    ("POST", "/api/campaigns"): R("edit", "create a campaign"),
    ("GET", "/api/campaigns/checks"): R("look", "list the uncertainty checks"),
    ("POST", "/api/campaigns/checks/estimate"): R("look", "estimate an uncertainty check"),
    ("POST", "/api/campaigns/checks"): R("run", "start an uncertainty check"),
    ("GET", "/api/campaigns/checks/{check_id}"): R("look", "read an uncertainty check"),
    ("GET", "/api/campaigns/jobs/{job_id}"): R("look", "read a job"),
    ("POST", "/api/campaigns/jobs/{job_id}/cancel"): R("run", "cancel a job"),
    ("GET", "/api/campaigns/{cid}"): R("look", "read a campaign"),
    ("POST", "/api/campaigns/{cid}"): R("edit", "change a campaign"),
    ("POST", "/api/campaigns/{cid}/delete"): R("edit", "move a campaign to the trash"),
    ("POST", "/api/campaigns/{cid}/restore"): R("edit", "restore a campaign"),
    ("POST", "/api/campaigns/{cid}/target/read"): R("look", "read how the target conditions are read"),
    ("POST", "/api/campaigns/{cid}/table"): R(NEVER, "read a table chosen in a file dialog"),
    ("POST", "/api/campaigns/{cid}/pool"): R("edit", "set the pool of a campaign"),
    ("GET", "/api/campaigns/{cid}/pool"): R("look", "read the pool of a campaign"),
    ("POST", "/api/campaigns/{cid}/measured"): R("edit", "mark the measured candidates of a pool"),
    ("POST", "/api/campaigns/{cid}/rank"): R("run", "propose a batch (rank the pool)"),
    ("POST", "/api/campaigns/{cid}/results"): R("edit", "enter a result"),
    ("POST", "/api/campaigns/{cid}/results/table"): R("edit", "enter results from a table"),
    ("POST", "/api/campaigns/{cid}/results/{rid}"): R("edit", "correct a result"),
    ("DELETE", "/api/campaigns/{cid}/results/{rid}"): R("edit", "remove a result"),
    ("POST", "/api/campaigns/{cid}/proposals/{pid}/not-measured"): R("edit", "mark a proposal"),
    ("POST", "/api/campaigns/{cid}/transfer/check"): R("look", "check the transfer of results to your data"),
    ("POST", "/api/campaigns/{cid}/transfer"): R("edit", "add the measured results to your data"),
    ("POST", "/api/campaigns/{cid}/export"): R(NEVER, "write results to a file"),
    ("GET", "/api/campaigns/{cid}/map"): R("look", "read the map of a campaign"),
    # the agent itself (routes_agent)
    ("GET", "/api/agent/level"): R(ANY, "read the agent level"),
    ("POST", "/api/agent/level"): R(NEVER, "change the agent level (only the user, in the page)"),
    ("GET", "/api/agent/state"): R(ANY, "read the open pages"),
    ("GET", "/api/agent/connect"): R(NEVER, "a page's own request"),
    ("POST", "/api/agent/sessions/poll"): R(NEVER, "a page's own request"),
    ("POST", "/api/agent/sessions/result"): R(NEVER, "a page's own request"),
    ("GET", "/api/agent/activity"): R("look", "read the activity list"),
    ("POST", "/api/agent/activity/clear"): R(NEVER, "clear the activity list"),
    ("POST", "/api/agent/command"): R("steer", "change what the page shows"),
    ("POST", "/api/agent/own/read"): R("edit", "read a table for your samples"),
    ("POST", "/api/agent/campaigns/{cid}/table"): R("edit", "read a table for a campaign"),
    ("POST", "/api/agent/predict"): R("look", "predict with the ready models"),
}


def info_of(request: Request) -> dict:
    """The record of this agent request that the middleware lists (created there, filled by guard and the routes)."""
    return request.scope.setdefault("excorr_agent", {})


def guard(request: Request) -> None:
    """Dependency of every router (server.py): nothing for a request without the agent header; for an agent request
    the rule of its route, refused with 403 above the current level or when the route is not open to agents."""
    if not is_agent(request):
        return
    route = request.scope.get("route")
    key = (request.method, getattr(route, "path", request.url.path))
    rule = ROUTES.get(key)
    info = info_of(request)
    info["params"] = dict(request.path_params)
    if rule is None or rule.level == NEVER:
        what = rule.what if rule else f"{key[0]} {key[1]}"
        info.update(what=what, needs=NEVER)
        raise HTTPException(403, {"refused": True, "what": what, "needs": NEVER, "level": level(),
                                  "message": f"Refused: {what} is not open to agents at any level; nothing was "
                                             "changed. The user does this in the page, if wanted."})
    info.update(what=rule.what, needs=rule.level)
    if rule.level == ANY:
        return
    now = level()
    info["level"] = now
    if rank(now) < rank(rule.level):
        raise HTTPException(403, refusal(rule.what, rule.level, now))


# ---------------------------------------------------------------------------------------------- activity
class Activity:
    def __init__(self, size: int = ACTIVITY_MAX):
        self._d: deque = deque(maxlen=size)
        self._seq = 0
        self._lock = threading.Lock()
        self.last_at = None           # time.time() of the last agent request
        self.edits = 0                # agent requests at level edit or run that succeeded

    def add(self, tool: str, request: str, outcome: str, status: int, text: str, needs: str = "") -> dict:
        with self._lock:
            self._seq += 1
            e = {"seq": self._seq, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": tool or "", "request": request,
                 "outcome": outcome, "status": status, "text": text, "needs": needs}
            self._d.append(e)
            self.last_at = time.time()
            if outcome == "done" and needs in ("edit", "run"):
                self.edits += 1
            return e

    def list(self, after: int = 0) -> list[dict]:
        with self._lock:
            return [dict(e) for e in self._d if e["seq"] > after]

    @property
    def seq(self) -> int:
        return self._seq

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


# ---------------------------------------------------------------------------------------------- page sessions
class Sessions:
    """The open pages (one session per browser tab) and the commands for them."""

    def __init__(self, ttl: float = SESSION_TTL):
        self.ttl = ttl
        self._s: dict[str, dict] = {}
        self._pending: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _expire(self) -> None:
        now = time.monotonic()
        for sid in [k for k, s in self._s.items() if now - s["polled"] > self.ttl]:
            s = self._s.pop(sid)
            for cmd in s["queue"]:
                self._answer(cmd["cid"], {"done": False, "message": "The page was closed before it took the command."})

    def poll(self, sid: str | None, page: str, title: str = "", state=None, words: str = "", focused: bool = False,
             visible: bool = True, used: float | None = None) -> tuple[str, list[dict]]:
        """Register or refresh a page's session; returns (sid, commands to apply)."""
        try:                                            # what a page sends is checked: a bad value never breaks
            text = json.dumps(state if state is not None else {}, ensure_ascii=False, default=str, allow_nan=False)
        except (ValueError, TypeError):
            state, text = {"note": "the page sent a state that is no JSON"}, ""
        if len(text) > STATE_MAX:
            state = {"note": f"the state of the page has {len(text):,} characters; at most {STATE_MAX:,} are kept"}
        try:
            used = float(used) / 1000.0 if used else 0.0     # the page sends milliseconds
        except (TypeError, ValueError):
            used = 0.0
        now = time.time()
        used = min(max(used, 0.0), now) if math.isfinite(used) else 0.0
        with self._lock:
            self._expire()
            if not sid or not isinstance(sid, str) or len(sid) > 64:
                sid = secrets.token_urlsafe(9)
            s = self._s.get(sid)
            if s is None:
                s = self._s[sid] = {"sid": sid, "queue": [], "opened": time.time(), "used": 0.0}
            s.update(page=page if page in PAGES else "", title=str(title or "")[:200], state=state,
                     words=str(words or "")[:WORDS_MAX], focused=focused is True, visible=visible is not False,
                     polled=time.monotonic(), seen=now)
            s["used"] = max(s["used"], used)
            cmds, s["queue"] = s["queue"], []
        return sid, [c for c in map(self._timed, cmds) if c is not None]

    @staticmethod
    def _timed(cmd: dict) -> dict | None:
        """A command with a deadline (time.monotonic() by which the page must stop offering it: ask_deadline) goes
        out with `expires`, the seconds left from now, so that a page that takes it late (a hidden tab polls every
        5 s) shows it for a shorter time, never a longer one; None when no time is left."""
        if "deadline" not in cmd:
            return cmd
        left = cmd["deadline"] - time.monotonic()
        if left <= 0:
            return None
        return {**{k: v for k, v in cmd.items() if k != "deadline"}, "expires": round(left, 1)}

    def pages(self) -> list[dict]:
        with self._lock:
            self._expire()
            out = [{"session": s["sid"], "page": s["page"], "page_name": PAGE_NAMES.get(s["page"], s["page"]),
                    "title": s["title"], "words": s["words"], "state": s["state"], "focused": s["focused"],
                    "visible": s["visible"], "last_used": time.strftime("%Y-%m-%dT%H:%M:%S",
                                                                       time.localtime(s["used"])) if s["used"] else None}
                   for s in self._s.values()]
        default = self._default(out)
        for p in out:
            p["default"] = p["session"] == default
        return out

    def _default(self, pages: list[dict]) -> str | None:
        """The page the user worked in last: visible and focused first, then the newest use."""
        if not pages:
            return None
        with self._lock:
            used = {sid: s["used"] for sid, s in self._s.items()}
        best = max(pages, key=lambda p: (p["visible"], p["focused"], used.get(p["session"], 0.0)))
        return best["session"]

    def send(self, sid: str | None, cmd: dict) -> tuple[dict | None, str | None]:
        """Queue a command for a session (the default when sid is None). Returns (pending record, error text)."""
        pages = self.pages()
        if not pages:
            return None, "no page"
        target = sid or self._default(pages)
        with self._lock:
            s = self._s.get(target)
            if s is None:
                return None, f"There is no open page with the session {sid!r}; workspace lists them."
            cid = secrets.token_hex(6)
            cmd = {**cmd, "cid": cid}
            rec = {"event": threading.Event(), "result": None, "sid": target, "page": s["page"], "created": time.time()}
            self._pending[cid] = rec
            s["queue"].append(cmd)
            for old in [k for k, v in self._pending.items() if time.time() - v["created"] > 300]:
                self._pending.pop(old, None)
        return {"cid": cid, **rec}, None

    def _answer(self, cid: str, result: dict) -> bool:
        rec = self._pending.get(cid)
        if rec is None:
            return False
        rec["result"] = result
        rec["event"].set()
        return True

    def result(self, cid: str, result: dict) -> bool:
        """The page's answer to a command; the state it answers with is what it shows now."""
        with self._lock:
            rec = self._pending.get(cid)
            s = self._s.get(rec["sid"]) if rec else None
            if s is not None and result.get("state") is not None:
                try:
                    ok = len(json.dumps(result["state"], allow_nan=False, default=str)) <= STATE_MAX
                except (ValueError, TypeError):
                    ok = False
                s.update(state=result["state"] if ok else {"note": "the page answered a state that is not kept"},
                         words=str(result.get("words") or s["words"])[:WORDS_MAX])
                if result.get("page") in PAGES:
                    s["page"] = result["page"]
            return self._answer(cid, result)

    def wait(self, cid: str, timeout: float, give_up: bool = False) -> dict | None:
        """The page's answer, or None after timeout. give_up: without an answer the command is dropped, so that a
        later answer is not taken (result() returns False, and the page can say that the question expired)."""
        rec = self._pending.get(cid)
        if rec is None:
            return None
        rec["event"].wait(timeout)
        with self._lock:
            if rec["result"] is not None or give_up:
                self._pending.pop(cid, None)
            return rec["result"]


class Hub:
    """What the app keeps for the agent: the activity list and the page sessions (app.state.agent)."""

    def __init__(self):
        self.activity = Activity()
        self.sessions = Sessions()


def hub(request: Request) -> Hub:
    return request.app.state.agent


# ---------------------------------------------------------------------------------------------- the middleware
def _text_of(data, status: int, info: dict) -> tuple[str, str]:
    """(outcome, text) of an agent request for the activity list."""
    detail = data.get("detail") if isinstance(data, dict) else None
    if status == 403 and isinstance(detail, dict) and detail.get("refused"):
        return "refused", detail.get("message", "refused")
    if status >= 400:
        msg = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)[:300] if detail else ""
        return "error", f"{info.get('did') or info.get('what') or 'request'}: failed ({status}) {msg}".strip()
    if info.get("outcome"):
        return info["outcome"], info.get("did") or info.get("what") or ""
    did = info.get("did")
    if not did:
        did = info.get("what") or ""
        if isinstance(data, dict) and isinstance(data.get("message"), str):
            did += f": {data['message']}"
    return "done", did


def install(app) -> None:
    """The activity middleware and the hub (server.create_app calls it before its own guard middleware, so that the
    guard of the host and of X-ExCorr runs first)."""
    app.state.agent = Hub()

    @app.middleware("http")
    async def agent_activity(request: Request, call_next):
        if not is_agent(request):
            return await call_next(request)
        info = info_of(request)
        tool = (request.headers.get(TOOL_HEADER) or "")[:80]
        response = await call_next(request)
        body = b""
        async for chunk in response.body_iterator:
            body += chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")
        status = response.status_code
        try:
            data = json.loads(body) if body and "json" in (response.headers.get("content-type") or "") else None
        except ValueError:
            data = None
        if info.get("what") or request.url.path.startswith("/api/"):
            outcome, text = _text_of(data, status, info)
            app.state.agent.activity.add(tool, f"{request.method} {request.url.path}", outcome, status, text,
                                         info.get("needs", ""))
        return Response(content=body, status_code=status, headers=dict(response.headers),
                        background=response.background)
