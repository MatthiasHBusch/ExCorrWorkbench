"""API of the agent (stage 4, agent.py): the level (set only by the page), the page sessions, the activity list, the
commands that steer the open page, and the three routes an agent needs beside those of the pages: a table for your
samples or for a campaign given as rows or as a file path, and a prediction that never starts a preparation."""
import os
import re
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from . import agent, own
from .agent import hub, info_of, is_agent
from .data import Dataset
from .deps import dataset

router = APIRouter(prefix="/api/agent")


def _pages_only(request: Request) -> None:
    """A page's own request: refused with the agent header (guard refuses it before; this holds if the table
    changed)."""
    if is_agent(request):
        raise HTTPException(403, {"refused": True, "needs": agent.NEVER, "level": agent.level(),
                                  "message": "Refused: only the page itself makes this request. " + agent.ASK_USER})


# ---------------------------------------------------------------------------------------------- the level
class LevelQ(BaseModel):
    level: str


def _level_answer() -> dict:
    now = agent.level()
    return {"level": now, "text": agent.LEVEL_TEXT[now], "default": agent.DEFAULT,
            "levels": [{"key": k, "text": agent.LEVEL_TEXT[k]} for k in agent.LEVELS]}


@router.get("/level")
def get_level():
    return _level_answer()


@router.post("/level")
def post_level(q: LevelQ, request: Request):
    """Set by the user in the page's header; never with the agent header."""
    _pages_only(request)
    try:
        agent.set_level(q.level)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:                              # config.ConfigUnavailable and other write failures
        raise HTTPException(503, f"The level cannot be saved now: {e}") from None
    return _level_answer()


@router.get("/connect")
def connect(request: Request):
    """How an MCP client starts this workbench's MCP server (agent.mcp_command): shown and copied by the agent menu
    of the pages; a page's own request."""
    _pages_only(request)
    return agent.mcp_command()


# ---------------------------------------------------------------------------------------------- the state
@router.get("/state")
def state(request: Request):
    """The open pages with what they show; for an agent at level off only the level."""
    now = agent.level()
    if is_agent(request) and now == "off":
        info_of(request).update(outcome="refused", did="read the open pages: refused, the user switched the agent off")
        return {"level": "off", "refused": True, "text": agent.LEVEL_TEXT["off"],
                "message": "The user switched the agent off: nothing of the running app is shown to agents. "
                           + agent.ASK_USER}
    h = hub(request)
    pages = h.sessions.pages()
    base = str(request.base_url).rstrip("/")
    return {"level": now, "text": agent.LEVEL_TEXT[now], "pages": pages, "address": base + "/",
            "page_files": {k: base + "/" + v for k, v in agent.PAGES.items()},
            "activity": {"entries": h.activity.seq}}


# ---------------------------------------------------------------------------------------------- page sessions
class PollQ(BaseModel):
    sid: str | None = None
    page: str = ""
    title: str = ""
    state: Any = None
    words: str = ""
    focused: bool = False
    visible: bool = True
    used: float | None = None


@router.post("/sessions/poll")
def poll(q: PollQ, request: Request):
    """A page publishes its state and takes its commands (about once a second)."""
    _pages_only(request)
    h = hub(request)
    sid, cmds = h.sessions.poll(q.sid, q.page, q.title, q.state, q.words, q.focused, q.visible, q.used)
    act = h.activity
    return {"sid": sid, "level": agent.level(), "commands": cmds,
            "activity": {"seq": act.seq, "last_at": act.last_at}, "edits": act.edits}


class ResultQ(BaseModel):
    cid: str
    done: bool = False
    allowed: bool = False                       # the answer to `ask`: the user clicked "Allow once"
    message: str = Field("", max_length=2000)
    applied: list[str] = Field(default_factory=list)
    refused: list[str] = Field(default_factory=list)
    page: str = ""
    state: Any = None
    words: str = ""


@router.post("/sessions/result")
def result(q: ResultQ, request: Request):
    _pages_only(request)
    ok = hub(request).sessions.result(q.cid, q.model_dump(exclude={"cid"}))
    return {"taken": ok}


# ---------------------------------------------------------------------------------------------- activity
@router.get("/activity")
def activity(request: Request, after: int = 0):
    a = hub(request).activity
    return {"entries": a.list(after)[::-1], "seq": a.seq, "last_at": a.last_at, "level": agent.level()}


@router.post("/activity/clear")
def activity_clear(request: Request):
    _pages_only(request)
    hub(request).activity.clear()
    return {"cleared": True}


# ---------------------------------------------------------------------------------------------- commands
class CommandQ(BaseModel):
    kind: str                                   # open, apply, note
    session: str | None = None
    page: str | None = None
    state: dict | None = None
    text: str | None = Field(None, max_length=500)
    wait: float = agent.COMMAND_WAIT


def _page_key(name) -> str | None:
    n = str(name or "").strip().lower()
    alias = {"data": "data", "data view": "data", "index": "data", "index.html": "data", "map": "map",
             "map.html": "map", "predict": "predict", "predict.html": "predict", "own": "own", "your data": "own",
             "own.html": "own", "al": "al", "active learning": "al", "campaigns": "al", "al.html": "al"}
    return alias.get(n)


def _said(q: CommandQ, page: str | None) -> str:
    if q.kind == "note":
        return f"showed the note \"{(q.text or '')[:80]}\""
    names = sorted(str(k)[:30] for k in (q.state or {}).keys())
    keys = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "") or "nothing"
    if q.kind == "open":
        return f"opened the page {agent.PAGE_NAMES.get(page, page)}" + (f" with {keys}" if q.state else "")
    return f"set {keys} on the page"


@router.post("/command")
def command(q: CommandQ, request: Request):
    """Open a page with a state, apply a state to the open page, or show a note; waits for the page's answer."""
    h = hub(request)
    info = info_of(request)
    page = None
    if q.kind not in ("open", "apply", "note"):
        raise HTTPException(400, "kind must be open, apply or note.")
    if q.kind == "open":
        page = _page_key(q.page)
        if page is None:
            raise HTTPException(400, f"Unknown page {q.page!r}; pages: {', '.join(agent.PAGES)}.")
    if q.kind == "apply" and not q.state:
        raise HTTPException(400, "Give the state to apply.")
    if q.kind == "note":
        text = " ".join(str(q.text or "").split())
        if not text:
            raise HTTPException(400, "Give the text of the note.")
        q.text = text
    cmd = {"kind": q.kind, "page": page, "file": agent.PAGES.get(page or "", ""), "state": q.state or {},
           "text": q.text or "", "needs": "steer", "say": _said(q, page)}
    rec, err = h.sessions.send(q.session, cmd)
    base = str(request.base_url).rstrip("/")
    if rec is None:
        info.update(outcome="not done", did=f"{cmd['say']}: no page of the workbench is open")
        if err == "no page":
            return {"done": False, "no_page": True, "address": base + "/",
                    "message": f"No page of the workbench is open in a browser. Ask the user to open {base}/ (or "
                               "to start the workbench); nothing was shown."}
        raise HTTPException(404, err)
    res = h.sessions.wait(rec["cid"], max(0.5, min(float(q.wait or agent.COMMAND_WAIT), 30.0)))
    if res is None:
        info.update(outcome="not answered", did=f"{cmd['say']}: the page did not answer in time")
        return {"done": False, "pending": True, "session": rec["sid"],
                "message": "The command was given to the page, which has not answered yet (busy, loading, or in a "
                           "tab in the background). workspace shows what it shows now."}
    done = bool(res.get("done"))
    refused = res.get("refused") or []
    info.update(outcome="done" if done else "refused by the page",
                did=f"{cmd['say']}" + (f" ({res.get('message')})" if res.get("message") else ""))
    return {"done": done, "session": rec["sid"], "page": res.get("page") or rec["page"],
            "message": res.get("message") or ("Done." if done else "The page refused the command."),
            "applied": res.get("applied") or [], "refused": refused, "state": res.get("state"),
            "words": res.get("words") or ""}


# ---------------------------------------------------------------------------------------------- tables
class TableQ(BaseModel):
    path: str | None = None
    sheet: str | None = None
    header_row: int | None = Field(None, ge=1)
    columns: list[str] | None = None
    rows: list[list[Any]] | None = None
    value: bool = False


DEVICE = re.compile(r"^(con|prn|aux|nul|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3]|conin\$|conout\$|clock\$)$",
                    re.I)


def path_problem(text) -> tuple[str, str]:
    r"""(problem, path) of a path an agent gives, from its text alone: no call on the file system happens before it is
    accepted. Accepted: a full local path (on Windows with its drive letter), without network shares (\\host\share,
    //host), device paths (\\?\, \\.\), device names (CON, NUL, COM1, …) or a colon after the drive (an
    alternate data stream), ending in a table ending of the import. problem "" when accepted; path normalised."""
    s = str(text or "").strip().strip('"').strip("'")
    if not s or len(s) > 1000 or any(ord(c) < 32 for c in s):
        return "it is not a path", s
    if s[:2] in ("\\\\", "//", "\\/", "/\\") or s.startswith("\\??\\"):
        return "network shares and device paths are not read", s
    win = re.match(r"^[A-Za-z]:[\\/]", s)
    if os.name == "nt" and not win:
        return "give the full path with its drive letter (C:\\...)", s
    if os.name != "nt" and not (win or s.startswith("/")):
        return "give the full path", s
    rest = s[2:] if win else s
    if ":" in rest:
        return "a colon inside the path is not read", s
    for part in re.split(r"[\\/]+", rest):
        if DEVICE.match(part.split(".")[0].rstrip(" ")):
            return f"{part!r} is a device name", s
    norm = os.path.normpath(s)
    suffix = os.path.splitext(norm)[1].lower()
    if suffix not in own.SUFFIXES:
        return f"only tables with the endings {', '.join(own.SUFFIXES)} are read", norm
    return "", norm


def _allowed(path: str, request: Request) -> str:
    """Why the user allows the agent to read this file, or HTTPException 403: the user chose the very file in an open
    dialog of this session (files.was_opened: a save target does not count), or the user clicked "Allow once" in the
    question the page shows now (`ask` over the page sessions; no page open, no answer within agent.ASK_WAIT, or the
    level below edit when the answer comes: refused)."""
    from . import files
    if files.was_opened(path):
        return "chosen by the user in an open dialog of this session"
    h = hub(request)
    cmd = {"kind": "ask", "needs": "edit", "path": path, "deadline": agent.ask_deadline(agent.ASK_WAIT),
           "say": f"asked to read the file {path}"}
    rec, err = h.sessions.send(None, cmd)
    why = None
    if rec is None:
        why = "no page of the workbench is open to ask the user"
    else:
        res = h.sessions.wait(rec["cid"], agent.ASK_WAIT, give_up=True)
        now = agent.level()
        if res is None:
            why = f"the user did not answer within {agent.ASK_WAIT:g} s"
        elif not (res.get("done") and res.get("allowed")):
            why = "the user refused it" if res.get("done") else (res.get("message") or "the page refused it")
        elif agent.rank(now) < agent.rank(cmd["needs"]):      # the level was lowered while the question was open
            why = (f"the agent level is now \"{now}\" (the user changed it while the question was open); reading a "
                   f"file needs \"{cmd['needs']}\"")
    if why:
        raise HTTPException(403, {"refused": True, "what": f"read the file {path}", "needs": "the user's permission",
                                  "level": agent.level(),
                                  "message": f"Refused: reading the file {path} needs the user's permission, and "
                                             f"{why}. The user allows it once in the page (a question with the full "
                                             "path), or chooses the file in a file dialog of the workbench. Nothing "
                                             "was read."})
    return "allowed once by the user in the page"


def _agent_table(q: TableQ, request: Request) -> tuple[own.Table, str]:
    """The table an agent gives: rows inline (columns + rows, the import's limits), or a file path: a local path
    with a table ending of the import (path_problem, from the text alone) that the user allows (_allowed), read once
    (it is not added to the paths chosen in a dialog, files.was_chosen). Returns (table, where) and puts the full
    path into the activity list."""
    info = info_of(request)
    if not is_agent(request):          # the page reads only files chosen in its file dialog (files.was_chosen)
        raise HTTPException(403, "This route is for the agent; the page reads tables through its file dialog.")
    if q.rows is not None or q.columns is not None:
        if q.path:
            raise HTTPException(400, "Give rows or a path, not both.")
        cols = [str(c) for c in (q.columns or [])]
        if not cols:
            raise HTTPException(400, "Give the column names (columns) with the rows.")
        if len(q.rows or []) > own.MAX_ROWS:
            raise HTTPException(400, f"At most {own.MAX_ROWS:,} rows at once.")
        try:
            t = own._build([(1, cols)] + [(i + 2, list(r)) for i, r in enumerate(q.rows or [])],
                           "rows given by the agent", header_row=1)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        info["did"] = f"{info.get('what')}: {len(t)} rows given inline"
        return t, "rows given by the agent"
    if not q.path:
        raise HTTPException(400, "Give rows (columns and rows) or the path of a table file.")
    problem, p = path_problem(q.path)
    if problem:
        info["did"] = f"{info.get('what')}: refused the path {p[:300]} ({problem})"
        raise HTTPException(400, f"The path {p[:300]} is not read: {problem}.")
    info["did"] = f"{info.get('what')}: asked the user to allow the file {p}"
    how = _allowed(p, request)
    info["did"] = f"{info.get('what')}: read the file {p} ({how})"
    try:
        t = own.read_table(p, q.sheet, q.header_row)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except Exception as e:                                   # noqa: BLE001 - a file the readers choke on
        raise HTTPException(400, f"The table cannot be read: {type(e).__name__}: {e}") from None
    return t, p


@router.post("/own/read")
def own_read(q: TableQ, request: Request, ds: Dataset = Depends(dataset)):
    """As /api/own/read (the token for check and add), for a table the agent gives."""
    from .prediction import clean
    from .routes_own import TABLES
    t, where = _agent_table(q, request)
    prop = own.propose(t, ds.df)
    token = TABLES.put(t, key=f"agent:{where}".lower())
    return clean({"token": token, "file": t.file, "source": where, "sheet": t.sheet, "sheets": t.sheets,
                  "rows": len(t), "header_row": t.header_row, "columns": prop["columns"], "mapping": prop["mapping"],
                  "preview": t.preview(20)})


@router.post("/campaigns/{cid}/table")
def campaign_table(cid: str, q: TableQ, request: Request, ds: Dataset = Depends(dataset)):
    """As /api/campaigns/{cid}/table (a token for the pool or for results), for a table the agent gives."""
    from . import campaigns
    from .routes_campaigns import TABLES
    if not is_agent(request):
        raise HTTPException(403, "This route is for the agent; the page reads tables through its file dialog.")
    try:                                                     # the campaign first, before anything is read
        campaigns._read(cid)
    except KeyError:
        raise HTTPException(404, f"No campaign {cid!r}.") from None
    except campaigns.CampaignError as e:
        raise HTTPException(409, str(e)) from None
    t, where = _agent_table(q, request)
    token = TABLES.put(t)
    return campaigns.clean({"token": token, "file": t.file, "source": where, "sheet": t.sheet, "sheets": t.sheets,
                            "rows": len(t), "columns": t.columns,
                            "mapping": campaigns.propose_mapping(t, ds.df, q.value), "preview": t.preview(5)})


# ---------------------------------------------------------------------------------------------- predictions
class PredictQ(BaseModel):
    items: list[dict] = Field(default_factory=list)
    models: list[str] | None = None


@router.post("/predict")
def predict(q: PredictQ, request: Request, ds: Dataset = Depends(dataset)):
    """Predictions with the models that are ready; never starts a preparation (that is level run)."""
    from . import prediction
    from .routes_predict import _models, service
    svc = service(request, ds)
    names = _models(q.models or list(prediction.DEFAULT_MODELS))
    if not any(svc.ready([n]) for n in names):
        raise HTTPException(409, "None of the models asked for is ready. Preparing them is a computation (the tool "
                                 "prepare_models, level run), or the user opens the page Predict.")
    try:
        # a model that is not ready is listed in not_available; below run a changed store starts no refit
        return svc.predict(q.items, names, check=agent.rank(agent.level()) >= agent.rank("run"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
