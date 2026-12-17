"""The MCP tools that act in the RUNNING web app (stage 4; agent.py has the levels): what the user sees, steering the
open page, the user's samples, the models, the campaigns, and a guide through a campaign.

They talk to the web app over its local API with the header X-ExCorr-Agent: 1, so every call is checked against the
level the user set in the page header, listed in the page's activity list, and refused calls change nothing. Each tool
returns a dict with `done` (true or false) and a plain `message`; a refused call has `refused: true`, the level it
needs and the current level. Long computations answer at once with a job id (job_status reads it).

`App` is the way to the web app: HttpApp (urllib, no proxy, the address of the running workbench) in the MCP server,
ClientApp (an httpx-like client, e.g. FastAPI's TestClient) in the tests. Nothing here reads or writes the user's files
itself.
"""
import json
import pathlib
import urllib.error
import urllib.parse
import urllib.request
from typing import Annotated, Any

from pydantic import Field

# tool name -> the level it needs ("any": also without the app); register() checks that each tool says so
LEVEL_OF = {
    "pages": "look", "open_page": "steer", "set_view": "steer", "show_note": "steer",
    "own_preview": "edit", "own_check": "edit", "own_add": "edit", "own_imports": "look", "own_rows": "look",
    "own_remove": "edit", "models_status": "look", "set_training": "edit", "predict": "look", "prepare_models": "run",
    "campaign_list": "look", "campaign_create": "edit", "campaign_get": "look", "campaign_pool": "edit",
    "campaign_settings": "edit", "campaign_propose": "run", "job_status": "look", "job_cancel": "run",
    "campaign_result": "edit", "campaign_not_measured": "edit", "campaign_transfer": "edit",
    "uncertainty_check": "run", "campaign_delete": "edit", "guide": "any",
}


def rank(level: str) -> int:
    levels = ("off", "look", "steer", "edit", "run")
    return levels.index(level) if level in levels else -1


def headers(tool: str) -> dict:
    return {"Content-Type": "application/json", "X-ExCorr": "1", "X-ExCorr-Agent": "1",
            "X-ExCorr-Agent-Tool": tool}


class AppDown(Exception):
    """The web app does not answer at the address."""


class HttpApp:
    """The running web app over HTTP on this computer. The address: the one given (--web-url), else the port of the
    workbench's note (running.json in the cache folder, written by the command excorr-workbench) when the default
    port does not answer."""

    def __init__(self, url_fn):
        self.url_fn = url_fn
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method: str, path: str, body=None, tool: str = "", timeout: float = 60.0):
        url = self.url_fn()
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url + path, data=data, method=method, headers=headers(tool))
        try:
            with self.opener.open(req, timeout=timeout) as r:
                raw = r.read()
                status = r.status
        except urllib.error.HTTPError as e:
            raw, status = e.read(), e.code
            e.close()
        except (urllib.error.URLError, OSError) as e:
            raise AppDown(url) from e
        try:
            return status, json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            return status, None


class ClientApp:
    """An httpx-like client (FastAPI's TestClient in the tests) as the way to the app."""

    def __init__(self, client):
        self.client = client

    def call(self, method: str, path: str, body=None, tool: str = "", timeout: float = 60.0):
        r = self.client.request(method, path, json=body, headers=headers(tool))
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, None


class Stop(Exception):
    def __init__(self, answer: dict):
        super().__init__(answer.get("message", ""))
        self.answer = answer


def _q(s) -> str:
    return urllib.parse.quote(str(s), safe="")


# ---------------------------------------------------------------------------------------------- guides
GUIDES = {
    "campaign": {
        "title": "An active-learning campaign, step by step",
        "steps": [
            "1. Ask the user for the goal (inhibitors: high IP; accelerators: low IP) and the target conditions: "
            "material, medium, concentration and unit, temperature, time, pH, method. Nothing is assumed: ask for "
            "what is missing. (The page Active learning explains the same; open it with open_page, level steer.)",
            "2. campaign_create with a name, the goal and the target (level edit). open_page('al', {'campaign': id, "
            "'section': 'target'}) shows it to the user (level steer).",
            "3. The pool of candidates: campaign_pool with source 'excorr' (every structure of ExCorr 2.0), "
            "'subset' with filters of the data view, or 'table' with rows (columns + rows) or a file path the user "
            "named (level edit). Say how many candidates it holds and how many were measured already.",
            "4. The settings, if the user wants others than the defaults: campaign_settings (strategy exploration, "
            "exploitation or balanced; k; batch size; ranking model gp or compact; weight of the results) (edit).",
            "5. campaign_propose ranks the pool and proposes a batch (level run). It answers at once with a job; "
            "job_status until done; then campaign_get shows the proposals. set_view({'campaign': id, 'section': "
            "'propose'}) shows them to the user.",
            "6. The user measures. Enter a result ONLY with the value the user tells you (campaign_result, level "
            "edit): never a predicted value, never a value you guess. A proposal that will not be measured: "
            "campaign_not_measured.",
            "7. The next round: campaign_propose again; the campaign's results go into the ranking model's training.",
            "8. To add the measured results to the user's samples (used by Predict if the user switched that on): "
            "campaign_transfer with check_only true shows what would be added (look); then campaign_transfer "
            "(edit). Placeholders and open proposals are never added.",
            "9. Optional, before relying on the uncertainty: uncertainty_check with estimate_only true (look), then "
            "without (level run), job_status, and uncertainty_check with the check id to read it.",
        ],
        "notes": [
            "Every step answers what happened; a refused step names the level it needs: ask the user to raise the "
            "level in the page header if they want that step, never work around it.",
            "Predictions for new compounds are uncertain (paper: R2 inside cells 0.16); say so when you present a "
            "batch, and present it as candidates to test, not as expected values.",
        ],
    },
    "own_data": {
        "title": "Adding the user's own measurements",
        "steps": [
            "1. own_preview with rows (columns + rows) or the path of a table file the user named (.csv, .tsv, .txt, "
            ".xlsx, .xlsm, .parquet; a full local path) (level edit). For a file the page asks the user to allow it "
            "once (tell the user to look at the page); without their click it is not read. It answers the columns "
            "and the proposed assignment to the columns of ExCorr 2.0 (mapping: column of ExCorr 2.0 -> position "
            "of the column, from 0).",
            "2. Show the user the assignment; correct it with them. A structure (isomeric_SMILES) and a value (IE) "
            "are required.",
            "3. own_check with the token and the mapping: what would be added, duplicates, rows that cannot be "
            "used, messages (edit).",
            "4. own_add with the token, the mapping and a label (edit): one import, marked as added by the agent.",
            "5. own_imports and own_rows show what is stored (look); own_remove removes an import (edit), only when "
            "the user asks.",
            "Sending samples to the authors is done by the user on the page Your data; no tool does it.",
        ],
    },
    "levels": {
        "title": "What the agent may do",
        "steps": [],                                    # filled below from agent.LEVEL_TEXT
    },
}


def _guide_levels():
    from . import agent
    GUIDES["levels"]["steps"] = [f"{k}: {agent.LEVEL_TEXT[k]}" for k in agent.LEVELS] + [
        "The level is set by the user in the header of every page; no tool can change it. A refused call changes "
        "nothing and says which level it needs."]


_guide_levels()


# ---------------------------------------------------------------------------------------------- the tools
class AppTools:
    def __init__(self, app):
        self.app = app

    # ------------------------------------------------------------------ the call
    def call(self, tool: str, method: str, path: str, body=None, timeout: float = 60.0):
        try:
            status, data = self.app.call(method, path, body, tool=tool, timeout=timeout)
        except AppDown as e:
            raise Stop({"done": False, "app_running": False,
                        "message": f"The web app of the workbench does not answer at {e.args[0]}/. These tools work "
                                   "in the running app: ask the user to start the workbench (command "
                                   "excorr-workbench, or the way they start it)."}) from None
        if 200 <= status < 300:
            return data
        detail = data.get("detail") if isinstance(data, dict) else data
        if status == 403 and isinstance(detail, dict) and detail.get("refused"):
            raise Stop({"done": False, "refused": True, "message": detail.get("message", "Refused."),
                        "needs": detail.get("needs"), "level": detail.get("level"), "what": detail.get("what")})
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail, ensure_ascii=False)[:2000]
        raise Stop({"done": False, "status": status, "message": str(detail or f"The app answered {status}.")})

    # ------------------------------------------------------------------ what the user sees, steering
    def pages(self) -> dict:
        s = self.call("pages", "GET", "/api/agent/state")
        if s.get("refused"):
            return {"done": False, "refused": True, "level": s["level"], "message": s["message"]}
        pages = s["pages"]
        default = next((p for p in pages if p["default"]), None)
        msg = (f"{len(pages)} page{'s' if len(pages) != 1 else ''} open; the user worked last in "
               f"{default['page_name']} (session {default['session']})." if default else
               f"No page of the workbench is open; the user can open {s['address']}.")
        return {"done": True, "level": s["level"], "level_text": s["text"], "pages": pages, "address": s["address"],
                "message": msg}

    def _command(self, tool: str, body: dict) -> dict:
        r = self.call(tool, "POST", "/api/agent/command", body, timeout=40)
        return r

    def open_page(self, page: str, state: dict | None = None, session: str | None = None) -> dict:
        return self._command("open_page", {"kind": "open", "page": page, "state": state, "session": session})

    def set_view(self, state: dict, session: str | None = None) -> dict:
        return self._command("set_view", {"kind": "apply", "state": state, "session": session})

    def show_note(self, text: str, session: str | None = None) -> dict:
        return self._command("show_note", {"kind": "note", "text": text, "session": session})

    # ------------------------------------------------------------------ your data
    def own_preview(self, columns: list | None = None, rows: list | None = None, path: str | None = None,
                    sheet: str | None = None, header_row: int | None = None) -> dict:
        r = self.call("own_preview", "POST", "/api/agent/own/read",
                      {"columns": columns, "rows": rows, "path": path, "sheet": sheet, "header_row": header_row},
                      timeout=120)                    # the user may be asked to allow the file (up to a minute)
        assigned = {c["name"]: c["target"] for c in r["columns"] if c.get("target")}
        return {"done": True, "token": r["token"], "source": r["source"], "rows": r["rows"],
                "columns": r["columns"], "mapping": r["mapping"], "preview": r["preview"][:10],
                "message": f"Read {r['rows']} rows from {r['source']}; proposed assignment: "
                           + (", ".join(f"{k} -> {v}" for k, v in assigned.items()) or "none")
                           + ". Check it with the user, then own_check and own_add with the token."}

    def own_check(self, token: str, mapping: dict) -> dict:
        r = self.call("own_check", "POST", "/api/own/check", {"token": token, "mapping": mapping})
        msg = (f"{r['usable']} of {r['rows']} rows can be added ({r['add_skipping']} when duplicates are skipped)."
               if r.get("ready") else f"Not ready: assign {' and '.join(r.get('missing') or [])}.")
        return {"done": True, "message": msg, "check": r}      # r["refused"] counts rows: not the agent's refusal

    def own_add(self, token: str, mapping: dict, label: str = "", skip_duplicates: bool = True) -> dict:
        r = self.call("own_add", "POST", "/api/own/add", {"token": token, "mapping": mapping, "label": label,
                                                          "skip_duplicates": skip_duplicates})
        return {"done": bool(r.get("added")), "message": r.get("message", ""), "import": r.get("batch"),
                "added": r.get("added"), "skipped": r.get("skipped"), "models": r.get("models")}

    def own_imports(self) -> dict:
        r = self.call("own_imports", "GET", "/api/own/batches")
        return {"done": True, "message": f"{r['samples']} samples in {len(r['batches'])} imports.", **r}

    def own_rows(self, import_id: str | None = None, offset: int = 0, limit: int = 50) -> dict:
        q = f"?offset={int(offset)}&limit={int(limit)}" + (f"&batch={_q(import_id)}" if import_id else "")
        r = self.call("own_rows", "GET", "/api/own/rows" + q)
        return {"done": True, "message": f"rows {r['offset'] + 1} to {r['offset'] + len(r['rows'])} of {r['total']}.",
                **r}

    def own_remove(self, import_id: str) -> dict:
        r = self.call("own_remove", "DELETE", f"/api/own/batches/{_q(import_id)}")
        return {"done": True, "message": f"Removed {r['removed']} samples (import {import_id}).",
                "removed": r["removed"], "samples": r.get("samples"), "models": r.get("models")}

    # ------------------------------------------------------------------ models
    def models_status(self) -> dict:
        s = self.call("models_status", "GET", "/api/predict/status")
        t = s.get("training") or {}
        msg = (f"Ready: {', '.join(s['ready_models']) or 'none'}"
               + ("; being prepared" if s.get("preparing") else "")
               + f". Training set: ExCorr 2.0{' with your samples' if t.get('use_own') else ' alone'}.")
        return {"done": True, "message": msg, "ready_models": s["ready_models"], "preparing": s["preparing"],
                "calibrated": s["calibrated"], "default_models": s["default_models"],
                "models": s["models"], "training": t,
                "steps": [x for x in s["steps"] if x.get("state") in ("running", "failed")]}

    def set_training(self, use_own: bool | None = None, own_factor: float | None = None) -> dict:
        s = self.call("set_training", "POST", "/api/predict/training", {"use_own": use_own, "own_factor": own_factor})
        t = s.get("training") or {}
        return {"done": True, "training": t,
                "message": f"Training settings saved: your samples {'used' if t.get('use_own') else 'not used'}"
                           f", weight {t.get('own_factor')}; the models are refitted in the background if needed."}

    def predict(self, items: list, models: list | None = None) -> dict:
        r = self.call("predict", "POST", "/api/agent/predict", {"items": items, "models": models}, timeout=300)
        return {"done": True, "message": f"{len(r.get('records') or [])} predictions; read them with their "
                                         "uncertainty metrics and say how uncertain they are.", **r}

    def prepare_models(self, models: list | None = None) -> dict:
        body = {"models": models} if models else {}
        s = self.call("prepare_models", "POST", "/api/predict/prepare", body)
        return {"done": True, "preparing": s.get("preparing"), "ready_models": s.get("ready_models"),
                "message": "The preparation runs in the background; models_status shows the progress."}

    # ------------------------------------------------------------------ campaigns
    @staticmethod
    def _campaign(c: dict) -> dict:
        """The campaign in short: what an agent needs to lead the next step."""
        keep = ("id", "name", "goal", "target", "settings", "best", "placeholders", "to_transfer",
                "expected_seconds", "created_at", "updated_at", "folder")
        out = {k: c.get(k) for k in keep}
        p = c.get("pool") or {}
        out["pool"] = {k: p.get(k) for k in ("source", "size", "left_out_count", "built_at", "file")}
        out["rounds"] = len(c.get("rounds") or [])
        out["proposals"] = [{k: x.get(k) for k in ("id", "round", "rank", "name", "smiles", "predicted_IP",
                                                   "predicted_sd", "score", "state", "placeholder", "result")}
                            for x in c.get("proposals") or []]
        out["results"] = [{k: x.get(k) for k in ("id", "name", "smiles", "IE", "IP", "entered_as", "round",
                                                 "proposal", "transferred", "by")} for x in c.get("results") or []]
        out["log"] = (c.get("log") or [])[-20:]
        if "jobs" in c:
            out["jobs"] = c["jobs"]
        return out

    def campaign_list(self) -> dict:
        r = self.call("campaign_list", "GET", "/api/campaigns")
        o = r.get("options") or {}
        return {"done": True, "message": f"{len(r['campaigns'])} campaigns.", "campaigns": r["campaigns"],
                "damaged": r.get("damaged"), "jobs": r.get("jobs"),
                "options": {k: o.get(k) for k in ("goals", "strategies", "models", "settings", "k_range",
                                                  "batch_range", "weight_range", "target_fields", "pool_max")}}

    def campaign_create(self, name: str, goal: str = "inhibitor", target: dict | None = None,
                        settings: dict | None = None) -> dict:
        c = self.call("campaign_create", "POST", "/api/campaigns",
                      {"name": name, "goal": goal, "target": target or {}, "settings": settings or {}})
        return {"done": True, "message": f"Created the campaign {c['name']!r} (id {c['id']}). Next: the pool "
                                         "(campaign_pool).", "campaign": self._campaign(c)}

    def campaign_get(self, campaign: str) -> dict:
        c = self.call("campaign_get", "GET", f"/api/campaigns/{_q(campaign)}")
        n_open = sum(1 for p in c.get("proposals") or [] if p.get("state") == "open")
        return {"done": True, "message": f"{c['name']}: {len(c.get('rounds') or [])} rounds, {n_open} open "
                                         f"proposals, {len(c.get('results') or [])} results.",
                "campaign": self._campaign(c)}

    def campaign_pool(self, campaign: str, source: str = "excorr", filters: dict | None = None,
                      columns: list | None = None, rows: list | None = None, path: str | None = None,
                      mapping: dict | None = None) -> dict:
        cid = _q(campaign)
        body = {"source": source, "filters": filters}
        if source == "table":
            t = self.call("campaign_pool", "POST", f"/api/agent/campaigns/{cid}/table",
                          {"columns": columns, "rows": rows, "path": path}, timeout=120)
            body.update(token=t["token"], mapping=mapping if mapping is not None else t["mapping"])
        r = self.call("campaign_pool", "POST", f"/api/campaigns/{cid}/pool", body, timeout=600)
        return {"done": True, "message": r.get("message", ""), "campaign": self._campaign(r["campaign"])}

    def campaign_settings(self, campaign: str, name: str | None = None, goal: str | None = None,
                          target: dict | None = None, settings: dict | None = None) -> dict:
        c = self.call("campaign_settings", "POST", f"/api/campaigns/{_q(campaign)}",
                      {"name": name, "goal": goal, "target": target, "settings": settings})
        return {"done": True, "message": "Saved.", "campaign": self._campaign(c)}

    def campaign_propose(self, campaign: str) -> dict:
        j = self.call("campaign_propose", "POST", f"/api/campaigns/{_q(campaign)}/rank")
        return {"done": True, "job": j, "message": f"Ranking started (job {j['id']}, about {j.get('expected_seconds')} "
                                                   "s); job_status reads its progress, campaign_get the batch."}

    def job_status(self, job: str) -> dict:
        j = self.call("job_status", "GET", f"/api/campaigns/jobs/{_q(job)}")
        return {"done": True, "message": f"The job is {j['state']}: {j.get('text') or ''}".strip(), "job": j}

    def job_cancel(self, job: str) -> dict:
        j = self.call("job_cancel", "POST", f"/api/campaigns/jobs/{_q(job)}/cancel")
        return {"done": True, "message": "Asked the job to stop; nothing of it is stored.", "job": j}

    def campaign_result(self, campaign: str, value: float, scale: str = "IE", proposal: str | None = None,
                        smiles: str | None = None, name: str | None = None, result: str | None = None) -> dict:
        cid = _q(campaign)
        if result:
            r = self.call("campaign_result", "POST", f"/api/campaigns/{cid}/results/{_q(result)}",
                          {"value": value, "scale": scale})
        else:
            r = self.call("campaign_result", "POST", f"/api/campaigns/{cid}/results",
                          {"value": value, "scale": scale, "proposal": proposal, "smiles": smiles, "name": name})
        return {"done": True, "message": r.get("message", ""), "result": r.get("result"),
                "campaign": self._campaign(r["campaign"])}

    def campaign_not_measured(self, campaign: str, proposal: str, undo: bool = False) -> dict:
        r = self.call("campaign_not_measured", "POST",
                      f"/api/campaigns/{_q(campaign)}/proposals/{_q(proposal)}/not-measured", {"undo": undo})
        return {"done": True, "message": r.get("message", ""), "campaign": self._campaign(r["campaign"])}

    def campaign_transfer(self, campaign: str, check_only: bool = False, results: list | None = None,
                          skip_duplicates: bool = True) -> dict:
        cid = _q(campaign)
        if check_only:
            r = self.call("campaign_transfer", "POST", f"/api/campaigns/{cid}/transfer/check")
            return {"done": True, "message": r.get("message") or f"{r.get('usable', 0)} of {r.get('rows', 0)} results "
                                                                  "would be added.", "check": r}
        r = self.call("campaign_transfer", "POST", f"/api/campaigns/{cid}/transfer",
                      {"ids": results, "skip_duplicates": skip_duplicates})
        return {"done": bool(r.get("added")), "message": r.get("message", ""), "added": r.get("added"),
                "import": r.get("batch"), "marked": r.get("marked"), "models": r.get("models")}

    def uncertainty_check(self, filters: dict | None = None, model: str = "gp", estimate_only: bool = False,
                          check: str | None = None) -> dict:
        if check:
            r = self.call("uncertainty_check", "GET", f"/api/campaigns/checks/{_q(check)}")
            return {"done": True, "message": " ".join(r.get("sentences") or []) or "The check.", "check": r}
        body = {"filters": filters or {}, "model": model}
        if estimate_only:
            r = self.call("uncertainty_check", "POST", "/api/campaigns/checks/estimate", body)
            return {"done": not r.get("problem"), "message": r.get("problem") or
                    f"{r['rows']} rows of {r['papers']} papers, about {r['expected_seconds']} s.", **r}
        j = self.call("uncertainty_check", "POST", "/api/campaigns/checks", body)
        return {"done": True, "job": j, "message": f"The check started (job {j['id']}); job_status reads it, then "
                                                   "uncertainty_check with the check id of the job's result."}

    def campaign_delete(self, campaign: str, confirm: str) -> dict:
        r = self.call("campaign_delete", "POST", f"/api/campaigns/{_q(campaign)}/delete", {"confirm": confirm})
        return {"done": True, "message": r.get("message", ""), "moved_to": r.get("moved_to")}

    def guide(self, topic: str = "campaign") -> dict:
        g = GUIDES.get((topic or "").strip().lower())
        if g is None:
            return {"done": False, "message": f"No guide {topic!r}; guides: {', '.join(GUIDES)}."}
        return {"done": True, "topic": topic, **g, "message": g["title"]}

    def meta(self) -> dict | None:
        """/api/meta of the app (level look) for get_workspace_state; None when refused or not answered."""
        try:
            r = self.call("get_workspace_state", "GET", "/api/meta", timeout=2)
        except Exception:                               # noqa: BLE001 - the state says what it has
            return None
        return r if isinstance(r, dict) else None

    def level(self) -> dict | None:
        """The level for get_workspace_state (None when the app does not answer)."""
        try:
            r = self.call("get_workspace_state", "GET", "/api/agent/level", timeout=2)
        except Exception:                               # noqa: BLE001 - not running, or an older app
            return None
        if not isinstance(r, dict) or r.get("level") not in ("off", "look", "steer", "edit", "run"):
            return None                                 # an app of an older version
        return {"level": r["level"], "text": r.get("text", ""),
                "note": "set by the user in the header of every page of the workbench; no tool can change it"}


def _answering(fn):
    """A tool method answers its refusal or error as a dict (Stop), also when called in-process."""
    import functools

    @functools.wraps(fn)
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except Stop as e:
            return e.answer
        except Exception as e:                          # noqa: BLE001 - a tool answers a sentence, never raises
            return {"done": False, "message": f"The tool could not complete: {type(e).__name__}: {e}"[:2000]}
    return wrapped


for _name in LEVEL_OF:
    setattr(AppTools, _name, _answering(getattr(AppTools, _name)))


# ---------------------------------------------------------------------------------------------- MCP wrapping
def register(srv, tools: AppTools, ToolAnnotations, render) -> None:
    """Declare the tools on the MCP server. Each answers JSON (render) with done / refused and a message."""

    def tool(level: str, destructive: bool = False):
        ro = level in ("look", "any")
        ann = ToolAnnotations(read_only_hint=ro, destructive_hint=destructive, idempotent_hint=ro,
                              open_world_hint=False)

        def deco(fn):
            assert LEVEL_OF[fn.__name__] == level, fn.__name__
            return srv.tool(annotations=ann, structured_output=False)(fn)
        return deco

    def run(fn, *a, **kw) -> str:
        return render(fn(*a, **kw))            # the methods answer every refusal and failure as a dict

    Session = Annotated[str | None, Field(description="the session of a page from pages; empty: the page the user "
                                                      "worked in last")]
    Cid = Annotated[str, Field(description="the campaign's id (campaign_list)")]

    @tool("look")
    def pages() -> str:
        """Level look. What the user sees: the pages of the workbench open in the browser (Data, Map, Predict, Your
        data, Active learning), each with its session, what it shows in words and its state (filters, selection,
        open campaign, rows of Predict), which one the user worked in last (the default for the steering tools),
        and the agent level the user set. At level off it says only that the user switched the agent off."""
        return run(tools.pages)

    @tool("steer")
    def open_page(page: Annotated[str, Field(description="data, map, predict, own (Your data) or al (Active "
                                                         "learning)")],
                  state: Annotated[dict | None, Field(description="what the page should show; see set_view")] = None,
                  session: Session = None) -> str:
        """Level steer. Open a page of the workbench in the user's browser tab (the page the user worked in last,
        or `session`) and show a state there. Answers what the page applied (after it loaded), or that no page is
        open. The page shows the user a line with an undo link."""
        return run(tools.open_page, page, state, session)

    @tool("steer")
    def set_view(state: Annotated[dict, Field(description=(
            "data: {filters (spec of the data view: df, facets, text, doi, sid, year, ip, ie, structures), sort, "
            "desc, page (from 1), select (a sample_id: its detail), own (show my samples)}; map: {filters, layout "
            "(umap|pca), color (a property, e.g. IP_median), pick (an InChIKey)}; predict: {rows: [{name, smiles, "
            "material, medium, conc, conc_unit, temperature_C, duration_h, pH, method}], models}; own: {import (an "
            "import's id, null to close)}; al: {campaign (id), section (target, pool, propose, results, map, "
            "check)}"))],
            session: Session = None) -> str:
        """Level steer. Change what the open page shows (it does not change data and runs nothing: rows given to
        Predict are filled in, not predicted). Answers what was applied and refused and the page's state after it;
        the page shows the user a line with an undo link."""
        return run(tools.set_view, state, session)

    @tool("steer")
    def show_note(text: Annotated[str, Field(description="a short note, plain text, at most 500 characters")],
                  session: Session = None) -> str:
        """Level steer. Show the user a note on the open page ("The agent: ..."), which they can dismiss."""
        return run(tools.show_note, text, session)

    @tool("edit")
    def own_preview(columns: Annotated[list[str] | None, Field(description="column names of rows given here")] = None,
                    rows: Annotated[list[list[Any]] | None, Field(description="the rows, one list of cells each "
                                                                              "(at most 20,000)")] = None,
                    path: Annotated[str | None, Field(description="or: the full path of a table file the user "
                                                                  "named (.csv .tsv .txt .xlsx .xlsm .parquet)")] = None,
                    sheet: Annotated[str | None, Field(description="Excel: the sheet")] = None,
                    header_row: Annotated[int | None, Field(description="the row with the column names, from 1; "
                                                                        "empty: found")] = None) -> str:
        """Level edit. Read the user's measurements for "Your data": rows given here, or a table file: a full local
        path, read once and only when the user allows it (the page asks them, with the full path; tell them to look
        at the page; it waits up to a minute) or chose that file to open in a file dialog of the workbench. Answers a token, the columns with the proposed assignment
        to the columns of ExCorr 2.0 (mapping: column of ExCorr 2.0 -> position from 0) and the first rows. Nothing
        is stored; own_check and own_add take the token."""
        return run(tools.own_preview, columns, rows, path, sheet, header_row)

    Token = Annotated[str, Field(description="the token of own_preview")]
    Mapping = Annotated[dict, Field(description="column of ExCorr 2.0 (isomeric_SMILES, IE, IUPAC, BaseMaterial, "
                                                "Alloy, AggressiveComponent, conc_value, conc_unit, ...) -> position "
                                                "of the column, from 0, as own_preview proposed it or corrected")]

    @tool("edit")
    def own_check(token: Token, mapping: Mapping) -> str:
        """Level edit. What adding these rows would do, without writing: rows that can be added, duplicates of
        ExCorr 2.0 or of the user's samples, rows that cannot be used and why, messages of the reading."""
        return run(tools.own_check, token, mapping)

    @tool("edit")
    def own_add(token: Token, mapping: Mapping,
                label: Annotated[str, Field(description="a label of the import")] = "",
                skip_duplicates: Annotated[bool, Field(description="leave out duplicates")] = True) -> str:
        """Level edit. Add the usable rows to the user's samples as one import (marked as added by the agent). The
        models are refitted in the background if the user's samples are used for training."""
        return run(tools.own_add, token, mapping, label, skip_duplicates)

    @tool("look")
    def own_imports() -> str:
        """Level look. The imports of the user's samples (id, label, file, when, how many) and the number of
        samples."""
        return run(tools.own_imports)

    @tool("look")
    def own_rows(import_id: Annotated[str | None, Field(description="an import's id; empty: all")] = None,
                 offset: int = 0, limit: Annotated[int, Field(description="at most 500")] = 50) -> str:
        """Level look. Rows of the user's samples in the columns of ExCorr 2.0."""
        return run(tools.own_rows, import_id, offset, limit)

    @tool("edit", destructive=True)
    def own_remove(import_id: Annotated[str, Field(description="the import's id (own_imports)")]) -> str:
        """Level edit. Remove an import and its samples. Only when the user asked for it."""
        return run(tools.own_remove, import_id)

    @tool("look")
    def models_status() -> str:
        """Level look. The models of the page Predict: which are ready, being prepared or failed, and the training
        settings (ExCorr 2.0 alone or with the user's samples, and their weight)."""
        return run(tools.models_status)

    @tool("edit")
    def set_training(use_own: Annotated[bool | None, Field(description="train with the user's samples")] = None,
                     own_factor: Annotated[float | None, Field(description="weight of one of the user's samples "
                                                                           "against a row of ExCorr 2.0")] = None
                     ) -> str:
        """Level edit. Change the training settings of Predict; the models are refitted in the background."""
        return run(tools.set_training, use_own, own_factor)

    @tool("look")
    def predict(items: Annotated[list[dict], Field(description="rows as on the page Predict: {smiles, material, "
                                                               "medium, conc, conc_unit, temperature_C, duration_h, "
                                                               "pH, method, name}")],
                models: Annotated[list[str] | None, Field(description="compact, lgbm_fp, rf, knn, gp; empty: the "
                                                                      "defaults")] = None) -> str:
        """Level look. Predictions with the models that are ready, with their uncertainty metrics (distance to the
        measured compounds and conditions, near compounds, model spread, the cross-validated error at that
        distance). Starts no preparation: when no model is ready it says so (prepare_models, level run). Present
        predictions as uncertain."""
        return run(tools.predict, items, models)

    @tool("run")
    def prepare_models(models: Annotated[list[str] | None, Field(description="empty: the defaults")] = None) -> str:
        """Level run. Prepare (fit or load) the models of Predict in the background; models_status shows the
        progress."""
        return run(tools.prepare_models, models)

    @tool("look")
    def campaign_list() -> str:
        """Level look. The active-learning campaigns (id, name, goal, rounds, results, open proposals, pool size,
        best result) with the options (goals, strategies, ranking models, settings and their ranges)."""
        return run(tools.campaign_list)

    @tool("edit")
    def campaign_create(name: str,
                        goal: Annotated[str, Field(description="inhibitor (find high IP) or accelerator (low IP)")]
                        = "inhibitor",
                        target: Annotated[dict | None, Field(description="target conditions: material, medium, "
                                                                         "conc, conc_unit, temperature_C, "
                                                                         "duration_h, pH, method")] = None,
                        settings: Annotated[dict | None, Field(description="strategy, k, batch_size, model, weight, "
                                                                           "skip_measured")] = None) -> str:
        """Level edit. Create a campaign (marked as created by the agent). Then: campaign_pool."""
        return run(tools.campaign_create, name, goal, target, settings)

    @tool("look")
    def campaign_get(campaign: Cid) -> str:
        """Level look. A campaign: goal, target, settings, pool, proposals (with their predicted IP and SD, which
        are predictions, never measurements), results, the best so far, what can go to the user's data, the
        agent's entries in its log, its jobs."""
        return run(tools.campaign_get, campaign)

    @tool("edit")
    def campaign_pool(campaign: Cid,
                      source: Annotated[str, Field(description="excorr (every structure of ExCorr 2.0), subset "
                                                               "(with filters), table (rows or path)")] = "excorr",
                      filters: Annotated[dict | None, Field(description="subset: the filter spec of the data "
                                                                        "view")] = None,
                      columns: Annotated[list[str] | None, Field(description="table: column names")] = None,
                      rows: Annotated[list[list[Any]] | None, Field(description="table: rows")] = None,
                      path: Annotated[str | None, Field(description="table: the path of a table file the user "
                                                                    "named")] = None,
                      mapping: Annotated[dict | None, Field(description="table: isomeric_SMILES, IUPAC, CAS -> "
                                                                        "position; empty: as proposed")] = None) -> str:
        """Level edit. Build the pool of candidates of a campaign (replaces the pool before) and mark the candidates
        measured already under the target conditions."""
        return run(tools.campaign_pool, campaign, source, filters, columns, rows, path, mapping)

    @tool("edit")
    def campaign_settings(campaign: Cid, name: str | None = None, goal: str | None = None,
                          target: dict | None = None,
                          settings: Annotated[dict | None, Field(description="strategy (exploration, exploitation, "
                                                                             "balanced), k, batch_size, model (gp, "
                                                                             "compact), weight, skip_measured")]
                          = None) -> str:
        """Level edit. Change the name, goal, target conditions or settings of a campaign (empty: kept)."""
        return run(tools.campaign_settings, campaign, name, goal, target, settings)

    @tool("run")
    def campaign_propose(campaign: Cid) -> str:
        """Level run. Rank the pool and propose the next batch (a background job; answers its id at once). The
        open proposals of earlier rounds count as placeholders with their predicted value inside the ranking only;
        they never become data."""
        return run(tools.campaign_propose, campaign)

    @tool("look")
    def job_status(job: Annotated[str, Field(description="the job's id")]) -> str:
        """Level look. The state and progress of a job (ranking or uncertainty check) and its result."""
        return run(tools.job_status, job)

    @tool("run")
    def job_cancel(job: Annotated[str, Field(description="the job's id")]) -> str:
        """Level run. Stop a running job; nothing of it is stored."""
        return run(tools.job_cancel, job)

    @tool("edit")
    def campaign_result(campaign: Cid,
                        value: Annotated[float, Field(description="the MEASURED value exactly as the user stated it")],
                        scale: Annotated[str, Field(description="IE (percent) or IP")] = "IE",
                        proposal: Annotated[str | None, Field(description="the proposal it belongs to")] = None,
                        smiles: Annotated[str | None, Field(description="or: the structure measured")] = None,
                        name: str | None = None,
                        result: Annotated[str | None, Field(description="to correct a result: its id")] = None) -> str:
        """Level edit. Enter (or, with `result`, correct) a measured result. ONLY a value the user gave you in
        their own words for this measurement: never a predicted value, a value from the data or a guess. The
        campaign's log records that the agent entered it."""
        return run(tools.campaign_result, campaign, value, scale, proposal, smiles, name, result)

    @tool("edit")
    def campaign_not_measured(campaign: Cid, proposal: str,
                              undo: Annotated[bool, Field(description="open it again")] = False) -> str:
        """Level edit. Mark a proposal that will not be measured (it leaves the placeholders), or open it again."""
        return run(tools.campaign_not_measured, campaign, proposal, undo)

    @tool("edit")
    def campaign_transfer(campaign: Cid,
                          check_only: Annotated[bool, Field(description="only show what would be added (level "
                                                                        "look)")] = False,
                          results: Annotated[list[str] | None, Field(description="result ids; empty: all")] = None,
                          skip_duplicates: bool = True) -> str:
        """Level edit (check_only: look). Add the campaign's measured results to the user's samples as one import
        (never placeholders or open proposals), with the duplicate check of Your data."""
        return run(tools.campaign_transfer, campaign, check_only, results, skip_duplicates)

    @tool("run")
    def uncertainty_check(filters: Annotated[dict | None, Field(description="the subset of ExCorr 2.0 (filter spec "
                                                                            "of the data view)")] = None,
                          model: Annotated[str, Field(description="gp or compact")] = "gp",
                          estimate_only: Annotated[bool, Field(description="only rows, papers and time (look)")]
                          = False,
                          check: Annotated[str | None, Field(description="read a finished check by its id "
                                                                         "(look)")] = None) -> str:
        """Level run (estimate_only and check: look). Test on a subset of ExCorr 2.0, held out by paper, how well
        the predicted uncertainty ordered the actual errors. A background job."""
        return run(tools.uncertainty_check, filters, model, estimate_only, check)

    @tool("edit", destructive=True)
    def campaign_delete(campaign: Cid,
                        confirm: Annotated[str, Field(description="the campaign's id again")]) -> str:
        """Level edit. Move a campaign to the trash folder (nothing is deleted for good). Only when the user asked
        for it."""
        return run(tools.campaign_delete, campaign, confirm)

    @tool("any")
    def guide(topic: Annotated[str, Field(description="campaign, own_data or levels")] = "campaign") -> str:
        """Any level, also without the web app. The steps of a campaign (or of adding own data, or the levels)
        with the tool and the level of each step, to lead a user through it."""
        return run(tools.guide, topic)
