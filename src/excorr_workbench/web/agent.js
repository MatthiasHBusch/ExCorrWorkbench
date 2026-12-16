/* The agent beside the user (stage 4; agent.py on the server): the control "Agent: <level>" in the header of every
   page, with the menu of the levels and the activity list behind it; the page's session with the server (what the
   page shows, published about once a second, and the agent's commands taken in the answer); the agent's notes and
   the line "The agent changed the view … Undo".
   A page joins with EXR.agent.page({state, apply, refresh}) once it can show a state:
     state()      -> {state: {...}, words: "what is on screen, in words"}; the state is in the form apply takes
     apply(s)     -> shows the state s; returns {applied: [...], refused: [...]} or a Promise of it
     refresh()    -> optional: load again what the agent may have changed (its samples, campaigns)
   Every command is checked here again against the level this page shows. Nothing of the agent is ever put into the
   page as HTML: notes and texts are plain text (textContent or EXR.esc). */
"use strict";
(function () {
  var esc = EXR.esc;
  var LEVELS = ["off", "look", "steer", "edit", "run"];
  var FILE = location.pathname.split("/").pop() || "index.html";
  var PAGE = { "index.html": "data", "map.html": "map", "predict.html": "predict", "own.html": "own", "al.html": "al" }[FILE] || "";
  var SID_KEY = "exr.agent.sid", PENDING_KEY = "exr.agent.pending", BACK_KEY = "exr.agent.back", SEEN_KEY = "exr.agent.seen";
  var A = { level: null, levels: [], hooks: null, queue: [], busy: false, edits: null, used: 0, open: false,
    seq: 0, lastAt: null, entries: [] };

  function rank(l) { return LEVELS.indexOf(l); }
  function ss(k, v) {
    try {
      if (v === undefined) return JSON.parse(sessionStorage.getItem(k) || "null");
      if (v === null) sessionStorage.removeItem(k); else sessionStorage.setItem(k, JSON.stringify(v));
    } catch (e) { /* storage off */ }
    return null;
  }
  function wait(ms) { return new Promise(function (ok) { setTimeout(ok, ms); }); }

  EXR.agent = {
    page: function (hooks) {
      A.hooks = hooks;
      var back = ss(BACK_KEY);                    // "Undo" of an agent's open: the state the user had on this page
      if (back && back.page === PAGE) {
        ss(BACK_KEY, null);
        try { hooks.apply(back.state || {}); } catch (e) { /* the page shows what it can */ }
      }
      flush();
    },
    level: function () { return A.level; },
    /* the keys of a state this page does not know, as the refused part of apply's answer */
    unknown: function (state, known) {
      return Object.keys(state || {}).filter(function (k) { return known.indexOf(k) < 0; }).map(function (k) {
        return k + ": not on this page";
      });
    }
  };

  /* ---------------------------------------------------------------- the control in the header */
  function control() {
    var head = document.querySelector("header.top");
    if (!head) return null;
    var box = document.getElementById("agent-ctl");
    if (!box) {
      box = document.createElement("span");
      box.id = "agent-ctl";
      box.className = "agentctl";
      head.appendChild(box);
      document.addEventListener("mousedown", function (e) {
        if (A.open && !box.contains(e.target)) { A.open = false; render(); }
      });
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape" && A.open) { A.open = false; render(); }
      });
    }
    return box;
  }
  function seen() { return ss(SEEN_KEY) || 0; }
  function render() {
    var box = control();
    if (!box) return;
    var fresh = Math.max(0, A.seq - seen());
    var recent = A.lastAt && Date.now() / 1000 - A.lastAt < 120;
    var h = '<button type="button" id="agent-btn" aria-haspopup="true" aria-expanded="' + (A.open ? "true" : "false") +
      '" title="What an agent (Claude Desktop) may do in the workbench, and what it did">' +
      (recent ? '<span class="agentdot" title="an agent called in the last two minutes"></span>' : "") +
      "Agent: " + esc(A.level || "…") + (fresh && !A.open ? ' <span class="agentbadge">' + fresh + "</span>" : "") + "</button>";
    if (A.open) {
      h += '<div class="agentpanel" role="dialog" aria-label="Agent"><h4>What an agent may do in the workbench</h4>' +
        A.levels.map(function (l) {
          return '<label class="agentlevel"><input type="radio" name="agent-level" value="' + esc(l.key) + '"' +
            (l.key === A.level ? " checked" : "") + "> <b>" + esc(l.key) + "</b> " + esc(l.text) + "</label>";
        }).join("") +
        '<p class="small muted">Only you set the level, here; it holds for every page. It is a rule for agents that ' +
        "work through the workbench's MCP server (Claude Desktop). A program on this computer that calls the " +
        "workbench directly acts as you; the level does not limit such programs.</p>" +
        '<h4>Activity <a href="#" id="agent-clear" class="small">clear</a></h4><div class="agentlist">' +
        (A.entries.length ? A.entries.map(function (e) {
          return '<div class="agententry ' + esc(String(e.outcome).replace(/[^a-z]/g, "")) + '"><span class="muted">' +
            esc(String(e.at).slice(11)) + "</span> <b>" + esc(e.tool || "request") + "</b> " +
            '<span class="agentoutcome">' + esc(e.outcome) + "</span><br>" + esc(e.text) + "</div>";
        }).join("") : '<p class="small muted">No agent call since the workbench started (or since the list was ' +
          "cleared).</p>") + "</div></div>";
    }
    box.innerHTML = h;
    document.getElementById("agent-btn").onclick = function () {
      A.open = !A.open;
      render();
      if (A.open) loadActivity();
    };
    Array.prototype.forEach.call(box.querySelectorAll('input[name="agent-level"]'), function (r) {
      r.onchange = function () {
        EXR.api("agent/level", { level: r.value }).then(function (l) { A.level = l.level; render(); })
          .catch(function (err) { alert(err.message); render(); });
      };
    });
    var clear = document.getElementById("agent-clear");
    if (clear) clear.onclick = function (e) {
      e.preventDefault();
      EXR.api("agent/activity/clear", {}).then(function () { A.entries = []; render(); });
    };
  }
  function loadActivity() {
    return EXR.api("agent/activity").then(function (r) {
      A.entries = r.entries || [];
      A.seq = r.seq;
      ss(SEEN_KEY, r.seq);
      render();
    }).catch(function () { /* the server may be stopped */ });
  }

  /* ---------------------------------------------------------------- notes and the line of a change */
  function area() {
    var a = document.getElementById("agent-area");
    if (!a) {
      a = document.createElement("div");
      a.id = "agent-area";
      a.className = "agentarea";
      a.setAttribute("aria-live", "polite");
      document.body.appendChild(a);
    }
    return a;
  }
  function box(cls, label, text, link, onLink) {
    var d = document.createElement("div");
    d.className = cls;
    var b = document.createElement("b");
    b.textContent = label;
    var t = document.createElement("span");
    t.textContent = " " + text;
    d.appendChild(b);
    d.appendChild(t);
    if (link) {
      var a = document.createElement("a");
      a.href = "#";
      a.textContent = link;
      a.onclick = function (e) { e.preventDefault(); onLink(); if (d.parentNode) d.parentNode.removeChild(d); };
      d.appendChild(document.createTextNode(" · "));
      d.appendChild(a);
    }
    var x = document.createElement("button");
    x.type = "button";
    x.className = "agentx";
    x.setAttribute("aria-label", "dismiss");
    x.textContent = "×";
    x.onclick = function () { if (d.parentNode) d.parentNode.removeChild(d); };
    d.appendChild(x);
    area().appendChild(d);
    return d;
  }
  function showNote(text) { box("agentnote", "The agent:", text); }
  function showChange(say, undo) {
    var old = document.querySelectorAll("#agent-area .agentline");
    Array.prototype.forEach.call(old, function (o) { o.parentNode.removeChild(o); });   // one line: the last change
    box("agentline", "The agent", say + ".", undo ? "Undo" : null, undo);
  }

  /* ---------------------------------------------------------------- the session */
  function current() {
    if (!A.hooks) return { state: null, words: "the page is loading" };
    try {
      var s = A.hooks.state() || {};
      return { state: s.state || {}, words: String(s.words || "") };
    } catch (e) { return { state: null, words: "the page cannot say what it shows (" + e.message + ")" }; }
  }
  function poll() {
    var st = current();
    EXR.api("agent/sessions/poll", { sid: ss(SID_KEY), page: PAGE, title: document.title, state: st.state, words: st.words,
      focused: document.hasFocus(), visible: !document.hidden, used: A.used || null }).then(function (r) {
      ss(SID_KEY, r.sid);
      var redraw = r.level !== A.level || (r.activity && (r.activity.seq !== A.seq || r.activity.last_at !== A.lastAt));
      A.level = r.level;
      if (r.activity) { A.seq = r.activity.seq; A.lastAt = r.activity.last_at; }
      if (redraw) { if (A.open) loadActivity(); else render(); }
      if (A.edits !== null && r.edits !== A.edits && A.hooks && A.hooks.refresh) {
        try { A.hooks.refresh(); } catch (e) { /* the page loads again when the user acts */ }
      }
      A.edits = r.edits;
      (r.commands || []).forEach(function (c) { A.queue.push(c); });
      flush();
    }).catch(function () { /* the server may be stopped: ask again */ }).then(function () { setTimeout(poll, 1000); });
  }
  function answer(c, done, message, applied, refused) {
    var st = current();
    return EXR.api("agent/sessions/result", { cid: c.cid, done: !!done, message: message || "", applied: applied || [],
      refused: refused || [], page: PAGE, state: st.state, words: st.words }).catch(function () { /* the agent hears nothing */ });
  }

  /* ---------------------------------------------------------------- commands */
  function flush() {
    if (A.busy || !A.queue.length || A.level === null) return;
    var c = A.queue[0];
    if (c.kind !== "note" && !A.hooks) {                 // the page is still loading: wait up to 8 s
      c.since = c.since || Date.now();
      if (Date.now() - c.since < 8000) { setTimeout(flush, 300); return; }
      A.queue.shift();
      answer(c, false, "The page is not ready (it is still loading, or it has no data file).");
      flush();
      return;
    }
    A.queue.shift();
    A.busy = true;
    function fin() { A.busy = false; flush(); }
    run(c).then(fin, function (e) { answer(c, false, "The page could not apply it: " + e.message).then(fin); });
  }
  function run(c) {
    if (rank(A.level) < rank(c.needs)) {
      return answer(c, false, "Refused by the page: it shows the agent level \"" + A.level + "\"; this needs \"" +
        c.needs + "\". Only the user changes the level.", [], ["the level"]);
    }
    if (c.kind === "arrived") {                          // opened by the agent from another page: apply, answer
      return show(c.state || {}, c.say, c.back).then(function (res) {
        return answer(c, true, "Opened.", ["page"].concat(res.applied), res.refused);
      });
    }
    if (c.kind === "note") {
      showNote(c.text);
      return answer(c, true, "The note is shown.", ["note"]);
    }
    if (c.kind === "open" && c.page !== PAGE) {
      var before = current();
      ss(PENDING_KEY, { cid: c.cid, state: c.state || {}, needs: c.needs, say: c.say,
        back: { file: FILE, page: PAGE, state: before.state } });
      location.href = c.file;
      return new Promise(function () { /* the page goes; the new page answers */ });
    }
    return show(c.state || {}, c.say, null).then(function (res) {
      var ok = res.applied.length > 0 || !res.refused.length;
      return answer(c, ok, ok ? "Shown." : "Nothing could be applied.", res.applied, res.refused);
    });
  }
  /* apply a state with the line and its undo; back: the page and state to return to (an open from another page) */
  function show(state, say, back) {
    var before = current();
    var empty = !state || !Object.keys(state).length;
    var p = empty ? Promise.resolve({ applied: [], refused: [] }) : Promise.resolve(A.hooks.apply(state));
    return p.then(function (res) {
      res = res || {};
      res = { applied: res.applied || [], refused: res.refused || [] };
      var undo = back ? function () {
        ss(BACK_KEY, { page: back.page, state: back.state });
        location.href = back.file;
      } : function () { A.hooks.apply(before.state || {}); };
      showChange(say + (res.refused.length ? " (not applied: " + res.refused.join("; ") + ")" : ""), undo);
      return settle().then(function () { return res; });
    });
  }
  /* wait until what the page shows stops changing (its queries answered), at most 5 s */
  function settle() {
    var t0 = Date.now(), last = null, same = 0;
    function step() {
      var w = current().words;
      same = w === last ? same + 1 : 0;
      last = w;
      if ((same >= 2 && Date.now() - t0 >= 750) || Date.now() - t0 > 5000) return Promise.resolve();
      return wait(250).then(step);
    }
    return step();
  }

  /* an open by the agent from another page: this page answers once it is ready */
  var pending = ss(PENDING_KEY);
  if (pending) {
    ss(PENDING_KEY, null);
    A.queue.push({ kind: "arrived", cid: pending.cid, state: pending.state, needs: pending.needs, say: pending.say,
      back: pending.back });
  }
  ["mousedown", "keydown"].forEach(function (ev) {
    document.addEventListener(ev, function () { A.used = Date.now(); }, true);
  });
  EXR.api("agent/level").then(function (l) {
    A.levels = l.levels || [];
    if (A.level === null) A.level = l.level;
    render();
    flush();
  }).catch(function () { /* an older server: no agent */ });
  render();
  poll();
})();
