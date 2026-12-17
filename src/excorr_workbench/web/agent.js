/* The agent beside the user (stage 4; agent.py on the server): the control "Agent: <level>" in the header of every
   page, with the menu of the levels and the activity list behind it; the page's session with the server (what the
   page shows, published about once a second, and the agent's commands taken in the answer); the agent's notes and
   the line "The agent changed the view … Undo".
   A page joins with EXR.agent.page({state, apply, refresh}) once it can show a state:
     state()      -> {state: {...}, words: "what is on screen, in words"}; the state is in the form apply takes
     apply(s)     -> shows the state s; returns {applied: [...], refused: [...]} or a Promise of it
     refresh()    -> optional: load again what the agent may have changed (its samples, campaigns)
   Every command is checked here again against the level this page shows. Nothing of the agent is ever put into the
   page as HTML: notes and texts are plain text (textContent or EXR.esc).
   What the page does BECAUSE of an agent command is done as the agent: while it handles a command (and a little
   after, for the requests its answers cause) and after a navigation the agent caused, until the user's first own
   pointer or key input, every request of the page to /api/ carries the agent header, so the server's level decides
   (e.g. Predict, opened by an agent at level steer, does not start preparing its models: that needs run). A request
   the server refuses then is shown in the agent's line, not as an error of the page. */
"use strict";
(function () {
  var esc = EXR.esc;
  var LEVELS = ["off", "look", "steer", "edit", "run"];
  var FILE = location.pathname.split("/").pop() || "index.html";
  var PAGE = { "index.html": "data", "map.html": "map", "predict.html": "predict", "own.html": "own", "al.html": "al" }[FILE] || "";
  var SID_KEY = "exr.agent.sid", PENDING_KEY = "exr.agent.pending", BACK_KEY = "exr.agent.back", SEEN_KEY = "exr.agent.seen";
  var A = { level: null, levels: [], hooks: null, queue: [], busy: false, edits: null, used: 0, open: false,
    seq: 0, lastAt: null, entries: [], arrived: false, until: 0, delay: 1000, connect: null, copied: "" };
  var NOTES_MAX = 5;

  /* ---------------------------------------------------------------- requests on the agent's behalf */
  function asAgent() { return A.arrived || Date.now() < A.until; }
  function onBehalf(ms) { A.until = Math.max(A.until, Date.now() + ms); }
  function userActs(e) {                               // the user's own input ends acting on the agent's behalf
    if (!e.isTrusted) return;
    A.arrived = false;
    A.until = 0;
    A.used = Date.now();
  }
  var realFetch = window.fetch.bind(window);
  window.fetch = function (url, opt) {
    var u = typeof url === "string" ? url : (url && url.url) || "";
    if (!asAgent() || !/^\/api\//.test(u) || /^\/api\/agent\//.test(u)) return realFetch(url, opt);
    var h = {}, given = (opt && opt.headers) || {};
    if (typeof given.forEach === "function" && !Array.isArray(given)) given.forEach(function (v, k) { h[k] = v; });
    else Object.keys(given).forEach(function (k) { h[k] = given[k]; });
    h["X-ExCorr-Agent"] = "1";
    h["X-ExCorr-Agent-Tool"] = "the page, for the agent";
    return realFetch(url, Object.assign({}, opt || {}, { headers: h })).then(function (r) {
      if (r.status !== 403) return r;
      return r.clone().json().then(function (j) {
        var d = j && j.detail;
        if (!d || !d.refused) return r;
        showChange("asked the page for something it may not do: not started: " + (d.what || "a request") +
          (d.needs && d.needs !== "never" ? " needs the level " + d.needs : " is not open to agents"), null);
        return new Promise(function () { /* not done: the page waits for the user */ });
      }, function () { return r; });
    });
  };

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
      '" title="What an agent (an MCP client such as Claude Desktop or CTXAgent) may do in the workbench, how to ' +
      'connect one, and what it did">' +
      (recent ? '<span class="agentdot" title="an agent called in the last two minutes"></span>' : "") +
      "Agent: " + esc(A.level || "…") + (fresh && !A.open ? ' <span class="agentbadge">' + fresh + "</span>" : "") + "</button>";
    if (A.open) {
      h += '<div class="agentpanel" role="dialog" aria-label="Agent"><h4>What an agent may do in the workbench</h4>' +
        A.levels.map(function (l) {
          return '<label class="agentlevel"><input type="radio" name="agent-level" value="' + esc(l.key) + '"' +
            (l.key === A.level ? " checked" : "") + "> <b>" + esc(l.key) + "</b> " + esc(l.text) + "</label>";
        }).join("") +
        '<p class="small muted">Only you set the level, here; it holds for every page. It is a rule for agents that ' +
        "work through the workbench's MCP server (Claude Desktop, CTXAgent or another MCP client). A program on " +
        "this computer that calls the workbench directly acts as you; the level does not limit such programs.</p>" +
        connectHtml() +
        '<h4>Activity <a href="#" id="agent-clear" class="small">clear</a></h4><div class="agentlist">' +
        (A.entries.length ? A.entries.map(function (e) {
          return '<div class="agententry ' + esc(String(e.outcome).replace(/[^a-z]/g, "")) + '"><span class="muted">' +
            esc(String(e.at).slice(11)) + "</span> <b>" + esc(e.tool || "request") + "</b> " +
            '<span class="agentoutcome">' + esc(e.outcome) + "</span><br>" + esc(e.text) + "</div>";
        }).join("") : '<p class="small muted">No agent call since the workbench started (or since the list was ' +
          "cleared).</p>") + "</div></div>";
    }
    box.innerHTML = h;
    if (EXR.headPad) EXR.headPad();                   // the control can wrap the header to a second line
    document.getElementById("agent-btn").onclick = function () {
      A.open = !A.open;
      render();
      if (A.open) { loadActivity(); loadConnect(); }
    };
    Array.prototype.forEach.call(box.querySelectorAll('input[name="agent-level"]'), function (r) {
      r.onchange = function () {
        EXR.api("agent/level", { level: r.value }).then(function (l) { A.level = l.level; render(); })
          .catch(function (err) { alert(err.message); render(); });
      };
    });
    var copy = document.getElementById("agent-copy"), copyJson = document.getElementById("agent-copy-json");
    if (copy) copy.onclick = function () { copyText(A.connect.line, "Copied."); };
    if (copyJson) copyJson.onclick = function (e) {
      e.preventDefault();
      copyText(A.connect.json, "Copied as JSON.");
    };
    var clear = document.getElementById("agent-clear");
    if (clear) clear.onclick = function (e) {
      e.preventDefault();
      EXR.api("agent/activity/clear", {}).then(function () { A.entries = []; render(); });
    };
  }
  /* how an MCP client starts the workbench's MCP server (agent.mcp_command on the server): the command line, a
     button that copies it, and the same as an entry of Claude Desktop's configuration file */
  function connectHtml() {
    var c = A.connect;
    var h = "<h4>Connect an agent</h4>";
    if (!c) return h + '<p class="small muted">Loading…</p>';
    if (c.failed) return h + '<p class="small muted">The command could not be read (see the page "Working with the ' +
      'agent" of the documentation).</p>';
    h += '<p class="small muted">An MCP client (' + (c.clients || []).map(function (x) {
      return '<a href="' + esc(x.url) + '" target="_blank" rel="noopener noreferrer">' + esc(x.name) + "</a>";
    }).join(", ") + (c.clients && c.clients.length ? ", or another one" : "an agent") + ") starts the workbench's " +
      "MCP server with this command. Give it to the client as the server's command, then restart or connect it " +
      "there.</p>" +
      '<div class="agentcmd mono" id="agent-cmd">' + esc(c.line) + "</div>" +
      '<div class="agentcopy"><button type="button" id="agent-copy">Copy to clipboard</button> ' +
      '<a href="#" id="agent-copy-json" class="small" title="the same server as an entry for the file ' +
      'claude_desktop_config.json of Claude Desktop">copy as JSON for Claude Desktop</a> ' +
      '<span class="small agentcopied" aria-live="polite">' + esc(A.copied) + "</span></div>";
    var env = c.env || {}, keys = Object.keys(env);
    if (keys.length) h += '<p class="small muted">Beside the command, the client must set ' +
      (keys.length === 1 ? "this environment variable" : "these environment variables") + " for this workbench: " +
      keys.map(function (k) { return esc(k) + ' = <span class="mono">' + esc(env[k]) + "</span>"; }).join(", ") +
      " (the JSON holds " + (keys.length === 1 ? "it" : "them") + ").</p>";
    return h;
  }
  function loadConnect() {
    if (A.connect && !A.connect.failed) return;
    EXR.api("agent/connect").then(function (r) { A.connect = r; }, function () { A.connect = { failed: true }; })
      .then(render);
  }
  function said(text) {                                // only the message changes: focus and a selection stay
    function put() {
      var el = document.querySelector("#agent-ctl .agentcopied");
      if (el) el.textContent = A.copied;
    }
    A.copied = text;
    put();
    setTimeout(function () { if (A.copied === text) { A.copied = ""; put(); } }, 4000);
  }
  function copyText(text, done) {
    function byHand() {                                // no clipboard access: an old way, then the user's own copy
      var t = document.createElement("textarea"), ok = false;
      t.value = text;
      t.setAttribute("readonly", "");
      t.style.position = "fixed";
      t.style.opacity = "0";
      document.body.appendChild(t);
      t.select();
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(t);
      if (ok) { said(done); return; }
      said("Not copied: select the command and press Ctrl+C.");
      var el = document.getElementById("agent-cmd");
      if (el && window.getSelection) {
        var r = document.createRange();
        r.selectNodeContents(el);
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(r);
      }
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { said(done); }, byHand);
    } else byHand();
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
      var all = document.createElement("button");
      all.type = "button";
      all.className = "agentall";
      all.textContent = "dismiss all";
      all.onclick = function () {
        Array.prototype.forEach.call(a.querySelectorAll(".agentnote, .agentline"), function (d) { d.parentNode.removeChild(d); });
        tidy();
      };
      a.appendChild(all);
      document.body.appendChild(a);
    }
    return a;
  }
  function tidy() {
    var a = document.getElementById("agent-area");
    if (a) a.querySelector(".agentall").hidden = a.querySelectorAll(".agentnote, .agentline, .agentask").length < 2;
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
    x.onclick = function () { if (d.parentNode) d.parentNode.removeChild(d); tidy(); };
    d.appendChild(x);
    area().appendChild(d);
    tidy();
    return d;
  }
  function showNote(text) {                            // at most NOTES_MAX; the oldest goes; returns how many went
    var notes = area().querySelectorAll(".agentnote"), gone = 0;
    for (var i = 0; i <= notes.length - NOTES_MAX; i++) { notes[i].parentNode.removeChild(notes[i]); gone++; }
    box("agentnote", "The agent:", text);
    return gone;
  }
  /* the agent asks to read a file: only the user's own click on this page's button answers (event.isTrusted). The
     question is shown until c.until (set when the poll brought it: the server sends the seconds left of its own wait,
     less a margin), so a page that took it late shows it for a shorter time, never longer than the server waits. */
  function showAsk(c) {
    var left = (c.until || Date.now() + 60000) - Date.now() - 1000;
    if (left <= 0) return;                             // too late to ask: the server refuses without an answer
    var d = document.createElement("div"), done = false;
    d.className = "agentask";
    var head = document.createElement("b");
    head.textContent = "The agent wants to read this file once:";
    var path = document.createElement("div");
    path.className = "mono agentpath";
    path.textContent = String(c.path || "");
    d.appendChild(head);
    d.appendChild(path);
    function expired() {
      box("agentline", "The question has expired:", "the agent's request to read " + String(c.path || "the file") +
        " was refused without your answer; the file was not read.");
    }
    function finish(allowed, message) {
      if (done) return;
      done = true;
      if (d.parentNode) d.parentNode.removeChild(d);
      tidy();
      if (Date.now() >= c.until) { expired(); return; }
      var lowered = allowed && rank(A.level) < rank(c.needs);
      if (lowered) {                                   // the level was lowered while the question was open
        allowed = false;
        box("agentline", "Not allowed:", "the agent level is now \"" + A.level + "\"; reading a file needs \"" +
          c.needs + "\". The file was not read.");
      }
      answer(c, !lowered, lowered ? "Refused by the page: it shows the agent level \"" + A.level + "\"; reading a " +
        "file needs \"" + c.needs + "\"." : message, allowed ? ["allowed once"] : [],
        allowed ? [] : [lowered ? "the level" : "refused"], { allowed: allowed }).then(function (r) {
        if (r && r.taken === false && !lowered) expired();    // the server stopped waiting before the click came
      });
    }
    [["Allow once", true], ["Refuse", false]].forEach(function (b) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = b[0];
      btn.onclick = function (e) {
        if (!e || !e.isTrusted) return;                // a script's click is no answer of the user
        finish(b[1], b[1] ? "The user allowed reading the file once." : "The user refused.");
      };
      d.appendChild(btn);
    });
    area().appendChild(d);
    tidy();
    setTimeout(function () {
      if (done) return;
      done = true;
      if (d.parentNode) d.parentNode.removeChild(d);
      tidy();
    }, left);
  }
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
        onBehalf(5000);                                // loading again what the agent changed: on its behalf
        try { A.hooks.refresh(); } catch (e) { /* the page loads again when the user acts */ }
      }
      A.edits = r.edits;
      (r.commands || []).forEach(function (c) {
        if (c.expires != null) c.until = Date.now() + Number(c.expires) * 1000;   // seconds left, from the server
        A.queue.push(c);
      });
      flush();
      A.delay = 1000;
    }).catch(function () {                             // the server may be stopped: ask less often, up to 30 s
      A.delay = Math.min(30000, A.delay < 2000 ? 2000 : A.delay * 2);
    }).then(function () { setTimeout(poll, document.hidden ? Math.max(A.delay, 5000) : A.delay); });
  }
  function answer(c, done, message, applied, refused, extra) {
    var st = current();
    return EXR.api("agent/sessions/result", Object.assign({ cid: c.cid, done: !!done, message: message || "",
      applied: applied || [], refused: refused || [], page: PAGE, state: st.state, words: st.words }, extra || {}))
      .catch(function () { /* the agent hears nothing */ });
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
    onBehalf(10000);                                   // the page's requests for this command: as the agent
    function fin() { A.busy = false; onBehalf(2000); flush(); }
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
      var gone = showNote(c.text);
      return answer(c, true, "The note is shown." + (gone ? " " + gone + " earlier note" + (gone === 1 ? " was" : "s were") +
        " removed (at most " + NOTES_MAX + " are shown)." : ""), ["note"]);
    }
    if (c.kind === "ask") {
      showAsk(c);                                      // answered by the user's click, or not at all
      return Promise.resolve();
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
    A.arrived = true;                                  // this page was opened by the agent: its requests are the agent's
    A.queue.push({ kind: "arrived", cid: pending.cid, state: pending.state, needs: pending.needs, say: pending.say,
      back: pending.back });
  }
  ["pointerdown", "mousedown", "keydown"].forEach(function (ev) {
    document.addEventListener(ev, userActs, true);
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
