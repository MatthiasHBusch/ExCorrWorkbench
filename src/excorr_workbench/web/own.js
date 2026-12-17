/* The page "Your data": a table of own measurements is read by the local server (own.py), its columns are assigned
   to columns of ExCorr 2.0 (chips moved onto the columns of the file: dragging with the pointer, clicking, or the
   keyboard), the server checks the assignment after every change (what would be added, duplicates, hints), and the
   samples are added to the store on this computer only when the button is clicked. Below: the stored batches. */
"use strict";
(function () {
  var esc = EXR.esc;
  var ST = null;            // /own/state: folder, counts, targets, groups
  var TG = {};              // target key -> {key, label, group, description, required}
  var T = null;             // the loaded table: /own/read's answer
  var assign = {};          // target -> column index
  var how = {};             // column index -> "name" | "guess" | "user"
  var why = {};             // column index -> reason of the automatic assignment
  var picked = null;        // the target picked up by a click or the keyboard
  var drag = null;          // {t, id (pointer), x0, y0, ghost, on, over, el}
  var dragEnded = 0;        // time a drag ended: the click the browser sends after it is ignored
  var check = null, checking = false, checkSeq = 0, checkTimer = null;
  var rereadAt = 0;         // time the file was last read again by itself after a 410
  var readError = "";       // the message of the last read that failed
  var batchList = [], openBatch = null, rowsOffset = 0, sureDel = null;
  var PAGE = 50;

  /* EXR.api with the HTTP status on the error (410: the table is no longer in memory) */
  function call(path, body, method) {
    var opt = body === undefined && !method ? {} : {
      method: method || "POST",
      headers: { "Content-Type": "application/json", "X-ExCorr": "1" },
      body: body === undefined ? undefined : JSON.stringify(body)
    };
    return fetch("/api/" + path, opt).then(function (r) {
      return r.text().then(function (t) {
        var j = null;
        try { j = t ? JSON.parse(t) : null; } catch (e) { /* not JSON */ }
        if (!r.ok) {
          var err = new Error((j && j.detail) || r.status + " " + r.statusText);
          err.status = r.status;
          throw err;
        }
        return j;
      });
    });
  }

  function message(text, bad) {
    document.getElementById("msg").innerHTML = text ? '<p class="' + (bad ? "warn" : "small") + '">' + esc(text) +
      "</p>" : "";
  }

  function plural(n, one, many) { return n.toLocaleString("en") + " " + (n === 1 ? one : (many || one + "s")); }

  /* ---------------------------------------------------------------- start */
  EXR.api("meta").then(function (meta) {
    EXR.renderFooter(meta);
    if (!meta.data) {
      document.getElementById("main").innerHTML = '<div id="chooser"></div>';
      EXR.renderDataChooser(document.getElementById("chooser"), meta);
      return;
    }
    return EXR.api("own/state").then(function (st) {
      ST = st;
      st.targets.forEach(function (t) { TG[t.key] = t; });
      renderIntro();
      wire();
      loadBatches();
      agentJoin();                                    // agent (stage 4)
    });
  }).catch(function (e) { message(e.message, true); });

  /* ---- agent (stage 4): what this page shows, and the import an agent opens (agent.js); the agent adds samples
     through the API, never through this page, and nothing here sends a mail ----
     state: {import: the id of the import whose rows are shown, or null} */
  function agentJoin() {
    if (!EXR.agent) return;
    EXR.agent.page({
      state: function () {
        var total = batchList.reduce(function (n, b) { return n + (+b.stored || 0); }, 0);
        var b = batchList.filter(function (x) { return x.id === openBatch; })[0];
        return { state: { import: openBatch },
          words: "Your data: " + total + " samples in " + batchList.length + " imports" +
            (b ? "; the rows of the import " + (b.label || b.id) + " are shown" : "") +
            (T ? "; a table is loaded for adding: " + T.file + " (" + T.rows + " rows)" : "") };
      },
      apply: function (s) {
        var refused = EXR.agent.unknown(s, ["import"]);
        if (!("import" in s)) return { applied: [], refused: refused };
        if (!s.import) {
          openBatch = null;
          document.getElementById("rowsview").innerHTML = "";
          return loadBatches().then(function () { return { applied: ["import"], refused: refused }; });
        }
        return loadBatches().then(function () {
          if (!batchList.some(function (x) { return x.id === s.import; })) {
            return { applied: [], refused: refused.concat(["import: no import " + s.import]) };
          }
          openBatch = s.import; rowsOffset = 0;
          renderBatches(batchList.reduce(function (n, b) { return n + (+b.stored || 0); }, 0));
          showRows();
          var el = document.getElementById("rowsview");
          if (el && el.scrollIntoView) el.scrollIntoView({ block: "start" });
          return { applied: ["import"], refused: refused };
        });
      },
      refresh: function () { loadBatches(); loadTraining(); }
    });
  }
  /* ---- end agent (stage 4) ---- */

  function renderIntro() {
    document.getElementById("intro").innerHTML =
      "<p>Add measurements of your own: load a table (CSV, Excel or parquet), assign its columns to the columns of " +
      "ExCorr 2.0, check what will be added, then add them. The values are read the way the prediction reads a " +
      "query (medium, concentration, material), so that they can be compared with the measured data.</p>" +
      "<p><b>Your samples are stored on this computer only</b>, in the folder " +
      '<span class="mono folder">' + esc(ST.folder) + "</span>. Nothing leaves this computer unless you send the " +
      "mail this page prepares for you (below). They are kept apart " +
      "from ExCorr 2.0 and never written into its data file. " +
      'They also appear in the <a href="index.html">data view</a> and on the <a href="map.html">map</a>, marked as ' +
      "yours (the switch “show my samples” there hides them). " + '<span id="o-train"></span></p>' +   // stage 2
      '<div id="o-kept" class="kept"></div>' +
      "<p>The authors of ExCorr 2.0 would be glad to receive data for a later release. " +
      '<button id="o-send">Send to the authors…</button> prepares a mail to them in your own mail program, with ' +
      "your usable samples attached as an Excel file in the column names of ExCorr 2.0; the page first shows what " +
      "will be attached. You see the mail in your mail program and send it yourself, or close it: the workbench " +
      "sends nothing by itself. One import alone: “send…” in the list below. " +
      '<button id="o-export">Export…</button> writes all samples to a file you choose.</p>';
    document.getElementById("o-export").onclick = exportAll;
    document.getElementById("o-send").onclick = function () { openSend(null); };
    loadOutbox();
    renderKept(ST.kept);
    loadTraining();
  }

  /* copies of store files that could not be read: kept in the folder, never removed silently */
  function renderKept(kept) {
    var el = document.getElementById("o-kept");
    if (!el || !kept) return;
    if (!kept.length) { el.innerHTML = ""; return; }
    el.innerHTML = '<p class="warn">' + (kept.length === 1 ? "A file of your samples could not be read and was " +
      "kept as a copy" : kept.length + " files of your samples could not be read and were kept as copies") +
      " (they are not used; look at them, then remove them yourself) in the folder " +
      '<span class="mono folder">' + esc(ST.folder) + "</span>: " + kept.map(function (k) {
        return '<span class="mono">' + esc(k.name) + "</span> (" + esc(String(k.date || "").replace("T", " ")) + ")";
      }).join(", ") + ".</p>";
  }

  /* ---- stage 2: whether the models of the page Predict use the samples (training set, see training.py) ---- */
  function fitTime(s) { return s >= 90 ? "about " + Math.round(s / 60) + " min" : "about " + s + " s"; }

  /* The state of the training with the two settings, which can be changed here as on the page Predict. */
  function renderTraining(st, err) {
    var t = st.training, el = document.getElementById("o-train");
    if (!t || !el) return;
    var link = '<a href="predict.html">Predict</a>';
    var stored = t.own_in_store != null ? t.own_in_store : (ST ? ST.samples : 0);
    var range = t.factor_range || [1, 50];
    var use = '<label title="Fit the models on ExCorr 2.0 together with your samples"><input type="checkbox" ' +
      'id="o-use"' + (t.use_own ? " checked" : "") + (t.fixed ? " disabled" : "") + "> use my samples for the models</label>";
    var weight = 'each sample counts <input type="number" id="o-weight" class="rownum" min="' + esc(String(range[0])) +
      '" max="' + esc(String(range[1])) + '" step="0.5" value="' + esc(String(t.own_factor)) + '"' +
      (t.use_own && !t.fixed ? "" : " disabled") + ' title="weight of one of your samples relative to one row of ' +
      "ExCorr 2.0 (" + esc(String(range[0])) + " to " + esc(String(range[1])) + ')"> times a row of ExCorr 2.0';
    var text;
    if (!t.use_own) {
      text = stored ? "Your samples are stored, but the models of the page " + link + " do not use them at the moment."
        : "The models of the page " + link + " will not use samples you add.";
    } else if (!stored) {
      text = "When you add samples, the models of the page " + link + " are refitted with them.";
    } else {
      text = "The models of the page " + link + " are fitted on ExCorr 2.0 and your samples (the expected error " +
        "there stays the one of ExCorr 2.0 alone)." +
        (t.ready ? " The models ready now: " + esc(t.ready.label) + "." : "") +
        (t.preparing_id && !t.error ? " A refit with the current samples and settings is running in the background." :
          "");
    }
    if (t.error) {                       // a refit that failed: the earlier models answer; retry as on Predict
      text += ' <span class="warn">' + esc(t.error) + '</span> <a href="#" id="o-retry">Retry</a>';
    }
    el.innerHTML = text + '<span class="train-set">' + use + " · " + weight + "</span>" +
      (err ? ' <span class="warn">' + esc(err) + "</span>" : "");
    var retry = document.getElementById("o-retry");
    if (retry) retry.onclick = function (e) { e.preventDefault(); setTraining({}, st); };
    var u = document.getElementById("o-use"), w = document.getElementById("o-weight");
    if (u) u.onchange = function () { setTraining({ use_own: u.checked }, st); };
    if (w) w.onchange = function () {
      var v = parseFloat(String(w.value).replace(",", "."));
      if (!isFinite(v)) { w.value = t.own_factor; return; }
      if (v !== t.own_factor) setTraining({ own_factor: v }, st);
    };
  }

  function setTraining(body, before) {
    EXR.api("predict/training", body).then(function (st) { renderTraining(st, ""); })
      .catch(function (e) { renderTraining(before, e.message); });
  }

  function loadTraining() {
    return EXR.api("predict/status").then(function (st) { renderTraining(st, ""); })
      .catch(function () { /* the line stays empty */ });
  }

  function refitText(m) {
    if (!m) return "";
    if (!m.use_own) return " The models do not use your samples (switched off on the page Predict).";
    if (m.refitting) return " The models of Predict are being refitted with your samples in the background (" +
      fitTime(m.refit_seconds) + " on a fast PC); until then they answer as before.";
    return " The models of Predict will be fitted with your samples when that page prepares them.";
  }
  /* ---- end stage 2 ---- */

  function wire() {
    document.getElementById("o-load").onclick = function () { load(null); };
    document.getElementById("o-sheet").onchange = function () { readFile(T && T.path, this.value, null); };
    document.getElementById("o-head").onchange = function () {
      var n = parseInt(this.value, 10);
      if (!T || !(n >= 1)) { if (T) this.value = T.header_row; return; }
      if (n !== T.header_row) readFile(T.path, T.sheet, n);
    };
    document.getElementById("o-cancel").onclick = function () { closeMap(""); };
    document.getElementById("o-add").onclick = addNow;
    var tray = document.getElementById("tray");
    tray.addEventListener("click", function (e) {
      if (e.target.closest(".chip")) return;
      if (picked) dropOn("tray");
    });
    tray.addEventListener("keydown", function (e) {
      if (e.target !== tray) return;
      if ((e.key === "Enter" || e.key === " ") && picked) { e.preventDefault(); dropOn("tray"); }
    });
    var tab = document.getElementById("mtab");
    tab.addEventListener("click", function (e) {
      var slot = e.target.closest("th.slot");
      if (!slot || e.target.closest(".chip")) return;
      if (picked) dropOn(+slot.getAttribute("data-col"));
    });
    tab.addEventListener("keydown", function (e) {
      var slot = e.target.closest ? e.target.closest("th.slot") : null;
      if (!slot || e.target !== slot) return;
      if ((e.key === "Enter" || e.key === " ") && picked) { e.preventDefault(); dropOn(+slot.getAttribute("data-col")); }
    });
    var mv = document.getElementById("mapview");
    mv.addEventListener("pointerdown", onDown);
    mv.addEventListener("click", onChipClick);
    mv.addEventListener("keydown", onChipKey);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && (picked || drag)) { cancelDrag(); picked = null; renderMap(); }
    });
    window.addEventListener("blur", function () { if (drag) cancelDrag(); });     // no ghost left behind
  }

  /* ---------------------------------------------------------------- loading a table */
  function load() {
    EXR.chooseFile({ purpose: "table", title: "Choose a table of your measurements (CSV, Excel or parquet)" })
      .then(function (p) { if (p) readFile(p, null, null); })
      .catch(function (e) { message(e.message, true); });
  }

  /* keep: {columns, assign, how} of the table before (read again after a 410): the assignment stays where a
     column of the same name is still there (at the same position first) */
  function readFile(path, sheet, headerRow, keep) {
    if (!path) return Promise.resolve(null);
    message("reading the table…");
    return call("own/read", { path: path, sheet: sheet || null, header_row: headerRow || null }).then(function (r) {
      r.path = path;
      T = r;
      assign = {}; how = {}; why = {}; picked = null; check = null;
      r.columns.forEach(function (c) { why[c.index] = c.reason || ""; });
      if (keep) {
        var used = {};
        Object.keys(keep.assign).forEach(function (t) {
          var j = keep.assign[t], name = keep.columns[j] ? keep.columns[j].name : null, at = null;
          if (name === null) return;
          if (r.columns[j] && r.columns[j].name === name && !used[j]) at = j;
          else r.columns.forEach(function (c) { if (at === null && c.name === name && !used[c.index]) at = c.index; });
          if (at === null) return;
          used[at] = true;
          assign[t] = at;
          how[at] = keep.how[j] || "user";
        });
      } else {
        Object.keys(r.mapping || {}).forEach(function (t) { assign[t] = r.mapping[t]; });
        r.columns.forEach(function (c) { if (c.target) how[c.index] = c.how === "name" ? "name" : "guess"; });
      }
      message("");
      var sb = document.getElementById("o-sheet-box"), sel = document.getElementById("o-sheet");
      sb.hidden = !(r.sheets && r.sheets.length > 1);
      sel.innerHTML = (r.sheets || []).map(function (s) {
        return '<option value="' + esc(s) + '"' + (s === r.sheet ? " selected" : "") + ">" + esc(s) + "</option>";
      }).join("");
      document.getElementById("o-head-box").hidden = r.header_row == null;
      document.getElementById("o-head").value = r.header_row == null ? "" : r.header_row;
      document.getElementById("o-file").textContent = r.file + (r.sheet ? " (sheet " + r.sheet + ")" : "") + ": " +
        plural(r.rows, "row") + ", " + plural(r.columns.length, "column");
      if (!keep) document.getElementById("o-label").value = "";
      document.getElementById("mapview").hidden = false;
      renderBody();
      renderMap();
      scheduleCheck(0);
      return r;
    }).catch(function (e) {
      readError = e.message;
      message(e.message, true);
      if (T) document.getElementById("o-head").value = T.header_row == null ? "" : T.header_row;
      return null;
    });
  }

  /* 410: the table is no longer in memory. The page knows the file: it reads it again by itself (once within a
     short time; a second 410 closes the view) and keeps the assignment where the columns are still there. */
  function reread(err, then) {
    if (!T || !T.path || Date.now() - rereadAt < 5000) { closeMap(); message(err.message, true); return; }
    rereadAt = Date.now();
    var keep = { columns: T.columns, assign: assign, how: how };
    readFile(T.path, T.sheet, T.header_row, keep).then(function (r) {
      if (!r) { var why = readError; closeMap(); message(why, true); return; }   // the file is gone or not chosen
      if (then) message(then);
    });
  }

  function closeMap(text) {
    T = null; check = null; picked = null; assign = {};
    checkSeq++;
    document.getElementById("mapview").hidden = true;
    document.getElementById("o-sheet-box").hidden = true;
    document.getElementById("o-head-box").hidden = true;
    document.getElementById("o-file").textContent = "";
    message(text || "");
  }

  /* ---------------------------------------------------------------- the assignment view */
  function colOf(t) { return assign.hasOwnProperty(t) ? assign[t] : null; }
  function targetAt(j) {
    for (var t in assign) if (assign.hasOwnProperty(t) && assign[t] === j) return t;
    return null;
  }
  function stateOf(j) {
    if (targetAt(j) === null) return "none";
    return how[j] === "guess" ? "guess" : "ok";
  }
  var STATE_TEXT = { ok: "recognised", guess: "guess: please check", none: "not assigned: will be discarded" };

  function chip(t, inSlot) {
    var g = TG[t], j = colOf(t);
    var guess = inSlot && how[j] === "guess";
    return '<span class="chip' + (g.required ? " req" : "") + (picked === t ? " picked" : "") + '" tabindex="0" ' +
      'role="button" data-t="' + esc(t) + '" title="' + esc(g.description + (g.required ? " (required)" : "") +
      (inSlot && why[j] && how[j] !== "user" ? "\nAssigned because " + why[j] : "")) + '" aria-label="' +
      esc(t + " (" + g.label + ")" + (inSlot ? ", assigned" : ", not assigned") + (picked === t ? ", picked up" : "")) + '">' +
      '<span class="key">' + esc(t) + "</span>" +                       // the column name of ExCorr 2.0, as in the release
      (g.label && g.label.toLowerCase() !== t.toLowerCase() ? ' <span class="lab">' + esc(g.label) + "</span>" : "") +
      (guess ? '<button type="button" data-act="ok" title="confirm this guess" aria-label="confirm ' + esc(g.label) +
        '">✓</button>' : "") +
      (inSlot ? '<button type="button" data-act="x" title="back to the unassigned columns" aria-label="unassign ' +
        esc(g.label) + '">×</button>' : "") + "</span>";
  }

  function renderMap() {
    if (!T) return;
    var tray = document.getElementById("tray");
    var groups = ST.groups.map(function (g) {
      var ts = ST.targets.filter(function (t) { return t.group === g.key && colOf(t.key) === null; });
      return ts.length ? '<span class="grp"><b>' + esc(g.label) + "</b>" + ts.map(function (t) {
        return chip(t.key, false);
      }).join("") + "</span>" : "";
    }).join("");
    tray.innerHTML = groups || '<span class="empty">every column of ExCorr 2.0 is assigned</span>';
    var head = '<thead><tr><th class="ln"></th>' + T.columns.map(function (c) {
      var t = targetAt(c.index), st = stateOf(c.index);
      return '<th class="slot st-' + st + '" data-col="' + c.index + '" tabindex="0" aria-label="' +
        esc("column " + (c.name || (c.index + 1)) + ": " + STATE_TEXT[st]) + '">' +
        (t ? chip(t, true) : '<span class="hint">drop here</span>') +
        '<span class="stx">' + esc(STATE_TEXT[st]) + "</span></th>";
    }).join("") + '</tr><tr><th class="ln">row</th>' + T.columns.map(function (c) {
      var st = stateOf(c.index);
      return '<th class="cname st-' + st + '" title="' + esc((c.name || "(no name)") + "\n" + (why[c.index] || "")) +
        '">' + (c.name ? esc(c.name) : '<i class="muted">(no name)</i>') + "</th>";
    }).join("") + "</tr></thead>";
    var tab = document.getElementById("mtab");
    var body = tab.querySelector("tbody");
    tab.innerHTML = head;
    if (body) tab.appendChild(body);
    var assigned = {};
    Object.keys(assign).forEach(function (t) { assigned[assign[t]] = true; });
    Array.prototype.forEach.call(tab.querySelectorAll("tbody tr"), function (tr) {
      Array.prototype.forEach.call(tr.children, function (td, k) {
        if (k > 0) td.className = assigned[k - 1] ? "" : "off";
      });
    });
    if (picked || drag) highlight(true);
  }

  function renderBody() {
    var shown = T.preview.length;
    var rows = T.preview.map(function (r, i) {
      return '<tr><td class="ln">' + esc(T.lines[i]) + "</td>" + r.map(function (v) {
        return '<td title="' + esc(v) + '">' + esc(v) + "</td>";
      }).join("") + "</tr>";
    }).join("");
    var tab = document.getElementById("mtab");
    tab.innerHTML = "<tbody>" + rows + "</tbody>";
    document.getElementById("m-shown").textContent = shown.toLocaleString("en") + " of " +
      plural(T.rows, "row") + " shown" + (T.rows ? "" : ": the file has a header but no rows") + ".";
  }

  /* ---------------------------------------------------------------- moving chips */
  function move(t, dest) {
    var from = colOf(t);
    if (dest === "tray") {
      if (from !== null) { delete assign[t]; delete how[from]; }
    } else {
      if (from === dest) return;
      var other = targetAt(dest);
      if (other) {
        if (from !== null) { assign[other] = from; how[from] = "user"; }      // slot to slot: the two swap
        else delete assign[other];                                            // from the tray: the old one goes back
      } else if (from !== null) {
        delete how[from];
      }
      assign[t] = dest;
      how[dest] = "user";
    }
    picked = null;
    renderMap();
    focusChip(t);
    scheduleCheck();
  }

  function dropOn(dest) { if (picked) move(picked, dest); }

  function focusChip(t) {
    var el = document.querySelector('#mapview .chip[data-t="' + t + '"]');
    if (el) el.focus();
  }

  function highlight(on) {
    Array.prototype.forEach.call(document.querySelectorAll("#mtab th.slot, #tray"), function (el) {
      el.classList.toggle("droppable", !!on);
      if (!on) el.classList.remove("dropover");
    });
  }

  function onChipClick(e) {
    var btn = e.target.closest("button[data-act]");
    var c = e.target.closest(".chip");
    if (!c) return;
    var t = c.getAttribute("data-t"), j = colOf(t);
    e.stopPropagation();
    if (Date.now() - dragEnded < 300) return;
    if (!btn) { clickChip(t); return; }                        // a click without dragging: pick up or drop
    if (btn.getAttribute("data-act") === "x") move(t, "tray");
    else if (j !== null) { how[j] = "user"; renderMap(); focusChip(t); scheduleCheck(); }
  }

  function clickChip(t) {
    var j = colOf(t);
    if (picked === t) { picked = null; renderMap(); focusChip(t); return; }
    if (picked && j !== null) { move(picked, j); return; }    // a chip in a column: the picked chip goes there
    picked = t;
    renderMap();
    focusChip(t);
  }

  function onChipKey(e) {
    var c = e.target;
    if (!c.classList || !c.classList.contains("chip")) return;
    var t = c.getAttribute("data-t");
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); clickChip(t); }
    else if ((e.key === "Delete" || e.key === "Backspace") && colOf(t) !== null) { e.preventDefault(); move(t, "tray"); }
  }

  /* pointer dragging: a ghost follows the pointer; a short press without movement is a click */
  function onDown(e) {
    if (drag) return;                             // a second pointer while one drags: ignored
    if (e.button !== 0 || e.target.closest("button")) return;
    var c = e.target.closest(".chip");
    if (!c) return;
    e.preventDefault();
    drag = { t: c.getAttribute("data-t"), id: e.pointerId, x0: e.clientX, y0: e.clientY, ghost: null, on: false,
      over: null, el: c };
    try { c.setPointerCapture(e.pointerId); } catch (err) { /* the pointer is gone already */ }
    c.addEventListener("lostpointercapture", onLost);
    document.addEventListener("pointermove", onMove);
    document.addEventListener("pointerup", onUp);
    document.addEventListener("pointercancel", onCancel);
  }

  function onCancel(e) { if (drag && e.pointerId === drag.id) cancelDrag(); }
  function onLost(e) { if (drag && e.pointerId === drag.id) cancelDrag(); }     // capture lost without a pointerup

  function targetUnder(x, y) {
    var el = document.elementFromPoint(x, y);
    if (!el) return null;
    var slot = el.closest("#mtab th.slot");
    if (slot) return slot;
    return el.closest("#tray");
  }

  function onMove(e) {
    if (!drag || e.pointerId !== drag.id) return;
    if (!drag.on) {
      if (Math.abs(e.clientX - drag.x0) + Math.abs(e.clientY - drag.y0) < 6) return;
      drag.on = true;
      var g = drag.el.cloneNode(true);
      g.classList.add("ghost");
      g.removeAttribute("tabindex");
      document.body.appendChild(g);
      drag.ghost = g;
      document.body.classList.add("dragging");
      highlight(true);
    }
    drag.ghost.style.left = (e.clientX + 8) + "px";
    drag.ghost.style.top = (e.clientY + 8) + "px";
    var over = targetUnder(e.clientX, e.clientY);
    if (over !== drag.over) {
      if (drag.over) drag.over.classList.remove("dropover");
      if (over) over.classList.add("dropover");
      drag.over = over;
    }
  }

  function onUp(e) {
    if (!drag || e.pointerId !== drag.id) return;
    var d = drag;
    var over = d.on ? targetUnder(e.clientX, e.clientY) : null;
    cancelDrag();
    if (d.on) dragEnded = Date.now();
    if (!d.on || !over) return;                   // no movement: the click event that follows picks the chip up
    if (over.id === "tray") move(d.t, "tray");
    else move(d.t, +over.getAttribute("data-col"));
  }

  function cancelDrag() {
    document.removeEventListener("pointermove", onMove);
    document.removeEventListener("pointerup", onUp);
    document.removeEventListener("pointercancel", onCancel);
    if (drag && drag.el) {
      drag.el.removeEventListener("lostpointercapture", onLost);
      try { if (drag.el.hasPointerCapture && drag.el.hasPointerCapture(drag.id)) drag.el.releasePointerCapture(drag.id); }
      catch (err) { /* released already */ }
    }
    if (drag && drag.ghost && drag.ghost.parentNode) drag.ghost.parentNode.removeChild(drag.ghost);
    document.body.classList.remove("dragging");
    drag = null;
    highlight(!!picked);
  }

  /* ---------------------------------------------------------------- the check */
  function scheduleCheck(delay) {
    if (!T) return;
    checkSeq++;
    checking = true;
    updateButton();
    renderWarn();
    clearTimeout(checkTimer);
    checkTimer = setTimeout(runCheck, delay == null ? 400 : delay);
  }

  function runCheck() {
    if (!T) return;
    var seq = ++checkSeq;
    call("own/check", { token: T.token, mapping: assign }).then(function (r) {
      if (seq !== checkSeq) return;                 // a newer change is on its way
      check = r; checking = false;
      renderWarn(); updateButton();
    }).catch(function (e) {
      if (seq !== checkSeq) return;
      checking = false;
      if (e.status === 410) { reread(e, ""); return; }
      check = { error: e.message };
      renderWarn(); updateButton();
    });
  }

  function skipDup() {
    var cb = document.getElementById("o-skip");
    return cb ? cb.checked : true;
  }

  function nToAdd() {
    if (!check || check.error || !check.ready) return 0;
    return skipDup() ? check.add_skipping : check.add_keeping;
  }

  function updateButton() {
    var b = document.getElementById("o-add");
    var n = nToAdd();
    b.disabled = checking || n <= 0;
    b.textContent = checking ? "Checking…" : "Add " + plural(n, "sample");
  }

  function rowList(rows, count) {
    if (!rows || !rows.length) return "";
    return ' <span class="rows">(row' + (rows.length > 1 ? "s " : " ") + esc(rows.join(", ")) +
      (count > rows.length ? " …" : "") + ")</span>";
  }

  function matchText(kind, m) {
    if (!m) return "";
    if (kind === "file") return "row " + m.row + " of the file (IE " + EXR.fmtEff(m.IE, "IE") + ")";
    if (kind === "own") return "your sample " + m.own_id + (m.IE != null ? " (IE " + EXR.fmtEff(m.IE, "IE") + ")" : "");
    return "ExCorr 2.0 " + m.sample_id + (m.IE != null ? " (IE " + EXR.fmtEff(m.IE, "IE") + ")" : "");
  }

  function dupList(block, title) {
    var where = { file: "inside the file", own: "in your samples", release: "in ExCorr 2.0" };
    var parts = ["file", "own", "release"].filter(function (k) { return block[k] && block[k].count; });
    if (!parts.length) return "";
    return "<li>" + title + "<ul>" + parts.map(function (k) {
      var b = block[k];
      return "<li>" + plural(b.count, "row") + " " + where[k] + ": " + b.examples.slice(0, 5).map(function (x) {
        return "row " + esc(x.row) + " = " + esc(matchText(k, x.match));
      }).join("; ") + (b.count > 5 ? " …" : "") + "</li>";
    }).join("") + "</ul></li>";
  }

  function renderWarn() {
    var box = document.getElementById("warn");
    if (!T) { box.innerHTML = ""; return; }
    var keepSkip = skipDup();
    if (!check) { box.className = "warnbox"; box.innerHTML = '<p class="busy">checking…</p>'; return; }
    if (check.error) { box.className = "warnbox stop"; box.innerHTML = '<p class="warn">' + esc(check.error) + "</p>"; return; }
    var c = check, out = [];
    var busy = checking ? '<p class="busy">checking the new assignment…</p>' : "";
    if (!c.ready) {
      box.className = "warnbox stop";
      box.innerHTML = busy + "<h3>Nothing can be added yet</h3><p>Assign " + esc(c.missing.join(" and ")) +
        ": every sample needs a structure and a value.</p>" + discardedText(c);
      return;
    }
    var ndup = (c.duplicates.file.count + c.duplicates.own.count + c.duplicates.release.count);
    var n = keepSkip ? c.add_skipping : c.add_keeping;
    out.push("<h3>" + (n ? plural(n, "sample") + " will be added" : "No sample would be added") + " (of " +
      plural(c.rows, "row") + " in the file)</h3>");
    var li = [];
    if (c.refused.count) {
      li.push("<li>" + plural(c.refused.count, "row") + " cannot be added:<ul>" + c.refused.by_reason.map(function (g) {
        return "<li>" + esc(g.reason) + ": " + plural(g.count, "row") + rowList(g.rows, g.count) + "</li>";
      }).join("") + "</ul></li>");
    }
    li.push(discardedItem(c));
    if (ndup) {
      li.push(dupList(c.duplicates, plural(ndup, "duplicate") + " (same experiment, same value" +
        (keepSkip ? "; skipped" : "; added anyway") + "):"));
    }
    var nrep = c.repeats.file.count + c.repeats.own.count + c.repeats.release.count;
    if (nrep) li.push(dupList(c.repeats, plural(nrep, "repeat") + " under the same conditions with another value " +
      "(added: a new measurement):"));
    var probs = c.messages.filter(function (m) { return m.kind === "problem"; });
    var notes = c.messages.filter(function (m) { return m.kind !== "problem"; });
    if (probs.length) {
      li.push("<li>Values that could not be used for some rows (the sample is added without them):<ul>" +
        probs.map(function (m) { return "<li>" + esc(m.text) + ": " + plural(m.count, "row") + rowList(m.rows, m.count) + "</li>"; }).join("") +
        "</ul></li>");
    }
    if (c.hints.length) li.push("<li>Please check:<ul>" + c.hints.map(function (h) { return "<li>" + esc(h) + "</li>"; }).join("") + "</ul></li>");
    if (c.notes.length || notes.length) {
      li.push('<li class="small muted">How values were read:<ul>' + c.notes.concat(notes.map(function (m) {
        return m.text + " (" + plural(m.count, "row") + ")";
      })).map(function (t) { return "<li>" + esc(t) + "</li>"; }).join("") +
        (c.message_groups > c.messages.length ? "<li>… and " + (c.message_groups - c.messages.length) + " more</li>" : "") +
        "</ul></li>");
    }
    out.push("<ul>" + li.join("") + "</ul>");
    out.push('<p><label><input type="checkbox" id="o-skip"' + (keepSkip ? " checked" : "") + "> skip duplicates</label> " +
      '<span class="small muted" title="' + esc(c.rule) + '">what counts as a duplicate?</span></p>');
    box.className = "warnbox" + (n ? (li.join("").length ? "" : " ok") : " stop");
    box.innerHTML = busy + out.join("");
    document.getElementById("o-skip").onchange = function () { renderWarn(); updateButton(); };
  }

  function discardedItem(c) {
    if (!c.discarded_columns.length) return "";
    return "<li>" + plural(c.discarded_columns.length, "column") + " of the file will be discarded (not assigned): " +
      c.discarded_columns.map(function (d) { return "<b>" + esc(d.name || "(column " + (d.index + 1) + ", no name)") + "</b>"; })
        .join(", ") + "</li>";
  }

  function discardedText(c) {
    var t = discardedItem(c);
    return t ? "<ul>" + t + "</ul>" : "";
  }

  /* ---------------------------------------------------------------- adding */
  function addNow() {
    if (!T || checking || nToAdd() <= 0) return;
    var b = document.getElementById("o-add");
    b.disabled = true;
    b.textContent = "Adding…";
    call("own/add", { token: T.token, mapping: assign, skip_duplicates: skipDup(),
      label: document.getElementById("o-label").value }).then(function (r) {
      closeMap(r.message + (r.batch ? " Stored as " + (r.batch.label || r.batch.id) + "." : "") + refitText(r.models));
      loadBatches();
      loadTraining();
    }).catch(function (e) {
      if (e.status === 410) {
        reread(e, "The table was no longer in memory and was read again from the file: nothing was added. Check " +
          "the assignment and click the button again.");
        return;
      }
      message(e.message, true);
      updateButton();
    });
  }

  /* ---------------------------------------------------------------- the stored samples */
  function loadBatches() {
    return EXR.api("own/batches").then(function (r) {
      batchList = r.batches || [];
      renderBatches(r.samples || 0);
      renderKept(r.kept);
      if (openBatch && !batchList.some(function (b) { return b.id === openBatch; })) {
        openBatch = null;
        document.getElementById("rowsview").innerHTML = "";
      }
    }).catch(function (e) { document.getElementById("batches").innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }

  function renderBatches(total) {
    var el = document.getElementById("batches");
    if (!batchList.length) {
      el.innerHTML = '<p class="small muted">No samples yet.</p>';
      return;
    }
    el.innerHTML = '<table class="plain batches"><thead><tr><th>label</th><th>file</th><th>added</th>' +
      '<th class="num">samples</th><th></th></tr></thead><tbody>' + batchList.map(function (b) {
        var skipped = b.skipped ? " (" + [b.skipped.duplicates ? b.skipped.duplicates + " duplicates skipped" : "",
          b.skipped.refused ? b.skipped.refused + " rows not usable" : ""].filter(Boolean).join(", ") + ")" : "";
        return "<tr><td>" + esc(b.label) + (b.by === "agent" || b.by_agent ? ' <span class="badge-agent" title="' +   // agent (stage 4)
          esc(b.note || "added by an agent") + '">agent</span>' : "") + "</td><td>" + esc(b.file || "") + (b.sheet ? " (" + esc(b.sheet) + ")" : "") +
          "</td><td class=\"nowrap\">" + esc(String(b.added_at || "").replace("T", " ").slice(0, 16)) + "</td>" +
          '<td class="num" title="' + esc("rows in the file: " + (b.rows_in_file != null ? b.rows_in_file : "?") + skipped) +
          '">' + esc(b.stored) + "</td><td class=\"nowrap\">" +
          '<button data-show="' + esc(b.id) + '">' + (openBatch === b.id ? "hide" : "show") + "</button> " +
          '<button data-send="' + esc(b.id) + '" title="prepare a mail to the authors with the samples of this ' +
          'import">send…</button> ' +
          '<button data-del="' + esc(b.id) + '"' + (sureDel === b.id ? ' class="sure"' : "") + ">" +
          (sureDel === b.id ? "Remove " + esc(b.stored) + " samples?" : "remove") + "</button></td></tr>";
      }).join("") + "</tbody></table>" +
      '<p class="small muted">' + plural(total, "sample") + " in " + plural(batchList.length, "batch", "batches") +
      ".</p>";
    Array.prototype.forEach.call(el.querySelectorAll("button[data-show]"), function (btn) {
      btn.onclick = function () {
        var id = btn.getAttribute("data-show");
        if (openBatch === id) { openBatch = null; document.getElementById("rowsview").innerHTML = ""; renderBatches(total); return; }
        openBatch = id; rowsOffset = 0;
        renderBatches(total);
        showRows();
      };
    });
    Array.prototype.forEach.call(el.querySelectorAll("button[data-send]"), function (btn) {
      btn.onclick = function () { openSend([btn.getAttribute("data-send")]); };
    });
    Array.prototype.forEach.call(el.querySelectorAll("button[data-del]"), function (btn) {
      btn.onclick = function () {
        var id = btn.getAttribute("data-del");
        if (sureDel !== id) { sureDel = id; renderBatches(total); return; }       // asks once
        sureDel = null;
        call("own/batches/" + encodeURIComponent(id), undefined, "DELETE").then(function (r) {
          message("Removed " + plural(r.removed, "sample") + "." + refitText(r.models));
          loadBatches();
          loadTraining();
        }).catch(function (e) { message(e.message, true); });
      };
    });
  }

  var COLS = [["row", "row"], ["IUPAC", "name"], ["isomeric_SMILES", "SMILES"], ["BaseMaterial", "metal"],
    ["Alloy", "alloy"], ["AggressiveComponent", "medium"], ["conc", "conc."], ["conc_mM", "conc. mM"],
    ["Temperatue_Celsius", "T °C"], ["duration_h", "time h"], ["pH", "pH"], ["Method", "method"],
    ["IP", "IP (IE)"], ["DOI", "DOI"], ["Year", "year"], ["locator", "locator"], ["messages", "read as"]];

  function cellOf(r, k) {
    if (k === "IP") return r.IP == null ? "" : '<span title="' + esc(EXR.SCALES.IP.title) + '">' + EXR.fmtEff(r.IP, "IP") +
      "</span> (" + EXR.fmtEff(r.IE, "IE") + ")";
    if (k === "conc") return esc(((r.conc_value || "") + " " + (r.conc_unit || "")).trim());
    if (k === "DOI") return EXR.doiLink(r.DOI);
    var v = r[k];
    if (typeof v === "number") return esc(EXR.fmt(v));
    return esc(v == null ? "" : v);
  }

  function showRows() {
    var id = openBatch;
    EXR.api("own/rows?batch=" + encodeURIComponent(id) + "&offset=" + rowsOffset + "&limit=" + PAGE).then(function (r) {
      if (openBatch !== id) return;
      var b = batchList.filter(function (x) { return x.id === id; })[0] || {};
      var el = document.getElementById("rowsview");
      var last = Math.min(r.offset + r.rows.length, r.total);
      el.className = "rowsview";
      el.innerHTML = "<h3>" + esc(b.label || id) + "</h3>" +
        '<div class="mwrap"><table class="mtab"><thead><tr>' + COLS.map(function (c) {
          return '<th class="cname">' + esc(c[1]) + "</th>";
        }).join("") + "</tr></thead><tbody>" + r.rows.map(function (row) {
          return "<tr>" + COLS.map(function (c) {
            var raw = c[0] === "IP" || c[0] === "conc" ? "" : (row[c[0]] == null ? "" : String(row[c[0]]));
            return '<td title="' + esc(raw) + '">' + cellOf(row, c[0]) + "</td>";
          }).join("") + "</tr>";
        }).join("") + "</tbody></table></div>" +
        '<p class="pager small">' + (r.total ? (r.offset + 1) + "–" + last + " of " + r.total : "no rows") +
        ' <button id="r-prev"' + (r.offset > 0 ? "" : " disabled") + '>previous</button> <button id="r-next"' +
        (last < r.total ? "" : " disabled") + ">next</button></p>";
      document.getElementById("r-prev").onclick = function () { rowsOffset = Math.max(0, rowsOffset - PAGE); showRows(); };
      document.getElementById("r-next").onclick = function () { rowsOffset += PAGE; showRows(); };
    }).catch(function (e) { message(e.message, true); });
  }

  /* ---------------------------------------------------------------- sending to the authors */
  /* SEND: /own/send/prepare's answer shown in the panel, with SEND.state "idle" | "opening" | "opened" and
     SEND.attempted (an open of its file was started: the panel never deletes that file) */
  var SEND = null;
  var sendBusy = false;     // state "opening": Cancel, the switch and the text are locked

  function openSend(batchIds) {
    prepareSend(batchIds, false, null);
  }

  /* keep: {subject, body} the user wrote (kept when the attachment is written again) */
  function prepareSend(batchIds, anonymous, keep) {
    if (sendBusy) return;
    var old = SEND;
    var box = document.getElementById("sendview");
    box.hidden = false;
    box.innerHTML = '<p class="busy small muted">writing the file for the mail…</p>';
    call("own/send/prepare", { batches: batchIds, anonymous: !!anonymous }).then(function (r) {
      if (old && !old.attempted && old.file !== r.file) dropFile(old.file);
      r.batchIds = batchIds;
      r.state = "idle";
      r.attempted = false;
      SEND = r;
      renderSend(keep);
      renderOutbox(r.outbox, r.folder);
      box.scrollIntoView({ block: "nearest" });
    }).catch(function (e) {
      box.innerHTML = '<p class="warn">' + esc(e.message) + '</p><p><button id="s-cancel">Close</button></p>';
      document.getElementById("s-cancel").onclick = closeSend;
    });
  }

  function renderSend(keep) {
    var r = SEND, box = document.getElementById("sendview");
    var left = r.left_out.length ? " " + plural(r.selected - r.samples, "sample") + " left out: " +
      r.left_out.map(function (x) { return esc(x.reason) + " (" + esc(x.count) + ")"; }).join(", ") +
      " (only samples with a readable structure and a finite value are attached)." : "";
    if (r.above_100) {
      left += " " + plural(r.above_100, "attached value") + " above 100 %: " +
        (r.above_100 > 1 ? "they go" : "it goes") + " along as stored; the models here do not train on " +
        (r.above_100 > 1 ? "them" : "it") + ".";
    }
    box.innerHTML = "<h2>Send to the authors" + (r.batches ? ": one import" : ": all your samples") + "</h2>" +
      "<p>To: <b>" + esc(r.to_name) + "</b> &lt;" + esc(r.to) + "&gt;</p>" +
      "<p>Attached: " + '<span class="mono">' + esc(r.file) + "</span> with " + plural(r.samples, "sample") +
      (r.selected !== r.samples ? " of " + esc(r.selected) : "") + "." + left + ' The file is in the folder ' +
      '<span class="mono folder">' + esc(r.folder) + "</span>.</p>" +
      '<p class="small">The columns carry the names of ExCorr 2.0. Along with the values go: ' + esc(r.bookkeeping) +
      ". The folders of your original files are not included." + (r.anonymous ? " Left out as you chose: " +
      (r.anonymous_text ? esc(r.anonymous_text.emptied) + ". Kept: " + esc(r.anonymous_text.kept) :
        "the columns " + esc((r.emptied || []).join(", ")) + " are empty") + "." : "") +
      " The first rows:</p>" +
      '<div class="mwrap"><table class="mtab"><thead><tr>' + r.columns.map(function (c) {
        return '<th class="cname">' + esc(c) + "</th>";
      }).join("") + "</tr></thead><tbody>" + r.rows.map(function (row) {
        return "<tr>" + row.map(function (v) {
          var t = v == null ? "" : String(v);
          return '<td title="' + esc(t) + '">' + esc(t) + "</td>";
        }).join("") + "</tr>";
      }).join("") + "</tbody></table></div>" +
      '<p><label><input type="checkbox" id="s-anon"' + (r.anonymous ? " checked" : "") + "> leave out the labels " +
      "and file names of my imports (" + esc(r.anonymous_text ? r.anonymous_text.emptied + " are left out; " +
      r.anonymous_text.kept + " stay" : "the columns " + (r.emptied || []).join(", ") + " stay empty") +
      ")</label></p>" +
      '<label class="block small" for="s-subject">Subject</label><input type="text" id="s-subject" class="subject" ' +
      'maxlength="200">' +
      '<label class="block small" for="s-body">Text of the mail (fill in the lines; you can change it here and in ' +
      "your mail program)</label>" + '<textarea id="s-body" rows="13" maxlength="20000"></textarea>' +
      '<p class="small muted">The button opens the mail in your mail program, with the file attached where the ' +
      "mail program allows it. Nothing is sent until you send it there.</p>" +
      '<p class="actions"><button id="s-open" class="primary">Open the mail in my mail program</button> ' +
      '<button id="s-cancel">' + (r.state === "opened" ? "Close" : "Cancel") + "</button></p>" +
      '<div id="s-result" aria-live="polite"></div>';
    if (r.state === "opened") document.getElementById("s-open").disabled = true;
    document.getElementById("s-subject").value = keep ? keep.subject : r.subject;
    document.getElementById("s-body").value = keep ? keep.body : r.body;
    document.getElementById("s-anon").onchange = function () {
      if (SEND.state !== "idle") { this.checked = SEND.anonymous; return; }
      prepareSend(SEND.batchIds, this.checked, { subject: document.getElementById("s-subject").value,
        body: document.getElementById("s-body").value });
    };
    document.getElementById("s-open").onclick = function (e) { e.preventDefault(); openMail(false); };
    document.getElementById("s-cancel").onclick = closeSend;
  }

  /* while an open runs, nothing in the panel can change or delete the file */
  function setSendBusy(on) {
    sendBusy = on;
    ["s-open", "s-cancel", "s-anon", "s-subject", "s-body"].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.disabled = on;
    });
  }

  /* again (true only from the "open it again" link after a success): a second draft only when asked for */
  function openMail(again) {
    if (!SEND || SEND.state === "opening" || (SEND.state === "opened" && again !== true)) return;
    var out = document.getElementById("s-result");
    SEND.state = "opening";
    SEND.attempted = true;                                     // from now on the file is never deleted by the panel
    setSendBusy(true);
    out.innerHTML = '<p class="busy small muted">opening your mail program…</p>';
    call("own/send/open", { file: SEND.file, subject: document.getElementById("s-subject").value,
      body: document.getElementById("s-body").value }).then(function (r) {
      if (r.method === "none") {                               // opening is switched off: nothing was opened
        SEND.state = "idle";
        setSendBusy(false);
        out.innerHTML = '<p class="warn">' + esc(r.message) + "</p>";
        loadOutbox();
        return;
      }
      SEND.state = "opened";
      setSendBusy(false);
      document.getElementById("s-open").disabled = true;      // one draft per click; "open it again" for another
      document.getElementById("s-cancel").textContent = "Close";
      out.innerHTML = '<p class="small"><b>The mail was opened in your mail program.</b> ' +
        '<a href="#" id="s-again">open it again</a></p>' +
        '<p class="' + (r.attached ? "small" : "warn") + '">' + esc(r.message) + "</p>" +
        (r.attached ? "" : '<p class="small">The file: <span class="mono">' + esc(r.folder) + "</span>" +
          '<span class="mono">' + esc(sepOf(r.folder) + r.file) + "</span></p>");
      document.getElementById("s-again").onclick = function (e) { e.preventDefault(); openMail(true); };
      loadOutbox();
    }).catch(function (e) {
      if (SEND) SEND.state = "idle";                          // back to idle: every control unlocked, file kept
      setSendBusy(false);
      out.innerHTML = '<p class="warn">' + esc(e.message) + "</p>";
      loadOutbox();
    });
  }

  function sepOf(folder) { return String(folder).indexOf("\\") >= 0 ? "\\" : "/"; }

  function closeSend() {
    if (sendBusy) return;
    if (SEND && !SEND.attempted) dropFile(SEND.file);           // never tried in a mail: not kept
    SEND = null;
    var box = document.getElementById("sendview");
    box.hidden = true;
    box.innerHTML = "";
  }

  function dropFile(name) {
    return call("own/outbox/" + encodeURIComponent(name), undefined, "DELETE").then(function (r) {
      renderOutbox(r.files, r.folder);
    }).catch(function () { /* stays in the list */ });
  }

  function loadOutbox() {
    return EXR.api("own/outbox").then(function (r) { renderOutbox(r.files, r.folder, r.keep); })
      .catch(function () { /* the list stays as it is */ });
  }

  function renderOutbox(list, folder, keep) {
    var el = document.getElementById("outbox");
    if (!el) return;
    if (!list || !list.length) { el.innerHTML = ""; return; }
    el.innerHTML = "<h3>Files prepared for mails</h3>" + '<p class="small muted">In the folder <span class="mono">' +
      esc(folder) + "</span>; the " + esc(keep || 20) + " newest are kept.</p>" +
      '<table class="plain"><thead><tr><th>file</th><th>written</th><th class="num">size</th><th></th></tr></thead><tbody>' +
      list.map(function (f) {
        return '<tr><td class="mono">' + esc(f.name) + '</td><td class="nowrap">' +
          esc(String(f.date || "").replace("T", " ")) + '</td><td class="num">' +
          esc(Math.max(1, Math.round(f.bytes / 1024)) + " kB") + '</td><td><button data-drop="' + esc(f.name) +
          '">delete</button></td></tr>';
      }).join("") + "</tbody></table>";
    Array.prototype.forEach.call(el.querySelectorAll("button[data-drop]"), function (btn) {
      btn.onclick = function () {
        var name = btn.getAttribute("data-drop");
        if (SEND && SEND.file === name) {
          if (sendBusy) return;                                 // an open of this file is on its way
          SEND.attempted = true;                                // the panel's file: not deleted twice
        }
        dropFile(name);
      };
    });
  }

  function exportAll() {
    EXR.chooseFile({ kind: "save", purpose: "export", title: "Export your samples", initialfile: "excorr_own_samples.csv" })
      .then(function (p) {
        if (!p) return null;
        return call("own/export", { path: p }).then(function (r) { message("Exported to " + r.path + "."); });
      }).catch(function (e) { message(e.message, true); });
  }
})();
