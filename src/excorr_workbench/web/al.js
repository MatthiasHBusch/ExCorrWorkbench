/* The page "Active learning": campaigns of the local server (campaigns.py). A campaign has a goal, target conditions,
   a pool of candidates, settings and its history; every change is saved by the server at once (no save button).
   Ranking and the uncertainty check run as background jobs with progress. Values in IP with IE in brackets. */
"use strict";
(function () {
  var esc = EXR.esc;
  var LIST = null;            // /campaigns: campaigns, options, folder
  var C = null;               // the open campaign (its view)
  var OPTS = null, OWNALLOYS = [], FACETS = null;
  var poolOff = 0, POOLN = 50, poolTable = null, resTable = null;
  var jobTimer = null, targetTimer = null, readSeq = 0;
  var sureDel = false, mapData = null, mapTimer = null, mapHover = null;
  var ROUND_COLOURS = ["#4c78a8", "#f58518", "#72b7b2", "#b279a2", "#9d755d", "#eeca3b"];
  var LATER = "#8a8f96";      // rounds after the sixth share it; the hover names the round
  var MAPC = { excorr: "#c4c7cc", tested: "#4c78a8", batch: "#f58518", pool: "#72b7b2", ink: "#1f2328" };
  var LABELS = { material: "material", medium: "medium", conc: "conc.", conc_unit: "unit", temperature_C: "T °C",
    duration_h: "time h", pH: "pH", method: "method" };
  var PLACE = { material: "mild steel", medium: "1 M HCl", conc: "1", conc_unit: "mM", temperature_C: "30",
    duration_h: "24", pH: "", method: "weight loss" };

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
        if (!r.ok) { var err = new Error((j && j.detail) || r.status + " " + r.statusText); err.status = r.status; throw err; }
        return j;
      });
    });
  }
  function message(text, bad) {
    document.getElementById("msg").innerHTML = text ? '<p class="' + (bad ? "warn" : "small") + '">' + esc(text) + "</p>" : "";
  }
  function plural(n, one, many) { return Number(n).toLocaleString("en") + " " + (n === 1 ? one : (many || one + "s")); }
  function ipie(ip) { return ip == null ? "" : EXR.fmtEff(ip, "IP") + " (" + esc(EXR.ieText(ip)) + ")"; }
  function num(x, d) { return x == null ? "" : (+x).toFixed(d == null ? 2 : d); }
  function secs(s) { return s >= 90 ? "about " + Math.round(s / 60) + " min" : "about " + Math.round(s) + " s"; }
  function base() { return "campaigns/" + encodeURIComponent(C.id); }
  function timeOf(iso) { return String(iso || "").replace("T", " ").slice(0, 19); }

  /* ---------------------------------------------------------------- start */
  EXR.api("meta").then(function (meta) {
    EXR.renderFooter(meta);
    if (!meta.data) {
      document.getElementById("main").innerHTML = '<div id="chooser"></div>';
      EXR.renderDataChooser(document.getElementById("chooser"), meta);
      return null;
    }
    EXR.api("predict/options").then(function (o) { OPTS = o; renderLists(); }).catch(function () { /* lists stay empty */ });
    EXR.api("predict/materials").then(function (r) { OWNALLOYS = r.materials || []; renderLists(); }).catch(function () {});
    EXR.api("query", { filters: {}, size: 1 }).then(function (r) { FACETS = r.facets; renderCheck(); }).catch(function () {});
    return loadList().then(function () {
      var last = EXR.store.get("exr.al.open", null);
      var ids = LIST.campaigns.map(function (c) { return c.id; });
      if (last && ids.indexOf(last) >= 0) openCampaign(last);
      else if (ids.length) openCampaign(ids[0]);
      renderCheck();
    });
  }).catch(function (e) { message(e.message, true); });

  function loadList() {
    return EXR.api("campaigns").then(function (l) { LIST = l; renderIntro(); renderBar(); });
  }

  function renderIntro() {
    document.getElementById("intro").innerHTML =
      "<p>A campaign searches a pool of candidate structures for good inhibitors (or accelerators) under one set of " +
      "target conditions. In each round a model ranks the pool and proposes a small batch to measure; you enter " +
      "the measured values, and they go into the training of the ranking model for the next round.</p>" +
      "<p>Everything is saved on this computer after every change, in the folder <span class=\"mono folder\">" +
      esc(LIST.folder) + "</span>; campaigns are kept apart from ExCorr 2.0 and from your samples (the button " +
      "<i>Add the measured results to my data</i> copies them into your samples when you want).</p>" +
      "<p>Predictions for new compounds are uncertain, and so is the uncertainty itself: the " +
      '<a href="#check-h">uncertainty check</a> below tests on ExCorr 2.0 how well the predicted uncertainty ' +
      "ordered the actual errors.</p>";
  }

  /* ---------------------------------------------------------------- the campaign bar */
  function renderBar() {
    var el = document.getElementById("campbar");
    var opts = LIST.campaigns.map(function (c) {
      return '<option value="' + esc(c.id) + '"' + (C && C.id === c.id ? " selected" : "") + ">" + esc(c.name) + " (" +
        plural(c.rounds, "round") + ", " + plural(c.results, "result") + ")</option>";
    }).join("");
    el.innerHTML = (LIST.campaigns.length ? '<label class="small">campaign <select id="cb-sel">' + opts + "</select></label>" : "") +
      ' <input type="text" id="cb-name" maxlength="120" placeholder="name of a new campaign"> ' +
      '<select id="cb-goal" aria-label="goal">' + Object.keys(LIST.options.goals).map(function (g) {
        return '<option value="' + esc(g) + '">' + esc(LIST.options.goals[g]) + "</option>";
      }).join("") + '</select> <button id="cb-new">New campaign</button>' +
      '<span class="grow"></span><span class="saved" id="cb-saved">' + (C ? "saved " + esc(timeOf(C.updated_at)) : "") +
      "</span>" + (C ? ' <button id="cb-del"' + (sureDel ? ' class="sure"' : "") + ">" +
        (sureDel ? "Move " + esc(C.name) + " to the trash?" : "Delete campaign") + "</button>" : "") +
      (LIST.damaged.length ? '<div class="warnbox stop" style="width:100%">' + LIST.damaged.map(function (d) {
        return "<p>" + esc(d.error) + (d.restorable ? ' <button data-restore="' + esc(d.id) + '">Restore the state ' +
          "before the last change</button>" : "") + "</p>";
      }).join("") + "</div>" : "");
    var sel = document.getElementById("cb-sel");
    if (sel) sel.onchange = function () { openCampaign(sel.value); };
    document.getElementById("cb-new").onclick = function () {
      var name = document.getElementById("cb-name").value.trim();
      if (!name) { message("Give the new campaign a name.", true); return; }
      call("campaigns", { name: name, goal: document.getElementById("cb-goal").value }).then(function (c) {
        return loadList().then(function () { openCampaign(c.id); message("Campaign created. Give the target conditions, then build the pool."); });
      }).catch(function (e) { message(e.message, true); });
    };
    var del = document.getElementById("cb-del");
    if (del) del.onclick = function () {
      if (!sureDel) { sureDel = true; renderBar(); return; }          // asks once
      sureDel = false;
      call(base() + "/delete", { confirm: C.id }).then(function (r) {
        C = null; document.getElementById("camp").hidden = true;
        message(r.message);
        return loadList();
      }).catch(function (e) { message(e.message, true); });
    };
    Array.prototype.forEach.call(el.querySelectorAll("[data-restore]"), function (b) {
      b.onclick = function () {
        call("campaigns/" + encodeURIComponent(b.dataset.restore) + "/restore", {}).then(function (c) {
          return loadList().then(function () { openCampaign(c.id); });
        }).catch(function (e) { message(e.message, true); });
      };
    });
  }

  function openCampaign(id) {
    sureDel = false;
    return EXR.api("campaigns/" + encodeURIComponent(id)).then(function (c) {
      C = c; poolOff = 0; mapData = null;
      EXR.store.set("exr.al.open", id);
      document.getElementById("camp").hidden = false;
      renderBar(); renderTarget(); renderPool(); renderPropose(); renderResults(); renderMap(); loadMap();
      var run = (c.jobs || []).filter(function (j) { return j.state === "running"; })[0];
      if (run) watchJob(run, "propose-job");
    }).catch(function (e) { message(e.message, true); });
  }

  /* the answer of a change: the campaign as saved now */
  function took(c, text) {
    if (c && c.id) C = c;
    else if (c && c.campaign) C = c.campaign;
    document.getElementById("cb-saved").textContent = "saved " + timeOf(C.updated_at);
    if (text) message(text);
  }

  function refreshAll() {
    renderBar(); renderTarget(); renderPool(); renderPropose(); renderResults(); loadMap();
  }

  /* ---------------------------------------------------------------- goal and target conditions */
  function datalist(id, list) {
    return '<datalist id="' + id + '">' + list.map(function (o) {
      return '<option value="' + esc(o[0]) + '"' + (o[1] ? ' label="' + esc(o[1]) + '"' : "") + ">";
    }).join("") + "</datalist>";
  }
  function renderLists() {
    var o = OPTS || {}, h = [];
    var mats = OWNALLOYS.map(function (m) { return [m.name, "your alloy · " + m.metal]; })
      .concat((o.metals || []).map(function (m) { return [m.value, "metal, no alloy given"]; }))
      .concat((o.alloys || []).slice(0, 300).map(function (a) { return [a.value, a.metal]; }));
    h.push(datalist("al-material", mats));
    h.push(datalist("al-medium", (o.media_examples || []).concat(o.media || []).map(function (m) { return [m.value, ""]; })));
    h.push(datalist("al-conc_unit", (o.units || []).map(function (u) { return [u, ""]; })));
    h.push(datalist("al-method", (o.methods || []).map(function (m) { return [m.value, ""]; })));
    document.getElementById("dls").innerHTML = h.join("");
  }

  function renderTarget() {
    var t = C.target || {}, o = LIST.options;
    var el = document.getElementById("target");
    el.innerHTML = '<div class="panel"><p><label class="small">goal <select id="t-goal">' + Object.keys(o.goals).map(function (g) {
      return '<option value="' + esc(g) + '"' + (C.goal === g ? " selected" : "") + ">" + esc(o.goals[g]) + "</option>";
    }).join("") + '</select></label> <label class="small">name <input type="text" id="t-name" maxlength="120" value="' +
      esc(C.name) + '"></label></p>' +
      '<p class="small muted">The conditions of the measurements you plan, as on the page Predict: every candidate is ' +
      "ranked under them, and a candidate counts as measured already when ExCorr 2.0 or your samples hold it under " +
      "the same conditions (same compound, base metal, medium and its strength, concentration, temperature, time and " +
      "method; a field left empty matches only rows that lack it too).</p>" +
      '<div class="fields">' + o.target_fields.map(function (k) {
        var list = { material: 1, medium: 1, conc_unit: 1, method: 1 }[k] ? ' list="al-' + k + '"' : "";
        return "<label>" + esc(LABELS[k]) + '<input type="text" data-t="' + esc(k) + '" value="' + esc(t[k] || "") + '"' +
          list + ' placeholder="' + esc(PLACE[k]) + '"></label>';
      }).join("") + '</div><div class="readas" id="t-readas"></div></div>';
    Array.prototype.forEach.call(el.querySelectorAll("input[data-t]"), function (inp) {
      inp.oninput = function () { clearTimeout(targetTimer); targetTimer = setTimeout(saveTarget, 700); readTarget(); };
    });
    document.getElementById("t-goal").onchange = function () {
      call(base(), { goal: this.value }).then(function (c) { took(c, "Goal changed."); renderPropose(); renderResults(); })
        .catch(function (e) { message(e.message, true); });
    };
    document.getElementById("t-name").onchange = function () {
      call(base(), { name: this.value }).then(function (c) { took(c); return loadList(); })
        .catch(function (e) { message(e.message, true); });
    };
    readTarget();
  }

  function targetValues() {
    var t = {};
    Array.prototype.forEach.call(document.querySelectorAll("#target input[data-t]"), function (inp) {
      if (inp.value.trim()) t[inp.dataset.t] = inp.value.trim();
    });
    return t;
  }

  function saveTarget() {
    call(base(), { target: targetValues() }).then(function (c) { took(c); renderPool(); })
      .catch(function (e) { message(e.message, true); });
  }

  function readTarget() {
    var seq = ++readSeq;
    clearTimeout(readTarget.t);
    readTarget.t = setTimeout(function () {
      call(base() + "/target/read", { target: targetValues() }).then(function (c) {
        if (seq !== readSeq) return;
        document.getElementById("t-readas").innerHTML = readAs(c);
      }).catch(function (e) { if (seq === readSeq) document.getElementById("t-readas").innerHTML = '<span class="warn">' + esc(e.message) + "</span>"; });
    }, 300);
  }

  function nm(x) { return x == null ? "" : String(+(+x).toPrecision(4)); }
  function known(text, k) {
    return k === false ? '<span class="warn" title="not in the training rows: the model treats it as missing">' +
      esc(text) + " (not in the data)</span>" : esc(text);
  }
  function readAs(c) {
    var p = [];
    if (c.metal) {
      p.push(c.metal.value ? known(c.metal.value, c.metal.known) + (c.metal.how && c.metal.how !== "given" ?
        ' <span class="muted">' + esc(c.metal.how) + "</span>" : "") : '<span class="warn">no base metal</span>');
      if (c.alloy_family) p.push("family " + esc(c.alloy_family));
      var comp = c.composition || {};
      if (comp.basis) p.push("composition " + esc(comp.basis === "none" ? "none (no element known)" : comp.own ? "your alloy" : comp.basis));
      p.push(c.medium && c.medium.family ? known(c.medium.family, c.medium.known) + (c.medium.molar != null ? " " +
        esc(nm(c.medium.molar)) + " M" : "") : '<span class="warn">no medium</span>');
      if (c.conc && c.conc.mM != null) p.push(esc(nm(c.conc.mM)) + " mM");
      else if (c.conc && c.conc.ppm != null) p.push(esc(nm(c.conc.ppm)) + " ppm");
      if (c.temperature_C != null) p.push(esc(nm(c.temperature_C)) + " °C");
      if (c.duration_h != null) p.push(esc(nm(c.duration_h)) + " h");
      if (c.pH != null) p.push("pH " + esc(nm(c.pH)));
      if (c.method && c.method.value) p.push(known(c.method.value, c.method.known));
    }
    var m = (c.messages || []).map(function (x) {
      return /^note:/.test(x) ? '<span class="muted">' + esc(x) + "</span>" : '<span class="warn">' + esc(x) + "</span>";
    });
    return '<span class="lab">read as</span> ' + p.join(" · ") + (m.length ? "<div>" + m.join("; ") + "</div>" : "");
  }

  /* ---------------------------------------------------------------- filters (subset pool, uncertainty check) */
  var FKEYS = ["df", "facets", "text", "doi", "sid", "year", "ip", "ie", "structures"];
  function filterForm(pre) {
    function multi(col, label) {
      var vals = FACETS && FACETS[col] ? FACETS[col] : [];
      return "<label>" + esc(label) + ' <select multiple id="' + pre + "-" + col + '">' + vals.map(function (v) {
        return '<option value="' + esc(v[0]) + '">' + esc(v[0] || "(empty)") + " (" + esc(Number(v[1]).toLocaleString("en")) +
          ")</option>";
      }).join("") + "</select></label>";
    }
    return '<div class="filters-al">' + multi("BaseMaterial", "base metal") + multi("medium_family", "medium family") +
      multi("source_block", "source block") +
      '<label>year <span class="range"><input type="text" id="' + pre + '-y0" placeholder="from"> to <input type="text" id="' +
      pre + '-y1" placeholder="to"></span></label>' +
      '<label>IP <span class="range"><input type="text" id="' + pre + '-i0" placeholder="from"> to <input type="text" id="' +
      pre + '-i1" placeholder="to"></span></label>' +
      '<label>name or SMILES contains <input type="text" id="' + pre + '-text"></label></div>' +
      '<p class="small"><button type="button" id="' + pre + '-dv">Take the filters of the data view</button> ' +
      '<span class="muted" id="' + pre + '-dvnote"></span></p>';
  }
  function readFilter(pre) {
    if (readFilter.taken && readFilter.taken[pre]) return readFilter.taken[pre];
    var f = { facets: {} };
    ["BaseMaterial", "medium_family", "source_block"].forEach(function (col) {
      var s = document.getElementById(pre + "-" + col);
      if (!s) return;
      var v = Array.prototype.filter.call(s.options, function (o) { return o.selected; }).map(function (o) { return o.value; });
      if (v.length) f.facets[col] = v;
    });
    var g = function (id) { var e = document.getElementById(pre + "-" + id); return e ? e.value.trim().replace(",", ".") : ""; };
    if (g("y0") || g("y1")) f.year = [g("y0") || null, g("y1") || null];
    if (g("i0") || g("i1")) f.ip = [g("i0") || null, g("i1") || null];
    if (g("text")) f.text = g("text");
    return f;
  }
  function wireFilter(pre, onChange) {
    var root = document.getElementById(pre + "-dv");
    if (!root) return;
    root.onclick = function () {
      var s = null;
      try { s = JSON.parse(sessionStorage.getItem("exr.filters") || "null"); } catch (e) { s = null; }
      var note = document.getElementById(pre + "-dvnote");
      if (!s) { note.textContent = "The data view has no filters stored in this window; open the page Data first."; return; }
      var f = {};
      FKEYS.forEach(function (k) { if (s[k] != null && s[k] !== "") f[k] = s[k]; });
      readFilter.taken = readFilter.taken || {};
      readFilter.taken[pre] = f;
      note.textContent = "Using the filters of the data view: " + JSON.stringify(f) + " (change a field here to use these fields instead).";
      if (onChange) onChange();
    };
    Array.prototype.forEach.call(document.querySelectorAll('[id^="' + pre + '-"]'), function (el) {
      if (el.tagName === "BUTTON") return;
      el.addEventListener("change", function () {
        if (readFilter.taken) delete readFilter.taken[pre];
        var note = document.getElementById(pre + "-dvnote");
        if (note) note.textContent = "";
        if (onChange) onChange();
      });
    });
  }

  /* ---------------------------------------------------------------- the pool */
  function renderPool() {
    var p = C.pool || {}, el = document.getElementById("pool"), src = { table: "a table", excorr: "all compounds of " +
      "ExCorr 2.0 (training rows)", subset: "a filtered subset of ExCorr 2.0" }[p.source];
    var h = ['<div class="panel">'];
    h.push("<p>" + (p.size ? "<b>" + plural(p.size, "candidate") + "</b> from " + esc(src || "?") +
      (p.file ? " (" + esc(p.file) + (p.sheet ? ", sheet " + esc(p.sheet) : "") + ")" : "") +
      (p.filters ? ' <span class="small muted">filters ' + esc(JSON.stringify(p.filters)) + "</span>" : "") +
      ', built ' + esc(timeOf(p.built_at)) + "." : "No pool yet: choose a source (at most " +
      Number(LIST.options.pool_max).toLocaleString("en") + " structures).") + "</p>");
    if (p.damaged) h.push('<p class="warn">' + esc(p.damaged) + "</p>");
    if (p.left_out_count) {
      h.push('<p class="small">' + plural(p.left_out_count, "structure") + " left out: " + p.left_out.slice(0, 10).map(function (x) {
        return (x.row ? "row " + esc(x.row) + ": " : "") + '<span class="mono">' + esc(String(x.smiles).slice(0, 40)) + "</span> (" + esc(x.reason) + ")";
      }).join("; ") + (p.left_out_count > 10 ? " …" : "") + "</p>");
    }
    h.push('<div class="srcs"><button id="p-table">From a table…</button><button id="p-all">All compounds of ExCorr 2.0</button>' +
      '<button id="p-sub">A filtered subset of ExCorr 2.0…</button></div><div id="p-src"></div>');
    h.push('<p class="small"><label><input type="checkbox" id="p-skip"' + (C.settings.skip_measured ? " checked" : "") +
      "> leave out candidates measured already under the target conditions</label> " +
      '<button id="p-meas" title="look again in ExCorr 2.0 and your samples">check again</button></p></div>');
    h.push('<div id="p-list"></div>');
    el.innerHTML = h.join("");
    document.getElementById("p-table").onclick = function () { loadTable("pool"); };
    document.getElementById("p-all").onclick = function () { buildPool({ source: "excorr" }); };
    document.getElementById("p-sub").onclick = function () {
      document.getElementById("p-src").innerHTML = '<div class="panel">' + filterForm("pf") +
        '<p><button id="pf-go" class="primary">Build the pool from this subset</button></p></div>';
      wireFilter("pf");
      document.getElementById("pf-go").onclick = function () { buildPool({ source: "subset", filters: readFilter("pf") }); };
    };
    document.getElementById("p-skip").onchange = function () {
      call(base(), { settings: { skip_measured: this.checked } }).then(function (c) { took(c); })
        .catch(function (e) { message(e.message, true); });
    };
    document.getElementById("p-meas").onclick = function () {
      call(base() + "/measured", {}).then(function (r) {
        message(plural(r.measured, "candidate") + " measured already under the target conditions.");
        showPool();
      }).catch(function (e) { message(e.message, true); });
    };
    showPool();
  }

  function buildPool(body) {
    message("building the pool… (reading every structure; up to a minute for a large pool)");
    return call(base() + "/pool", body).then(function (r) {
      took(r, r.message);
      document.getElementById("p-src").innerHTML = "";
      renderPool(); renderPropose(); loadMap();
    }).catch(function (e) { message(e.message, true); });
  }

  /* a table for the pool (structure, name, CAS) or for results (structure, value; name, CAS) */
  function loadTable(kind) {
    EXR.chooseFile({ purpose: "table", title: kind === "pool" ? "Choose a table of candidate structures" :
      "Choose a table of measured values" }).then(function (path) {
      if (!path) return null;
      return call(base() + "/table", { path: path, value: kind !== "pool" }).then(function (t) {
        var slots = [["isomeric_SMILES", "structure (SMILES)"], ["IUPAC", "name"], ["CAS", "CAS"]];
        if (kind !== "pool") slots.splice(1, 0, ["IE", "value"]);
        var box = document.getElementById(kind === "pool" ? "p-src" : "r-src");
        box.innerHTML = '<div class="panel"><p class="small">' + esc(t.file) + ": " + plural(t.rows, "row") + "</p>" +
          '<div class="colmap">' + slots.map(function (s) {
            return "<label>" + esc(s[1]) + ' <select data-slot="' + esc(s[0]) + '"><option value="">(none)</option>' +
              t.columns.map(function (c, j) {
                return '<option value="' + j + '"' + (t.mapping[s[0]] === j ? " selected" : "") + ">" + esc(c || "(column " + (j + 1) + ")") + "</option>";
              }).join("") + "</select></label>";
          }).join("") + (kind !== "pool" ? '<label>scale <select id="r-scale"><option value="IE">IE in %</option>' +
            '<option value="IP">IP</option></select></label>' : "") + "</div>" +
          '<p><button class="primary" id="tb-go">' + (kind === "pool" ? "Build the pool" : "Read the results") +
          '</button> <button id="tb-x">Close</button></p></div>';
        document.getElementById("tb-x").onclick = function () { box.innerHTML = ""; };
        document.getElementById("tb-go").onclick = function () {
          var m = {};
          Array.prototype.forEach.call(box.querySelectorAll("select[data-slot]"), function (s) {
            if (s.value !== "") m[s.dataset.slot] = +s.value;
          });
          if (kind === "pool") { buildPool({ source: "table", token: t.token, mapping: m }); return; }
          call(base() + "/results/table", { token: t.token, mapping: m, scale: document.getElementById("r-scale").value })
            .then(function (r) {
              took(r.campaign, r.message + (r.refused_count ? " Not used: " + r.refused.slice(0, 5).map(function (x) {
                return "row " + x.row + " (" + x.reason + ")"; }).join("; ") + (r.refused_count > 5 ? " …" : "") : ""));
              box.innerHTML = ""; renderResults(); renderPool(); loadMap();
            }).catch(function (e) { message(e.message, true); });
        };
      });
    }).catch(function (e) { message(e.message, true); });
  }

  function showPool() {
    if (!C.pool || !C.pool.size) { document.getElementById("p-list").innerHTML = ""; return; }
    var id = C.id;
    EXR.api(base() + "/pool?offset=" + poolOff + "&limit=" + POOLN + "&sort=rank").then(function (r) {
      if (!C || C.id !== id) return;
      var last = Math.min(r.offset + r.rows.length, r.total);
      document.getElementById("p-list").innerHTML = '<p class="small muted">' + plural(r.measured, "candidate") +
        " measured already under the target conditions. Order: the last ranking (before its batch was built), else " +
        "the order of the pool.</p>" +
        '<div class="mwrap"><table class="al"><thead><tr><th class="num">rank</th><th>name</th><th>SMILES</th>' +
        '<th>measured already (IP, IE)</th><th class="num">predicted IP</th><th class="num">SD</th><th class="num">score</th>' +
        "<th>state</th></tr></thead><tbody>" + r.rows.map(function (x) {
          return "<tr><td class=\"num\">" + esc(x.rank == null ? "" : x.rank) + "</td><td>" + esc(x.name) + '</td><td class="smi mono" title="' +
            esc(x.smiles) + '">' + esc(x.smiles) + "</td><td>" + (x.measured_IP != null ? ipie(x.measured_IP) + ' <span class="muted">' +
            esc(x.measured_where) + ", " + plural(x.measured_n || 0, "value") + "</span>" : "") + '</td><td class="num">' +
            num(x.predicted_IP) + '</td><td class="num">' + num(x.predicted_sd) + '</td><td class="num">' + num(x.score) +
            "</td><td>" + (x.state ? '<span class="state">' + esc(x.state) + "</span>" : "") + "</td></tr>";
        }).join("") + "</tbody></table></div>" +
        '<p class="pager small">' + (r.offset + 1) + "–" + last + " of " + r.total + ' <button id="pp-prev"' +
        (r.offset > 0 ? "" : " disabled") + '>previous</button> <button id="pp-next"' + (last < r.total ? "" : " disabled") + ">next</button></p>";
      document.getElementById("pp-prev").onclick = function () { poolOff = Math.max(0, poolOff - POOLN); showPool(); };
      document.getElementById("pp-next").onclick = function () { poolOff += POOLN; showPool(); };
    }).catch(function (e) { document.getElementById("p-list").innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }

  /* ---------------------------------------------------------------- proposals: settings and the ranking job */
  function strategyText(s, k, goal) {
    var better = goal === "inhibitor" ? "highest" : "lowest";
    if (s === "exploration") return "Exploration: the candidates with the largest uncertainty come first, whatever " +
      "their predicted value; this measures where the model knows least.";
    if (s === "exploitation") return "Exploitation: the candidates with the " + better + " predicted IP come first; " +
      "this measures what the model expects to work best, and learns little where it is unsure.";
    return "Balanced: score = " + (goal === "inhibitor" ? "" : "−") + "predicted IP + " + num(k, 1) +
      " × uncertainty; with k = 0 this is exploitation, and the larger k, the more the uncertainty counts.";
  }

  function renderPropose() {
    var s = C.settings, o = LIST.options, el = document.getElementById("propose");
    var open = C.placeholders || 0;
    el.innerHTML = '<div class="panel">' +
      '<p class="small"><b>Strategy</b> ' + Object.keys(o.strategies).map(function (k) {
        return '<label><input type="radio" name="st" value="' + esc(k) + '"' + (s.strategy === k ? " checked" : "") +
          "> " + esc(k) + "</label>";
      }).join(" ") + '</p><div class="k-row small"' + (s.strategy === "balanced" ? "" : " hidden") + '>k <input type="range" id="s-k" min="' +
      o.k_range[0] + '" max="' + o.k_range[1] + '" step="0.1" value="' + esc(String(s.k)) + '"> <span id="s-kv">' + num(s.k, 1) + "</span></div>" +
      '<p class="mean-note" id="s-note">' + esc(strategyText(s.strategy, s.k, C.goal)) + "</p>" +
      '<p class="small">batch size <input type="number" id="s-n" min="' + o.batch_range[0] + '" max="' + o.batch_range[1] +
      '" step="1" value="' + esc(String(s.batch_size)) + '" class="rownum"> · ranking model <select id="s-model">' +
      Object.keys(o.models).map(function (m) {
        return '<option value="' + esc(m) + '"' + (s.model === m ? " selected" : "") + ">" + esc(o.models[m]) + "</option>";
      }).join("") + '</select> · each result counts <input type="number" id="s-w" min="' + o.weight_range[0] + '" max="' +
      o.weight_range[1] + '" step="0.5" value="' + esc(String(s.weight)) + '" class="rownum"> times a row of ExCorr 2.0</p>' +
      '<p class="small muted">The ranking model is trained on the training set of the page Predict (ExCorr 2.0 and, if ' +
      "switched on there, your samples) plus this campaign's measured results; this never changes what Predict uses. " +
      "The batch is built one pick at a time: each pick enters the training of the ranking model with its predicted " +
      "value as a placeholder, so that one batch does not hold near-identical structures. " +
      (s.model === "compact" ? "With the paper's model the placeholder step uses the Gaussian process: a candidate's SD " +
        "is scaled by how much the Gaussian process's uncertainty of it falls. " : "") +
      "Placeholders are never stored as data. " + (open ? "<b>" + plural(open, "open proposal") + "</b> of earlier rounds " +
        "count as placeholders too (enter their values or mark them not measured). " : "") + "</p>" +
      '<p class="actions"><button id="s-go" class="primary"' + (C.pool && C.pool.size ? "" : " disabled") + ">Propose a batch</button> " +
      '<span class="small muted">' + esc(secs(C.expected_seconds || 0)) + " on a fast PC" +
      (s.model === "compact" ? " (the paper's model is fitted once per training set: about a minute more)" : "") +
      '</span></p><div class="job" id="propose-job"></div></div>';
    Array.prototype.forEach.call(el.querySelectorAll('input[name="st"]'), function (r) {
      r.onchange = function () { setSetting({ strategy: r.value }); };
    });
    var k = document.getElementById("s-k");
    k.oninput = function () {
      document.getElementById("s-kv").textContent = num(k.value, 1);
      document.getElementById("s-note").textContent = strategyText("balanced", +k.value, C.goal);
    };
    k.onchange = function () { setSetting({ k: +k.value }); };
    document.getElementById("s-n").onchange = function () { setSetting({ batch_size: this.value }); };
    document.getElementById("s-model").onchange = function () { setSetting({ model: this.value }); };
    document.getElementById("s-w").onchange = function () { setSetting({ weight: this.value }); };
    document.getElementById("s-go").onclick = function () {
      call(base() + "/rank", {}).then(function (j) { watchJob(j, "propose-job"); })
        .catch(function (e) { message(e.message, true); });
    };
  }

  function setSetting(s) {
    call(base(), { settings: s }).then(function (c) { took(c); renderPropose(); })
      .catch(function (e) { message(e.message, true); renderPropose(); });
  }

  function watchJob(j, boxId, onDone) {
    var box = document.getElementById(boxId);
    clearTimeout(jobTimer);
    function show(info) {
      if (!box) return;
      if (info.state === "running") {
        box.innerHTML = '<span class="bar"><i style="width:' + Math.round(info.progress * 100) + '%"></i></span>' +
          esc(info.text) + ' <span class="muted">' + Math.round(info.seconds) + " s" +
          (info.expected_seconds ? " of " + esc(secs(info.expected_seconds)) : "") + '</span> <button id="job-x">Cancel</button>';
        document.getElementById("job-x").onclick = function () { call("campaigns/jobs/" + info.id + "/cancel", {}); };
        jobTimer = setTimeout(function () {
          EXR.api("campaigns/jobs/" + info.id).then(show).catch(function (e) { box.innerHTML = '<span class="warn">' + esc(e.message) + "</span>"; });
        }, 1000);
      } else if (info.state === "done") {
        box.innerHTML = '<span class="muted">' + esc((info.result && info.result.message) || "done") + "</span>";
        if (onDone) onDone(info); else if (C && info.campaign === C.id) openCampaign(C.id).then(function () { return loadList(); });
      } else {
        box.innerHTML = '<span class="warn">' + esc(info.state === "failed" ? "Failed: " + info.error : info.text) + "</span>";
      }
    }
    show(j);
  }

  /* ---------------------------------------------------------------- results and history */
  function colourOf(round) {
    return round >= 1 && round <= ROUND_COLOURS.length ? ROUND_COLOURS[round - 1] : LATER;
  }

  function valueCell(p) {
    if (p.state === "measured") {
      return ipie(p.measured_IP) + ' <button data-edit="' + esc(p.result) + '">correct</button> <button data-rm="' +
        esc(p.result) + '">remove</button>';
    }
    if (p.state === "not_measured") return '<span class="muted">not measured</span> <button data-undo="' + esc(p.id) + '">undo</button>';
    return '<input type="text" data-v="' + esc(p.id) + '" aria-label="measured value of ' + esc(p.name || p.smiles) + '"> ' +
      '<select data-sc="' + esc(p.id) + '"><option value="IE">IE %</option><option value="IP">IP</option></select> ' +
      '<button data-save="' + esc(p.id) + '">save</button> <button data-nm="' + esc(p.id) + '" title="it leaves the ' +
      'placeholders and is not proposed again">not measured</button>';
  }

  function renderResults() {
    var el = document.getElementById("results"), h = [];
    h.push('<div class="panel"><p class="small">Enter each measured value when you have it (IE in % or IP); it is ' +
      "saved at once. " + (C.best ? "Best so far: <b>" + ipie(C.best.IP) + "</b> (" + esc(C.best.name || C.best.result) + ")." : "") + "</p>" +
      '<p class="actions small"><input type="text" id="r-smi" class="mono" placeholder="SMILES of another structure" size="28"> ' +
      '<input type="text" id="r-name" placeholder="name" size="12"> <input type="text" id="r-val" placeholder="value" size="6"> ' +
      '<select id="r-sc"><option value="IE">IE %</option><option value="IP">IP</option></select> <button id="r-add">Save result</button> ' +
      '<button id="r-table">Results from a table…</button></p><div id="r-src"></div>' +
      '<p class="actions"><button id="r-tr">Add the measured results to my data…</button> <button id="r-ex">Export the results…</button> ' +
      '<span class="small muted">' + plural(C.to_transfer || 0, "result") + " not in your data yet</span></p><div id=\"r-trbox\"></div></div>");
    var rounds = (C.history || []).slice().reverse();
    rounds.forEach(function (rd) {
      h.push('<div class="round"><h3><span class="legend-r"><span><i style="background:' + colourOf(rd.round) + '"></i></span></span>Round ' +
        esc(rd.round) + "</h3><p class=\"meta\">" + esc(timeOf(rd.created_at)) + " · " + esc(rd.strategy) +
        (rd.strategy === "balanced" ? " (k " + esc(num(rd.k, 1)) + ")" : "") + " · " + esc(rd.model) + " · trained on " +
        esc(rd.training ? rd.training.label : "") + " · " + plural(rd.eligible || 0, "eligible candidate") +
        (rd.best_so_far ? " · best so far: " + ipie(rd.best_so_far.IP) + " (" + esc(rd.best_so_far.name || rd.best_so_far.result) + ")" : "") +
        '</p><table class="al"><thead><tr><th class="num">#</th><th>name</th><th>SMILES</th><th class="num">predicted IP</th>' +
        '<th class="num">SD</th><th class="num">score</th><th>measured</th><th>state</th></tr></thead><tbody>' +
        rd.proposals.map(function (p) {
          return '<tr data-key="' + esc(p.key) + '"><td class="num">' + esc(p.rank) + "</td><td>" + esc(p.name) +
            '</td><td class="smi mono" title="' + esc(p.smiles) + '">' + esc(p.smiles) + '</td><td class="num">' +
            ipie(p.predicted_IP) + '</td><td class="num">' + num(p.predicted_sd) + '</td><td class="num">' + num(p.score) +
            "</td><td>" + valueCell(p) + '</td><td><span class="state ' + esc(p.state) + '">' +
            esc(p.state === "open" ? "open (placeholder)" : p.state.replace("_", " ")) + "</span></td></tr>";
        }).join("") + "</tbody></table></div>");
    });
    var free = (C.results || []).filter(function (r) { return !r.proposal; });
    if (free.length) {
      h.push('<div class="round"><h3>Results not proposed by a round</h3><table class="al"><thead><tr><th>name</th><th>SMILES</th>' +
        "<th>measured</th><th>entered</th></tr></thead><tbody>" + free.map(function (r) {
          return '<tr data-key="' + esc(r.key) + '"><td>' + esc(r.name) + '</td><td class="smi mono" title="' + esc(r.smiles) + '">' +
            esc(r.smiles) + "</td><td>" + ipie(r.IP) + ' <button data-edit="' + esc(r.id) + '">correct</button> <button data-rm="' +
            esc(r.id) + '">remove</button></td><td class="small">' + esc(timeOf(r.measured_at)) + "</td></tr>";
        }).join("") + "</tbody></table></div>");
    }
    h.push('<div class="charts" id="r-charts"></div>');
    el.innerHTML = h.join("");
    wireResults(el);
    renderChart();
  }

  function wireResults(el) {
    document.getElementById("r-add").onclick = function () {
      call(base() + "/results", { smiles: document.getElementById("r-smi").value, name: document.getElementById("r-name").value,
        value: document.getElementById("r-val").value, scale: document.getElementById("r-sc").value }).then(function (r) {
        took(r, r.message); renderResults(); showPool(); loadMap();
      }).catch(function (e) { message(e.message, true); });
    };
    document.getElementById("r-table").onclick = function () { loadTable("results"); };
    document.getElementById("r-tr").onclick = transferCheck;
    document.getElementById("r-ex").onclick = function () {
      EXR.chooseFile({ kind: "save", purpose: "export", title: "Export the measured results",
        initialfile: "campaign_results.csv" }).then(function (p) {
        if (!p) return null;
        return call(base() + "/export", { path: p }).then(function (r) { message("Exported to " + r.path + "."); });
      }).catch(function (e) { message(e.message, true); });
    };
    Array.prototype.forEach.call(el.querySelectorAll("[data-save]"), function (b) {
      b.onclick = function () {
        var id = b.dataset.save;
        call(base() + "/results", { proposal: id, value: el.querySelector('[data-v="' + id + '"]').value,
          scale: el.querySelector('[data-sc="' + id + '"]').value }).then(function (r) {
          took(r, r.message); renderResults(); renderPropose(); showPool(); loadMap();
        }).catch(function (e) { message(e.message, true); });
      };
    });
    Array.prototype.forEach.call(el.querySelectorAll("[data-v]"), function (inp) {      // Enter in a value field saves it
      inp.onkeydown = function (e) {
        if (e.key !== "Enter") return;
        e.preventDefault();
        var b = null;
        Array.prototype.forEach.call(el.querySelectorAll("[data-save]"), function (x) {
          if (x.dataset.save === inp.dataset.v) b = x;
        });
        if (b) b.click();
      };
    });
    Array.prototype.forEach.call(el.querySelectorAll("[data-nm], [data-undo]"), function (b) {
      b.onclick = function () {
        var id = b.dataset.nm || b.dataset.undo;
        call(base() + "/proposals/" + encodeURIComponent(id) + "/not-measured", { undo: !!b.dataset.undo }).then(function (r) {
          took(r, r.message); renderResults(); renderPropose(); showPool(); loadMap();
        }).catch(function (e) { message(e.message, true); });
      };
    });
    Array.prototype.forEach.call(el.querySelectorAll("[data-edit]"), function (b) {
      b.onclick = function () {
        var td = b.parentNode, rid = b.dataset.edit;
        td.innerHTML = '<input type="text" id="ed-v" size="6"> <select id="ed-s"><option value="IE">IE %</option>' +
          '<option value="IP">IP</option></select> <button id="ed-ok">save</button> <button id="ed-x">cancel</button>';
        document.getElementById("ed-x").onclick = renderResults;
        document.getElementById("ed-ok").onclick = function () {
          call(base() + "/results/" + encodeURIComponent(rid), { value: document.getElementById("ed-v").value,
            scale: document.getElementById("ed-s").value }).then(function (r) { took(r, r.message); renderResults(); loadMap(); })
            .catch(function (e) { message(e.message, true); });
        };
      };
    });
    Array.prototype.forEach.call(el.querySelectorAll("[data-rm]"), function (b) {
      b.onclick = function () {
        if (!b.classList.contains("sure")) { b.classList.add("sure"); b.textContent = "remove for good?"; return; }
        call(base() + "/results/" + encodeURIComponent(b.dataset.rm), undefined, "DELETE").then(function (r) {
          took(r, r.message); renderResults(); renderPropose(); showPool(); loadMap();
        }).catch(function (e) { message(e.message, true); });
      };
    });
  }

  function transferCheck() {
    var box = document.getElementById("r-trbox");
    box.innerHTML = '<p class="small muted">checking…</p>';
    call(base() + "/transfer/check", {}).then(function (c) {
      if (!c.rows) { box.innerHTML = '<p class="small">' + esc(c.message) + "</p>"; return; }
      var ndup = c.duplicates.own.count + c.duplicates.release.count + c.duplicates.file.count;
      var nrep = c.repeats.own.count + c.repeats.release.count + c.repeats.file.count;
      box.innerHTML = '<div class="warnbox' + (ndup ? "" : " ok") + '"><h3>' + plural(c.usable, "measured result") +
        " can be added to your samples</h3><ul>" +
        (ndup ? "<li>" + plural(ndup, "duplicate") + " (same experiment and value): " + c.duplicates.own.count + " in your samples, " +
          c.duplicates.release.count + " in ExCorr 2.0</li>" : "") +
        (nrep ? "<li>" + plural(nrep, "repeat") + " under the same conditions with another value (added: a new measurement)</li>" : "") +
        "<li>They are stored as one import labelled with the campaign's name; open proposals and placeholders are never " +
        "added. Results added are counted through your samples from then on, not twice.</li></ul>" +
        '<p><label><input type="checkbox" id="tr-skip" checked> skip duplicates</label> <button class="primary" id="tr-go">Add them</button> ' +
        '<button id="tr-x">Cancel</button></p></div>';
      document.getElementById("tr-x").onclick = function () { box.innerHTML = ""; };
      document.getElementById("tr-go").onclick = function () {
        call(base() + "/transfer", { skip_duplicates: document.getElementById("tr-skip").checked }).then(function (r) {
          took(r.campaign, r.message + (r.models && r.models.refitting ? " The models of Predict are refitted with " +
            "your samples in the background." : ""));
          box.innerHTML = ""; renderResults();
        }).catch(function (e) { message(e.message, true); });
      };
    }).catch(function (e) { box.innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }

  /* ---------------------------------------------------------------- chart: measured against predicted IP */
  function ticks(lo, hi, n) {
    var step = Math.pow(10, Math.floor(Math.log(Math.max(hi - lo, 1e-9) / n) / Math.LN10));
    [1, 2, 2.5, 5, 10].some(function (f) { if ((hi - lo) / (step * f) <= n) { step *= f; return true; } return false; });
    var out = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v / step) * step);
    return out;
  }

  function renderChart() {
    var pts = C.chart || [], box = document.getElementById("r-charts");
    if (!pts.length) { box.innerHTML = '<p class="small muted">The chart of measured against predicted IP appears with the first measured proposal.</p>'; return; }
    var W = 380, Hh = 320, L = 46, R = 12, T = 12, B = 40;
    var vals = [];
    pts.forEach(function (p) { vals.push(p.predicted_IP, p.IP); });
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), pad = (hi - lo) * 0.08 || 0.2;
    lo -= pad; hi += pad;
    var sx = function (v) { return L + (v - lo) / (hi - lo) * (W - L - R); };
    var sy = function (v) { return Hh - B - (v - lo) / (hi - lo) * (Hh - T - B); };
    var tk = ticks(lo, hi, 5), s = [];
    s.push('<svg width="' + W + '" height="' + Hh + '" role="img" aria-label="measured against predicted IP">');
    s.push('<rect x="' + L + '" y="' + T + '" width="' + (W - L - R) + '" height="' + (Hh - T - B) + '" fill="none" stroke="#d9dcdf"/>');
    tk.forEach(function (v) {
      s.push('<line x1="' + sx(v) + '" x2="' + sx(v) + '" y1="' + (Hh - B) + '" y2="' + (Hh - B + 4) + '" stroke="#5d646d"/>' +
        '<text x="' + sx(v) + '" y="' + (Hh - B + 16) + '" text-anchor="middle">' + esc(num(v, 1)) + "</text>");
      s.push('<line x1="' + (L - 4) + '" x2="' + L + '" y1="' + sy(v) + '" y2="' + sy(v) + '" stroke="#5d646d"/>' +
        '<text x="' + (L - 6) + '" y="' + (sy(v) + 4) + '" text-anchor="end">' + esc(num(v, 1)) + "</text>");
    });
    s.push('<line x1="' + sx(lo) + '" y1="' + sy(lo) + '" x2="' + sx(hi) + '" y2="' + sy(hi) + '" stroke="#5d646d" stroke-dasharray="4 3" stroke-width="1"/>');
    s.push('<text x="' + ((L + W - R) / 2) + '" y="' + (Hh - 6) + '" text-anchor="middle">predicted IP (at proposal)</text>');
    s.push('<text transform="translate(12,' + ((T + Hh - B) / 2) + ') rotate(-90)" text-anchor="middle">measured IP</text>');
    pts.forEach(function (p) {
      s.push('<circle cx="' + sx(p.predicted_IP).toFixed(1) + '" cy="' + sy(p.IP).toFixed(1) + '" r="3.5" fill="' +
        colourOf(p.round) + '" stroke="#ffffff" stroke-width="0.8"><title>' + esc((p.name || "") + ", round " + p.round +
        ": predicted " + num(p.predicted_IP) + ", measured " + num(p.IP) + " IP (IE " + EXR.ieText(p.IP) + ")") + "</title></circle>");
    });
    s.push("</svg>");
    var rounds = {};
    pts.forEach(function (p) { rounds[p.round] = true; });
    var leg = '<div class="legend-r">' + Object.keys(rounds).map(Number).sort(function (a, b) { return a - b; }).map(function (r) {
      return '<span><i style="background:' + colourOf(r) + '"></i>round ' + r + (r > ROUND_COLOURS.length ? " (grey: later rounds)" : "") + "</span>";
    }).join("") + "<span>dashed: measured = predicted</span></div>";
    var tbl = '<div class="tbl"><table class="al"><thead><tr><th>round</th><th>name</th><th class="num">predicted</th>' +
      '<th class="num">measured</th></tr></thead><tbody>' + pts.map(function (p) {
        return "<tr><td>" + esc(p.round) + "</td><td>" + esc(p.name) + '</td><td class="num">' + num(p.predicted_IP) +
          '</td><td class="num">' + num(p.IP) + "</td></tr>";
      }).join("") + "</tbody></table></div>";
    var best = (C.history || []).map(function (rd) {
      return "round " + rd.round + ": " + (rd.best_so_far ? num(rd.best_so_far.IP) + " IP" : "none");
    }).join("; ");
    box.innerHTML = '<div class="chart">' + s.join("") + leg + "</div>" + '<div class="chart">' + tbl + "</div>" +
      '<p class="small" style="flex-basis:100%">Best value so far per round (' + (C.goal === "inhibitor" ? "highest" : "lowest") +
      " IP): " + esc(best) + ".</p>";
  }

  /* ---------------------------------------------------------------- the map */
  var MAPW = 760, MAPH = 460;
  var LAYER_TEXT = { excorr: "ExCorr 2.0", tested: "tested (a result)", batch: "current batch (open proposals)",
    pool: "pool, not yet proposed" };

  function renderMap() {
    var el = document.getElementById("map"), m = C.settings.map;
    el.innerHTML = '<p class="small muted">Positions: the map of the page Map (one point per structure, the layout of ' +
      "this data build); a structure that is not in it is placed at the mean position of its most similar structures " +
      "(UMAP) or by the projection of its descriptors (PCA). A structure in several layers is drawn in the topmost " +
      "visible one. Click a tested or proposed point to find its row.</p>" +
      '<div class="mapleg" id="m-leg"></div><div class="mapbox"><canvas id="m-cv" width="' + MAPW + '" height="' + MAPH +
      '" aria-label="map of the campaign"></canvas><div class="maptip" id="m-tip" hidden></div></div>' +
      '<p class="small muted" id="m-note"></p>';
    var cv = document.getElementById("m-cv"), dpr = window.devicePixelRatio || 1;
    cv.width = MAPW * dpr; cv.height = MAPH * dpr; cv.style.width = MAPW + "px"; cv.style.height = MAPH + "px";
    cv.onmousemove = hoverMap;
    cv.onmouseleave = function () { document.getElementById("m-tip").hidden = true; };
    cv.onclick = clickMap;
    renderLegend();
    if (m) drawMap();
  }

  function markIcon(layer) {
    var c = document.createElement("canvas");
    c.width = 18; c.height = 18;
    drawMark(c.getContext("2d"), layer, 9, 9);
    return c.toDataURL();
  }

  function renderLegend() {
    var leg = document.getElementById("m-leg"), m = C.settings.map, cnt = mapData && mapData.counts ? mapData.counts : {};
    leg.innerHTML = ["batch", "tested", "pool", "excorr"].map(function (L) {
      return '<label><input type="checkbox" data-layer="' + L + '"' + (m.layers[L] ? " checked" : "") + '><img alt="" src="' +
        markIcon(L) + '" width="18" height="18"> ' + esc(LAYER_TEXT[L]) + " (" + esc(cnt[L] == null ? "…" : Number(cnt[L]).toLocaleString("en")) +
        ")</label>";
    }).join("") + '<span class="seg">' + [["umap", "UMAP"], ["pca", "PCA"]].map(function (l) {
      return '<button data-lay="' + l[0] + '"' + (m.layout === l[0] ? ' class="on"' : "") + ">" + l[1] + "</button>";
    }).join("") + '</span><button id="m-zoom">' + (m.zoom === "campaign" ? "Whole map" : "Zoom to the campaign") + "</button>";
    Array.prototype.forEach.call(leg.querySelectorAll("[data-layer]"), function (cb) {
      cb.onchange = function () {
        var l = {}; l[cb.dataset.layer] = cb.checked;
        saveMap({ layers: l });
      };
    });
    Array.prototype.forEach.call(leg.querySelectorAll("[data-lay]"), function (b) {
      b.onclick = function () { saveMap({ layout: b.dataset.lay }, true); };
    });
    document.getElementById("m-zoom").onclick = function () { saveMap({ zoom: m.zoom === "campaign" ? "all" : "campaign" }); };
  }

  function saveMap(s, reload) {
    call(base(), { settings: { map: s } }).then(function (c) {
      took(c); renderLegend();
      if (reload) loadMap(); else drawMap();
    }).catch(function (e) { message(e.message, true); });
  }

  function loadMap() {
    if (!C) return;
    clearTimeout(mapTimer);
    var id = C.id;
    EXR.api(base() + "/map?layout=" + C.settings.map.layout).then(function (r) {
      if (!C || C.id !== id) return;
      var note = document.getElementById("m-note");
      if (!r.ready) {
        var st = r.status || {};
        note.textContent = "The map is being prepared (" + (st.message || st.state || "") + "); it appears here when ready.";
        mapTimer = setTimeout(loadMap, 3000);
        return;
      }
      mapData = r;
      note.textContent = r.pending ? "Placing " + r.pending.toLocaleString("en") + " more structures on the map…" :
        (r.unplaced ? r.unplaced + " structures have no position on this layout." : "");
      renderLegend(); drawMap();
      if (r.pending) mapTimer = setTimeout(loadMap, 200);
    }).catch(function (e) { var n = document.getElementById("m-note"); if (n) n.textContent = e.message; });
  }

  function drawMark(ctx, L, x, y) {
    ctx.beginPath();
    if (L === "batch") {                               // a larger diamond, ink outline
      ctx.moveTo(x, y - 7.5); ctx.lineTo(x + 7.5, y); ctx.lineTo(x, y + 7.5); ctx.lineTo(x - 7.5, y); ctx.closePath();
      ctx.fillStyle = MAPC.batch; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = MAPC.ink; ctx.stroke();
    } else if (L === "tested") {                       // a filled circle with a surface-coloured ring
      ctx.arc(x, y, 6, 0, 2 * Math.PI);                // large enough to be found among the pool's circles
      ctx.fillStyle = MAPC.tested; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#ffffff"; ctx.stroke();
    } else if (L === "pool") {                         // a small open circle
      ctx.arc(x, y, 2.6, 0, 2 * Math.PI);
      ctx.lineWidth = 1; ctx.strokeStyle = MAPC.pool; ctx.stroke();
    } else {                                           // ExCorr 2.0: a small grey dot
      ctx.arc(x, y, 1.5, 0, 2 * Math.PI);
      ctx.fillStyle = MAPC.excorr; ctx.fill();
    }
  }

  function drawnIn(layers, vis) {                      // campaigns.drawn_in: batch > tested > pool > excorr
    var order = ["batch", "tested", "pool", "excorr"];
    for (var i = 0; i < order.length; i++) if (layers.indexOf(order[i]) >= 0 && vis[order[i]]) return order[i];
    return null;
  }

  function drawMap() {
    var cv = document.getElementById("m-cv");
    if (!cv || !mapData) return;
    var ctx = cv.getContext("2d"), dpr = window.devicePixelRatio || 1, vis = C.settings.map.layers;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, MAPW, MAPH);
    var pts = mapData.points.filter(function (p) { return p.x != null; });
    var b = mapData.bounds || [0, 1, 0, 1];
    if (C.settings.map.zoom === "campaign") {
      var sel = pts.filter(function (p) { var L = drawnIn(p.layers, vis); return L && L !== "excorr"; });
      if (sel.length) {
        var xs = sel.map(function (p) { return p.x; }), ys = sel.map(function (p) { return p.y; });
        b = [Math.min.apply(null, xs), Math.max.apply(null, xs), Math.min.apply(null, ys), Math.max.apply(null, ys)];
        var px = (b[1] - b[0]) * 0.1 || 1, py = (b[3] - b[2]) * 0.1 || 1;
        b = [b[0] - px, b[1] + px, b[2] - py, b[3] + py];
      }
    }
    var m = 14;
    var sx = function (v) { return m + (v - b[0]) / ((b[1] - b[0]) || 1) * (MAPW - 2 * m); };
    var sy = function (v) { return MAPH - m - (v - b[2]) / ((b[3] - b[2]) || 1) * (MAPH - 2 * m); };
    mapData.sx = sx; mapData.sy = sy;
    var top = {};                                      // excorr points drawn in a higher visible layer
    pts.forEach(function (p) { var L = drawnIn(p.layers, vis); if (L && L !== "excorr" && p.layers.indexOf("excorr") >= 0) top[p.key] = 1; });
    if (vis.excorr) {
      var bg = mapData.background;
      for (var i = 0; i < bg.x.length; i++) if (!top[bg.keys[i]]) drawMark(ctx, "excorr", sx(bg.x[i]), sy(bg.y[i]));
    }
    ["pool", "tested", "batch"].forEach(function (L) {
      pts.forEach(function (p) { if (drawnIn(p.layers, vis) === L) drawMark(ctx, L, sx(p.x), sy(p.y)); });
    });
    mapData.drawn = pts.filter(function (p) { var L = drawnIn(p.layers, vis); return L && L !== "excorr"; });
  }

  function nearest(e) {
    if (!mapData || !mapData.drawn) return null;
    var r = e.target.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, best = null, bd = 64;
    mapData.drawn.forEach(function (p) {
      var dx = mapData.sx(p.x) - x, dy = mapData.sy(p.y) - y, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = p; }
    });
    return best ? { p: best, x: x, y: y } : null;
  }

  function hoverMap(e) {
    var hit = nearest(e), tip = document.getElementById("m-tip");
    if (!hit) { tip.hidden = true; return; }
    var p = hit.p, L = drawnIn(p.layers, C.settings.map.layers), lines = [esc(p.name || p.smiles)];
    if (L === "batch") lines.push("current batch, rank " + esc(p.rank) + ": predicted " + ipie(p.predicted_IP) + ", SD " + num(p.predicted_sd));
    if (p.IP != null) lines.push("measured " + ipie(p.IP) + ", round " + esc(p.round));
    if (L === "pool") lines.push("in the pool, not yet proposed");
    tip.innerHTML = lines.join("<br>");
    tip.style.left = Math.min(hit.x + 12, MAPW - 200) + "px";
    tip.style.top = (hit.y + 12) + "px";
    tip.hidden = false;
  }

  function clickMap(e) {
    var hit = nearest(e);
    if (!hit || hit.p.layers.indexOf("pool") >= 0 && hit.p.layers.length === 1) return;
    var rows = document.querySelectorAll('#results tr[data-key]');
    Array.prototype.forEach.call(rows, function (tr) { tr.classList.remove("hl"); });
    var row = Array.prototype.filter.call(rows, function (tr) { return tr.getAttribute("data-key") === hit.p.key; })[0];
    if (row) { row.classList.add("hl"); row.scrollIntoView({ block: "center" }); }
  }

  /* ---------------------------------------------------------------- uncertainty check */
  var checkShown = null;
  function renderCheck() {
    var el = document.getElementById("check");
    if (!LIST || !el) return;
    el.innerHTML = '<div class="panel"><p class="small">A test of the ranking model\'s uncertainty, not a simulated ' +
      "campaign: the rows of a subset of ExCorr 2.0 are held out by paper (5 folds, fewer with fewer papers), each " +
      "fold predicted by a model fitted on all other rows; then: how often the 90 % interval held the measured value, " +
      "the mean absolute error by fifth of the uncertainty, and the rank correlation of uncertainty and error (with a " +
      "95 % interval over papers). At most " + Number(LIST.options.check_max_rows).toLocaleString("en") + " rows.</p>" +
      filterForm("ck") + '<p class="small">model <select id="ck-model"><option value="gp">Gaussian process (latent SD)</option>' +
      '<option value="compact">the paper\'s model (SD over its bootstrap members; slower)</option></select> ' +
      '<span id="ck-est" class="muted"></span> <button id="ck-go" class="primary" disabled>Run the check</button></p>' +
      '<div class="job" id="check-job"></div></div><div id="ck-list"></div><div id="ck-res"></div>';
    wireFilter("ck", estimate);
    document.getElementById("ck-model").onchange = estimate;
    document.getElementById("ck-go").onclick = function () {
      call("campaigns/checks", { filters: readFilter("ck"), model: document.getElementById("ck-model").value }).then(function (j) {
        watchJob(j, "check-job", function (info) { checkShown = info.result.check; loadChecks(); });
      }).catch(function (e) { message(e.message, true); });
    };
    estimate();
    loadChecks();
  }

  function estimate() {
    var est = document.getElementById("ck-est"), go = document.getElementById("ck-go");
    call("campaigns/checks/estimate", { filters: readFilter("ck"), model: document.getElementById("ck-model").value }).then(function (e) {
      est.innerHTML = plural(e.rows, "row") + " of " + plural(e.papers, "paper") + (e.problem ? ' <span class="warn">' +
        esc(e.problem) + "</span>" : ", " + e.folds + " folds, " + esc(secs(e.expected_seconds)) + " on a fast PC");
      go.disabled = !!e.problem;
    }).catch(function (e) { est.innerHTML = '<span class="warn">' + esc(e.message) + "</span>"; go.disabled = true; });
  }

  function loadChecks() {
    EXR.api("campaigns/checks").then(function (r) {
      var el = document.getElementById("ck-list");
      if (!r.checks.length) { el.innerHTML = ""; return; }
      if (!checkShown) checkShown = r.checks[0].id;
      el.innerHTML = '<p class="small">stored checks <select id="ck-sel">' + r.checks.map(function (c) {
        return '<option value="' + esc(c.id) + '"' + (c.id === checkShown ? " selected" : "") + ">" + esc(timeOf(c.created_at)) +
          " · " + esc(c.settings ? c.settings.model : "") + " · " + esc(c.rows) + " rows · " + esc(JSON.stringify(c.settings ? c.settings.filters : {})) +
          "</option>";
      }).join("") + '</select> <span class="muted">(in ' + esc(r.folder) + ")</span></p>";
      document.getElementById("ck-sel").onchange = function () { checkShown = this.value; showCheck(); };
      showCheck();
    }).catch(function () {});
  }

  function showCheck() {
    EXR.api("campaigns/checks/" + encodeURIComponent(checkShown)).then(function (r) {
      var q = r.quintiles, s = r.spearman, W = 360, Hh = 230, L = 46, R = 10, T = 10, B = 44;
      var top = Math.max.apply(null, q.map(function (x) { return x.mae || 0; })) * 1.15 || 1;
      var bw = (W - L - R) / 5, sv = [];
      sv.push('<svg width="' + W + '" height="' + Hh + '" role="img" aria-label="mean absolute error by fifth of the uncertainty">');
      ticks(0, top, 4).forEach(function (v) {
        var y = Hh - B - v / top * (Hh - T - B);
        sv.push('<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y + '" y2="' + y + '" stroke="#eceef0"/>' +
          '<text x="' + (L - 6) + '" y="' + (y + 4) + '" text-anchor="end">' + esc(num(v, 2)) + "</text>");
      });
      q.forEach(function (x, i) {
        var h = (x.mae || 0) / top * (Hh - T - B), xx = L + i * bw + bw * 0.3;
        sv.push('<rect x="' + xx + '" y="' + (Hh - B - h) + '" width="' + (bw * 0.4) + '" height="' + h + '" fill="#4c78a8"><title>' +
          esc("fifth " + x.quintile + ": uncertainty " + num(x.unc_lo) + " to " + num(x.unc_hi) + ", " + x.rows + " rows, MAE " +
          num(x.mae) + " IP") + "</title></rect>" + '<text x="' + (L + i * bw + bw / 2) + '" y="' + (Hh - B + 15) +
          '" text-anchor="middle">' + x.quintile + "</text>");
      });
      sv.push('<text x="' + ((L + W - R) / 2) + '" y="' + (Hh - 8) + '" text-anchor="middle">fifth of the uncertainty (1 = smallest)</text>');
      sv.push('<text transform="translate(12,' + ((T + Hh - B) / 2) + ') rotate(-90)" text-anchor="middle">mean abs. error (IP)</text></svg>');
      var tbl = '<table class="al"><thead><tr><th>fifth</th><th class="num">rows</th><th class="num">uncertainty</th>' +
        '<th class="num">MAE (IP)</th></tr></thead><tbody>' + q.map(function (x) {
          return "<tr><td>" + x.quintile + '</td><td class="num">' + x.rows + '</td><td class="num">' + num(x.unc_lo) + "–" +
            num(x.unc_hi) + '</td><td class="num">' + num(x.mae) + "</td></tr>";
        }).join("") + "</tbody></table>";
      document.getElementById("ck-res").innerHTML = '<div class="panel"><p><b>' + plural(r.rows, "row") + " of " +
        plural(r.papers, "paper") + "</b>, " + r.folds + " folds, model " + esc(r.settings.model) + " (" + esc(r.uncertainty) +
        "), " + esc(r.settings.training) + ". Coverage of the 90 % interval: <b>" + num(100 * r.coverage90, 0) + " %</b>; " +
        "rank correlation of uncertainty and absolute error: <b>" + num(s.rho) + "</b>" + (s.lo != null ? " (95 % interval " +
        num(s.lo) + " to " + num(s.hi) + ", over papers)" : "") + ".</p>" + r.sentences.map(function (t) {
          return "<p>" + esc(t) + "</p>";
        }).join("") + '<div class="charts"><div class="chart">' + sv.join("") + '</div><div class="chart">' + tbl + "</div></div></div>";
    }).catch(function (e) { document.getElementById("ck-res").innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }
})();
