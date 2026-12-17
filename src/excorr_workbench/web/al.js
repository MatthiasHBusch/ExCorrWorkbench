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
      agentJoin();                                    // agent (stage 4)
    });
  }).catch(function (e) { message(e.message, true); });

  /* ---- agent (stage 4): what this page shows, and the campaign and section an agent opens (agent.js); the agent
     changes campaigns through the API, and this page loads them again then (refresh) ----
     state: {campaign: the id of the open campaign, section: target, pool, propose, results, map or check} */
  var agentSection = null;
  function agentJoin() {
    if (!EXR.agent) return;
    var SECTIONS = { target: "target", pool: "pool", propose: "propose", results: "results", map: "map", check: "check-h" };
    EXR.agent.page({
      state: function () {
        var open = C ? C.proposals.filter(function (p) { return p.state === "open"; }).length : 0;
        return { state: { campaign: C ? C.id : null, section: agentSection },
          words: "Active learning: " + (LIST ? LIST.campaigns.length : 0) + " campaigns" + (C ? "; open: " + C.name +
            " (goal " + C.goal + ", " + C.rounds.length + " rounds, " + open + " open proposals, " + C.results.length +
            " results, pool " + ((C.pool || {}).size || 0) + ")" : "; none open") +
            (agentSection ? "; scrolled to " + agentSection : "") };
      },
      apply: function (s) {
        var done = [], refused = EXR.agent.unknown(s, ["campaign", "section"]);
        var p = Promise.resolve();
        if (s.campaign) {
          if (!LIST || !LIST.campaigns.some(function (c) { return c.id === s.campaign; })) {
            p = loadList();                           // created a moment ago by the agent
          }
          p = p.then(function () {
            if (!LIST.campaigns.some(function (c) { return c.id === s.campaign; })) {
              refused.push("campaign: no campaign " + s.campaign);
              return null;
            }
            done.push("campaign");
            return openCampaign(s.campaign);
          });
        }
        return p.then(function () {
          if (s.section != null) {
            var el = document.getElementById(SECTIONS[s.section] || "");
            if (!el) refused.push("section: one of " + Object.keys(SECTIONS).join(", "));
            else {
              var head = el.previousElementSibling && el.id !== "check-h" ? el.previousElementSibling : el;
              if (head.scrollIntoView) head.scrollIntoView({ block: "start" });
              agentSection = s.section;
              done.push("section");
            }
          }
          return { applied: done, refused: refused };
        });
      },
      refresh: function () {
        loadList().then(function () {
          if (C && LIST.campaigns.some(function (c) { return c.id === C.id; })) return openCampaign(C.id);
          if (C) { C = null; document.getElementById("camp").hidden = true; }
          return null;
        }).catch(function () {});
      }
    });
  }
  /* ---- end agent (stage 4) ---- */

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
      if (!C || C.id !== c.id) { draft = {}; editing = null; typed = {}; }   // typed text belongs to one campaign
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
    if (ranking()) {
      el.querySelector(".panel").insertAdjacentHTML("beforeend", lockNote());
      lock(el, function (x) { return x.id === "t-name"; });
    }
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
    if (ranking()) {
      el.querySelector(".panel").insertAdjacentHTML("beforeend", lockNote());
      lock(el.querySelector(".panel"));
    }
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
  function strategyText(s, k, goal, sim) {
    var better = goal === "inhibitor" ? "highest" : "lowest";
    var same = " In every strategy a candidate is skipped when it has the same parent structure as a result of this " +
      "campaign, a pick of this batch or an open proposal (the first InChIKey block of the largest fragment: salt " +
      "forms, acids and stereoisomers of one parent structure count as one). A batch can come out " +
      "shorter than asked when these rules leave too few candidates; the message of the ranking says how many each " +
      "rule skipped.";
    if (s === "exploration") return "Exploration: the candidates with the largest uncertainty come first, whatever " +
      "their predicted value; each pick lowers the uncertainty of its neighbours (placeholder), so the batch spreads " +
      "out." + same;
    if (s === "exploitation") return "Exploitation: the candidates with the " + better + " predicted IP come first. " +
      "A placeholder does not change predicted values, so pure exploitation would take the top values even when " +
      "they are near-identical; therefore a candidate whose similarity (Tanimoto) to a pick of this batch is above " +
      num(sim == null ? 0.7 : sim, 2) + " is skipped (1 switches this off)." + same;
    return "Balanced: score = " + (goal === "inhibitor" ? "" : "−") + "predicted IP + " + num(k, 1) +
      " × uncertainty; with k = 0 this is exploitation, and the larger k, the more the uncertainty counts; each pick " +
      "lowers the uncertainty of its neighbours." + same;
  }

  /* while a ranking of this campaign runs, what it reads cannot be changed (the server refuses it too) */
  function ranking() { return !!(C && C.ranking); }
  function lockNote() {
    return ranking() ? '<p class="small warn">A ranking of this campaign runs: the goal, the target conditions, the ' +
      "pool and the settings of the ranking cannot be changed until it ends or is cancelled.</p>" : "";
  }
  function lock(root, keep) {
    if (!ranking() || !root) return;
    Array.prototype.forEach.call(root.querySelectorAll("input, select, button"), function (x) {
      if (!keep || !keep(x)) x.disabled = true;
    });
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
      '<p class="small"' + (s.strategy === "exploitation" ? "" : " hidden") + '>similarity limit <input type="number" ' +
      'id="s-sim" min="0" max="1" step="0.05" value="' + esc(String(s.similarity == null ? 0.7 : s.similarity)) +
      '" class="rownum" title="exploitation skips a candidate whose Tanimoto to a pick of this batch is above this; 1: no limit"></p>' +
      '<p class="mean-note" id="s-note">' + esc(strategyText(s.strategy, s.k, C.goal, s.similarity)) + "</p>" + lockNote() +
      '<p class="small">batch size <input type="number" id="s-n" min="' + o.batch_range[0] + '" max="' + o.batch_range[1] +
      '" step="1" value="' + esc(String(s.batch_size)) + '" class="rownum"> · ranking model <select id="s-model">' +
      Object.keys(o.models).map(function (m) {
        return '<option value="' + esc(m) + '"' + (s.model === m ? " selected" : "") + ">" + esc(o.models[m]) + "</option>";
      }).join("") + '</select> · each result counts <input type="number" id="s-w" min="' + o.weight_range[0] + '" max="' +
      o.weight_range[1] + '" step="0.5" value="' + esc(String(s.weight)) + '" class="rownum"> times a row of ExCorr 2.0</p>' +
      '<p class="small muted">The ranking model is trained on the training set of the page Predict (ExCorr 2.0 and, if ' +
      "switched on there, your samples) plus this campaign's measured results; this never changes what Predict uses. " +
      "The batch is built one pick at a time: each pick enters the training of the ranking model with its predicted " +
      "value as a placeholder, which lowers the uncertainty of its neighbours (see the strategy for what keeps a batch " +
      "apart). " +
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
      document.getElementById("s-note").textContent = strategyText("balanced", +k.value, C.goal, s.similarity);
    };
    document.getElementById("s-sim").onchange = function () { setSetting({ similarity: this.value }); };
    k.onchange = function () { setSetting({ k: +k.value }); };
    document.getElementById("s-n").onchange = function () { setSetting({ batch_size: this.value }); };
    document.getElementById("s-model").onchange = function () { setSetting({ model: this.value }); };
    document.getElementById("s-w").onchange = function () { setSetting({ weight: this.value }); };
    document.getElementById("s-go").onclick = function () {
      call(base() + "/rank", {}).then(function (j) {
        C.ranking = true; renderTarget(); renderPool(); renderPropose();
        watchJob(j, "propose-job");
      }).catch(function (e) { message(e.message, true); });
    };
    lock(el, function (x) { return x.id === "job-x"; });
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
        if (onDone) onDone(info);
        else if (C && info.campaign === C.id) openCampaign(C.id).then(function () { return loadList(); });
        box = document.getElementById(boxId) || box;
        box.innerHTML = '<span class="muted">' + esc((info.result && info.result.message) || "done") + "</span>";
      } else {
        if (!onDone && C && info.campaign === C.id && C.ranking) {
          C.ranking = false; renderTarget(); renderPool(); renderPropose();
          box = document.getElementById(boxId) || box;
        }
        box.innerHTML = '<span class="warn">' + esc(info.state === "failed" ? "Failed: " + info.error : info.text) + "</span>";
      }
    }
    show(j);
  }

  /* ---------------------------------------------------------------- results and history */
  function colourOf(round) {
    return round >= 1 && round <= ROUND_COLOURS.length ? ROUND_COLOURS[round - 1] : LATER;
  }

  var typed = {};             // proposal id -> {v, sc}: values typed and not saved yet (kept across re-renders)
  var resultsWaiting = false;
  var FREE_IDS = ["r-smi", "r-name", "r-val", "r-sc"];
  var draft = {};             // the "another structure" fields: id -> value typed (kept across re-renders)
  var editing = null;         // an open "correct" editor: {rid, v, s} (kept across re-renders)

  /* ---- agent (stage 4): who entered, corrected or marked something (by, changed_by, marked_by, history) ---- */
  function resultOf(id) {
    return (C.results || []).filter(function (r) { return r.id === id; })[0] || null;
  }
  function whoMark(rec) {
    if (!rec) return "";
    var hist = (rec.history || []).map(function (x) {
      var o = x.old || {}, n = x.new || {};
      return timeOf(x.at) + " corrected by " + (x.by === "agent" ? "an agent" : "you") + ": " +
        (o.value_given || o.IE) + " " + (o.entered_as || "IE") + " to " + (n.value_given || n.IE) + " " + (n.entered_as || "IE");
    });
    var agentDid = rec.by === "agent" || rec.changed_by === "agent" || rec.marked_by === "agent" ||
      (rec.history || []).some(function (x) { return x.by === "agent"; });
    if (!agentDid && !hist.length) return "";
    var title = [rec.by === "agent" ? "entered by an agent" : rec.marked_by === "agent" ? "marked by an agent" :
      (rec.by ? "entered by you" : "")].concat(hist).filter(Boolean).join("\n");
    return ' <span class="badge-agent' + (agentDid ? "" : " plain") + '" title="' + esc(title) + '">' +
      (agentDid ? "agent" : "corrected") + "</span>";
  }
  function historyBox() {
    var log = (C.log || []).slice().reverse();
    if (!log.length) return "";
    return '<details class="history"><summary>History (' + plural(log.length, "change") + ")</summary><ul>" +
      log.map(function (e) {
        return "<li><span class=\"muted\">" + esc(timeOf(e.at)) + "</span> " + (e.by === "agent" ?
          '<span class="badge-agent" title="done by an agent through the app">agent</span> ' : "") + esc(e.what) + "</li>";
      }).join("") + "</ul></details>";
  }
  /* ---- end agent (stage 4) ---- */

  /* what the diversity rules skipped in a round, and picks dropped at the save (campaigns.rank: skipped, dropped) */
  function roundNote(rd) {
    var sk = rd.skipped || {}, parts = [];
    if (sk.result) parts.push(plural(sk.result, "candidate") + " with the same parent structure as a result");
    if (sk.open_proposal) parts.push(plural(sk.open_proposal, "candidate") + " with the same parent structure as an open proposal");
    if (sk.same_structure) parts.push(plural(sk.same_structure, "candidate") + " with the same parent structure as a pick of this batch");
    if (sk.similar) parts.push(plural(sk.similar, "candidate") + " more similar than " + num(rd.similarity, 2) + " (Tanimoto) to a pick");
    var n = rd.proposed != null ? rd.proposed : (rd.proposals || []).length, t = [];
    if (rd.batch_size && n < rd.batch_size) t.push(n + " of " + rd.batch_size + " asked: the batch is shorter.");
    if (parts.length) t.push("Skipped: " + parts.join("; ") + ".");
    (rd.dropped || []).forEach(function (x) { t.push("Dropped " + (x.name || x.smiles) + ": " + x.reason + "."); });
    return t.length ? '<p class="small muted">' + esc(t.join(" ")) + "</p>" : "";
  }

  function valueCell(p) {
    if (p.state === "measured") {
      return ipie(p.measured_IP) + whoMark(resultOf(p.result)) + ' <button data-edit="' + esc(p.result) +
        '">correct</button> <button data-rm="' + esc(p.result) + '">remove</button>';
    }
    if (p.state === "not_measured") return '<span class="muted">not measured</span>' + whoMark({ marked_by: p.marked_by }) +
      ' <button data-undo="' + esc(p.id) + '">undo</button>';
    return '<input type="text" data-v="' + esc(p.id) + '" aria-label="measured value of ' + esc(p.name || p.smiles) + '"> ' +
      '<select data-sc="' + esc(p.id) + '"><option value="IE">IE %</option><option value="IP">IP</option></select> ' +
      '<button data-save="' + esc(p.id) + '">save</button> <button data-nm="' + esc(p.id) + '" title="it leaves the ' +
      'placeholders and is not proposed again">not measured</button>';
  }

  function renderResults() {
    var el = document.getElementById("results"), h = [];
    var a = document.activeElement;
    if (a && a.getAttribute && a.getAttribute("data-v") != null && el.contains(a)) {
      var pid = a.getAttribute("data-v"), still = false;
      (C.proposals || []).forEach(function (p) { if (p.id === pid && p.state === "open") still = true; });
      if (still) {                                     // the row being typed in is unchanged: render when it is left
        if (!resultsWaiting) {
          resultsWaiting = true;
          a.addEventListener("blur", function () {
            resultsWaiting = false;
            setTimeout(function () { if (C) renderResults(); }, 0);
          }, { once: true });
        }
        return;
      }
    }
    h.push('<div class="panel"><p class="small">Enter each measured value when you have it (IE in % or IP); it is ' +
      "saved at once. " + (C.best ? "Best so far: <b>" + ipie(C.best.IP) + "</b> (" + esc(C.best.name || C.best.result) + ")." : "") + "</p>" +
      '<p class="small muted">In the tables of the rounds, "predicted IP" and "model\'s SD" come from the ranking model ' +
      "fitted on measured data only and are what the evaluation compares; \"score at the pick\" is what the ranking used, " +
      "after the placeholders (its values are in the cell's tooltip).</p>" +
      '<p class="actions small"><input type="text" id="r-smi" class="mono" placeholder="SMILES of another structure" size="28"> ' +
      '<input type="text" id="r-name" placeholder="name" size="12"> <input type="text" id="r-val" placeholder="value" size="6"> ' +
      '<select id="r-sc"><option value="IE">IE %</option><option value="IP">IP</option></select> <button id="r-add">Save result</button> ' +
      '<button id="r-table">Results from a table…</button></p><div id="r-src"></div>' +
      '<p class="actions"><button id="r-tr">Add the measured results to my data…</button> <button id="r-ex">Export the results…</button> ' +
      '<span class="small muted">' + (C.to_transfer == null ? "your samples cannot be read at the moment" :
        plural(C.to_transfer, "measured result") + " not in your data now") + '</span></p><div id="r-trbox"></div></div>');
    var rounds = (C.history || []).slice().reverse();
    rounds.forEach(function (rd) {
      h.push('<div class="round"><h3><span class="legend-r"><span><i style="background:' + colourOf(rd.round) + '"></i></span></span>Round ' +
        esc(rd.round) + "</h3><p class=\"meta\">" + esc(timeOf(rd.created_at)) + " · " + esc(rd.strategy) +
        (rd.strategy === "balanced" ? " (k " + esc(num(rd.k, 1)) + ")" : "") + " · " + esc(rd.model) + " · trained on " +
        esc(rd.training ? rd.training.label : "") + " · " + plural(rd.eligible || 0, "eligible candidate") +
        (rd.best_so_far ? " · best so far: " + ipie(rd.best_so_far.IP) + " (" + esc(rd.best_so_far.name || rd.best_so_far.result) + ")" : "") +
        "</p>" + roundNote(rd) +
        '<table class="al"><thead><tr><th class="num">#</th><th>name</th><th>SMILES</th>' +
        '<th class="num" title="from the ranking model fitted on measured data only (no placeholder); compared with the ' +
        'measured value in the evaluation">predicted IP</th><th class="num" title="the model\'s SD, without the ' +
        'measurement scatter">model\'s SD</th><th class="num" title="the score the ranking gave this candidate when it ' +
        'was picked, from the values after the placeholders of this batch and of open proposals">score at the pick</th>' +
        "<th>measured</th><th>state</th></tr></thead><tbody>" +
        rd.proposals.map(function (p) {
          var old = p.prediction_from !== "measured" && ((p.rank || 1) > 1 || (rd.placeholders_open || 0) > 0);
          var rk = p.rank_IP != null ? "ranking value after the placeholders: " + num(p.rank_IP) + " IP, SD " + num(p.rank_sd) : "";
          return '<tr data-key="' + esc(p.key) + '"><td class="num">' + esc(p.rank) + "</td><td>" + esc(p.name) +
            '</td><td class="smi mono" title="' + esc(p.smiles) + '">' + esc(p.smiles) + '</td><td class="num">' +
            ipie(p.predicted_IP) + (old ? ' <span class="muted" title="stored before predictions were taken from measured ' +
            'data only">(with placeholders)</span>' : "") + '</td><td class="num">' + num(p.predicted_sd) +
            '</td><td class="num"' + (rk ? ' title="' + esc(rk) + '"' : "") + ">" + num(p.score) +
            '</td><td class="meas">' + valueCell(p) + '</td><td><span class="state ' + esc(p.state) + '">' +
            esc(p.state === "open" ? "open (placeholder)" : p.state.replace("_", " ")) + "</span></td></tr>";
        }).join("") + "</tbody></table></div>");
    });
    var free = (C.results || []).filter(function (r) { return !r.proposal; });
    if (free.length) {
      h.push('<div class="round"><h3>Results not proposed by a round</h3><table class="al"><thead><tr><th>name</th><th>SMILES</th>' +
        "<th>measured</th><th>entered</th></tr></thead><tbody>" + free.map(function (r) {
          return '<tr data-key="' + esc(r.key) + '"><td>' + esc(r.name) + '</td><td class="smi mono" title="' + esc(r.smiles) + '">' +
            esc(r.smiles) + "</td><td>" + ipie(r.IP) + whoMark(r) + ' <button data-edit="' + esc(r.id) + '">correct</button> <button data-rm="' +
            esc(r.id) + '">remove</button></td><td class="small">' + esc(timeOf(r.measured_at)) + "</td></tr>";
        }).join("") + "</tbody></table></div>");
    }
    h.push(historyBox());                             // agent (stage 4): who changed what
    var focused = a && a.id && (FREE_IDS.indexOf(a.id) >= 0 || a.id === "ed-v") && el.contains(a) ? a.id : null;
    el.innerHTML = h.join("");
    FREE_IDS.forEach(function (fid) {                 // what was typed for another structure stays
      var x = document.getElementById(fid);
      if (!x) return;
      if (draft[fid] != null) x.value = draft[fid];
      x.oninput = x.onchange = function () { draft[fid] = x.value; };
    });
    Array.prototype.forEach.call(el.querySelectorAll("[data-v]"), function (inp) {
      var t = typed[inp.getAttribute("data-v")];
      var sc = byData(el, "data-sc", inp.getAttribute("data-v"));
      if (t) { inp.value = t.v; if (sc) sc.value = t.sc; }
      inp.oninput = function () { typed[inp.getAttribute("data-v")] = { v: inp.value, sc: sc ? sc.value : "IE" }; };
      if (sc) sc.onchange = function () { typed[inp.getAttribute("data-v")] = { v: inp.value, sc: sc.value }; };
    });
    wireResults(el);
    if (editing) {                                    // an open "correct" editor stays open with what was typed
      var eb = byData(el, "data-edit", editing.rid);
      if (eb) openEditor(eb, editing); else editing = null;
    }
    if (focused && document.getElementById(focused)) document.getElementById(focused).focus();
    renderEvaluation();
  }

  /* the element with this attribute value (ids are compared as text, never put into a CSS selector) */
  function byData(root, attr, value) {
    var hit = null;
    Array.prototype.forEach.call(root.querySelectorAll("[" + attr + "]"), function (x) {
      if (!hit && x.getAttribute(attr) === value) hit = x;
    });
    return hit;
  }

  function wireResults(el) {
    document.getElementById("r-add").onclick = function () {
      call(base() + "/results", { smiles: document.getElementById("r-smi").value, name: document.getElementById("r-name").value,
        value: document.getElementById("r-val").value, scale: document.getElementById("r-sc").value }).then(function (r) {
        draft = {};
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
        var id = b.dataset.save, inp = byData(el, "data-v", id), sc = byData(el, "data-sc", id);
        call(base() + "/results", { proposal: id, value: inp ? inp.value : "", scale: sc ? sc.value : "IE" }).then(function (r) {
          delete typed[id];
          if (inp) inp.blur();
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
      b.onclick = function () { openEditor(b, { rid: b.dataset.edit, v: "", s: "IE" }); };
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

  /* the "correct" editor of a result in the cell of its button; what is typed is kept in `editing` */
  function openEditor(b, state) {
    var td = b.parentNode, rid = state.rid;
    editing = { rid: rid, v: state.v || "", s: state.s || "IE" };
    td.innerHTML = '<input type="text" id="ed-v" size="6"> <select id="ed-s"><option value="IE">IE %</option>' +
      '<option value="IP">IP</option></select> <button id="ed-ok">save</button> <button id="ed-x">cancel</button>';
    var v = document.getElementById("ed-v"), s = document.getElementById("ed-s");
    v.value = editing.v; s.value = editing.s;
    v.oninput = function () { if (editing) editing.v = v.value; };
    s.onchange = function () { if (editing) editing.s = s.value; };
    document.getElementById("ed-x").onclick = function () { editing = null; renderResults(); };
    document.getElementById("ed-ok").onclick = function () {
      call(base() + "/results/" + encodeURIComponent(rid), { value: v.value, scale: s.value }).then(function (r) {
        editing = null; took(r, r.message); renderResults(); loadMap();
      }).catch(function (e) { message(e.message, true); });
    };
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

  /* ---------------------------------------------------------------- evaluation: predictions stored at proposal time
     against the values measured afterwards (campaigns.evaluation, part of the campaign's answer) */
  var INK = "#1f2328", MUTED = "#5d646d", GRID = "#eceef0";

  function stat(x, d) { return x == null ? "–" : num(x, d == null ? 2 : d); }

  function roundLabel(r) { return "round " + r.round + (r.strategy ? " (" + r.strategy + ")" : ""); }

  /* the x axis of plots A and B: one band per round; labels turned when the bands are narrow */
  function bandAxis(rounds, L, W, R, base) {
    var n = Math.max(rounds.length, 1), bw = (W - L - R) / n, turn = bw < 120, s = [];
    rounds.forEach(function (r, i) {
      var x0 = L + i * bw, cx = x0 + bw / 2;
      if (i % 2 === 1) s.push('<rect x="' + x0 + '" y="10" width="' + bw + '" height="' + (base - 10) + '" fill="#f6f7f8"/>');
      s.push(turn ? '<text transform="translate(' + cx + "," + (base + 12) + ') rotate(-35)" text-anchor="end">' +
        esc(roundLabel(r)) + "</text>" : '<text x="' + cx + '" y="' + (base + 16) + '" text-anchor="middle">' +
        esc(roundLabel(r)) + "</text>");
    });
    return { bw: bw, svg: s.join(""), bottom: turn ? 90 : 40 };
  }

  function yAxis(lo, hi, L, W, R, sy, label, top, base) {
    var s = [];
    ticks(lo, hi, 5).forEach(function (v) {
      s.push('<line x1="' + L + '" x2="' + (W - R) + '" y1="' + sy(v) + '" y2="' + sy(v) + '" stroke="' + GRID + '"/>' +
        '<text x="' + (L - 6) + '" y="' + (sy(v) + 4) + '" text-anchor="end">' + esc(num(v, 1)) + "</text>");
    });
    s.push('<text transform="translate(12,' + ((top + base) / 2) + ') rotate(-90)" text-anchor="middle">' + esc(label) + "</text>");
    return s.join("");
  }

  function plotA(ev) {
    var rounds = ev.rounds, W = 1180, L = 50, R = 12, T = 10;
    var turn = (W - L - R) / Math.max(rounds.length, 1) < 120, B = turn ? 90 : 40, Hh = 330 + (turn ? 50 : 0), base = Hh - B;
    var open = (C.proposals || []).filter(function (p) { return p.state === "open" && p.predicted_IP != null; });
    var vals = [];
    ev.samples.forEach(function (p) {
      vals.push(p.predicted_IP, p.IP);
      if (p.predicted_lo != null) vals.push(p.predicted_lo, p.predicted_hi);
    });
    open.forEach(function (p) { vals.push(p.predicted_IP); });
    if (!vals.length) return "";
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), pad = (hi - lo) * 0.08 || 0.2;
    lo -= pad; hi += pad;
    var sy = function (v) { return base - (v - lo) / (hi - lo) * (base - T); };
    var ax = bandAxis(rounds, L, W, R, base), s = [];
    s.push('<svg width="' + W + '" height="' + Hh + '" role="img" aria-label="predicted and measured IP by batch">');
    s.push(ax.svg + yAxis(lo, hi, L, W, R, sy, "IP", T, base));
    if (lo < 0 && hi > 0) s.push('<line x1="' + L + '" x2="' + (W - R) + '" y1="' + sy(0) + '" y2="' + sy(0) +
      '" stroke="' + MUTED + '" stroke-dasharray="4 3"/>');
    rounds.forEach(function (r, i) {
      var meas = ev.samples.filter(function (p) { return p.round === r.round; });
      var op = open.filter(function (p) { return p.round === r.round; });
      var items = meas.map(function (p) { return { m: p, rank: p.rank }; }).concat(op.map(function (p) { return { o: p, rank: p.rank }; }));
      items.sort(function (a, b) { return (a.rank || 0) - (b.rank || 0); });
      var col = colourOf(r.round), x0 = L + i * ax.bw;
      items.forEach(function (it, j) {
        var x = (x0 + (j + 0.5) / items.length * ax.bw).toFixed(1);
        if (it.o) {
          var o = it.o;
          s.push('<circle cx="' + x + '" cy="' + sy(o.predicted_IP).toFixed(1) + '" r="3.5" fill="#ffffff" stroke="' + col +
            '" stroke-opacity="0.45" stroke-width="1.2"><title>' + esc((o.name || o.smiles) + ", round " + o.round + ", rank " +
            o.rank + ": open, predicted " + num(o.predicted_IP) + " IP (SD " + num(o.predicted_sd) + ")") + "</title></circle>");
          return;
        }
        var p = it.m, t = esc((p.name || p.smiles) + ", round " + p.round + ", rank " + p.rank + ": predicted " +
          num(p.predicted_IP) + " IP (model's SD " + stat(p.predicted_sd) + ", expected SD of a measurement " +
          stat(p.predicted_sd_new) + "), measured " + num(p.IP) + " IP (IE " + EXR.ieText(p.IP) + "), difference " +
          num(p.difference) + (p.prediction_from === "with placeholders" ? "; prediction stored with placeholders" : "") +
          (p.measured_after_round ? "; measured after round " + p.measured_after_round + " was proposed" : ""));
        s.push('<g class="evc" data-key="' + esc(p.key) + '" style="cursor:pointer"><title>' + t + "</title>");
        if (p.predicted_lo != null && p.predicted_hi != null) s.push('<line x1="' + x + '" x2="' + x + '" y1="' + sy(p.predicted_lo).toFixed(1) +
          '" y2="' + sy(p.predicted_hi).toFixed(1) + '" stroke="' + MUTED + '" stroke-width="0.8" stroke-opacity="0.6"/>');
        s.push('<line x1="' + x + '" x2="' + x + '" y1="' + sy(p.predicted_IP).toFixed(1) + '" y2="' + sy(p.IP).toFixed(1) +
          '" stroke="' + col + '" stroke-width="1.4"/>' +
          '<circle cx="' + x + '" cy="' + sy(p.predicted_IP).toFixed(1) + '" r="3.5" fill="#ffffff" stroke="' + col + '" stroke-width="1.2"/>' +
          '<circle cx="' + x + '" cy="' + sy(p.IP).toFixed(1) + '" r="3.5" fill="' + col + '" stroke="#ffffff" stroke-width="0.8"/>' +
          '<rect x="' + (x - 6) + '" y="' + Math.min(sy(p.predicted_IP), sy(p.IP)).toFixed(1) + '" width="12" height="' +
          Math.max(4, Math.abs(sy(p.predicted_IP) - sy(p.IP))).toFixed(1) + '" fill="transparent"/></g>');
      });
    });
    s.push("</svg>");
    return s.join("") + '<div class="legend-r"><span>open circle: predicted at proposal</span><span>filled circle: measured' +
      "</span><span>thin grey whisker: predicted 90 % interval (where stored)</span><span>light open circle alone: open proposal</span>" +
      (lo < 0 && hi > 0 ? "<span>dashed: IP 0</span>" : "") + "<span>colour: round (grey after round 6)</span></div>";
  }

  function plotB(ev) {
    var rounds = ev.rounds, W = 1180, L = 50, R = 12, T = 10;
    var turn = (W - L - R) / Math.max(rounds.length, 1) < 120, B = turn ? 90 : 40, Hh = 240 + (turn ? 50 : 0), base = Hh - B;
    // compared: the proposals with an SD expected for a new measurement (stored, or from the stored 90 % interval)
    var err = function (r) { return r.with_sd_new ? r.mae_sd_new : null; };
    var vals = [0];
    rounds.forEach(function (r) { if (err(r) != null) vals.push(err(r)); if (r.mean_sd_new != null) vals.push(r.mean_sd_new); });
    var hi = Math.max.apply(null, vals) * 1.15 || 1;
    var sy = function (v) { return base - v / hi * (base - T); };
    var ax = bandAxis(rounds, L, W, R, base), s = [], line = [];
    s.push('<svg width="' + W + '" height="' + Hh + '" role="img" aria-label="mean absolute error and expected SD of a measurement by batch">');
    s.push(ax.svg + yAxis(0, hi, L, W, R, sy, "IP", T, base));
    rounds.forEach(function (r, i) {
      var cx = L + (i + 0.5) * ax.bw, e = err(r), bw = Math.min(40, ax.bw * 0.35);
      var left = r.without_sd_new ? ", " + r.without_sd_new + " measured without a stored interval left out" : "";
      if (e != null) {
        var hollow = r.with_sd_new < 2;
        s.push('<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + sy(e).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' +
          (base - sy(e)).toFixed(1) + '" fill="' + (hollow ? "#ffffff" : "#4c78a8") + '" stroke="#4c78a8"><title>' +
          esc(roundLabel(r) + ": mean absolute error " + num(e) + " IP, n = " + r.with_sd_new + (hollow ? " (one value: its difference)" : "") + left) +
          "</title></rect>");
        if (hollow) s.push('<text x="' + cx + '" y="' + (sy(e) - 4).toFixed(1) + '" text-anchor="middle">n=1</text>');
      } else if (r.without_sd_new) {
        s.push('<text x="' + cx + '" y="' + (base - 6) + '" text-anchor="middle" fill="' + MUTED + '">' +
          esc(r.without_sd_new + " without interval") + "</text>");
      }
      if (r.mean_sd_new != null && r.with_sd_new) line.push([cx, sy(r.mean_sd_new), r]);
    });
    if (line.length > 1) s.push('<polyline fill="none" stroke="#f58518" stroke-width="1.2" points="' + line.map(function (q) {
      return q[0].toFixed(1) + "," + q[1].toFixed(1); }).join(" ") + '"/>');
    line.forEach(function (q) {
      s.push('<circle cx="' + q[0].toFixed(1) + '" cy="' + q[1].toFixed(1) + '" r="3.5" fill="#f58518" stroke="#ffffff"><title>' +
        esc(roundLabel(q[2]) + ": mean expected SD of a measurement " + num(q[2].mean_sd_new) + " IP, n = " + q[2].with_sd_new) + "</title></circle>");
    });
    s.push("</svg>");
    var out = 0;
    rounds.forEach(function (r) { out += r.without_sd_new || 0; });
    return s.join("") + '<div class="legend-r"><span><i style="background:#4c78a8;border-radius:0"></i>mean absolute error ' +
      "(hollow: one measured value)</span><span><i style=\"background:#f58518\"></i>expected SD of a measurement (model " +
      "uncertainty plus measurement scatter), mean over the same proposals</span>" +
      (out ? "<span>" + esc(plural(out, "measured proposal") + " without a stored interval left out of this plot") + "</span>" : "") + "</div>";
  }

  function plotC(ev) {                                 // measured against predicted, coloured by round
    var pts = ev.samples, W = 380, Hh = 320, L = 46, R = 12, T = 12, B = 40;
    var vals = [];
    pts.forEach(function (p) { vals.push(p.predicted_IP, p.IP); });
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), pad = (hi - lo) * 0.08 || 0.2;
    lo -= pad; hi += pad;
    var sx = function (v) { return L + (v - lo) / (hi - lo) * (W - L - R); };
    var sy = function (v) { return Hh - B - (v - lo) / (hi - lo) * (Hh - T - B); };
    var s = [];
    s.push('<svg width="' + W + '" height="' + Hh + '" role="img" aria-label="measured against predicted IP">');
    s.push('<rect x="' + L + '" y="' + T + '" width="' + (W - L - R) + '" height="' + (Hh - T - B) + '" fill="none" stroke="#d9dcdf"/>');
    ticks(lo, hi, 5).forEach(function (v) {
      s.push('<line x1="' + sx(v) + '" x2="' + sx(v) + '" y1="' + (Hh - B) + '" y2="' + (Hh - B + 4) + '" stroke="' + MUTED + '"/>' +
        '<text x="' + sx(v) + '" y="' + (Hh - B + 16) + '" text-anchor="middle">' + esc(num(v, 1)) + "</text>");
      s.push('<line x1="' + (L - 4) + '" x2="' + L + '" y1="' + sy(v) + '" y2="' + sy(v) + '" stroke="' + MUTED + '"/>' +
        '<text x="' + (L - 6) + '" y="' + (sy(v) + 4) + '" text-anchor="end">' + esc(num(v, 1)) + "</text>");
    });
    s.push('<line x1="' + sx(lo) + '" y1="' + sy(lo) + '" x2="' + sx(hi) + '" y2="' + sy(hi) + '" stroke="' + MUTED + '" stroke-dasharray="4 3"/>');
    s.push('<text x="' + ((L + W - R) / 2) + '" y="' + (Hh - 6) + '" text-anchor="middle">predicted IP (at proposal)</text>');
    s.push('<text transform="translate(12,' + ((T + Hh - B) / 2) + ') rotate(-90)" text-anchor="middle">measured IP</text>');
    pts.forEach(function (p) {
      s.push('<circle cx="' + sx(p.predicted_IP).toFixed(1) + '" cy="' + sy(p.IP).toFixed(1) + '" r="3.5" fill="' +
        colourOf(p.round) + '" stroke="#ffffff" stroke-width="0.8"><title>' + esc((p.name || p.smiles) + ", round " + p.round +
        ": predicted " + num(p.predicted_IP) + ", measured " + num(p.IP) + " IP (IE " + EXR.ieText(p.IP) + ")") + "</title></circle>");
    });
    s.push("</svg>");
    var rs = {};
    pts.forEach(function (p) { rs[p.round] = true; });
    return s.join("") + '<div class="legend-r">' + Object.keys(rs).map(Number).sort(function (a, b) { return a - b; }).map(function (r) {
      return '<span><i style="background:' + colourOf(r) + '"></i>round ' + r + "</span>";
    }).join("") + "<span>dashed: measured = predicted</span></div>";
  }

  /* the value with the compound's name on one line, cut with an ellipsis (the whole name in the title) */
  function bestText(b) {
    return b ? '<span class="evbest" title="' + esc(b.name || "") + '">' + ipie(b.IP) + " " + esc(b.name || "") + "</span>" : "–";
  }

  function evalRow(r, label) {
    var one = r.measured === 1;
    return "<tr><td>" + label + '</td><td class="num">' + esc(r.proposed) + " / " + esc(r.measured) + " / " + esc(r.open) + " / " +
      esc(r.not_measured) + '</td><td class="num">' + stat(r.mean_predicted) + '</td><td class="num">' + stat(r.mean_measured) +
      '</td><td class="num">' + (one ? "difference " + stat(r.difference) : stat(r.bias)) + '</td><td class="num">' +
      (one ? "–" : stat(r.mae)) + '</td><td class="num">' + (one ? "–" : stat(r.rmse)) + '</td><td class="num">' +
      (r.with_interval ? esc(r.in_interval) + " of " + esc(r.with_interval) : "–") + '</td><td class="num">' + stat(r.spearman) +
      '</td><td class="num">' + stat(r.mean_sd_new) + (r.without_sd_new && r.with_sd_new ? ' <span class="muted">(n=' +
      esc(r.with_sd_new) + ")</span>" : "") + '</td><td class="num">' + stat(r.mean_sd) +
      '</td><td class="num">n=' + esc(r.measured) + "</td><td>" + bestText(r.best) +
      "</td><td>" + bestText(r.best_so_far || r.best) + "</td></tr>";
  }

  function renderEvaluation() {
    var el = document.getElementById("evaluation"), ev = C.evaluation;
    if (!el) return;
    if (!ev || !ev.rounds.length) { el.innerHTML = '<p class="small muted">The evaluation appears when a batch has been proposed.</p>'; return; }
    var head = '<div class="evwrap"><table class="al evtab"><thead><tr><th>round</th><th class="num">proposed / measured / open / not measured</th>' +
      '<th class="num">mean predicted IP</th><th class="num">mean measured IP</th><th class="num">bias (measured − predicted)</th>' +
      '<th class="num">mean abs. error</th><th class="num">RMSE</th><th class="num">inside 90 % interval</th>' +
      '<th class="num">rank correlation (from 4 values)</th><th class="num">expected SD of a measurement (model ' +
      'uncertainty plus measurement scatter)</th><th class="num">model\'s SD (without measurement scatter)</th><th class="num">n</th>' +
      "<th>best of the round</th><th>best so far</th></tr></thead><tbody>" + ev.rounds.map(function (r) {
        return evalRow(r, esc(roundLabel(r)) + (r.model ? ' <span class="muted">' + esc(r.model) + "</span>" : ""));
      }).join("") + evalRow(ev.all, "<b>all rounds</b>") + "</tbody></table></div>";
    var rows = '<table class="al"><thead><tr><th>round</th><th class="num">rank</th><th>name</th><th class="num">predicted IP ' +
      "(model's SD)</th>" +
      '<th class="num">90 % interval</th><th class="num">measured IP (IE)</th><th class="num">difference</th></tr></thead><tbody>' +
      ev.samples.map(function (p) {
        var notes = [];
        if (p.prediction_from === "with placeholders") notes.push("prediction stored with placeholders");
        if (p.measured_after_round) notes.push("measured after round " + p.measured_after_round + " was proposed; shown in round " +
          p.round + " with the prediction stored then");
        return '<tr data-key="' + esc(p.key) + '"><td>' + esc(p.round) + (p.measured_after_round ? ' <span class="muted" title="' +
          esc(notes[notes.length - 1]) + '">(measured after round ' + esc(p.measured_after_round) + ")</span>" : "") +
          '</td><td class="num">' + esc(p.rank) + "</td><td>" + esc(p.name || p.smiles) +
          (p.prediction_from === "with placeholders" ? ' <span class="muted" title="stored before predictions were taken from ' +
            'measured data only">(prediction stored with placeholders)</span>' : "") +
          '</td><td class="num">' + num(p.predicted_IP) + " (" + stat(p.predicted_sd) + ')</td><td class="num">' +
          (p.predicted_lo != null ? num(p.predicted_lo) + " to " + num(p.predicted_hi) : "–") + '</td><td class="num">' + ipie(p.IP) +
          '</td><td class="num">' + num(p.difference) + "</td></tr>";
      }).join("") + "</tbody></table>";
    var np = ev.not_proposed.count ? '<p class="small muted">Not proposed, no prediction (not in these numbers): ' +
      ev.not_proposed.results.map(function (r) { return esc(r.name); }).join(", ") + ".</p>" : "";
    el.innerHTML = '<div class="panel"><p class="small muted">Each measured proposal is compared with the prediction stored ' +
      "when it was proposed (never with a model trained on its measured value). Errors in IP; n beside every " +
      "statistic; a round with one measured value shows its difference only.</p>" + head +
      (ev.sentences || []).map(function (t) { return "<p>" + esc(t) + "</p>"; }).join("") + np +
      '<p class="actions"><button id="ev-ex">Export the evaluation…</button> <span class="small muted">.xlsx: the ' +
      "measured proposals and the per-round table (two sheets); .csv: the measured proposals only (one file)</span></p></div>" +
      (ev.samples.length || (C.proposals || []).some(function (p) { return p.state === "open"; }) ?
        "<h3>Predicted and measured, by batch</h3>" + '<div class="chart" style="overflow-x:auto">' + plotA(ev) + "</div>" : "") +
      (ev.samples.length ? "<h3>Error and expected SD of a measurement, by batch</h3>" + '<div class="chart" style="overflow-x:auto">' +
        plotB(ev) + "</div>" + '<div class="charts"><div class="chart"><h3 class="small">Measured against predicted</h3>' + plotC(ev) +
        '</div><div class="chart"><div class="tbl">' + rows + "</div></div></div>" : "");
    document.getElementById("ev-ex").onclick = function () {
      EXR.chooseFile({ kind: "save", purpose: "export", title: "Export the evaluation (.xlsx with the per-round table; .csv: proposals only)",
        initialfile: "campaign_evaluation.xlsx" }).then(function (p) {
        if (!p) return null;
        return call(base() + "/export", { path: p, what: "evaluation" }).then(function (r) {
          message("Exported to " + r.path + (/\.csv$/i.test(r.path) ? " (the measured proposals; the per-round table is in an .xlsx export)" : "") + ".");
        });
      }).catch(function (e) { message(e.message, true); });
    };
    Array.prototype.forEach.call(el.querySelectorAll("g.evc"), function (g) {
      g.addEventListener("click", function () {
        var rows_ = document.querySelectorAll("#results tr[data-key]");
        Array.prototype.forEach.call(rows_, function (tr) { tr.classList.remove("hl"); });
        var row = Array.prototype.filter.call(rows_, function (tr) { return tr.getAttribute("data-key") === g.getAttribute("data-key"); })[0];
        if (row) { row.classList.add("hl"); row.scrollIntoView({ block: "center" }); }
      });
    });
  }

  /* ---------------------------------------------------------------- the map */
  var MAPW = 760, MAPH = 460, mapStatic = null, mapSeq = 0;
  var LAYER_TEXT = { excorr: "ExCorr 2.0", tested: "tested (a result)", batch: "open proposals (this and earlier rounds)",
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
    var id = C.id, lay = C.settings.map.layout, seq = ++mapSeq;
    var held = mapStatic && mapStatic.campaign === id && mapStatic.layout === lay ? mapStatic.version : "";
    EXR.api(base() + "/map?layout=" + encodeURIComponent(lay) + (held ? "&have=" + encodeURIComponent(held) : "")).then(function (r) {
      // an answer is used only if it is the latest asked and still fits what the page shows (campaign, layout, version)
      if (seq !== mapSeq || !C || C.id !== id || C.settings.map.layout !== lay) return;
      if (r.ready && r.layout !== lay) return;
      if (r.ready && !r.static && (!mapStatic || mapStatic.campaign !== id || mapStatic.layout !== lay ||
          mapStatic.version !== r.static_version)) {
        mapStatic = null; loadMap(); return;          // the pool or the layout changed meanwhile: ask for everything
      }
      var note = document.getElementById("m-note");
      if (!r.ready) {
        var st = r.status || {};
        note.textContent = "The map is being prepared (" + (st.message || st.state || "") + "); it appears here when ready.";
        mapTimer = setTimeout(loadMap, 3000);
        return;
      }
      if (r.static) {                                  // background and pool: kept until the pool or the layout changes
        mapStatic = { campaign: id, layout: lay, version: r.static_version, background: r.background,
          pool: r.points.filter(function (p) { return p.layers[0] === "pool"; }) };
        r.points = r.points.filter(function (p) { return p.layers[0] !== "pool"; });
      }
      if (!r.static && r.placed_now && r.placed_now.length) {          // pool points placed by this call
        var at = {};
        r.placed_now.forEach(function (q) { at[q.key] = q; });
        mapStatic.pool.forEach(function (p) { if (at[p.key]) { p.x = at[p.key].x; p.y = at[p.key].y; } });
      }
      var gone = {};
      r.used.forEach(function (k) { gone[k] = 1; });
      r.points.forEach(function (p) { gone[p.key] = 1; });
      r.background = mapStatic.background;
      r.points = r.points.concat(mapStatic.pool.filter(function (p) { return !gone[p.key]; }));
      mapData = r;
      note.textContent = r.pending ? "Placing " + r.pending.toLocaleString("en") + " more structures on the map…" :
        (r.unplaced ? r.unplaced + " structures have no position on this layout." : "");
      renderLegend(); drawMap();
      if (r.pending) mapTimer = setTimeout(loadMap, 1500);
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
    if (L === "batch") lines.push("open proposal of round " + esc(p.round) + ", rank " + esc(p.rank) + ": predicted " +
      ipie(p.predicted_IP) + ", SD " + num(p.predicted_sd));
    else if (p.IP != null) lines.push("measured " + ipie(p.IP) + ", round " + esc(p.round));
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
        esc(e.problem) + "</span>" : ", " + esc(e.folds) + " folds, " + esc(secs(e.expected_seconds)) + " on a fast PC");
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
          '" text-anchor="middle">' + esc(x.quintile) + "</text>");
      });
      sv.push('<text x="' + ((L + W - R) / 2) + '" y="' + (Hh - 8) + '" text-anchor="middle">fifth of the uncertainty (1 = smallest)</text>');
      sv.push('<text transform="translate(12,' + ((T + Hh - B) / 2) + ') rotate(-90)" text-anchor="middle">mean abs. error (IP)</text></svg>');
      var tbl = '<table class="al"><thead><tr><th>fifth</th><th class="num">rows</th><th class="num">uncertainty</th>' +
        '<th class="num">MAE (IP)</th></tr></thead><tbody>' + q.map(function (x) {
          return "<tr><td>" + esc(x.quintile) + '</td><td class="num">' + esc(x.rows) + '</td><td class="num">' + num(x.unc_lo) + "–" +
            num(x.unc_hi) + '</td><td class="num">' + num(x.mae) + "</td></tr>";
        }).join("") + "</tbody></table>";
      document.getElementById("ck-res").innerHTML = '<div class="panel"><p><b>' + plural(r.rows, "row") + " of " +
        plural(r.papers, "paper") + "</b>, " + esc(r.folds) + " folds, model " + esc(r.settings.model) + " (" + esc(r.uncertainty) +
        "), " + esc(r.settings.training) + ". Coverage of the 90 % interval: <b>" + num(100 * r.coverage90, 0) + " %</b>; " +
        "rank correlation of uncertainty and absolute error: <b>" + num(s.rho) + "</b>" + (s.lo != null ? " (95 % interval " +
        num(s.lo) + " to " + num(s.hi) + ", over papers)" : " (" + esc(s.no_interval || "no interval") + ")") + ".</p>" +
        (r.structure_in_training != null ? '<p class="small muted">' + esc(Number(r.structure_in_training).toLocaleString("en")) +
          " of the held-out rows had their structure in the training rows from other papers: the same compound can stay " +
          "in training when its paper is held out.</p>" : "") + (r.sentences || []).map(function (t) {
          return "<p>" + esc(t) + "</p>";
        }).join("") + '<div class="charts"><div class="chart">' + sv.join("") + '</div><div class="chart">' + tbl + "</div></div></div>";
    }).catch(function (e) { document.getElementById("ck-res").innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }
})();
