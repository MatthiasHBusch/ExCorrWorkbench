/* Prediction page: compounds and conditions in, predictions with their uncertainty metrics out (see prediction.py and
   modeling/uncertainty.py). The models of the loaded build are prepared once in the background; this page shows the
   progress. Values in the scale chosen in the header (IP or IE), the other one beside it. One row per result; a
   click on the row opens its details under it. */
"use strict";
(function () {
  var esc = EXR.esc;
  var FIELDS = [["name", "name", 9], ["smiles", "SMILES", 22], ["metal", "base metal", 5], ["alloy", "alloy as printed", 10],
    ["medium", "medium", 12],
    ["conc", "conc.", 6], ["conc_unit", "unit", 5], ["temperature_C", "T °C", 5], ["duration_h", "time h", 5],
    ["pH", "pH", 4], ["method", "method", 13]];
  var EXAMPLE = [
    { name: "benzotriazole, steel", smiles: "c1ccc2[nH]nnc2c1", alloy: "mild steel", medium: "1 M HCl", conc: "1",
      conc_unit: "mM", temperature_C: "30", duration_h: "24", method: "weight loss" },
    { name: "5-chlorosalicylic acid, AZ31", smiles: "O=C(O)c1cc(Cl)ccc1O", alloy: "AZ31B", medium: "0.5 wt.% NaCl",
      conc: "50", conc_unit: "mM", temperature_C: "25", duration_h: "24", method: "H2 evolution" },
    { name: "cubane, steel", smiles: "C12C3C4C1C5C2C3C45", metal: "Fe", medium: "1 M HCl", conc: "1", conc_unit: "mM",
      temperature_C: "30", duration_h: "24", method: "weight loss" }
  ];
  var STORE_KEY = "exr.predict";
  var S = EXR.store.get(STORE_KEY, null) || {};
  var rows = S.rows && S.rows.length ? S.rows.map(function (r) {     // rows saved by an older page: "where"
    if (r.where && !r.metal && !r.alloy) r.alloy = r.where;
    delete r.where;
    return r;
  }) : [{}];
  var chosen = S.models || null;          // model names; null: the defaults of the server
  var status = null, result = null, polling = false, misses = 0;
  var open = {};                          // result rows whose details are shown (by index); none after a new prediction

  function save() { EXR.store.set(STORE_KEY, { rows: rows, models: chosen }); }

  /* ---------------------------------------------------------------- start */
  EXR.api("meta").then(function (meta) {
    EXR.renderFooter(meta);
    if (!meta.data) {
      document.getElementById("main").innerHTML = '<div id="chooser"></div>';
      EXR.renderDataChooser(document.getElementById("chooser"), meta);
      return;
    }
    renderTable();
    wire();
    refresh(true);
  }).catch(function (e) { message(e.message, true); });

  function message(text, bad) {
    document.getElementById("msg").innerHTML = text ? '<p class="' + (bad ? "warn" : "small muted") + '">' + esc(text) + "</p>" : "";
  }

  /* ---------------------------------------------------------------- models and their preparation */
  function refresh(start) {
    return EXR.api("predict/status").then(function (st) {
      status = st;
      if (!chosen) chosen = st.default_models.slice();
      renderPrep();
      var need = !ready() || !st.calibrated;
      if (start && need && !st.preparing) return prepare();
      if (st.preparing) poll();
      return null;
    }).catch(function (e) { document.getElementById("prep").innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }

  function prepare() {
    return EXR.api("predict/prepare", { models: chosen }).then(function (st) { status = st; renderPrep(); poll(); });
  }

  function poll() {
    if (polling) return;
    polling = true;
    setTimeout(function () {
      polling = false;
      EXR.api("predict/status").then(function (st) {
        misses = 0;
        status = st;
        renderPrep();
        if (st.preparing) poll();
      }).catch(function () {                        // a hiccup: ask again; a stopped server: say so and stop asking
        if (++misses < 5) { poll(); return; }
        document.getElementById("prep").innerHTML = '<p class="warn">The workbench does not answer (stopped?). ' +
          "Start it again and reload this page.</p>";
      });
    }, 1500);
  }

  function ready() {
    return status && chosen && chosen.length && chosen.every(function (m) { return status.ready_models.indexOf(m) >= 0; });
  }

  function renderPrep() {
    var st = status, box = document.getElementById("prep");
    if (!st) return;
    var h = ['<h3>Models</h3><div class="mods">'];
    st.models.forEach(function (m) {
      var hint = m.ready ? "ready" : m.cached ? "stored, read in a second" : "fitted on every row once, about " +
        (m.fit_seconds || "?") + " s on a fast PC" + (m.stored ? "" : ", at every start");
      h.push('<label title="' + esc(hint) + '"><input type="checkbox" data-m="' + esc(m.name) + '"' +
        (chosen.indexOf(m.name) >= 0 ? " checked" : "") + "> " + esc(m.label) +
        ' <span class="small muted">(' + esc(m.ready ? "ready" : hint) + ")</span></label>");
    });
    h.push("</div>");
    if (st.steps.length) {
      h.push('<ul class="steps">' + st.steps.map(function (s) {
        var icon = { done: "✓", running: "…", failed: "✗" }[s.state] || "·";
        var line = '<li><span class="st">' + icon + "</span>" + esc(s.label);
        if (s.state === "running") {
          var frac = s.expected_s ? Math.min(0.97, (s.seconds || 0) / s.expected_s) : 0;
          line += '<span class="bar"><i style="width:' + Math.round(frac * 100) + '%"></i></span>' +
            '<span class="muted">' + Math.round(s.seconds || 0) + " s of about " + s.expected_s + " s</span>";
        } else if (s.state === "done" && s.seconds != null) {
          line += ' <span class="muted">(' + s.seconds + " s)</span>";
        } else if (s.state === "failed") {
          line += ' <span class="warn">' + esc(s.error) + "</span>";
        }
        return line + "</li>";
      }).join("") + "</ul>");
    }
    if (!st.preparing && !ready()) {
      h.push('<p class="small">The chosen models are not ready. <button id="prep-go">Prepare them</button></p>');
    } else if (st.preparing) {
      h.push('<p class="small muted">Preparing in the background, once per data build; models and calibration are ' +
        "stored and read in seconds at later starts. You can enter compounds meanwhile.</p>");
    } else if (!st.calibrated) {
      h.push('<p class="small warn">The calibration of the expected error is missing.</p>');
    }
    box.innerHTML = h.join("");
    Array.prototype.forEach.call(box.querySelectorAll("[data-m]"), function (cb) {
      cb.onchange = function () {
        chosen = st.models.map(function (m) { return m.name; }).filter(function (n) {
          var c = box.querySelector('[data-m="' + n + '"]');
          return c && c.checked;
        });
        save();
        if (chosen.length && !ready()) prepare();
      };
    });
    var go = document.getElementById("prep-go");
    if (go) go.onclick = prepare;
  }

  /* ---------------------------------------------------------------- query table */
  function renderTable() {
    var t = document.getElementById("qtab");
    var h = ["<thead><tr><th>#</th>" + FIELDS.map(function (f) { return "<th>" + esc(f[1]) + "</th>"; }).join("") +
      "<th></th></tr></thead><tbody>"];
    rows.forEach(function (r, i) {
      h.push("<tr><td class=\"small muted\">" + (i + 1) + "</td>" + FIELDS.map(function (f) {
        return '<td style="min-width:' + f[2] * 7 + 'px"><input type="text" data-i="' + i + '" data-f="' + f[0] +
          '" value="' + esc(r[f[0]] || "") + '"' + (f[0] === "smiles" ? ' class="mono"' : "") + "></td>";
      }).join("") + '<td class="x"><button data-del="' + i + '" title="remove this row">×</button></td></tr>');
    });
    t.innerHTML = h.join("") + "</tbody>";
    Array.prototype.forEach.call(t.querySelectorAll("input"), function (inp) {
      inp.oninput = function () { rows[+inp.dataset.i][inp.dataset.f] = inp.value; save(); };
    });
    Array.prototype.forEach.call(t.querySelectorAll("[data-del]"), function (b) {
      b.onclick = function () { rows.splice(+b.dataset.del, 1); if (!rows.length) rows.push({}); save(); renderTable(); };
    });
  }

  function items() {
    return rows.filter(function (r) { return (r.smiles || "").trim(); }).map(function (r) {
      var it = {};
      FIELDS.forEach(function (f) { var v = String(r[f[0]] == null ? "" : r[f[0]]).trim(); if (v) it[f[0]] = v; });
      return it;
    });
  }

  function wire() {
    document.getElementById("q-add").onclick = function () { rows.push({}); save(); renderTable(); };
    document.getElementById("q-clear").onclick = function () {
      rows = [{}]; result = null; open = {}; save(); renderTable(); renderResults();
    };
    document.getElementById("q-example").onclick = function () {
      rows = EXAMPLE.map(function (r) { return Object.assign({}, r); }); save(); renderTable();
    };
    document.getElementById("q-load").onclick = function () {
      EXR.chooseFile({ purpose: "smiles", title: "Choose a table of compounds (CSV) or a list of SMILES" }).then(function (p) {
        if (!p) return null;
        return EXR.api("predict/table", { path: p }).then(function (t) {
          rows = t.items.map(function (it) { return Object.assign({}, it); });
          if (!rows.length) rows = [{}];
          save(); renderTable();
          message(t.rows + " rows read" + (t.rows > t.items.length ? " (the first " + t.items.length + " kept)" : "") +
            "; columns used: " + Object.keys(t.columns).join(", ") +
            (t.ignored.length ? "; ignored: " + t.ignored.join(", ") : ""));
        });
      }).catch(function (e) { message(e.message, true); });
    };
    document.getElementById("q-go").onclick = run;
    document.getElementById("q-save").onclick = function () {
      if (!result) return;
      EXR.chooseFile({ kind: "save", purpose: "export", title: "Save the predictions", initialfile: "predictions.csv" })
        .then(function (p) {
          if (!p) return null;
          return EXR.api("predict/export", { path: p, result: result }).then(function (r) { message("Saved to " + r.path); });
        }).catch(function (e) { message(e.message, true); });
    };
    document.addEventListener("exr-scale", function () { renderResults(); });
  }

  function run() {
    var its = items();
    if (!its.length) { message("Enter at least one SMILES.", true); return; }
    if (!ready()) { message("The models are still being prepared; see the progress above.", true); return; }
    message("predicting " + its.length + (its.length === 1 ? " compound" : " compounds") +
      (its.length > 20 ? " (about " + Math.ceil(its.length * 0.12) + " s)" : "") + "…");
    EXR.api("predict", { items: its, models: chosen }).then(function (r) {
      result = r;
      open = {};
      message(r.calibrated ? "" : "The calibration of the expected error is still running; predict again when it is done " +
        "to see that section.");
      document.getElementById("q-save").disabled = false;
      renderResults();
    }).catch(function (e) { message(e.message, true); refresh(false); });
  }

  /* ---------------------------------------------------------------- results */
  var SECTIONS = [["models", "Models"], ["calibration", "Expected error at this distance (cross-validation)"],
    ["chemistry", "Chemical distance to the measured compounds"], ["conditions", "Distance in the conditions"],
    ["near_compounds", "Measured values of near compounds"]];

  function effText(ip, withOther) {
    if (ip == null) return "—";
    var sc = EXR.scale();
    var main = sc === "IP" ? EXR.fmtEff(ip, "IP") : EXR.fmtEff(EXR.ieOf(ip), "IE");
    if (!withOther) return main;
    return main + ' <span class="muted">(' + (sc === "IP" ? "IE " + EXR.fmtEff(EXR.ieOf(ip), "IE") : "IP " + EXR.fmtEff(ip, "IP")) + ")</span>";
  }

  function predText(v) {          // [mean, lo, hi] in IP
    if (!v || v.length !== 3) return "—";
    return "<b>" + effText(v[0]) + "</b> [" + effText(v[1]) + ", " + effText(v[2]) + "]";
  }

  /* the same three values in the scale that is not chosen, for the brackets behind them: "IE 72 % [-5, 95]" beside
     IP, "IP 0.56 [-0.02, 1.26]" beside IE */
  function otherText(v) {
    if (!v || v.length !== 3 || v.some(function (x) { return x == null || isNaN(x); })) return "";
    if (EXR.scale() !== "IP") return "IP " + (+v[0]).toFixed(2) + " [" + (+v[1]).toFixed(2) + ", " + (+v[2]).toFixed(2) + "]";
    var ie = v.map(function (x) { return String(Math.round(EXR.ieOf(x)) + 0); });      // + 0: no "-0"
    return "IE " + ie[0] + " % [" + ie[1] + ", " + ie[2] + "]";
  }

  function metricOf(rec, section, name) {
    var s = (rec.sections || {})[section] || [];
    for (var i = 0; i < s.length; i++) if (s[i].name === name) return s[i];
    return null;
  }

  function firstModel(rec) {            // the paper's compact model if it was chosen, else the first one
    var s = (rec.sections || {}).models || [], first = null;
    for (var i = 0; i < s.length; i++) {
      if (s[i].name === "compact_prediction") return s[i];
      if (!first && /_prediction$/.test(s[i].name)) first = s[i];
    }
    return first;
  }

  function verdict(rec) {
    var v = (rec.domain || {}).verdict || "outside";
    return '<span class="verdict ' + esc(v) + '">' + esc(v) + "</span>";
  }

  function renderResults() {
    var box = document.getElementById("results");
    if (!result) { box.innerHTML = ""; return; }
    var sc = EXR.scale(), recs = result.records;
    var h = ['<h2>Results <span class="small muted">(' + esc(EXR.SCALES[sc].label) + "; models: " +
      esc(result.models.join(", ")) + "; data build " + esc(result.build) + ")</span></h2>"];
    var calModel = (recs.map(function (r) { return metricOf(r, "calibration", "expected_abs_error"); })
      .filter(Boolean)[0] || {}).meaning || "";
    calModel = (/cross-validation by paper group of (\w+)/.exec(calModel) || [])[1] || "compact";
    h.push('<table class="sum"><thead><tr><th><button type="button" class="tog" id="tog-all"></button></th>' +
      "<th>#</th><th>compound</th><th></th><th>domain</th>" +
      "<th>prediction [90 % interval]</th><th>models disagree (SD, IP)</th><th>nearest measured structure</th>" +
      "<th>expected |error| of " + esc(calModel) + " in the cross-validation (IP), median / 90 %</th></tr></thead><tbody>");
    recs.forEach(function (r, i) {
      var p = firstModel(r), nn = metricOf(r, "chemistry", "nearest_similarity"),
        dis = metricOf(r, "models", "model_disagreement_sd"), ex = metricOf(r, "calibration", "expected_abs_error");
      h.push('<tr class="r" data-go="' + i + '" title="show or hide the details"><td><button type="button" class="tog">' +
        "</button></td><td>" + (i + 1) + "</td><td>" + esc(r.name || (r.query || {}).input_smiles || "") +
        "</td><td>" + (r.query && r.query.isomeric_SMILES ? '<img alt="" src="' + EXR.svgSrc(r.query.isomeric_SMILES, "s") + '">' : "") +
        "</td><td>" + verdict(r) + "</td><td>" + (p ? predText(p.value) +
        (otherText(p.value) ? ' <span class="muted nowrap">(' + esc(otherText(p.value)) + ")</span>" : "") +
        ' <span class="small muted">' +
        esc(p.name.replace(/_prediction$/, "")) + "</span>" : esc(r.error || "—")) +
        "</td><td>" + (dis && dis.value != null ? dis.value.toFixed(2) : "—") +
        "</td><td>" + (nn && nn.value != null ? "Tanimoto " + nn.value.toFixed(2) : "—") +
        "</td><td>" + (ex && ex.value ? ex.value[0].toFixed(2) + " / " + ex.value[1].toFixed(2) : "—") + "</td></tr>");
      h.push('<tr class="det" id="rec-' + i + '" hidden><td colspan="9"></td></tr>');
    });
    h.push("</tbody></table>");
    box.innerHTML = h.join("");
    recs.forEach(function (r, i) { show(i, !!open[i]); });
    Array.prototype.forEach.call(box.querySelectorAll("[data-go]"), function (tr) {
      tr.onclick = function () { show(+tr.dataset.go, !open[+tr.dataset.go]); };
    });
    document.getElementById("tog-all").onclick = function () {
      var on = !allOpen();
      recs.forEach(function (r, i) { show(i, on); });
    };
  }

  function allOpen() {
    return !!result && result.records.every(function (r, i) { return open[i]; });
  }

  /* open or close the details of result row i; the card is drawn when it is first opened */
  function show(i, on) {
    var tr = document.querySelector('#results tr.r[data-go="' + i + '"]'), det = document.getElementById("rec-" + i);
    if (!tr || !det) return;
    open[i] = on;
    var b = tr.querySelector("button.tog"), cell = det.firstChild, all = document.getElementById("tog-all");
    tr.classList.toggle("open", on);
    b.textContent = on ? "▾" : "▸";
    b.setAttribute("aria-expanded", on ? "true" : "false");
    b.setAttribute("aria-label", (on ? "hide" : "show") + " the details of result " + (i + 1));
    if (on && !cell.firstChild) cell.innerHTML = card(result.records[i], i);
    det.hidden = !on;
    all.textContent = allOpen() ? "▾" : "▸";
    all.title = allOpen() ? "hide all details" : "show all details";
    all.setAttribute("aria-label", all.title);
  }

  function card(r, i) {
    var q = r.query || {}, d = r.domain || {};
    var h = ['<div class="rec"><div class="head">'];
    if (q.isomeric_SMILES) h.push('<img alt="structure" src="' + EXR.svgSrc(q.isomeric_SMILES, "l") + '">');
    h.push('<div class="who"><h3>' + (i + 1) + ". " + esc(r.name || q.input_smiles || "") + " " + verdict(r) + "</h3>");
    h.push('<div class="mono">' + esc(q.input_smiles || "") + "</div>");
    var cond = [q.BaseMaterial && ("on " + q.BaseMaterial + (q.Alloy && q.Alloy !== q.BaseMaterial ? " (" + q.Alloy + ")" : "")),
      q.medium_family && ("in " + (q.medium_conc_M != null ? EXR.fmt(Math.round(q.medium_conc_M * 1e4) / 1e4) + " M " : "") + q.medium_family),
      q.conc_mM != null && (EXR.fmt(Math.round(q.conc_mM * 1e4) / 1e4) + " mM"),
      q.Temperatue_Celsius != null && (q.Temperatue_Celsius + " °C"), q.duration_h != null && (q.duration_h + " h"),
      q.pH != null && ("pH " + q.pH), q.Method].filter(Boolean);
    h.push('<div class="cond">' + esc(cond.join(" · ") || "no conditions given") + "</div>");
    var p = firstModel(r);
    if (p) h.push('<p class="big">' + esc(p.name.replace(/_prediction$/, "")) + ": " + predText(p.value) +
      ' <span class="small muted">[90 % interval]</span>' +
      ' <span class="small muted">' + esc(EXR.scale() === "IP" ? (p.context || "").replace(/\s*\(90 ?% interval\)/, "") :
        "IP " + p.value.map(function (x) { return (+x).toFixed(2); }).join(", ")) + "</span></p>");
    if (d.reasons) h.push('<ul class="reasons">' + d.reasons.map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ul>");
    if (r.messages && r.messages.length) {
      h.push('<div class="msgs">' + r.messages.map(function (m) {
        var note = /^note:/.test(m);
        return '<div class="' + (note ? "note" : "warn") + '">' + esc(m) + "</div>";
      }).join("") + "</div>");
    }
    if (r.error) h.push('<p class="warn">' + esc(r.error) + "</p>");
    h.push("</div></div>");
    if (r.sections && Object.keys(r.sections).length) {
      h.push('<div class="secs">');
      SECTIONS.forEach(function (s) {
        var list = r.sections[s[0]];
        if (!list || !list.length) return;
        h.push('<div class="sec"><h4>' + esc(s[1]) + '</h4><table class="met">' + list.map(row).join("") + "</table></div>");
      });
      h.push("</div>");
    }
    if (r.analogues && r.analogues.length) h.push(analogues(r.analogues));
    h.push('<details class="rules"><summary>Rules of the domain verdict</summary><ul>' +
      (d.rules || result.domain_rules || []).map(function (x) { return "<li>" + esc(x) + "</li>"; }).join("") + "</ul></details>");
    return h.join("") + "</div>";
  }

  function pretty(name) { return name.replace(/_/g, " "); }

  function valueText(m) {
    var v = m.value;
    if (/_prediction$/.test(m.name)) return predText(v);
    if (v == null) return "—";
    if (Array.isArray(v)) return v.map(function (x) { return typeof x === "number" ? (Math.round(x * 1000) / 1000) : esc(x); }).join(" – ");
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (typeof v === "number") return esc(String(Math.round(v * 1000) / 1000));
    return esc(v);
  }

  function row(m) {
    var unit = m.unit && !/_prediction$/.test(m.name) ? ' <span class="muted">' + esc(m.unit) + "</span>" : "";
    return '<tr><td class="k" title="' + esc(m.meaning || "") + '">' + esc(pretty(m.name)) + "</td><td class=\"v\">" +
      valueText(m) + unit + "</td><td>" + esc(m.meaning || "") + (m.context ? '<div class="ctx">' + esc(m.context) + "</div>" : "") +
      "</td></tr>";
  }

  function analogues(list) {
    var sc = EXR.scale();
    return '<div class="sec"><h4>Near compounds and what they measured</h4><table class="ana"><thead><tr><th></th>' +
      "<th>compound</th><th>Tanimoto</th><th>values (papers)</th><th>mean " + esc(EXR.SCALES[sc].label) + "</th><th>range</th>" +
      "<th>level</th><th>sources</th></tr></thead><tbody>" + list.map(function (a) {
        return "<tr><td>" + '<img alt="" src="' + EXR.svgSrc(a.smiles, "s") + '"></td><td>' + esc(a.name || a.smiles) +
          "</td><td>" + a.similarity.toFixed(2) + "</td><td>" + a.values + " (" + a.papers + ")</td><td>" + effText(a.mean_ip, true) +
          "</td><td>" + effText(a.min_ip) + " to " + effText(a.max_ip) + "</td><td>" + esc(a.level) + "</td><td>" +
          (a.dois || []).map(function (x) { return EXR.doiLink ? EXR.doiLink(x) : esc(x); }).join("<br>") + "</td></tr>";
      }).join("") + "</tbody></table></div>";
  }
})();
