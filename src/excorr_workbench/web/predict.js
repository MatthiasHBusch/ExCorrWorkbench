/* Prediction page: compounds and conditions in, predictions with their uncertainty metrics out (see prediction.py and
   modeling/uncertainty.py). The models of the loaded build are prepared once in the background; this page shows the
   progress. Values in IP, with the IE beside it in brackets. One row per result; a
   click on the row opens its details under it. */
"use strict";
(function () {
  var esc = EXR.esc;
  var FIELDS = [["name", "name", 9], ["smiles", "SMILES", 20], ["material", "material", 16], ["medium", "medium", 12],
    ["conc", "conc.", 5], ["conc_unit", "unit", 5], ["temperature_C", "T °C", 4], ["duration_h", "time h", 4],
    ["pH", "pH", 3], ["method", "method", 12]];
  // what the model does with each field (tooltips of the column headers)
  var HELP = {
    name: "Your label for the row; not a model input.",
    smiles: "The structure (salts and counter-ions as written; the models use the parent).",
    material: "An alloy or a metal: pick one of your alloys, a metal (Fe, Cu, Mg …: no alloy given) or an alloy of " +
      "the training rows (mild steel, AZ31B …), or type an alloy as printed (a metal's name such as iron or copper " +
      "is read as the pure metal). The base metal is a category for the " +
      "model, the composition (25 elements in wt%) numbers: from your alloy, else looked up from the alloy name " +
      "(named grade, alloy class). \"New alloy…\" saves an alloy of your own with its composition.",
    medium: "Medium family (a category) and its strength (a number): 1 M HCl, 0.5 M H2SO4, 3.5 wt.% NaCl. Only the " +
      "first electrolyte named counts; additives are not model inputs. A family the training rows do not hold " +
      "is treated as missing.",
    conc: "Inhibitor concentration (a number).",
    conc_unit: "Unit of the concentration: mM, M, µM, ppm, mg/L, g/L, wt%. Without a unit: mM.",
    temperature_C: "Temperature in °C (a number).",
    duration_h: "Immersion or test time in hours (a number).",
    pH: "pH (a number); leave it empty unless it matters.",
    method: "A category of the training data. It rarely matters: with weight loss, potentiodynamic polarization or " +
      "impedance the prediction of the paper's model differs by 0.01 to 0.03 IP in the median and by less than " +
      "0.15 IP in nine of ten cases, that of the Gaussian process by about 0.05 IP in the median and less than " +
      "0.25 IP in nine of ten (4,000 training rows with only the method swapped, tools/method_effect.py); the " +
      "analogue model (kNN) does not read it. It can be left empty."
  };
  var PLACE = { smiles: "c1ccc2[nH]nnc2c1", material: "mild steel", medium: "1 M HCl", conc: "1", conc_unit: "mM",
    temperature_C: "30", duration_h: "24", method: "weight loss" };
  var BUILDS = { medium: "build the medium from family and strength", material: "save an alloy of your own" };
  var HIDDEN = ["metal", "alloy", "material_composition"];    // values of a loaded table or an older page, sent along
  var ELEMENTS = ["Fe", "C", "Mn", "Si", "P", "S", "Cr", "Ni", "Mo", "Cu", "Al", "Zn", "Mg", "Ti", "V", "Nb", "Sn", "Pb",
    "Zr", "Ca", "Y", "RE", "Li", "Co", "N"];            // until /options answers (the server's list wins)
  var EXAMPLE = [
    { name: "benzotriazole, steel", smiles: "c1ccc2[nH]nnc2c1", material: "mild steel", medium: "1 M HCl", conc: "1",
      conc_unit: "mM", temperature_C: "30", duration_h: "24", method: "weight loss" },
    { name: "5-chlorosalicylic acid, AZ31", smiles: "O=C(O)c1cc(Cl)ccc1O", material: "AZ31B", medium: "0.5 wt.% NaCl",
      conc: "50", conc_unit: "mM", temperature_C: "25", duration_h: "24", method: "H2 evolution" },
    { name: "cubane, steel", smiles: "C12C3C4C1C5C2C3C45", material: "Fe", medium: "1 M HCl", conc: "1", conc_unit: "mM",
      temperature_C: "30", duration_h: "24", method: "weight loss" }
  ];
  var STORE_KEY = "exr.predict";
  var S = EXR.store.get(STORE_KEY, null) || {};
  var rows = S.rows && S.rows.length ? S.rows.map(normalize) : [{}];
  var chosen = S.models || null;          // model names; null: the defaults of the server
  var status = null, result = null, polling = false, misses = 0;
  var open = {};                          // result rows whose details are shown (by index); none after a new prediction
  var opts = null, optsLoading = false;   // suggestion lists (/predict/options); opts.ready once the rows are loaded
  var own = [];                           // the user's own alloys (/predict/materials)
  var checks = [], checkNote = "";        // what the server reads from each row (/predict/check), by row index
  var checkSeq = 0, checkTimer = null;    // a newer request or a change of the rows makes older answers stale
  var pop = null;                         // the open builder: {el, input, i, kind}
  var cb = null;                          // the open list of the material field: {input, i, entries, active}

  /* a row of an older page or of a loaded table: "where" (older still), base metal and alloy as two fields, a
     composition. The material field shows the alloy (else the metal); until the user edits it, it is sent as the
     field it came from (as), and the other values go along unchanged (hidden), so the row reads as before. */
  function normalize(r) {
    r = Object.assign({}, r);
    if (r.where && !r.metal && !r.alloy) r.alloy = r.where;
    delete r.where;
    if (r.composition && !r.material_composition) r.material_composition = r.composition;
    delete r.composition;
    if (!r.material) {
      if (r.alloy) { r.material = r.alloy; r.as = "alloy"; delete r.alloy; }
      else if (r.metal) { r.material = r.metal; r.as = "metal"; delete r.metal; }
    }
    return r;
  }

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
    loadOptions();
    loadOwn();
    refresh(true);
    agentJoin();                                      // agent (stage 4)
  }).catch(function (e) { message(e.message, true); });

  /* ---- agent (stage 4): what this page shows, and the rows an agent fills in (agent.js); nothing is predicted ----
     state: {rows: [{name, smiles, material, medium, conc, conc_unit, temperature_C, duration_h, pH, method}],
     the models shown in words only: the model selection is the user's (an agent never sets it, and nothing the agent
     sets is stored but the rows) */
  function agentJoin() {
    if (!EXR.agent) return;
    var KEYS = FIELDS.map(function (f) { return f[0]; });
    EXR.agent.page({
      state: function () {
        var filled = rows.filter(function (r) { return (r.smiles || "").trim(); }).length;
        return { state: { rows: rows.map(function (r) {
          var o = {};
          KEYS.forEach(function (k) { if (r[k] != null && r[k] !== "") o[k] = r[k]; });
          return o;
        }) },
          words: "Predict: " + rows.length + " rows (" + filled + " with a SMILES); models " + (chosen || []).join(", ") +
            (ready() ? " (ready)" : " (not ready yet)") +
            (result ? "; results shown for " + (result.records || []).length + " rows" : "; no results shown") };
      },
      apply: function (s) {
        var done = [], refused = EXR.agent.unknown(s, ["rows", "models"]);
        if (s.models) refused.push("models: the user chooses the models");
        if (s.rows && s.rows.length) {
          rows = s.rows.slice(0, 500).map(function (r) {
            var o = {};
            KEYS.forEach(function (k) { if (r && r[k] != null && r[k] !== "") o[k] = String(r[k]); });
            return normalize(o);
          });
          checks = []; result = null; open = {};
          done.push("rows");
        }
        save();
        renderTable();
        renderResults();
        if (status) renderPrep();
        return { applied: done, refused: refused };
      }
    });
  }
  /* ---- end agent (stage 4) ---- */

  function message(text, bad) {
    document.getElementById("msg").innerHTML = text ? '<p class="' + (bad ? "warn" : "small muted") + '">' + esc(text) + "</p>" : "";
  }

  /* ---------------------------------------------------------------- models and their preparation */
  function refresh(start) {
    return EXR.api("predict/status").then(function (st) {
      status = st;
      if (!chosen) chosen = st.default_models.slice();
      renderPrep();
      afterStatus();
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
        afterStatus();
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

  /* ---------------------------------------------------------------- training set (ExCorr 2.0, with your samples) */
  function fitTime(s) { return s >= 90 ? "about " + Math.round(s / 60) + " min" : "about " + s + " s"; }

  var trErr = "";                         // the last refused change of the training settings (shown by the field)

  function trainingHead(t) {             // the ready set, a refit in the background, a refit that failed
    var h = ["<p>Trained on <b>" + esc(t.ready ? t.ready.label : "…") + "</b>." +
      (t.stale && !t.error ? ' <span class="warn">A newer training set is being prepared' +
        (t.preparing ? " (" + esc(t.preparing.label) + ")" : "") + " in the background, " + esc(fitTime(t.refit_seconds)) +
        " on a fast PC; the models above answer until it is ready.</span>" : "") + "</p>"];
    if (t.error) {
      h.push('<p class="small"><span class="warn">' + esc(t.error) + '</span> <a href="#" id="tr-retry">Retry</a></p>');
    }
    if (t.use_own && t.own_skipped && t.own_skipped.length) {
      h.push('<p class="small muted">' + esc("Not used for training: " + t.own_skipped.map(function (x) {
        return x.rows + (x.rows === 1 ? " sample" : " samples") + " (" + x.reason + ")";
      }).join(", ") + ".") + "</p>");
    }
    return h.join("");
  }

  function trainingCtrl(t) {             // the switch and the weight (not redrawn while the weight has the focus)
    if (t.fixed) return "";
    var n = t.own_in_store == null ? "?" : String(t.own_in_store);
    return '<p class="small"><label title="Fit the models on ExCorr 2.0 together with the samples of the page Your ' +
      'data"><input type="checkbox" id="tr-use"' + (t.use_own ? " checked" : "") + "> use my samples</label> " +
      '<span class="muted">(' + esc(n) + (t.own_in_store === 1 ? " sample" : " samples") + " stored" +
      (t.own_in_store == null ? ", the file cannot be read at the moment" : "") +
      ', page <a href="own.html">Your data</a>)</span> · each counts <input type="number" id="tr-f" min="' +
      t.factor_range[0] + '" max="' + t.factor_range[1] + '" step="0.5" value="' + esc(String(t.own_factor)) + '"' +
      (t.use_own ? "" : " disabled") + ' title="weight of one of your samples relative to one row of ExCorr 2.0 (' +
      t.factor_range[0] + " to " + t.factor_range[1] + ')"> times a row of ExCorr 2.0 <span class="warn" id="tr-err">' +
      esc(trErr) + "</span></p>";
  }

  function setTraining(body) {
    EXR.api("predict/training", body).then(function (st) {
      trErr = "";
      var f = document.getElementById("tr-f");
      if (f && document.activeElement === f) f.blur();  // the change is taken: the box is drawn in full again
      status = st; renderPrep(); poll();
    }).catch(function (e) {
      trErr = e.message;
      var err = document.getElementById("tr-err");
      if (err) err.textContent = trErr;
      refresh(false);
    });
  }

  function wireTraining() {
    var use = document.getElementById("tr-use"), f = document.getElementById("tr-f");
    if (use) use.onchange = function () { setTraining({ use_own: use.checked }); };
    if (f) f.onchange = function () {
      var v = parseFloat(String(f.value).replace(",", ".")), t = status && status.training;
      var lo = t ? t.factor_range[0] : 1, hi = t ? t.factor_range[1] : 50;
      if (!(v >= lo && v <= hi)) {
        trErr = "Give a number from " + lo + " to " + hi + ".";
        document.getElementById("tr-err").textContent = trErr;
        return;
      }
      setTraining({ own_factor: v });
    };
  }

  function renderPrep() {
    var st = status, box = document.getElementById("prep");
    if (!st) return;
    if (!document.getElementById("tr-ctrl")) {         // the parts of the box (an error message may have replaced it)
      box.innerHTML = '<div id="prep-mods"></div><div class="train" id="tr-box"><div id="tr-head"></div>' +
        '<div id="tr-ctrl"></div><div id="tr-foot"></div></div><div id="prep-steps"></div>';
    }
    var h = ['<h3>Models</h3><div class="mods">'];
    st.models.forEach(function (m) {
      var hint = m.ready ? "ready" : m.cached ? "stored, read in a second" : "fitted on every row once, about " +
        (m.fit_seconds || "?") + " s on a fast PC" + (m.stored ? "" : ", at every start");
      h.push('<label title="' + esc(hint) + '"><input type="checkbox" data-m="' + esc(m.name) + '"' +
        (chosen.indexOf(m.name) >= 0 ? " checked" : "") + "> " + esc(m.label) +
        ' <span class="small muted">(' + esc(m.ready ? "ready" : hint) + ")</span></label>");
    });
    h.push("</div>");
    document.getElementById("prep-mods").innerHTML = h.join("");
    var t = st.training, act = document.activeElement;
    document.getElementById("tr-box").hidden = !t;
    if (t) {
      document.getElementById("tr-head").innerHTML = trainingHead(t);
      if (!(act && act.id === "tr-f")) {                // the weight being typed is left as it is
        document.getElementById("tr-ctrl").innerHTML = trainingCtrl(t);
        wireTraining();
      }
      document.getElementById("tr-foot").innerHTML = '<p class="small muted">' +
        esc("Expected error: " + t.calibration + ".") + "</p>";
      var retry = document.getElementById("tr-retry");
      if (retry) retry.onclick = function (e) { e.preventDefault(); setTraining({}); };
    }
    h = [];
    if (st.steps.length) {
      h.push('<ul class="steps">' + st.steps.map(function (s) {
        var icon = { done: "✓", running: "…", failed: "✗" }[s.state] || "·";
        var line = '<li><span class="st">' + icon + "</span>" + esc(s.label);
        if (s.state === "running") {
          var frac = s.expected_s ? Math.min(0.97, (s.seconds || 0) / s.expected_s) : 0;
          line += '<span class="bar"><i style="width:' + Math.round(frac * 100) + '%"></i></span>' +
            '<span class="muted">' + Math.round(s.seconds || 0) + " s of about " + esc(String(s.expected_s)) + " s</span>";
        } else if (s.state === "done" && s.seconds != null) {
          line += ' <span class="muted">(' + esc(String(s.seconds)) + " s)</span>";
        } else if (s.state === "failed") {
          line += ' <span class="warn">' + esc(s.error) + "</span>";
        }
        return line + "</li>";
      }).join("") + "</ul>");
    }
    if (!st.preparing && !ready()) {
      h.push('<p class="small">The chosen models are not ready. <button id="prep-go">Prepare them</button></p>');
    } else if (st.preparing && !(st.training && st.training.stale)) {
      h.push('<p class="small muted">Preparing in the background, once per data build; models and calibration are ' +
        "stored and read in seconds at later starts. You can enter compounds meanwhile.</p>");
    } else if (!st.preparing && !st.calibrated) {      // while a refit runs the calibration may simply not be read yet
      h.push('<p class="small warn">The calibration of the expected error is missing.</p>');
    }
    document.getElementById("prep-steps").innerHTML = h.join("");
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
    closeBuilder(false);
    closeList();
    var t = document.getElementById("qtab");
    var h = ["<thead><tr><th>#</th>" + FIELDS.map(function (f) {
      return '<th title="' + esc(HELP[f[0]] || "") + '">' + esc(f[1]) + "</th>";
    }).join("") + "<th></th></tr></thead><tbody>"];
    rows.forEach(function (r, i) {
      h.push('<tr class="q"><td class="small muted">' + (i + 1) + "</td>" + FIELDS.map(function (f) { return cell(r, i, f); })
        .join("") + '<td class="x"><button data-del="' + i + '" title="remove this row" aria-label="remove row ' +
        (i + 1) + '">×</button></td></tr>');
      h.push('<tr class="readas" id="ra-' + i + '" hidden><td></td><td colspan="' + FIELDS.length +
        '"></td><td></td></tr>');
    });
    t.innerHTML = h.join("") + "</tbody>";
    Array.prototype.forEach.call(t.querySelectorAll("input"), function (inp) {
      var i = +inp.dataset.i, f = inp.dataset.f;
      inp.oninput = function () {
        rows[i][f] = inp.value;
        if (f === "material") { clearHidden(rows[i]); openList(i, inp.value); }
        save();
        scheduleCheck();
      };
      inp.onkeydown = function (e) {
        if (f === "material" && listKey(e, i)) return;
        if (e.key === "Escape" && pop) { e.preventDefault(); closeBuilder(true); }
        else if (e.key === "F2" && BUILDS[f]) { e.preventDefault(); openBuilder(f, i); }
      };
      if (f === "material") inp.onblur = function () { closeList(); };
    });
    Array.prototype.forEach.call(t.querySelectorAll("[data-b]"), function (b) {
      b.onclick = function () {
        if (pop && pop.i === +b.dataset.i && pop.kind === b.dataset.b) { closeBuilder(true); return; }
        openBuilder(b.dataset.b, +b.dataset.i);
      };
    });
    Array.prototype.forEach.call(t.querySelectorAll("[data-del]"), function (b) {
      b.onclick = function () {
        var i = +b.dataset.del;
        rows.splice(i, 1);
        checks.splice(i, 1);
        if (!rows.length) rows.push({});
        save(); renderTable();
      };
    });
    renderChecks();
    scheduleCheck();
  }

  /* one input cell; the first row shows the format as placeholders; medium and material have a builder button
     (outside the Tab order: Tab moves from field to field as before; F2 in the field opens the builder too) */
  function cell(r, i, f) {
    var k = f[0], list = { medium: "dl-medium", conc_unit: "dl-unit", method: "dl-method" }[k];
    var inp = '<input type="text" data-i="' + i + '" data-f="' + k + '" value="' + esc(r[k] || "") + '"' +
      (list ? ' list="' + list + '"' : "") + (i === 0 && PLACE[k] ? ' placeholder="' + esc(PLACE[k]) + '"' : "") +
      ' aria-label="' + esc(f[1] + ", row " + (i + 1)) + '"' + (k === "smiles" ? ' class="mono"' : "") +
      (k === "material" ? ' role="combobox" aria-autocomplete="list" aria-expanded="false" aria-controls="cb-list"' +
        ' autocomplete="off"' : "") + ">";
    if (BUILDS[k]) {
      inp = '<div class="withb">' + inp + '<button type="button" class="bld" tabindex="-1" data-b="' + k + '" data-i="' +
        i + '" title="' + esc(BUILDS[k] + " (F2 in the field)") + '" aria-label="' + esc(BUILDS[k] + ", row " + (i + 1)) +
        '">' + (k === "material" ? "+" : "…") + "</button></div>";
    }
    return '<td style="min-width:' + f[2] * 7 + 'px">' + inp + "</td>";
  }

  function fieldInput(i, f) {
    return document.querySelector('#qtab input[data-i="' + i + '"][data-f="' + f + '"]');
  }

  function clearHidden(r) {             // the user changed the material: what came with the old value goes
    HIDDEN.forEach(function (k) { delete r[k]; });
    delete r.as;
  }

  function setField(i, f, v) {
    rows[i][f] = v;
    if (f === "material") clearHidden(rows[i]);
    var inp = fieldInput(i, f);
    if (inp) inp.value = v;
    save();
    scheduleCheck();
  }

  function item(r, skip) {               // the fields of a row as the server takes them (empty ones left out)
    var it = {};
    FIELDS.forEach(function (f) {
      var v = String(r[f[0]] == null ? "" : r[f[0]]).trim();
      if (v && f[0] !== skip) it[f[0] === "material" ? r.as || "material" : f[0]] = v;
    });
    if (skip !== "material") {
      HIDDEN.forEach(function (k) { var v = String(r[k] == null ? "" : r[k]).trim(); if (v && !it[k]) it[k] = v; });
    }
    return it;
  }

  function items() {
    return rows.filter(function (r) { return (r.smiles || "").trim(); }).map(function (r) { return item(r); });
  }

  /* ---------------------------------------------------------------- suggestion lists */
  function loadOptions() {
    if (optsLoading) return;
    optsLoading = true;
    EXR.api("predict/options").then(function (o) {
      optsLoading = false;
      var was = opts && opts.ready, wasSet = opts ? opts.training_id : null;
      opts = o;
      if (o.elements && o.elements.length) ELEMENTS = o.elements;
      renderLists();
      // now the values can be checked against the training rows (again when the ready training set changed)
      if (o.ready && (!was || wasSet !== o.training_id)) scheduleCheck();
    }).catch(function () { optsLoading = false; });
  }

  function loadOwn() {
    return EXR.api("predict/materials").then(function (r) { own = r.materials || []; })
      .catch(function (e) { message("Your alloys cannot be read: " + e.message, true); });
  }

  function afterStatus() {               // the rows were loaded meanwhile: ask for the lists with their row counts
    var tid = status && status.training ? status.training.ready_id : null;
    if (opts && opts.ready) {              // another training set answers now: its rows count (your samples too)
      if (tid && (opts.training_id || null) !== tid) loadOptions();
      return;
    }
    var done = status && status.steps.some(function (s) { return s.step === "rows" && s.state === "done"; });
    if (done) loadOptions();
  }

  function rowsLabel(n, mine) {          // mine: how many of the rows are your samples (training set with them)
    if (n == null) return "";
    var s = n.toLocaleString("en") + (n === 1 ? " row" : " rows");
    if (mine) s += mine === n ? (n === 1 ? ", yours" : ", all yours") : ", " + mine.toLocaleString("en") + " yours";
    return s;
  }

  function datalist(id, list) {          // list: [[value, label]]
    return '<datalist id="' + id + '">' + list.map(function (o) {
      return '<option value="' + esc(o[0]) + '"' + (o[1] ? ' label="' + esc(o[1]) + '"' : "") + ">";
    }).join("") + "</datalist>";
  }

  function dataAlloys() {                // alloy strings of the rows, case ignored, with their most common metal
    var all = {}, out = [];
    ((opts && opts.alloys) || []).forEach(function (a) {
      var k = a.value.toLowerCase();
      if (!all[k]) { all[k] = { value: a.value, metal: a.metal, rows: 0, own: 0 }; out.push(all[k]); }
      all[k].rows += a.rows;
      all[k].own += a.own || 0;
    });
    return out.sort(function (a, b) { return b.rows - a.rows; });
  }

  function renderLists() {
    var o = opts, h = [];
    h.push(datalist("dl-method", o.methods.map(function (m) { return [m.value, rowsLabel(m.rows, m.own)]; })));
    h.push(datalist("dl-unit", o.units.map(function (u) { return [u, ""]; })));
    var seen = {}, media = [];
    o.media_examples.concat(o.media).forEach(function (m) {
      if (seen[m.value.toLowerCase()]) return;
      seen[m.value.toLowerCase()] = true;
      media.push([m.value, rowsLabel(m.rows, m.own)]);
    });
    h.push(datalist("dl-medium", media));
    h.push(datalist("dl-alloy", dataAlloys().map(function (a) {
      return [a.value, a.metal + " · " + rowsLabel(a.rows, a.own)];
    })));
    document.getElementById("dls").innerHTML = h.join("");
  }

  /* ---------------------------------------------------------------- the material field: a list with the metal beside
     each entry, filtered on name and metal (a datalist cannot show the metal or filter on it) */
  var GROUP_MAX = 60;

  function shortComp(m) {
    var el = Object.keys(m.composition || {});
    return el.length ? el.slice(0, 4).map(function (e) { return e + " " + num(m.composition[e]); }).join(", ") +
      (el.length > 4 ? ", …" : "") : "no other elements";
  }

  function entries(filter) {
    var q = String(filter || "").trim().toLowerCase(), out = [], mine = {};
    function hit(label, metal) { return !q || (label + " " + metal).toLowerCase().indexOf(q) >= 0; }
    function group(title, list) {
      var shown = list.filter(function (e) { return hit(e.value, e.metal); });
      if (!shown.length) return;
      out.push({ head: title });
      shown.slice(0, GROUP_MAX).forEach(function (e) { out.push(e); });
      if (shown.length > GROUP_MAX) out.push({ head: (shown.length - GROUP_MAX) + " more: type to narrow the list", more: true });
    }
    own.forEach(function (m) { mine[m.name.toLowerCase()] = true; });
    group("Your alloys", own.map(function (m) { return { value: m.name, metal: m.metal, info: shortComp(m), own: true }; }));
    group("Metals (no alloy given)", ((opts && opts.metals) || []).map(function (m) {
      return { value: m.value, metal: m.value, info: m.rows == null ? "no alloy given" : "no alloy given · " +
        rowsLabel(m.rows, m.own) };
    }));
    group("Alloys of the training rows", dataAlloys().filter(function (a) { return !mine[a.value.toLowerCase()]; })
      .map(function (a) { return { value: a.value, metal: a.metal, info: rowsLabel(a.rows, a.own) }; }));
    out.push({ action: "new", value: "New alloy…", metal: "", info: "an alloy of your own with its composition" });
    return out;
  }

  function listEl() {
    var el = document.getElementById("cb-list");
    if (!el) {
      el = document.createElement("div");
      el.id = "cb-list";
      el.className = "cb-list";
      el.setAttribute("role", "listbox");
      el.setAttribute("aria-label", "materials");
      el.hidden = true;
      el.addEventListener("mousedown", function (e) {          // keep the focus in the field; pick on a click
        e.preventDefault();
        var o = e.target.closest ? e.target.closest("[data-k]") : null;
        if (o && cb) pick(cb.entries[+o.dataset.k]);
      });
      document.body.appendChild(el);
    }
    return el;
  }

  function openList(i, filter) {
    var input = fieldInput(i, "material");
    if (!input) return;
    var list = entries(filter);
    if (!list.some(function (e) { return !e.head && !e.action; }) && filter) list = entries("");   // nothing fits: all
    cb = { input: input, i: i, entries: list, active: -1 };
    var el = listEl();
    el.innerHTML = list.map(function (e, k) {
      if (e.head) return '<div class="cb-head' + (e.more ? " more" : "") + '" role="presentation">' + esc(e.head) + "</div>";
      return '<div class="cb-opt' + (e.action ? " new" : "") + '" role="option" id="cb-o-' + k + '" data-k="' + k +
        '" aria-selected="false"><span class="nm">' + esc(e.value) + (e.own ? ' <span class="mine">yours</span>' : "") +
        '</span><span class="mt">' + esc(e.metal) + '</span><span class="in">' + esc(e.info || "") + "</span></div>";
    }).join("");
    var r = input.getBoundingClientRect();
    el.style.left = (r.left + window.pageXOffset) + "px";
    el.style.top = (r.bottom + window.pageYOffset + 1) + "px";
    el.style.minWidth = Math.max(r.width, 320) + "px";
    el.hidden = false;
    input.setAttribute("aria-expanded", "true");
  }

  function closeList() {
    if (!cb) return;
    cb.input.setAttribute("aria-expanded", "false");
    cb.input.removeAttribute("aria-activedescendant");
    cb = null;
    listEl().hidden = true;
  }

  function move(step) {
    var n = cb.entries.length, k = cb.active;
    for (var s = 0; s < n; s++) {
      k = (k + step + n) % n;
      if (!cb.entries[k].head) break;
    }
    var old = document.getElementById("cb-o-" + cb.active), now = document.getElementById("cb-o-" + k);
    if (old) { old.classList.remove("act"); old.setAttribute("aria-selected", "false"); }
    if (now) {
      now.classList.add("act");
      now.setAttribute("aria-selected", "true");
      cb.input.setAttribute("aria-activedescendant", now.id);
      if (now.scrollIntoView) now.scrollIntoView({ block: "nearest" });
    }
    cb.active = k;
  }

  /* keys of the material field; true when the key was the list's */
  function listKey(e, i) {
    var isOpen = cb && cb.i === i;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!isOpen) openList(i, "");
      move(e.key === "ArrowDown" ? 1 : -1);
      return true;
    }
    if (!isOpen) return false;
    if (e.key === "Enter") {
      e.preventDefault();
      if (cb.active >= 0) pick(cb.entries[cb.active]); else closeList();
      return true;
    }
    if (e.key === "Escape") { e.preventDefault(); closeList(); return true; }
    if (e.key === "Tab") {                       // Tab takes the highlighted entry and moves on as usual
      if (cb.active >= 0) pick(cb.entries[cb.active]); else closeList();
      return true;
    }
    return false;
  }

  function pick(e) {
    if (!cb || !e || e.head) return;
    var i = cb.i;
    closeList();
    if (e.action === "new") { openBuilder("material", i, true); return; }
    setField(i, "material", e.value);
  }

  /* ---------------------------------------------------------------- "read as": what the server reads from each row */
  function scheduleCheck() {
    checkSeq++;                          // an answer under way belongs to an older state of the rows
    clearTimeout(checkTimer);
    checkTimer = setTimeout(runCheck, 400);
  }

  function runCheck() {
    var idx = [], its = [];
    rows.forEach(function (r, i) {
      var it = item(r, "name");
      if (Object.keys(it).length && idx.length < 500) { idx.push(i); its.push(it); }
    });
    var seq = ++checkSeq;
    if (!its.length) { checks = []; checkNote = ""; renderChecks(); return; }
    EXR.api("predict/check", { items: its }).then(function (res) {
      if (seq !== checkSeq) return;                 // stale: the rows changed since
      checks = [];
      idx.forEach(function (i, k) { checks[i] = res.records[k]; });
      checkNote = res.note || "";
      renderChecks();
    }).catch(function (e) {
      if (seq !== checkSeq) return;
      checks = [];
      checkNote = "The entries cannot be checked: " + e.message;
      renderChecks();
    });
  }

  function num(x) { return x == null ? "" : String(+(+x).toPrecision(4)); }

  function known(text, k, what) {        // a category value; one the training rows do not hold in the warning style
    return k === false ? '<span class="warn" title="' + esc("not in the training rows: the model treats this " + what +
      " as missing") + '">' + esc(text) + " (not in the data)</span>" : esc(text);
  }

  function compText(c, max) {             // "C 0.17, Mn 0.6, … Fe bal."
    var el = Object.keys(c.elements || {}).filter(function (e) { return e !== c.balance; });
    var s = el.slice(0, max || 99).map(function (e) { return e + " " + num(c.elements[e]); }).join(", ");
    if (el.length > (max || 99)) s += ", …";
    return s + (c.balance ? (s ? ", " : "") + c.balance + " bal." : "");
  }

  function readAs(c, r) {
    var p = [], extra = [];
    if (r) {                             // values of a loaded table or an older page, sent along with the material
      if (r.metal) extra.push("base metal " + r.metal);
      if (r.alloy) extra.push("alloy " + r.alloy);
      if (r.material_composition) extra.push("composition " + r.material_composition);
    }
    if (c.metal) {
      p.push(c.metal.value ? known(c.metal.value, c.metal.known, "metal") + (c.metal.how && c.metal.how !== "given" ?
        ' <span class="muted">' + esc(c.metal.how) + "</span>" : "") : '<span class="warn">no base metal</span>');
      if (c.alloy_family) p.push("family " + esc(c.alloy_family));
      var comp = c.composition, basis = comp.own ? "your alloy" : comp.basis;
      p.push("composition " + esc(comp.basis === "none" ? "none (no element known)" : basis + ": " + compText(comp, 6)));
      p.push(c.medium.family ? known(c.medium.family, c.medium.known, "medium") +
        (c.medium.molar != null ? " " + esc(num(c.medium.molar)) + " M" : "") : '<span class="warn">no medium</span>');
      if (c.conc.mM != null) p.push(esc(num(c.conc.mM)) + " mM");
      else if (c.conc.ppm != null) p.push(esc(num(c.conc.ppm)) + " ppm");
      if (c.temperature_C != null) p.push(esc(num(c.temperature_C)) + " °C");
      if (c.duration_h != null) p.push(esc(num(c.duration_h)) + " h");
      if (c.pH != null) p.push("pH " + esc(num(c.pH)));
      if (c.method.value) p.push(known(c.method.value, c.method.known, "method"));
    }
    var m = (c.messages || []).filter(function (x) {     // where the base metal came from is in the line already
      return !(c.metal && c.metal.how && /^note: (base metal |your alloy )/.test(x));
    }).map(function (x) {
      return /^note:/.test(x) ? '<span class="muted">' + esc(x) + "</span>" : '<span class="warn">' + esc(x) + "</span>";
    });
    return '<span class="lab">read as</span> ' + p.join(" · ") +
      (extra.length ? ' <span class="muted">(also given with the row: ' + esc(extra.join("; ")) +
        "; editing the material drops these)</span>" : "") +
      (m.length ? '<div class="msgs">' + m.join("; ") + "</div>" : "");
  }

  function renderChecks() {
    rows.forEach(function (r, i) {
      var tr = document.getElementById("ra-" + i);
      if (!tr) return;
      var c = checks[i];
      tr.children[1].innerHTML = c ? readAs(c, r) : "";
      tr.hidden = !c;
    });
    var n = document.getElementById("q-note");
    if (n) n.textContent = checkNote;
  }

  /* ---------------------------------------------------------------- builders (medium, own alloy) */
  function openBuilder(kind, i, fresh) {
    closeBuilder(false);
    closeList();
    var input = fieldInput(i, kind);
    if (!input) return;
    var el = document.createElement("div");
    el.className = "builder";
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-label", kind === "medium" ? "medium of row " + (i + 1) : "alloy of your own");
    el.innerHTML = '<p class="small muted">Reading the current value…</p>';
    document.body.appendChild(el);
    pop = { el: el, input: input, i: i, kind: kind };
    place();
    el.addEventListener("keydown", function (e) {
      if (e.key === "Escape") { e.preventDefault(); closeBuilder(true); }
      else if (e.key === "Enter" && e.target.tagName === "INPUT" && !e.target.list) {
        e.preventDefault();
        var ok = el.querySelector(".ok");
        if (ok && !ok.disabled) ok.click();
      }
    });
    var mine = pop;
    if (kind === "material") {
      loadOwn().then(function () { if (pop === mine) alloyBuilder(fresh); });
      return;
    }
    EXR.api("predict/check", { items: [item(rows[i], "name")] }).then(function (res) {
      if (pop === mine) mediumBuilder(res.records[0] || {});
    }).catch(function () {
      if (pop === mine) mediumBuilder({});
    });
  }

  function place() {
    if (!pop) return;
    var r = pop.input.getBoundingClientRect(), el = pop.el;
    var maxLeft = window.pageXOffset + document.documentElement.clientWidth - el.offsetWidth - 8;
    el.style.left = Math.max(window.pageXOffset + 8, Math.min(r.left + window.pageXOffset, maxLeft)) + "px";
    el.style.top = (r.bottom + window.pageYOffset + 2) + "px";
  }

  /* a builder opens under its field and may reach below the window: scroll just far enough to show all of it */
  function reveal() {
    if (pop && pop.el.scrollIntoView) pop.el.scrollIntoView({ block: "nearest" });
  }

  function closeBuilder(focusBack) {
    if (!pop) return;
    var p = pop;
    pop = null;
    if (p.el.parentNode) p.el.parentNode.removeChild(p.el);
    if (focusBack && p.input && document.body.contains(p.input)) p.input.focus();
  }

  function decimal(text) {               // a number as typed ("0,5" too); NaN if it is none, null if empty
    var t = String(text || "").trim().replace(",", ".");
    if (!t) return null;
    return /^\d*\.?\d+(e-?\d+)?$/i.test(t) ? +t : NaN;
  }

  function buttons() {
    return '<div class="bb"><button type="button" class="ok primary">Apply</button>' +
      '<button type="button" class="cancel">Cancel</button></div>';
  }

  function mediumBuilder(c) {
    var el = pop.el, i = pop.i, text = pop.input.value.trim(), media = (opts && opts.media) || [];
    var med = c.medium || {}, fam = med.family && med.family !== "other" ? med.family : "";
    // the strength as written ("3.5 wt.% NaCl", "1 N H2SO4"), else the molarity the server read
    var m = /^\s*(\d+(?:[.,]\d+)?)\s*(m|n|wt\.?\s*%|%)\s/i.exec(text), x = "", unit = "M";
    if (m) { x = m[1].replace(",", "."); unit = /^n$/i.test(m[2]) ? "N" : /%/.test(m[2]) ? "wt.%" : "M"; }
    else if (med.molar != null) x = num(med.molar);
    var fams = media.slice();
    if (fam && !fams.some(function (f) { return f.value === fam; })) fams.push({ value: fam, rows: 0, units: ["M"] });
    el.innerHTML = '<div class="bh">Medium</div><div class="brow">' +
      '<label>family <select class="mb-fam"><option value="">(choose)</option>' + fams.map(function (f) {
        return '<option value="' + esc(f.value) + '"' + (f.value === fam ? " selected" : "") + ">" + esc(f.value) +
          (f.rows ? " (" + esc(rowsLabel(f.rows, f.own)) + ")" : f.rows === 0 ? " (not in the data)" : "") + "</option>";
      }).join("") + "</select></label>" +
      '<label>strength <input class="mb-x" type="text" inputmode="decimal" size="6" value="' + esc(x) + '"></label>' +
      '<select class="mb-u" aria-label="unit of the strength"></select></div>' +
      '<p class="small prev"></p>' +
      (med.mixed ? '<p class="small warn">The current text names more than one electrolyte; only the first (' +
        esc(fam) + ") counts.</p>" : "") +
      '<p class="small muted">The model reads one medium family and its strength; additives and a second ' +
      "electrolyte are not model inputs.</p>" + buttons();
    var sf = el.querySelector(".mb-fam"), sx = el.querySelector(".mb-x"), su = el.querySelector(".mb-u"),
      prev = el.querySelector(".prev"), ok = el.querySelector(".ok");
    function famInfo() { return fams.filter(function (f) { return f.value === sf.value; })[0] || { units: [] }; }
    function units() {
      var u = famInfo().units || [], keep = su.value || unit;
      su.innerHTML = u.length ? u.map(function (v) { return '<option value="' + esc(v) + '">' + esc(v) + "</option>"; }).join("")
        : '<option value="">no strength</option>';
      su.value = u.indexOf(keep) >= 0 ? keep : (u[0] || "");
      su.disabled = sx.disabled = !u.length;
      update();
    }
    function value() {
      var v = decimal(sx.value);
      if (!sf.value) return { text: "", bad: "Choose a family." };
      if (sx.disabled || v === null) return { text: sf.value, bad: "" };
      if (isNaN(v) || v <= 0) return { text: "", bad: "The strength is not a number above 0." };
      return { text: num(v) + " " + su.value + " " + sf.value, bad: "" };
    }
    function update() {
      var v = value();
      prev.innerHTML = v.bad ? '<span class="warn">' + esc(v.bad) + "</span>" : "writes: <b>" + esc(v.text) + "</b>" +
        (sx.disabled ? ' <span class="muted">(this medium is given without a strength)</span>' : "");
      ok.disabled = !!v.bad;
    }
    sf.onchange = units;
    sx.oninput = update;
    su.onchange = update;
    unit = unit || "M";
    units();
    ok.onclick = function () { var v = value(); if (!v.bad) { setField(i, "medium", v.text); closeBuilder(true); } };
    el.querySelector(".cancel").onclick = function () { closeBuilder(true); };
    place(); reveal();
    sf.focus();
  }

  function ownByName(name) {
    var low = String(name || "").trim().toLowerCase();
    return own.filter(function (m) { return m.name.toLowerCase() === low; })[0] || null;
  }

  /* an alloy of your own: name, base metal, the model's elements in wt% (the base metal is the balance); "start
     from" fills the fields with what the lookup gives for an alloy name. Opened on the material of the row: one of
     your alloys is edited (and can be deleted), any other text is offered as the start. fresh: always a new one. */
  function alloyBuilder(fresh) {
    var el = pop.el, i = pop.i, text = pop.input.value.trim(), edit = fresh ? null : ownByName(text);
    var metals = ((opts && opts.metals) || []).map(function (m) { return m.value; });
    var base = edit ? edit.metal : "", vals = edit ? edit.composition : {};
    if (base && metals.indexOf(base) < 0) metals.push(base);
    el.innerHTML = '<div class="bh">' + (edit ? "Your alloy " + esc(edit.name) : "New alloy of your own") + "</div>" +
      '<div class="brow"><label>name <input class="ab-name" type="text" maxlength="80" size="18" value="' +
      esc(edit ? edit.name : "") + '"></label>' +
      '<label>base metal <select class="ab-metal"><option value="">(choose)</option>' + metals.map(function (m) {
        return '<option value="' + esc(m) + '"' + (m === base ? " selected" : "") + ">" + esc(m) + "</option>";
      }).join("") + "</select></label></div>" +
      '<div class="brow"><label>start from <input class="ab-from" type="text" list="dl-alloy" size="18" ' +
      'placeholder="an alloy name, e.g. AZ31B" value="' + esc(edit || ownByName(text) ? "" : text) + '"></label>' +
      '<button type="button" class="ab-fill">Fill in</button></div>' +
      '<p class="small muted">Composition in wt%; the base metal is the balance; empty fields: not known.</p>' +
      '<div class="grid">' + ELEMENTS.map(function (e) {
        return '<label><span>' + esc(e) + '</span><input type="text" inputmode="decimal" data-el="' + esc(e) +
          '" value="' + esc(vals[e] != null ? num(vals[e]) : "") + '" aria-label="' + esc(e + " in wt%") + '"></label>';
      }).join("") + "</div>" +
      '<p class="small prev"></p>' +
      '<div class="bb">' + (edit ? '<button type="button" class="del">Delete</button>' : "") +
      '<span class="grow"></span><button type="button" class="ok primary">Save</button>' +
      '<button type="button" class="cancel">Cancel</button></div>';
    var fn = el.querySelector(".ab-name"), sm = el.querySelector(".ab-metal"), from = el.querySelector(".ab-from"),
      prev = el.querySelector(".prev"), ok = el.querySelector(".ok"), note = "", err = "";
    var inputs = Array.prototype.slice.call(el.querySelectorAll("input[data-el]"));
    function baseState() {                 // the base metal's field is the balance: not entered
      inputs.forEach(function (inp) {
        var isBase = inp.dataset.el === sm.value;
        inp.disabled = isBase;
        inp.placeholder = isBase ? "bal." : "";
        if (isBase) inp.value = "";
      });
    }
    function value() {
      var comp = {}, bad = [], sum = 0, name = fn.value.trim();
      inputs.forEach(function (inp) {
        inp.removeAttribute("aria-invalid");
        if (inp.disabled) return;
        var v = decimal(inp.value);
        if (v === null) return;
        if (isNaN(v) || v > 100) { bad.push(inp.dataset.el); inp.setAttribute("aria-invalid", "true"); return; }
        comp[inp.dataset.el] = v;
        sum += v;
      });
      var why = !name ? "Give a name." : /[\u0000-\u001f\u007f]/.test(name) ? "The name may not hold control characters." :
        !sm.value ? "Choose the base metal." : bad.length ? "Not a number from 0 to 100: " + bad.join(", ") + "." :
        sum > 100 ? "The elements add up to more than 100 wt%." : "";
      return { name: name, metal: sm.value, composition: comp, bad: why };
    }
    function update() {
      var v = value(), other = ownByName(v.name);
      var parts = Object.keys(v.composition).map(function (e) { return e + " " + num(v.composition[e]); });
      prev.innerHTML = (note ? '<span class="muted">' + esc(note) + "</span><br>" : "") +
        (err ? '<span class="warn">' + esc(err) + "</span><br>" : "") +
        (v.bad ? '<span class="warn">' + esc(v.bad) + "</span>" : "the model gets: <b>" +
          esc(parts.concat([v.metal + " bal."]).join(", ")) + "</b>" +
          (other && (!edit || other !== edit) ? ' <span class="warn">saving replaces your alloy ' + esc(other.name) +
            "</span>" : ""));
      ok.disabled = !!v.bad;
    }
    inputs.forEach(function (inp) { inp.oninput = update; });
    fn.oninput = update;
    sm.onchange = function () { baseState(); update(); };
    function fill() {
      var name = from.value.trim();
      if (!name) { note = "Enter an alloy name to start from."; update(); return; }
      note = "Looking up " + name + "…";
      update();
      var mine = pop, it = { alloy: name };
      if (sm.value) it.metal = sm.value;
      EXR.api("predict/check", { items: [it] }).then(function (res) {
        if (pop !== mine) return;
        var r = (res.records || [])[0] || {}, cc = r.composition || {}, m = (r.metal || {}).value || "";
        if (m && !sm.value) {
          if (!sm.querySelector('option[value="' + m + '"]')) sm.insertAdjacentHTML("beforeend",
            '<option value="' + esc(m) + '">' + esc(m) + "</option>");
          sm.value = m;
          baseState();
        }
        if (!cc.basis || cc.basis === "none") { note = name + " gives no composition: enter the elements."; update(); return; }
        inputs.forEach(function (inp) {
          if (!inp.disabled) inp.value = cc.elements[inp.dataset.el] != null && inp.dataset.el !== cc.balance ?
            num(cc.elements[inp.dataset.el]) : "";
        });
        note = "From " + name + ": " + cc.source + (cc["class"] ? " (" + cc["class"] + ")" : "") + ". Adjust as needed.";
        if (!fn.value.trim()) fn.value = name + " (mine)";
        update();
      }).catch(function (e) { if (pop === mine) { note = e.message; update(); } });
    }
    el.querySelector(".ab-fill").onclick = fill;
    from.onkeydown = function (e) { if (e.key === "Enter") { e.preventDefault(); fill(); } };
    ok.onclick = function () {
      var v = value();
      if (v.bad) return;
      ok.disabled = true;
      EXR.api("predict/materials", { name: v.name, metal: v.metal, composition: v.composition,
        replaces: edit && edit.name.toLowerCase() !== v.name.toLowerCase() ? edit.name : null }).then(function (r) {
        own = r.materials || [];
        var name = r.saved.name;
        closeBuilder(true);
        rows.forEach(function (row, k) {          // rows that named the old name follow the rename
          if (edit && k !== i && String(row.material || "").trim().toLowerCase() === edit.name.toLowerCase()) {
            setField(k, "material", name);
          }
        });
        setField(i, "material", name);
      }).catch(function (e) { err = e.message; update(); });
    };
    var del = el.querySelector(".del");
    if (del) {
      del.onclick = function () {
        if (!del.classList.contains("sure")) {   // asks once
          del.classList.add("sure");
          del.textContent = "Delete " + edit.name + "?";
          return;
        }
        fetch("/api/predict/materials/" + encodeURIComponent(edit.name), { method: "DELETE",
          headers: { "X-ExCorr": "1" } }).then(function (r) {
          return r.json().then(function (j) { if (!r.ok) throw new Error(j.detail || r.status); return j; });
        }).then(function (j) {
          own = j.materials || [];
          closeBuilder(true);
          scheduleCheck();
          message("Deleted your alloy " + edit.name + "; rows that name it read it as an alloy as printed now.");
        }).catch(function (e) { err = e.message; update(); });
      };
    }
    el.querySelector(".cancel").onclick = function () { closeBuilder(true); };
    if (base) baseState();
    update();
    place(); reveal();
    fn.focus();
  }

  function wire() {
    document.addEventListener("mousedown", function (e) {      // a click outside the builder closes it
      if (pop && !pop.el.contains(e.target) && e.target !== pop.input && !(e.target.dataset && e.target.dataset.b)) {
        closeBuilder(false);
      }
    });
    window.addEventListener("resize", function () { place(); closeList(); });
    document.getElementById("q-add").onclick = function () { rows.push({}); save(); renderTable(); };
    document.getElementById("q-clear").onclick = function () {
      rows = [{}]; checks = []; result = null; open = {}; save(); renderTable(); renderResults();
    };
    document.getElementById("q-example").onclick = function () {
      rows = EXAMPLE.map(normalize); checks = []; save(); renderTable();
    };
    document.getElementById("q-load").onclick = function () {
      EXR.chooseFile({ purpose: "smiles", title: "Choose a table of compounds (CSV) or a list of SMILES" }).then(function (p) {
        if (!p) return null;
        return EXR.api("predict/table", { path: p }).then(function (t) {
          rows = t.items.map(normalize);
          if (!rows.length) rows = [{}];
          checks = [];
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
    var main = EXR.fmtEff(ip, "IP");
    if (!withOther) return main;
    return main + ' <span class="muted">(IE ' + esc(EXR.ieShort(ip, 1)) + ")</span>";
  }

  function predText(v) {          // [mean, lo, hi] in IP
    if (!v || v.length !== 3) return "—";
    return "<b>" + effText(v[0]) + "</b> [" + effText(v[1]) + ", " + effText(v[2]) + "]";
  }

  /* the same three values as IE in whole percent, for the brackets behind them: "IE 72 % [-5, 95]" (EXR.ieShort:
     more decimals only where a value below 100 % would print as 100) */
  function otherText(v) {
    if (!v || v.length !== 3 || v.some(function (x) { return x == null || isNaN(x); })) return "";
    var ie = v.map(function (x) { return EXR.ieShort(x, 0).replace(" %", ""); });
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
    var recs = result.records;
    var h = ['<h2>Results <span class="small muted">(IP, with IE in brackets; models: ' +
      esc(result.models.join(", ")) + "; data build " + esc(result.build) +
      (result.training ? "; trained on " + esc(result.training.label) : "") + ")</span></h2>"];
    if (result.not_available && result.not_available.length) {     // asked for, but not in the ready training set
      h.push('<p class="warn">Not in these results: ' + result.not_available.map(function (x) {
        return esc(x.label || x.model) + " (" + esc(x.reason) + ")";
      }).join("; ") + '. Use "Prepare them" in the box Models to try again.</p>');
    }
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
      q.material_composition && ("composition " + q.material_composition),
      q.medium_family && ("in " + (q.medium_conc_M != null ? EXR.fmt(Math.round(q.medium_conc_M * 1e4) / 1e4) + " M " : "") + q.medium_family),
      q.conc_mM != null && (EXR.fmt(Math.round(q.conc_mM * 1e4) / 1e4) + " mM"),
      q.Temperatue_Celsius != null && (q.Temperatue_Celsius + " °C"), q.duration_h != null && (q.duration_h + " h"),
      q.pH != null && ("pH " + q.pH), q.Method].filter(Boolean);
    h.push('<div class="cond">' + esc(cond.join(" · ") || "no conditions given") + "</div>");
    var p = firstModel(r);
    if (p) h.push('<p class="big">' + esc(p.name.replace(/_prediction$/, "")) + ": " + predText(p.value) +
      ' <span class="small muted">[90 % interval]</span>' +
      ' <span class="small muted">' + esc((p.context || "").replace(/\s*\(90 ?% interval\)/, "")) + "</span></p>");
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
    return '<div class="sec"><h4>Near compounds and what they measured</h4><table class="ana"><thead><tr><th></th>' +
      "<th>compound</th><th>Tanimoto</th><th>values (papers)</th><th>mean IP (IE)</th><th>range, IP</th>" +
      "<th>level</th><th>sources</th></tr></thead><tbody>" + list.map(function (a) {
        return "<tr><td>" + '<img alt="" src="' + EXR.svgSrc(a.smiles, "s") + '"></td><td>' + esc(a.name || a.smiles) +
          "</td><td>" + a.similarity.toFixed(2) + "</td><td>" + a.values + " (" + a.papers + ")</td><td>" + effText(a.mean_ip, true) +
          "</td><td>" + effText(a.min_ip) + " to " + effText(a.max_ip) + "</td><td>" + esc(a.level) + "</td><td>" +
          (a.dois || []).map(function (x) { return EXR.doiLink ? EXR.doiLink(x) : esc(x); })
            .concat(a.own_values ? ['<span class="ownmark" title="' + esc(a.own_values + " of these values are your own " +
              "samples (page Your data)") + '">your sample: ' + esc((a.batches || []).join(", ")) + "</span>"] : [])
            .join("<br>") + "</td></tr>";
      }).join("") + "</tbody></table></div>";
  }
})();
