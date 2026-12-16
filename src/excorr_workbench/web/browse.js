/* Data view: filter, sort and page through all rows of the release; detail panel with all columns of a row.
   Every change of a filter asks the server (POST /api/query) for the counts, the facet counts and one page of rows. */
"use strict";
(function () {
  var esc = EXR.esc, fmt = EXR.fmt;
  var META = null, FACETS = [];
  var PAGE = 100;
  var view = { page: 0, pages: 1, sort: "sample_id", desc: false, sel: null, seq: 0 };
  var F = blank();
  /* the user's samples (page "Your data") among the rows: shown when the store holds any and the switch is on
     (sessionStorage "exr.ownShown", shared with the map; on unless switched off). OWN.info: GET /api/view/own */
  var OWN_KEY = "exr.ownShown";
  var OWN = { info: null, error: null };
  function ownShown() {
    var v = null;
    try { v = sessionStorage.getItem(OWN_KEY); } catch (e) { /* storage off */ }
    return v !== "0";
  }
  function ownOn() { return !!(OWN.info && OWN.info.samples > 0 && ownShown()); }
  /* a value of a facet as shown: the block of the user's samples by its name */
  function facetLabel(k, v) {
    if (k === "source_block" && v === "own") return "your samples";
    return v || "(empty)";
  }
  var COLS = [
    { k: "sample_id", label: "sample_id" },
    { k: "default_filter", label: "DF", title: "in the default filter" },
    { k: "struct", label: "Structure", nosort: true },
    { k: "IUPAC", label: "Compound" },
    { k: "BaseMaterial", label: "Base" },
    { k: "Alloy", label: "Alloy" },
    { k: "AggressiveComponent", label: "Medium" },
    { k: "medium_conc_M", label: "M" },
    { k: "conc_mM", label: "Conc.", title: "as printed; sorted by conc_mM" },
    { k: "Temperatue_Celsius", label: "T °C" },
    { k: "duration_h", label: "t h" },
    { k: "pH", label: "pH" },
    { k: "Method", label: "Method" },
    { k: "eff", label: "" },              // IP with IE in brackets
    { k: "Year", label: "Year" },
    { k: "DOI", label: "DOI" }
  ];

  function blank() {
    // effMin / effMax: the efficiency range, in IP
    return { df: "all", facets: {}, text: "", doi: "", sid: "", yearMin: "", yearMax: "", effMin: "", effMax: "",
      structures: null };
  }
  function spec(f) {
    f = f || F;
    var facets = {};
    Object.keys(f.facets).forEach(function (k) {
      var v = Object.keys(f.facets[k]);
      if (v.length) facets[k] = v;
    });
    var s = { df: f.df, facets: facets, text: f.text, doi: f.doi, sid: f.sid, year: [f.yearMin, f.yearMax] };
    if (f.effMin !== "" || f.effMax !== "") s.ip = [f.effMin, f.effMax];
    if (f.structures) s.structures = f.structures;
    return s;
  }
  /* a bound of an efficiency range given in IE (filters stored by an older page), in IP: the same rows */
  function ipBound(v) {
    if (v === "" || v == null || isNaN(v)) return "";
    return String(Math.round(EXR.ipOf(+v) * 1e4) / 1e4);
  }

  /* ---------------------------------------------------------------- linked with the map (map.js)
     The map stores a selection as {keys: [InChIKey, ...], filters: <its filter spec>} in sessionStorage
     "exr.selection". This view applies both, so that it shows the rows the map summarised, until the selection is
     cleared. It stores its own filter spec in "exr.filters" for the map to take over. */
  var SEL_KEY = "exr.selection";
  var SEL_APPLIED = null;      // the map's filters as applied here (JSON), to tell whether they still hold
  function readSelection() {
    try {
      var s = JSON.parse(sessionStorage.getItem(SEL_KEY) || "null");
      return s && s.keys && s.keys.length ? s : null;
    } catch (e) { return null; }
  }
  function takeSelection(s) {
    if (!s) return;
    if (s.filters) F = fromSpec(s.filters);
    F.structures = s.keys;
    SEL_APPLIED = s.filters ? otherFilters() : null;
  }
  /* a filter spec, as the server reads it, back into the state of the widgets */
  function fromSpec(s) {
    var f = blank(), year = s.year || [];
    function str(v) { return v == null ? "" : String(v); }
    f.df = s.df === "on" || s.df === "off" ? s.df : "all";
    Object.keys(s.facets || {}).forEach(function (k) {
      f.facets[k] = {};
      (s.facets[k] || []).forEach(function (v) { f.facets[k][v] = 1; });
    });
    f.text = str(s.text); f.doi = str(s.doi); f.sid = str(s.sid);
    f.yearMin = str(year[0]); f.yearMax = str(year[1]);
    if (s.ip) {
      f.effMin = str(s.ip[0]); f.effMax = str(s.ip[1]);
    } else if (s.ie) {                               // a range in IE: the same rows in IP
      f.effMin = ipBound(str(s.ie[0])); f.effMax = ipBound(str(s.ie[1]));
    }
    return f;
  }
  function otherFilters(f) {   // the filters besides the selection, as JSON
    var s = spec(f);
    delete s.structures;
    return JSON.stringify(s);
  }
  function dropSelection() {
    F.structures = null;
    SEL_APPLIED = null;
    try { sessionStorage.removeItem(SEL_KEY); } catch (e) { /* storage off */ }
  }
  function allRowsOfSelection() {
    var keys = F.structures;
    F = blank();
    F.structures = keys;
    SEL_APPLIED = null;
    try { sessionStorage.setItem(SEL_KEY, JSON.stringify({ keys: keys, from: "map" })); } catch (e) { /* storage off */ }
    renderFilters(); apply();
  }
  function renderSelNote() {
    var box = document.getElementById("f-sel");
    if (!box) return;
    var n = F.structures ? F.structures.length : 0;
    if (!n) { box.innerHTML = ""; return; }
    var others = otherFilters();
    box.innerHTML = '<div class="selnote"><b>' + n.toLocaleString("en") + "</b> structure" + (n === 1 ? "" : "s") +
      ' selected on the <a href="map.html">map</a>' + (SEL_APPLIED && others === SEL_APPLIED ? ", with the map's filters" : "") +
      (others !== otherFilters(blank()) ? ' · <a href="#" id="sel-all">show all rows of these structures</a>' : "") +
      ' · <a href="#" id="sel-clear">clear</a></div>';
    document.getElementById("sel-clear").onclick = function (e) { e.preventDefault(); dropSelection(); renderSelNote(); apply(); };
    var all = document.getElementById("sel-all");
    if (all) all.onclick = function (e) { e.preventDefault(); allRowsOfSelection(); };
  }
  function storeFilters() {
    try { sessionStorage.setItem("exr.filters", JSON.stringify(spec())); } catch (e) { /* storage off */ }
  }

  /* ---------------------------------------------------------------- start */
  EXR.api("meta").then(function (meta) {
    META = meta; FACETS = meta.facets;
    EXR.renderFooter(meta);
    if (!meta.data) {
      document.getElementById("main").innerHTML = '<div id="chooser" style="flex:1;overflow:auto"></div>';
      EXR.renderDataChooser(document.getElementById("chooser"), meta);
      return;
    }
    takeSelection(readSelection());
    return EXR.api("view/own").then(function (o) { OWN.info = o; }, function () { OWN.info = null; }).then(function () {
      renderFilters();
      apply();
      agentJoin();                                    // agent (stage 4)
    });
  }).catch(function (e) {
    document.getElementById("loading").textContent = "The server does not answer: " + e.message;
  });

  /* ---- agent (stage 4): what this page shows, and the state an agent asks it to show (agent.js) ----
     state: {filters (the filter spec as the server reads it), sort, desc, page (from 1), select (a sample_id whose
     detail is open), own (show my samples)} */
  function agentJoin() {
    if (!EXR.agent) return;
    EXR.agent.page({
      state: function () {
        var c = document.getElementById("counts");
        return { state: { filters: spec(), sort: view.sort, desc: view.desc, page: view.page + 1, select: view.sel,
          own: ownShown() },
          words: "Data view: " + (c ? Array.prototype.map.call(c.children, function (x) {
            return x.textContent.replace(/\s+/g, " ").trim();
          }).join("; ") : "") + "; page " + (view.page + 1) + " of " + view.pages +
            ", sorted by " + view.sort + (view.desc ? " (descending)" : "") +
            (view.sel ? "; the row " + view.sel + " is open in the detail panel" : "") };
      },
      apply: function (s) {
        var done = [], refused = EXR.agent.unknown(s, ["filters", "sort", "desc", "page", "select", "own"]);
        if (s.filters && typeof s.filters === "object") {
          dropSelection();
          F = fromSpec(s.filters);
          if (s.filters.structures && s.filters.structures.length) F.structures = s.filters.structures;
          done.push("filters");
        }
        if (typeof s.sort === "string" && s.sort) { view.sort = s.sort; view.desc = !!s.desc; done.push("sort"); }
        if (typeof s.own === "boolean") {
          try { sessionStorage.setItem(OWN_KEY, s.own ? "1" : "0"); } catch (e) { /* storage off */ }
          done.push("own");
        }
        if (s.page != null && isFinite(s.page)) { view.page = Math.max(0, Math.round(+s.page) - 1); done.push("page"); }
        renderFilters();
        apply(s.page != null && isFinite(s.page));
        if (typeof s.select === "string" && s.select) { view.sel = s.select; showDetail(s.select); done.push("select"); }
        return { applied: done, refused: refused };
      },
      refresh: function () {
        EXR.api("view/own").then(function (o) { OWN.info = o; renderOwnBox(); apply(true); }, function () {});
      }
    });
  }
  /* ---- end agent (stage 4) ---- */

  /* ---------------------------------------------------------------- query */
  function apply(keepPage) {
    if (!keepPage) view.page = 0;
    storeFilters();
    renderSelNote();
    var seq = ++view.seq;
    var q = { filters: spec(), sort: view.sort, desc: view.desc, page: view.page, size: PAGE };
    if (ownOn() || (OWN.info && OWN.info.error && ownShown())) q.own = true;
    EXR.api("query", q).then(function (r) {
      if (seq !== view.seq) return;           // an answer to an older request
      view.page = r.page; view.pages = r.pages;
      OWN.error = r.own_error || null;
      renderOwnBox();
      renderCounts(r.counts); renderFacetCounts(r.facets);
      renderTable(r.rows, r.counts.values + (r.counts.own ? r.counts.own.samples : 0));
    }).catch(function (e) {
      document.getElementById("counts").innerHTML = '<span class="warn">' + esc(e.message) + "</span>";
    });
  }

  /* ---------------------------------------------------------------- filters */
  function renderFilters() {
    var h = ['<div id="f-sel"></div><div id="f-own"></div>'];
    h.push('<h4>Default filter</h4><div class="small">' + [["all", "all rows"], ["on", "in the default filter"], ["off", "outside it"]].map(function (o) {
      return '<label><input type="radio" name="df" value="' + o[0] + '"' + (F.df === o[0] ? " checked" : "") + "> " + o[1] + "</label>";
    }).join("<br>") + "</div>");
    h.push('<h4>Compound name or SMILES</h4><input type="search" id="f-text" placeholder="substring" style="width:100%">');
    h.push('<h4>DOI</h4><input type="search" id="f-doi" placeholder="substring" style="width:100%">');
    h.push('<h4>sample_id</h4><input type="search" id="f-sid" placeholder="e.g. M0381" style="width:100%">');
    h.push('<h4>Year</h4><div class="range"><input type="number" id="f-y0" placeholder="from"> – <input type="number" id="f-y1" placeholder="to"></div>');
    h.push('<h4 title="' + esc(EXR.SCALES.IP.title) + '">IP' +
      '</h4><div class="range"><input type="number" id="f-i0" placeholder="min" step="any"> – <input type="number" id="f-i1" placeholder="max" step="any"></div>' +
      '<div class="small muted">1 = IE 90 %, 2 = IE 99 %; 0 = no effect, below 0 = accelerator</div>');
    FACETS.forEach(function (fc) {
      h.push("<h4>" + esc(fc.label) + ' <a href="#" class="small" data-clear="' + fc.key + '">clear</a></h4><div class="facet" id="facet-' +
        fc.key + '"><input type="search" placeholder="find" data-ff="' + fc.key + '"><div class="fl"></div></div>');
    });
    h.push('<p><button id="reset">Reset all filters</button></p>');
    document.getElementById("filters").innerHTML = h.join("");
    Array.prototype.forEach.call(document.querySelectorAll('input[name="df"]'), function (r) {
      r.onchange = function () { F.df = r.value; apply(); };
    });
    var deb;
    function bind(id, key) {
      document.getElementById(id).value = F[key] || "";       // the widgets show the filters in force
      document.getElementById(id).oninput = function (e) {
        F[key] = e.target.value.trim(); clearTimeout(deb); deb = setTimeout(apply, 250);
      };
    }
    bind("f-text", "text"); bind("f-doi", "doi"); bind("f-sid", "sid");
    bind("f-y0", "yearMin"); bind("f-y1", "yearMax"); bind("f-i0", "effMin"); bind("f-i1", "effMax");
    Array.prototype.forEach.call(document.querySelectorAll("[data-clear]"), function (a) {
      a.onclick = function (e) { e.preventDefault(); F.facets[a.dataset.clear] = {}; apply(); };
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-ff]"), function (inp) {
      inp.oninput = function () { filterFacetList(inp.dataset.ff, inp.value); };
    });
    document.getElementById("reset").onclick = function () { F = blank(); dropSelection(); renderFilters(); apply(); };
    renderSelNote();
    renderOwnBox();
  }
  /* the switch "show my samples": only when the store holds samples (or cannot be read now: then the notice) */
  function renderOwnBox() {
    var box = document.getElementById("f-own"), o = OWN.info;
    if (!box) return;
    var err = OWN.error || (o && o.error);
    if (!o || (!(o.samples > 0) && !err)) { box.innerHTML = ""; return; }
    box.innerHTML = '<div class="ownbox">' + (o.samples > 0 ?
      '<label title="Your samples from the page Your data, marked “yours”; ExCorr 2.0 itself is not changed">' +
      '<input type="checkbox" id="f-own-on"' + (ownShown() ? " checked" : "") + "> show my samples (" +
      o.samples.toLocaleString("en") + ")</label>" : "") +
      (err && ownShown() ? '<span class="warn">' + esc(err) + " The rows of ExCorr 2.0 are shown alone.</span>" : "") +
      "</div>";
    var cb = document.getElementById("f-own-on");
    if (cb) cb.onchange = function () {
      try { sessionStorage.setItem(OWN_KEY, cb.checked ? "1" : "0"); } catch (e) { /* storage off */ }
      apply();
    };
  }
  function filterFacetList(k, q) {
    q = q.toLowerCase();
    Array.prototype.forEach.call(document.querySelectorAll("#facet-" + k + " .fl label"), function (l) {
      l.style.display = !q || l.dataset.v.toLowerCase().indexOf(q) >= 0 ? "" : "none";
    });
  }
  function renderFacetCounts(facets) {
    FACETS.forEach(function (fc) {
      var k = fc.key, sel = F.facets[k] || {}, list = facets[k] || [];
      var h = list.filter(function (p) { return p[1] > 0 || sel[p[0]]; }).map(function (p) {
        return '<label data-v="' + esc(p[0]) + '"><input type="checkbox" data-k="' + k + '" data-v="' + esc(p[0]) + '"' +
          (sel[p[0]] ? " checked" : "") + "> " + esc(facetLabel(k, p[0])) + '<span class="c">' + p[1].toLocaleString("en") + "</span></label>";
      });
      var box = document.querySelector("#facet-" + k + " .fl");
      box.innerHTML = h.join("") || '<span class="small muted">none</span>';
      Array.prototype.forEach.call(box.querySelectorAll("input"), function (cb) {
        cb.onchange = function () {
          var s = F.facets[cb.dataset.k] = F.facets[cb.dataset.k] || {};
          if (cb.checked) s[cb.dataset.v] = 1; else delete s[cb.dataset.v];
          apply();
        };
      });
      var ff = document.querySelector('[data-ff="' + k + '"]');
      if (ff && ff.value) filterFacetList(k, ff.value);
    });
  }
  function renderCounts(c) {
    var d = META.data;
    document.getElementById("counts").innerHTML = "<span><b>" + c.values.toLocaleString("en") + "</b> values</span><span><b>" +
      c.papers.toLocaleString("en") + "</b> papers" + (c.without_doi ? ' <span class="small muted">(+' +
      c.without_doi.toLocaleString("en") + " values without DOI)</span>" : "") + "</span><span><b>" +
      c.structures.toLocaleString("en") + '</b> structures (distinct InChIKeys)</span><span class="small muted">of ' +
      d.rows.toLocaleString("en") + " rows in the release, " + d.default_filter.toLocaleString("en") + " in the default filter</span>" +
      (c.own ? '<span class="own-count" title="your samples from the page Your data, among the rows above the counts of ExCorr 2.0">+ <b>' +
        c.own.samples.toLocaleString("en") + "</b> of your samples" + (c.own.samples !== c.own.usable ?
        ' <span class="small muted">(' + c.own.usable.toLocaleString("en") + " usable)</span>" : "") + "</span>" : "");
  }

  /* ---------------------------------------------------------------- table */
  function cell(k, r) {
    switch (k) {
      case "sample_id": return '<span class="mono">' + esc(r.sample_id) + "</span>" + (r.own ?
        '<span class="badge-own" title="' + esc("your sample, " + (r.own_label || "")) + '">yours</span>' : "");
      case "default_filter": return r.default_filter ? "✓" : '<span class="muted">–</span>';
      case "struct": return r.smiles ? '<img class="thumb" loading="lazy" src="' + EXR.svgSrc(r.smiles) + '" alt="">' : "";
      case "IUPAC": return '<span title="' + esc(r.smiles) + '">' + esc(r.IUPAC || r.smiles) + "</span>";
      case "conc_mM": return esc(r.conc);
      case "eff": {
        if (r.IP == null || isNaN(r.IP)) return "";
        return "<b>" + esc(EXR.fmtEff(r.IP, "IP")) + '</b> <span class="muted nowrap" title="IE as printed">(' +
          esc(EXR.fmtEff(r.IE, "IE")) + ")</span>";
      }
      case "DOI": return '<span class="small">' + (r.own ? '<span class="muted">your sample, ' + esc(r.own_label) +
        "</span>" + (r.DOI ? "<br>" : "") : "") + esc(r.DOI) + "</span>";
      default: return esc(fmt(r[k]));
    }
  }
  function renderTable(rows, total) {
    var p0 = view.page * PAGE;
    var h = ['<table class="grid" id="btable"><thead><tr>'];
    COLS.forEach(function (c) {
      var key = c.k === "eff" ? "IP" : c.k, label = c.k === "eff" ? "IP (IE)" : c.label;
      var title = c.k === "eff" ? EXR.SCALES.IP.title + "; in brackets the efficiency IE in percent as printed" : c.title;
      var cls = c.nosort ? "" : "sortable" + (view.sort === key ? (view.desc ? " sorted-desc" : " sorted-asc") : "");
      h.push('<th class="' + cls + '" data-k="' + key + '"' + (title ? ' title="' + esc(title) + '"' : "") + ">" + esc(label) + "</th>");
    });
    h.push("</tr></thead><tbody>");
    rows.forEach(function (r) {
      h.push('<tr data-sid="' + esc(r.sample_id) + '" class="' + (r.sample_id === view.sel ? "sel" : "") + (r.own ? " own" : "") + '"' +
        (r.own ? ' title="' + esc("your sample, " + (r.own_label || "")) + '"' : "") + ">" + COLS.map(function (c) {
        return '<td class="' + (c.k === "IUPAC" ? "cmp" : "") + '">' + cell(c.k, r) + "</td>";
      }).join("") + "</tr>");
    });
    h.push("</tbody></table>");
    var wrap = document.getElementById("tablewrap");
    wrap.innerHTML = h.join("");
    wrap.scrollTop = 0;
    Array.prototype.forEach.call(wrap.querySelectorAll("th.sortable"), function (th) {
      th.onclick = function () {
        var k = th.dataset.k;
        if (view.sort === k) view.desc = !view.desc; else { view.sort = k; view.desc = false; }
        apply();
      };
    });
    Array.prototype.forEach.call(wrap.querySelectorAll("tbody tr"), function (tr) {
      tr.onclick = function () {
        view.sel = tr.dataset.sid;
        Array.prototype.forEach.call(wrap.querySelectorAll("tbody tr"), function (t) { t.classList.toggle("sel", t === tr); });
        showDetail(view.sel);
      };
    });
    var pages = view.pages;
    document.getElementById("pager").innerHTML = '<button id="pg-first">«</button><button id="pg-prev">‹ prev</button>' +
      '<span class="small">page <input type="number" id="pg-n" min="1" max="' + pages + '" value="' + (view.page + 1) +
      '" style="width:64px"> of ' + pages + " · rows " + (total ? p0 + 1 : 0) + "–" + Math.min(total, p0 + PAGE) + " of " +
      total.toLocaleString("en") + '</span><button id="pg-next">next ›</button><button id="pg-last">»</button>' +
      '<span class="small muted" style="margin-left:auto">click a column head to sort; <kbd>←</kbd> <kbd>→</kbd> page</span>';
    function go(p) { p = Math.max(0, Math.min(pages - 1, p)); if (p !== view.page) { view.page = p; apply(true); } }
    document.getElementById("pg-first").onclick = function () { go(0); };
    document.getElementById("pg-prev").onclick = function () { go(view.page - 1); };
    document.getElementById("pg-next").onclick = function () { go(view.page + 1); };
    document.getElementById("pg-last").onclick = function () { go(pages - 1); };
    document.getElementById("pg-n").onchange = function (e) { go((+e.target.value || 1) - 1); };
  }
  document.addEventListener("keydown", function (e) {
    var t = e.target.tagName;
    if (t === "INPUT" || t === "TEXTAREA" || t === "SELECT" || !META || !META.data) return;
    if (e.key === "ArrowRight" && view.page < view.pages - 1) { view.page++; apply(true); }
    if (e.key === "ArrowLeft" && view.page > 0) { view.page--; apply(true); }
  });

  /* ---------------------------------------------------------------- detail */
  function showDetail(sid) {
    var box = document.getElementById("detail");
    box.innerHTML = '<p class="small muted">loading…</p>';
    EXR.api("row/" + encodeURIComponent(sid)).then(function (r) {
      if (view.sel !== sid) return;
      var smi = r[META.data.structure_column];
      var h = ['<h3 style="margin:2px 0 4px" class="mono">' + esc(r.sample_id) + "</h3>"];
      if (smi) h.push('<div style="text-align:center;border:1px solid var(--line2);margin-bottom:6px"><img src="' +
        EXR.svgSrc(smi, "l") + '" alt="structure" style="max-width:100%;height:170px;object-fit:contain"></div>');
      h.push("<div><b>" + esc(r.IUPAC || "") + '</b></div><div class="mono">' + esc(smi || "(no structure)") + "</div>");
      var o = r.own_sample;
      if (o) {
        h.push('<div class="loc"><b>Source</b>: your sample <span class="badge-own">yours</span><br><b>Import</b>: ' +
          esc(o.label) + (o.file && o.file !== o.label ? ' <span class="muted">(' + esc(o.file) + ")</span>" : "") +
          "<br><b>Row of the file</b>: " + esc(o.row == null ? "—" : o.row) + "<br><b>Added</b>: " + esc(o.added_at || "—") +
          (r.DOI ? "<br><b>DOI</b>: " + EXR.doiLink(r.DOI) : "") + "<br><b>Locator</b>: " + esc(r.locator || "—") +
          (o.usable ? "" : '<br><span class="warn">Not used by the models and outside the default filter: ' + esc(o.reason) + "</span>") +
          (o.messages && o.messages.length ? '<br><b>Messages of the import</b>:<ul class="small" style="margin:2px 0 0;padding-left:18px">' +
            o.messages.map(function (m) { return "<li>" + esc(m) + "</li>"; }).join("") + "</ul>" : "") + "</div>");
      } else {
        h.push('<div class="loc"><b>Source</b>: ' + (r.DOI ? EXR.doiLink(r.DOI) : "no DOI") + "<br><b>Locator</b>: " +
          esc(r.locator || "—") + "</div>");
      }
      h.push("<table>");
      META.data.columns.forEach(function (col) {
        var v = r[col];
        var s = v == null || v === "" ? '<span class="muted">—</span>' : esc(fmt(v));
        if (col === "material_json" && v) {
          try { s = '<pre class="mono" style="white-space:pre-wrap;margin:0">' + esc(JSON.stringify(JSON.parse(v), null, 1)) + "</pre>"; } catch (e) { /* keep */ }
        }
        var derived = META.data.derived && META.data.derived[col];
        h.push('<tr><td class="k">' + esc(col) + (derived ? ' <span class="muted" title="' + esc(derived) +
          '">(derived)</span>' : "") + "</td><td>" + s + "</td></tr>");
      });
      h.push("</table>");
      box.innerHTML = h.join("");
    }).catch(function (e) { box.innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }
})();
