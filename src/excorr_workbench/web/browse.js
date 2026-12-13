/* Data view: filter, sort and page through all rows of the release; detail panel with all columns of a row.
   Every change of a filter asks the server (POST /api/query) for the counts, the facet counts and one page of rows. */
"use strict";
(function () {
  var esc = EXR.esc, fmt = EXR.fmt;
  var META = null, FACETS = [];
  var PAGE = 100;
  var view = { page: 0, pages: 1, sort: "sample_id", desc: false, sel: null, seq: 0 };
  var F = blank();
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
    { k: "eff", label: "" },              // IP or IE, as chosen in the header (EXR.scale)
    { k: "Year", label: "Year" },
    { k: "DOI", label: "DOI" }
  ];

  function blank() {
    // effMin / effMax: the efficiency range, in the scale effScale it was entered in (IP or IE)
    return { df: "all", facets: {}, text: "", doi: "", sid: "", yearMin: "", yearMax: "", effMin: "", effMax: "",
      effScale: EXR.scale(), structures: null };
  }
  function spec(f) {
    f = f || F;
    var facets = {};
    Object.keys(f.facets).forEach(function (k) {
      var v = Object.keys(f.facets[k]);
      if (v.length) facets[k] = v;
    });
    var s = { df: f.df, facets: facets, text: f.text, doi: f.doi, sid: f.sid, year: [f.yearMin, f.yearMax] };
    if (f.effMin !== "" || f.effMax !== "") s[f.effScale === "IP" ? "ip" : "ie"] = [f.effMin, f.effMax];
    if (f.structures) s.structures = f.structures;
    return s;
  }
  /* a bound of the efficiency range in the other scale, so that a switch keeps the same rows */
  function convertBound(v, to) {
    if (v === "" || v == null || isNaN(v)) return "";
    var x = to === "IP" ? EXR.ipOf(+v) : EXR.ieOf(+v);
    return String(Math.round(x * 1e4) / 1e4);
  }
  document.addEventListener("exr-scale", function (e) {
    var to = e.detail;
    if (F.effScale !== to) {
      F.effMin = convertBound(F.effMin, to); F.effMax = convertBound(F.effMax, to); F.effScale = to;
    }
    if (view.sort === "IE" || view.sort === "IP") view.sort = to;
    if (!META || !META.data) return;
    renderFilters(); apply(true);
    if (view.sel) showDetail(view.sel);
  });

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
    var eff = s.ip ? ["IP", s.ip] : s.ie ? ["IE", s.ie] : null;
    if (eff) {
      f.effScale = eff[0]; f.effMin = str(eff[1][0]); f.effMax = str(eff[1][1]);
      if (f.effScale !== EXR.scale()) {             // shown in the chosen scale, same rows
        f.effMin = convertBound(f.effMin, EXR.scale()); f.effMax = convertBound(f.effMax, EXR.scale());
        f.effScale = EXR.scale();
      }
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
    renderFilters();
    apply();
  }).catch(function (e) {
    document.getElementById("loading").textContent = "The server does not answer: " + e.message;
  });

  /* ---------------------------------------------------------------- query */
  function apply(keepPage) {
    if (!keepPage) view.page = 0;
    storeFilters();
    renderSelNote();
    var seq = ++view.seq;
    EXR.api("query", { filters: spec(), sort: view.sort, desc: view.desc, page: view.page, size: PAGE }).then(function (r) {
      if (seq !== view.seq) return;           // an answer to an older request
      view.page = r.page; view.pages = r.pages;
      renderCounts(r.counts); renderFacetCounts(r.facets); renderTable(r.rows, r.counts.values);
    }).catch(function (e) {
      document.getElementById("counts").innerHTML = '<span class="warn">' + esc(e.message) + "</span>";
    });
  }

  /* ---------------------------------------------------------------- filters */
  function renderFilters() {
    var h = ['<div id="f-sel"></div>'];
    h.push('<h4>Default filter</h4><div class="small">' + [["all", "all rows"], ["on", "in the default filter"], ["off", "outside it"]].map(function (o) {
      return '<label><input type="radio" name="df" value="' + o[0] + '"' + (F.df === o[0] ? " checked" : "") + "> " + o[1] + "</label>";
    }).join("<br>") + "</div>");
    h.push('<h4>Compound name or SMILES</h4><input type="search" id="f-text" placeholder="substring" style="width:100%">');
    h.push('<h4>DOI</h4><input type="search" id="f-doi" placeholder="substring" style="width:100%">');
    h.push('<h4>sample_id</h4><input type="search" id="f-sid" placeholder="e.g. M0381" style="width:100%">');
    h.push('<h4>Year</h4><div class="range"><input type="number" id="f-y0" placeholder="from"> – <input type="number" id="f-y1" placeholder="to"></div>');
    var sc = EXR.scale();
    h.push('<h4 title="' + esc(EXR.SCALES[sc].title) + '">' + (sc === "IP" ? "IP" : "IE (%)") +
      '</h4><div class="range"><input type="number" id="f-i0" placeholder="min" step="any"> – <input type="number" id="f-i1" placeholder="max" step="any"></div>' +
      (sc === "IP" ? '<div class="small muted">1 = 90 %, 2 = 99 %; 0 = no effect</div>' : ""));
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
    F.effScale = sc;
    Array.prototype.forEach.call(document.querySelectorAll("[data-clear]"), function (a) {
      a.onclick = function (e) { e.preventDefault(); F.facets[a.dataset.clear] = {}; apply(); };
    });
    Array.prototype.forEach.call(document.querySelectorAll("[data-ff]"), function (inp) {
      inp.oninput = function () { filterFacetList(inp.dataset.ff, inp.value); };
    });
    document.getElementById("reset").onclick = function () { F = blank(); dropSelection(); renderFilters(); apply(); };
    renderSelNote();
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
          (sel[p[0]] ? " checked" : "") + "> " + esc(p[0] || "(empty)") + '<span class="c">' + p[1].toLocaleString("en") + "</span></label>";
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
      d.rows.toLocaleString("en") + " rows in the release, " + d.default_filter.toLocaleString("en") + " in the default filter</span>";
  }

  /* ---------------------------------------------------------------- table */
  function cell(k, r) {
    switch (k) {
      case "sample_id": return '<span class="mono">' + esc(r.sample_id) + "</span>";
      case "default_filter": return r.default_filter ? "✓" : '<span class="muted">–</span>';
      case "struct": return r.smiles ? '<img class="thumb" loading="lazy" src="' + EXR.svgSrc(r.smiles) + '" alt="">' : "";
      case "IUPAC": return '<span title="' + esc(r.smiles) + '">' + esc(r.IUPAC || r.smiles) + "</span>";
      case "conc_mM": return esc(r.conc);
      case "eff": {
        var s = EXR.scale(), other = s === "IP" ? "IE" : "IP";
        return '<b title="' + esc(EXR.SCALES[other].label + " " + EXR.fmtEff(r[other], other)) + '">' + esc(EXR.fmtEff(r[s], s)) + "</b>";
      }
      case "DOI": return '<span class="small">' + esc(r.DOI) + "</span>";
      default: return esc(fmt(r[k]));
    }
  }
  function renderTable(rows, total) {
    var p0 = view.page * PAGE;
    var h = ['<table class="grid" id="btable"><thead><tr>'];
    var sc = EXR.scale();
    COLS.forEach(function (c) {
      var key = c.k === "eff" ? sc : c.k, label = c.k === "eff" ? EXR.SCALES[sc].label : c.label;
      var title = c.k === "eff" ? EXR.SCALES[sc].title : c.title;
      var cls = c.nosort ? "" : "sortable" + (view.sort === key ? (view.desc ? " sorted-desc" : " sorted-asc") : "");
      h.push('<th class="' + cls + '" data-k="' + key + '"' + (title ? ' title="' + esc(title) + '"' : "") + ">" + esc(label) + "</th>");
    });
    h.push("</tr></thead><tbody>");
    rows.forEach(function (r) {
      h.push('<tr data-sid="' + esc(r.sample_id) + '" class="' + (r.sample_id === view.sel ? "sel" : "") + '">' + COLS.map(function (c) {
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
      h.push('<div class="loc"><b>Source</b>: ' + (r.DOI ? EXR.doiLink(r.DOI) : "no DOI") + "<br><b>Locator</b>: " +
        esc(r.locator || "—") + "</div>");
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
