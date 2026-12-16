/* Chemical space map: one point per structure; the position comes from a layout fixed per data build (UMAP or PCA of
   the structures), colour and size from the values of the structure in the chosen rows. The rows are chosen by the
   page's own small filter panel or by the filters of the data view (sessionStorage "exr.filters", written by
   browse.js). A box or lasso selection opens in the data view (sessionStorage "exr.selection").
   Drawn with Plotly (scattergl, WebGL) from vendor/, nothing from the network. */
"use strict";
(function () {
  var esc = EXR.esc, fmt = EXR.fmt;
  var OWN_FACETS = [["BaseMaterial", "Base metal"], ["medium_family", "Medium family"], ["Method", "Method"]];
  var PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#eeca3b", "#9d755d", "#ff9da6"];
  var GREY = "#c4c7cc";
  var INK = "#1f2328";                             // the page's ink (app.css --ink): the ring of the user's samples
  /* the user's samples (page "Your data"): shown when the store holds any and the switch is on; the switch is the
     data view's (sessionStorage "exr.ownShown"), so that both pages agree. OWN.info: GET /api/view/own */
  var OWN_KEY = "exr.ownShown";
  var OWN = { info: null, error: null };
  function ownShown() {
    var v = null;
    try { v = sessionStorage.getItem(OWN_KEY); } catch (e) { /* storage off */ }
    return v !== "0";
  }
  function ownWanted() { return !!(OWN.info && (OWN.info.samples > 0 || OWN.info.error) && ownShown()); }
  /* colour limits of the efficiencies, kept in IP (IE -900 % and 99 %); a limit that is switched off follows the data */
  var LIM_DEFAULT = { lo: { on: true, ip: -1 }, hi: { on: true, ip: 2 } };
  var STATE_KEY = "exr.map";
  var META = null, P = null, PROPS = {};
  var F = { df: "on", facets: {}, text: "" };     // the page's own filters
  var DV = null;                                   // filters taken over from the data view, when chosen
  var view = { layout: "umap", color: "IP_median", size: false, picked: null, selection: null, selRev: 0, seq: 0,
    share: null,                                   // optional colour: share of values >= a threshold, {scale: "IP", at}
    lim: JSON.parse(JSON.stringify(LIM_DEFAULT)) };
  /* the server gives the efficiency properties on both scales (IP_median / IE_median, ...): the page offers the IP
     ones; a state stored by an older page may name an IE property or an IE threshold */
  function toIP(key) {
    var m = /^(IP|IE)_(median|max|min)$/.exec(key || "");
    return m ? "IP_" + m[2] : key;
  }
  function offered(p) { return p.kind !== "text" && p.scale !== "IE"; }
  var plotEl = document.getElementById("plot");
  var plotted = false;

  /* ---------------------------------------------------------------- state across pages of this tab */
  function store(key, value) {
    try { sessionStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* storage off: the page still works */ }
  }
  function stored(key) {
    try { return JSON.parse(sessionStorage.getItem(key) || "null"); } catch (e) { return null; }
  }
  function saveState() {
    store(STATE_KEY, { F: F, DV: DV, layout: view.layout, color: view.color, size: view.size, picked: view.picked,
      share: view.share, lim: view.lim });
  }
  function restoreState() {
    var s = stored(STATE_KEY);
    if (!s) return;
    if (s.F) F = s.F;
    DV = s.DV || null;
    view.layout = s.layout === "pca" ? "pca" : "umap";
    view.color = toIP(s.color || view.color);
    view.size = !!s.size;
    view.picked = s.picked || null;
    view.share = s.share && isFinite(s.share.at) ? s.share : null;
    ["lo", "hi"].forEach(function (k) {
      var l = s.lim && s.lim[k];
      if (l && typeof l.ip === "number" && isFinite(l.ip)) view.lim[k] = { on: !!l.on, ip: l.ip };
    });
    if (view.share && view.share.scale !== "IP") {
      view.share = { scale: "IP", at: Math.round(EXR.ipOf(view.share.at) * 1000) / 1000 };
    }
  }

  function spec() {
    if (DV) return DV;
    var facets = {};
    Object.keys(F.facets).forEach(function (k) {
      var v = Object.keys(F.facets[k]);
      if (v.length) facets[k] = v;
    });
    return { df: F.df, facets: facets, text: F.text };
  }

  /* a filter spec of the data view in words */
  function describe(s) {
    var out = [];
    if (s.df === "on") out.push("default filter");
    if (s.df === "off") out.push("outside the default filter");
    var labels = {};
    ((META && META.facets) || []).forEach(function (fc) { labels[fc.key] = fc.label; });
    Object.keys(s.facets || {}).forEach(function (k) {
      var v = s.facets[k] || [];
      if (v.length) {
        out.push((labels[k] || k) + ": " + v.slice(0, 3).map(function (x) {
          return k === "source_block" && x === "own" ? "your samples" : x;
        }).join(", ") + (v.length > 3 ? " and " + (v.length - 3) + " more" : ""));
      }
    });
    if (s.text) out.push('compound contains "' + s.text + '"');
    if (s.doi) out.push('DOI contains "' + s.doi + '"');
    if (s.sid) out.push('sample_id contains "' + s.sid + '"');
    [["year", "year"], ["ie", "IE"], ["ip", "IP"]].forEach(function (p) {
      var r = s[p[0]] || [];
      if ((r[0] !== "" && r[0] != null) || (r[1] !== "" && r[1] != null)) {
        out.push(p[1] + " " + (r[0] === "" || r[0] == null ? "…" : r[0]) + " to " + (r[1] === "" || r[1] == null ? "…" : r[1]));
      }
    });
    if (s.structures && s.structures.length) out.push(s.structures.length + " structures selected on the map");
    return out.length ? out.join("; ") : "no filter (all rows)";
  }

  /* ---------------------------------------------------------------- start */
  restoreState();
  EXR.api("meta").then(function (meta) {
    META = meta;
    EXR.renderFooter(meta);
    if (!meta.data) {
      document.getElementById("main").innerHTML = '<div id="chooser" style="flex:1;overflow:auto"></div>';
      EXR.renderDataChooser(document.getElementById("chooser"), meta);
      return;
    }
    if (typeof Plotly === "undefined") {
      message('<span class="warn">The plotting library (vendor/plotly.min.js) did not load.</span>');
      return;
    }
    return EXR.api("view/own").then(function (o) { OWN.info = o; }, function () { OWN.info = null; }).then(function () {
      renderFilters();
      renderBar();
      renderSel();
      poll();
      agentJoin();                                    // agent (stage 4)
    });
  }).catch(function (e) {
    document.getElementById("loading").textContent = "The server does not answer: " + e.message;
  });

  /* ---- agent (stage 4): what the map shows, and the state an agent asks it to show (agent.js) ----
     state: {filters (the map's own filters {df, facets of base metal, medium family and method, text}, or any
     filter spec of the data view, which the map then uses as "the filters of the data view"), layout (umap, pca),
     color (a property of the map, e.g. IP_median), pick (the InChIKey of the structure whose detail is open)} */
  function agentJoin() {
    if (!EXR.agent) return;
    var OWN_KEYS = OWN_FACETS.map(function (f) { return f[0]; });
    function ownFilters(s) {                          // only what the map's own panel can show
      return Object.keys(s).every(function (k) {
        return k === "df" || k === "text" || (k === "facets" && Object.keys(s.facets || {}).every(function (c) {
          return OWN_KEYS.indexOf(c) >= 0;
        }));
      }) && (s.df == null || s.df === "on" || s.df === "all");
    }
    EXR.agent.page({
      state: function () {
        var c = document.getElementById("mapcounts");
        return { state: { filters: spec(), layout: view.layout, color: view.color, pick: view.picked },
          words: "Map (" + view.layout.toUpperCase() + ", colour " + ((PROPS[view.color] || {}).label || view.color) +
            "): " + (c ? c.textContent : "") + "; rows: " + describe(spec()) +
            (view.picked ? "; the structure " + view.picked + " is open in the detail panel" : "") +
            (view.selection ? "; " + view.selection.length + " structures selected" : "") };
      },
      apply: function (s) {
        var done = [], refused = EXR.agent.unknown(s, ["filters", "layout", "color", "pick"]);
        if (s.filters && typeof s.filters === "object") {
          if (ownFilters(s.filters)) {
            var facets = {};
            Object.keys(s.filters.facets || {}).forEach(function (k) {
              facets[k] = {};
              (s.filters.facets[k] || []).forEach(function (v) { facets[k][v] = 1; });
            });
            F = { df: s.filters.df === "all" ? "all" : "on", facets: facets, text: String(s.filters.text || "") };
            DV = null;
          } else {
            DV = s.filters;
          }
          done.push("filters");
        }
        if (s.layout === "umap" || s.layout === "pca") { view.layout = s.layout; done.push("layout"); }
        else if (s.layout != null) refused.push("layout: umap or pca");
        if (typeof s.color === "string" && s.color) {
          if (!P || (PROPS[toIP(s.color)] && offered(PROPS[toIP(s.color)]))) { view.color = toIP(s.color); done.push("color"); }
          else refused.push("color: no property " + s.color);
        }
        if (typeof s.pick === "string" && s.pick) { view.picked = s.pick; done.push("pick"); }
        saveState();
        renderFilters();
        renderBar();
        if (P) load(); else if (view.picked) showDetail(view.picked);
        return { applied: done, refused: refused };
      }
    });
  }
  /* ---- end agent (stage 4) ---- */

  function message(html) {
    var m = document.getElementById("mapmsg");
    m.innerHTML = html || "";
    m.hidden = !html;
  }

  /* the layout is computed once per data build in the background; wait for it */
  function poll() {
    EXR.api("map/status").then(function (st) {
      if (st.state === "ready") {
        message("");
        load();
      } else if (st.state === "computing") {
        message("<p>" + esc(st.message) + '</p><p class="small muted">' + Math.round(st.elapsed || 0) + " s so far</p>");
        setTimeout(poll, 2000);
      } else {
        message('<p class="warn">' + esc(st.message || "The layout is " + st.state + ".") + "</p>" +
          (st.state === "error" ? '<p><button id="map-retry">Try again</button></p>' : ""));
        var again = document.getElementById("map-retry");
        if (again) again.onclick = function () { EXR.api("map/retry", {}).then(poll); };
      }
    }).catch(function (e) { message('<p class="warn">' + esc(e.message) + "</p>"); });
  }

  /* ---------------------------------------------------------------- query */
  function load() {
    var seq = ++view.seq, filters = spec();
    saveState();
    document.getElementById("mapcounts").textContent = "loading…";
    var q = { filters: filters }, cq = { filters: filters, size: 1 };
    if (view.share) q.share = view.share;
    if (ownWanted()) { q.own = true; cq.own = true; }
    Promise.all([EXR.api("map/points", q), EXR.api("query", cq)]).then(function (res) {
      if (seq !== view.seq) return;               // an answer to an older request
      P = res[0];
      OWN.error = P.own_error || null;
      renderOwnBox();
      PROPS = {};
      P.properties.forEach(function (p) { PROPS[p.key] = p; });
      view.color = toIP(view.color);
      if (!PROPS[view.color] || !offered(PROPS[view.color])) view.color = "IP_median";
      view.selection = null;
      view.selRev++;
      renderBar();
      renderSel();
      renderFacetCounts(res[1].facets);
      renderCounts(res[1].counts);
      draw();
      if (view.picked) showDetail(view.picked);
    }).catch(function (e) {
      if (seq !== view.seq) return;
      document.getElementById("mapcounts").innerHTML = '<span class="warn">' + esc(e.message) + "</span>";
    });
  }

  var lastCounts = null;
  function renderCounts(c) {
    if (c) lastCounts = c; else c = lastCounts;
    if (!c || !P) return;
    var u = P.unplaced[view.layout], shown = P.structures - u;
    var h = "<b>" + plural(shown, "structure") + "</b> from <b>" + plural(c.values, "value") + "</b> of <b>" +
      plural(c.papers, "paper") + "</b>" + (c.own ? " of ExCorr 2.0 + <b>" + plural(c.own.samples, "row") + "</b> of your samples" : "");
    if (u) h += " · " + plural(u, "structure") + " of these rows " + (u === 1 ? "has" : "have") + " no position in this layout";
    var placed = P.placed[view.layout], pl = P.columns[view.layout + "_placed"], only = P.columns.own_only;
    if (only) {                                    // those only in your samples are told with the ring below
      for (var j = 0; j < only.length; j++) if (only[j] && pl[j]) placed--;
    }
    if (placed) {
      h += " · ○ open circles: " + plural(placed, "structure") + " not in the fitted layout (no row in value_ok), " +
        "placed at the mean position of " + (placed === 1 ? "its" : "their") + " most similar structures";
    }
    if (P.own) {
      h += " · ring: " + plural(P.own.points, "structure") + " with " + plural(P.own.rows, "row") + " of your samples" +
        (P.own.own_only ? " (diamond: " + P.own.own_only.toLocaleString("en") + " only in your samples, placed by " +
          "their most similar structures)" : "");
    }
    if (P.rows_without_structure) h += " · " + plural(P.rows_without_structure, "row") + " without a structure";
    if (P.layouts[view.layout].fallback) h += ' · <span class="warn">' + esc(P.layouts[view.layout].fallback) + "</span>";
    document.getElementById("mapcounts").innerHTML = h;
  }

  /* ---------------------------------------------------------------- filters */
  function renderFilters() {
    var h = ['<div id="ownbox"></div><div id="own"' + (DV ? " hidden" : "") + ">"];
    h.push('<h4>Rows</h4><label class="small"><input type="checkbox" id="f-df"' + (F.df === "on" ? " checked" : "") +
      "> only the default filter</label>");
    h.push('<h4>Compound name or SMILES</h4><input type="search" id="f-text" placeholder="substring" style="width:100%">');
    OWN_FACETS.forEach(function (fc) {
      h.push("<h4>" + esc(fc[1]) + ' <a href="#" class="small" data-clear="' + fc[0] + '">clear</a></h4>' +
        '<div class="facet" id="facet-' + fc[0] + '"><div class="fl"><span class="small muted">…</span></div></div>');
    });
    h.push('<p><button id="reset">Reset the map\'s filters</button></p></div>');
    h.push('<div class="dvbox" id="dvbox"></div>');
    document.getElementById("filters").innerHTML = h.join("");
    document.getElementById("f-text").value = F.text || "";
    document.getElementById("f-df").onchange = function (e) { F.df = e.target.checked ? "on" : "all"; load(); };
    var deb;
    document.getElementById("f-text").oninput = function (e) {
      F.text = e.target.value.trim(); clearTimeout(deb); deb = setTimeout(load, 300);
    };
    Array.prototype.forEach.call(document.querySelectorAll("[data-clear]"), function (a) {
      a.onclick = function (e) { e.preventDefault(); F.facets[a.dataset.clear] = {}; load(); };
    });
    document.getElementById("reset").onclick = function () {
      F = { df: "on", facets: {}, text: "" }; renderFilters(); load();
    };
    renderDataViewBox();
    renderOwnBox();
  }

  /* the switch "show my samples", as in the data view; only when the store holds samples or cannot be read now */
  function renderOwnBox() {
    var box = document.getElementById("ownbox"), o = OWN.info;
    if (!box) return;
    var err = OWN.error || (o && o.error);
    if (!o || (!(o.samples > 0) && !err)) { box.innerHTML = ""; return; }
    box.innerHTML = '<div class="ownbox">' + (o.samples > 0 ?
      '<label title="Your samples from the page Your data, drawn with a ring; ExCorr 2.0 itself is not changed">' +
      '<input type="checkbox" id="m-own"' + (ownShown() ? " checked" : "") + "> show my samples (" +
      o.samples.toLocaleString("en") + ")</label>" : "") +
      (err && ownShown() ? '<span class="warn">' + esc(err) + " The map shows ExCorr 2.0 alone.</span>" : "") + "</div>";
    var cb = document.getElementById("m-own");
    if (cb) cb.onchange = function () {
      try { sessionStorage.setItem(OWN_KEY, cb.checked ? "1" : "0"); } catch (e) { /* storage off */ }
      load();
    };
  }

  function renderDataViewBox() {
    var box = document.getElementById("dvbox");
    var dv = stored("exr.filters");
    if (DV) {
      box.className = "dvbox on";
      box.innerHTML = "<b>The map uses the filters of the data view:</b> " + esc(describe(DV)) +
        '<p style="margin:6px 0 0"><button id="dv-own">Use the map\'s own filters</button></p>';
      document.getElementById("dv-own").onclick = function () {
        DV = null; renderFilters(); load();
      };
      return;
    }
    box.className = "dvbox";
    box.innerHTML = "<b>Filters of the data view</b><br>" + (dv ? esc(describe(dv)) +
      '<p style="margin:6px 0 0"><button id="dv-use">Use the filters of the data view</button></p>' :
      '<span class="muted">none yet: they are offered here once the <a href="index.html">data view</a> was open in this tab.</span>');
    if (dv) document.getElementById("dv-use").onclick = function () { DV = dv; renderFilters(); load(); };
  }

  function renderFacetCounts(facets) {
    OWN_FACETS.forEach(function (fc) {
      var k = fc[0], sel = F.facets[k] || {}, list = facets[k] || [];
      var box = document.querySelector("#facet-" + k + " .fl");
      if (!box) return;
      box.innerHTML = list.filter(function (p) { return p[1] > 0 || sel[p[0]]; }).map(function (p) {
        return '<label><input type="checkbox" data-k="' + k + '" data-v="' + esc(p[0]) + '"' + (sel[p[0]] ? " checked" : "") +
          "> " + esc(p[0] || "(empty)") + '<span class="c">' + p[1].toLocaleString("en") + "</span></label>";
      }).join("") || '<span class="small muted">none</span>';
      Array.prototype.forEach.call(box.querySelectorAll("input"), function (cb) {
        cb.onchange = function () {
          var s = F.facets[cb.dataset.k] = F.facets[cb.dataset.k] || {};
          if (cb.checked) s[cb.dataset.v] = 1; else delete s[cb.dataset.v];
          load();
        };
      });
    });
  }

  /* ---------------------------------------------------------------- controls above the plot */
  function renderBar() {
    var h = ['<span class="seg">' + [["umap", "UMAP"], ["pca", "PCA"]].map(function (l) {
      return '<button data-layout="' + l[0] + '"' + (view.layout === l[0] ? ' class="on"' : "") + ">" + l[1] + "</button>";
    }).join("") + "</span>"];
    var props = P ? P.properties.filter(offered) : [];
    h.push('<label>Colour <select id="m-color">' + props.map(function (p) {
      return '<option value="' + esc(p.key) + '"' + (p.key === view.color ? " selected" : "") + ">" + esc(p.label) + "</option>";
    }).join("") + "</select></label>");
    h.push('<label title="Colour option: the share of each structure’s values at or above a threshold you choose ' +
      '(off unless switched on)"><input type="checkbox" id="m-share"' + (view.share ? " checked" : "") +
      '> share of values with IP ≥ <input type="number" id="m-share-at" step="any" style="width:5.5em" ' +
      'placeholder="threshold" value="' + (view.share ? esc(view.share.at) : "") + '">' +
      (view.share ? ' <span class="muted">(IE ≥ ' + esc(EXR.ieText(view.share.at)) + ")</span>" : "") + "</label>");
    h.push('<label><input type="checkbox" id="m-size"' + (view.size ? " checked" : "") + "> size by number of values</label>");
    var cp = PROPS[view.color];
    if (cp && cp.kind === "ip") {
      var lim = view.lim;
      h.push('<span class="lims" title="Limits of the colour scale, in IP. A value beyond a limit gets the end colour; ' +
        'without a limit the scale reaches to the lowest or highest value shown.">colour from IP ' +
        limBox("lo", "lower limit of the colour scale") + " to " + limBox("hi", "upper limit of the colour scale") +
        (lim.lo.on || lim.hi.on ? ' <span class="muted">(IE ' + esc((lim.lo.on ? EXR.ieText(lim.lo.ip) : "…") + " to " +
          (lim.hi.on ? EXR.ieText(lim.hi.ip) : "…")) + ")</span>" : "") + "</span>");
    }
    h.push('<span class="small muted" id="m-note">' + esc(colorNote()) + "</span>");
    var bar = document.getElementById("mapbar");
    bar.innerHTML = h.join("");
    Array.prototype.forEach.call(bar.querySelectorAll("[data-layout]"), function (b) {
      b.onclick = function () {
        if (view.layout === b.dataset.layout) return;
        view.layout = b.dataset.layout; saveState(); renderBar(); redraw();
      };
    });
    document.getElementById("m-color").onchange = function (e) { view.color = e.target.value; saveState(); renderBar(); redraw(); };
    document.getElementById("m-size").onchange = function (e) { view.size = e.target.checked; saveState(); redraw(); };
    ["lo", "hi"].forEach(function (k) {
      var on = document.getElementById("m-lim-" + k + "-on"), at = document.getElementById("m-lim-" + k);
      if (!on) return;
      function set() {
        var v = at.value.trim() === "" ? NaN : Number(at.value);
        if (on.checked && !isFinite(v)) { at.focus(); return; }     // on without a number: wait for one
        view.lim[k] = { on: on.checked, ip: isFinite(v) ? v : view.lim[k].ip };
        saveState(); renderBar(); redraw();
      }
      on.onchange = set;
      at.onchange = function () { if (at.value.trim() !== "") on.checked = true; set(); };
    });
    var box = document.getElementById("m-share"), at = document.getElementById("m-share-at");
    function setShare() {
      var v = at.value.trim() === "" ? NaN : Number(at.value);
      if (box.checked && !isFinite(v)) { at.focus(); return; }      // on without a threshold: wait for one
      var was = view.share;
      view.share = box.checked ? { scale: "IP", at: v } : null;
      if (view.share && (!was || view.color !== "share")) view.color = "share";
      if (!view.share && view.color === "share") view.color = "IP_median";
      if (JSON.stringify(was) !== JSON.stringify(view.share)) load(); else { saveState(); renderBar(); redraw(); }
    }
    box.onchange = setShare;
    at.onchange = function () { if (!box.checked && at.value.trim() !== "") box.checked = true; setShare(); };
  }

  /* a limit of the colour scale: a checkbox and the number in IP */
  function limBox(k, label) {
    var l = view.lim[k], v = l.ip;
    return '<input type="checkbox" id="m-lim-' + k + '-on" aria-label="' + esc(label) + ' on"' + (l.on ? " checked" : "") +
      '> <input type="number" id="m-lim-' + k + '" step="any" style="width:5.5em" aria-label="' + esc(label) +
      '" value="' + esc(Math.round(v * 1000) / 1000) + '"' + (l.on ? "" : ' class="off"') + ">";
  }

  function colorNote() {
    var p = PROPS[view.color];
    if (!p) return "";
    if (p.kind === "ip") {
      var r = effRange(p);
      var end = function (ip) { return "IP " + EXR.fmtEff(ip, "IP").replace("-", "−") + " (IE " + EXR.ieText(ip) + ")"; };
      return "Colour scale from " + end(r.cmin) + " to " + end(r.cmax) +
        ": inhibitors from dark violet (no effect) over blue and green to yellow, accelerators from dark violet into red. " +
        (r.lo || r.hi ? "Values beyond " + (r.lo && r.hi ? "the limits" : r.lo ? "the lower limit" : "the upper limit") +
          " get the end colour" + (r.lo && r.hi ? "" : "; the other end follows the values shown") + ". " :
          "Both ends follow the values shown. ") + "Grey: no value.";
    }
    if (p.kind === "share") return "0–100 % of the structure's values at or above the threshold. Grey: no value.";
    if (p.kind === "count") return "Logarithmic colour scale.";
    if (p.kind === "category") return "The " + PALETTE.length + " most frequent in colour, the others grey.";
    return "";
  }

  /* after a change of layout, colour or size; the counts change with the layout (structures without position) */
  function redraw() {
    if (!P) return;
    renderCounts();
    draw();
  }

  /* ---------------------------------------------------------------- plot */
  function positioned() {
    var xs = P.columns[view.layout + "_x"], out = [];
    for (var i = 0; i < xs.length; i++) if (xs[i] != null) out.push(i);
    return out;
  }

  function groups(prop) {
    var v = P.columns[prop.key], idx = positioned();
    if (prop.kind !== "category") {
      var has = [], none = [];
      idx.forEach(function (i) { (v[i] == null ? none : has).push(i); });
      return [{ idx: has, name: prop.label, scale: true }, { idx: none, name: "no value", color: GREY }];
    }
    var count = {};
    idx.forEach(function (i) { var k = v[i] || ""; count[k] = (count[k] || 0) + 1; });
    var top = Object.keys(count).filter(function (k) { return k; }).sort(function (a, b) {
      return count[b] - count[a] || (a < b ? -1 : 1);
    }).slice(0, PALETTE.length);
    var out = top.map(function (k, j) { return { key: k, idx: [], name: k, color: PALETTE[j] }; });
    var rest = { idx: [], name: "other", color: GREY }, pos = {};
    top.forEach(function (k, j) { pos[k] = j; });
    idx.forEach(function (i) { var k = v[i] || ""; (k in pos ? out[pos[k]] : rest).idx.push(i); });
    if (rest.idx.length) out.push(rest);
    return out;
  }

  function valueText(prop, v) {
    if (v == null) return "no value";
    if (prop.kind === "ip") return EXR.fmtEff(v, "IP") + " (IE " + EXR.fmtEff(EXR.ieOf(v), "IE") + ")";
    if (prop.kind === "ie" || prop.kind === "share") return fmt(Math.round(v * 10) / 10) + " %";
    return String(v);
  }

  /* hover text is Plotly's pseudo-HTML, which decodes numeric entities but not &quot; */
  function hesc(s) { return esc(s).replace(/&quot;/g, "&#34;"); }

  function hover(i, prop) {
    var c = P.columns, name = c.name[i] || c.smiles[i] || c.inchikey[i];
    if (name.length > 70) name = name.slice(0, 67) + "…";
    var h = "<b>" + hesc(name) + "</b><br>" + hesc(prop.label) + ": " + hesc(valueText(prop, c[prop.key][i]));
    h += "<br>" + plural(c.n_values[i], "value") + ", " + plural(c.n_papers[i], "paper");
    if (c.own_rows && c.own_rows[i]) {
      h += "<br>" + plural(c.own_rows[i], "row") + " of your samples" + (c.own_only[i] ? " (only in your samples)" : "");
    }
    return c[view.layout + "_placed"][i] ? h + "<br><i>placed by its most similar structures</i>" : h;
  }

  function plural(n, word) { return n.toLocaleString("en") + " " + word + (n === 1 ? "" : "s"); }

  function sizeOf(n) { return 4 + 3 * Math.log(Math.max(1, n)) / Math.LN10; }

  function scaleOf(prop) {
    if (prop.kind === "count") {
      var max = 1;
      P.columns[prop.key].forEach(function (v) { if (v > max) max = v; });
      var top = Math.max(1, Math.log(max) / Math.LN10), vals = [], txt = [];
      for (var t = 0; t <= top + 1e-9; t++) { vals.push(t); txt.push(Math.pow(10, t).toLocaleString("en")); }
      return { cmin: 0, cmax: top, tickvals: vals, ticktext: txt, value: function (v) { return Math.log(Math.max(1, v)) / Math.LN10; } };
    }
    /* efficiencies are coloured on IP: equal steps of colour are equal factors of the remaining corrosion rate.
       The ticks carry the IE in brackets. */
    if (prop.kind === "ip") {
      var r = effRange(prop), span = r.cmax - r.cmin, vals = [], txt = [];
      var step = span <= 2 ? 0.5 : Math.max(1, Math.ceil(span / 8));
      for (var t = Math.ceil(r.cmin / step - 1e-9) * step; t <= r.cmax + 1e-9; t += step) vals.push(Math.round(t * 10) / 10);
      if (vals.length < 2) {                         // a narrow range between the usual ticks: five even steps
        vals = [];
        for (var k = 0; k <= 4; k++) vals.push(Math.round((r.cmin + span * k / 4) * 100) / 100);
      }
      vals.forEach(function (q) {
        txt.push(String(q).replace("-", "−") + (q === 0 ? "" : " (" + EXR.ieText(q) + ")"));
      });
      return { cmin: r.cmin, cmax: r.cmax, colorscale: diverging(-r.cmin / span), tickvals: vals, ticktext: txt,
        value: function (v) { return v; } };
    }
    return { cmin: 0, cmax: 100, ticksuffix: prop.kind === "share" ? " %" : "", value: function (v) { return v; } };
  }

  /* the colour range of an efficiency property in IP: each end is its limit (view.lim) or, with the limit switched
     off, the lowest or highest value among the points shown */
  function effRange(prop) {
    var v = P ? P.columns[prop.key] : [], ie = prop.kind === "ie", lo = Infinity, hi = -Infinity;
    if (P && (!view.lim.lo.on || !view.lim.hi.on)) {
      positioned().forEach(function (i) {
        if (v[i] == null) return;
        var x = ie ? EXR.ipOf(v[i]) : v[i];
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      });
    }
    var cmin = view.lim.lo.on || !isFinite(lo) ? view.lim.lo.ip : lo;
    var cmax = view.lim.hi.on || !isFinite(hi) ? view.lim.hi.ip : hi;
    if (view.lim.lo.on && view.lim.hi.on && cmin > cmax) { var sw = cmin; cmin = cmax; cmax = sw; }   // typed the other way round
    if (!(cmax - cmin > 1e-6)) {                    // one value only, or a limit beyond all values: a range of 1
      if (view.lim.hi.on && !view.lim.lo.on) cmin = cmax - 1; else cmax = cmin + 1;
    }
    return { cmin: cmin, cmax: cmax, lo: view.lim.lo.on, hi: view.lim.hi.on };
  }

  /* efficiencies hold inhibitors and accelerators (all modulators): Viridis from zero up (dark violet at "no
     effect" to yellow); below zero the same dark violet turns into red without a step, brighter the stronger the
     acceleration, so that an accelerator never looks like "no effect". The red stops were checked against the
     Viridis stops for red-green deficiency (no orange: it would come close to the green). zero: where IP 0 lies
     in the colour range (0 to 1); a range without accelerators (zero <= 0) is Viridis alone, one without
     inhibitors (zero >= 1) the red branch alone. */
  function diverging(zero) {
    var vir = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"], red = ["#e0301e", "#c41e30", "#8f1247"];
    var at = [0, 0.35, 0.7], out = [];
    if (zero >= 1) return red.map(function (c, j) { return [at[j], c]; }).concat([[1, vir[0]]]);
    if (zero > 0) red.forEach(function (c, j) { out.push([zero * at[j], c]); });
    zero = Math.max(0, zero);
    vir.forEach(function (c, j) { out.push([zero + (1 - zero) * j / (vir.length - 1), c]); });
    return out;
  }

  function trace(g, prop, sel) {
    var c = P.columns, xs = c[view.layout + "_x"], ys = c[view.layout + "_y"], placed = c[view.layout + "_placed"];
    var x = [], y = [], text = [], size = [], col = [], chosen = [], symbol = [], border = [], anyPlaced = false;
    var sc = g.scale ? scaleOf(prop) : null;
    g.idx.forEach(function (i, j) {
      x.push(xs[i]); y.push(ys[i]); text.push(hover(i, prop));
      if (view.size) size.push(sizeOf(c.n_values[i]));
      if (sc) col.push(sc.value(c[prop.key][i]));
      if (sel && sel[c.inchikey[i]]) chosen.push(j);
      symbol.push(placed[i] ? "circle-open" : "circle");
      border.push(placed[i] ? 1.5 : 0);          // WebGL draws an open marker with the border width only
      anyPlaced = anyPlaced || placed[i];
    });
    var marker = { size: view.size ? size : 6, opacity: 0.85, line: { width: 0 } };
    if (anyPlaced) { marker.symbol = symbol; marker.line = { width: border }; }
    if (sc) {
      marker.color = col;
      marker.colorscale = sc.colorscale || "Viridis";
      marker.cmin = sc.cmin;
      marker.cmax = sc.cmax;
      marker.showscale = true;
      marker.colorbar = { title: { text: hesc(prop.label + (prop.unit ? " (" + prop.unit + ")" : "")), side: "right" },
        thickness: 14, len: 0.85 };
      if (sc.tickvals) { marker.colorbar.tickvals = sc.tickvals; marker.colorbar.ticktext = sc.ticktext; }
      if (sc.ticksuffix) marker.colorbar.ticksuffix = sc.ticksuffix;
    } else {
      marker.color = g.color;
    }
    var t = { type: "scattergl", mode: "markers", name: hesc(g.name) + " (" + g.idx.length.toLocaleString("en") + ")",
      x: x, y: y, customdata: g.idx, hovertext: text, hovertemplate: "%{hovertext}<extra></extra>",
      marker: marker, showlegend: !sc && g.idx.length > 0, unselected: { marker: { opacity: 0.12 } } };
    if (sel) t.selectedpoints = chosen;
    return t;
  }

  /* the mark of the user's samples: a ring in the page's ink around each point with rows of them (a diamond where
     only they hold the structure); the fill keeps showing the property. Not hoverable: the point below answers. */
  function ownTraces(sel) {
    var c = P.columns, out = [];
    if (!c.own_rows) return out;
    var xs = c[view.layout + "_x"], ys = c[view.layout + "_y"];
    [[false, "circle-open", "ring: your samples"], [true, "diamond-open", "diamond: only in your samples"]].forEach(function (k) {
      var x = [], y = [], idx = [], size = [], chosen = [];
      positioned().forEach(function (i) {
        if (!c.own_rows[i] || !!c.own_only[i] !== k[0]) return;
        if (sel && sel[c.inchikey[i]]) chosen.push(idx.length);
        x.push(xs[i]); y.push(ys[i]); idx.push(i);
        size.push((view.size ? sizeOf(c.n_values[i]) : 6) + 10);
      });
      if (!idx.length) return;
      // a light halo under the ring, so that it stands off a dense cloud of points
      out.push({ type: "scattergl", mode: "markers", x: x, y: y, customdata: idx, hoverinfo: "skip", showlegend: false,
        marker: { symbol: k[1], size: size, color: "#ffffff", opacity: 0.9, line: { width: 5 } } });
      var t = { type: "scattergl", mode: "markers", name: k[2] + " (" + idx.length.toLocaleString("en") + ")", x: x, y: y,
        customdata: idx, hoverinfo: "skip", showlegend: true,
        marker: { symbol: k[1], size: size, color: INK, opacity: 1, line: { width: 2.4 } },
        unselected: { marker: { opacity: 0.25 } } };
      if (sel) t.selectedpoints = chosen;
      out.push(t);
    });
    return out;
  }

  /* a ring around the clicked point */
  function pickTrace() {
    var i = pickedIndex(), c = P.columns, xs = c[view.layout + "_x"], ys = c[view.layout + "_y"];
    var has = i >= 0 && xs[i] != null;
    return { type: "scattergl", mode: "markers", name: "clicked", x: has ? [xs[i]] : [], y: has ? [ys[i]] : [], customdata: [-1],
      hoverinfo: "skip", showlegend: false, marker: { symbol: "circle-open", size: 17, color: "#d62728", line: { width: 2.5 } } };
  }

  function pickedIndex() {
    return view.picked && P ? P.columns.inchikey.indexOf(view.picked) : -1;
  }

  function plotLayout() {
    var info = P.layouts[view.layout], b = P.bounds[view.layout] || [0, 1, 0, 1];
    var px = (b[1] - b[0]) * 0.03 || 1, py = (b[3] - b[2]) * 0.03 || 1, readable = view.layout === "pca";
    function axis(title, lo, hi) {
      return { title: { text: hesc(title) }, range: [lo, hi], zeroline: false, showgrid: readable, showticklabels: readable };
    }
    var y = axis(info.axes[1], b[2] - py, b[3] + py);
    y.scaleanchor = "x";
    y.scaleratio = 1;
    return {
      uirevision: view.layout,              // zoom and pan stay when the filters change, not when the layout does
      selectionrevision: view.layout + ":" + view.selRev,
      dragmode: "pan", hovermode: "closest", margin: { l: 44, r: 10, t: 30, b: 40 },
      xaxis: axis(info.axes[0], b[0] - px, b[1] + px), yaxis: y,
      legend: { orientation: "h", x: 0, y: 1.01, yanchor: "bottom", font: { size: 11 } },
      paper_bgcolor: "#fff", plot_bgcolor: "#fff",
      font: { family: "system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif", size: 12 }
    };
  }

  var CONFIG = {
    responsive: true, displaylogo: false, scrollZoom: true,
    modeBarButtonsToRemove: ["autoScale2d", "toggleSpikelines", "hoverClosestCartesian", "hoverCompareCartesian"],
    toImageButtonOptions: { format: "png", filename: "excorr_map", scale: 2 }
  };

  function draw() {
    var prop = PROPS[view.color], sel = null;
    if (view.selection) { sel = {}; view.selection.forEach(function (k) { sel[k] = 1; }); }
    var traces = groups(prop).map(function (g) { return trace(g, prop, sel); });
    traces = traces.concat(ownTraces(sel));
    traces.push(pickTrace());
    var lay = plotLayout();
    if (!plotted) {
      Plotly.newPlot(plotEl, traces, lay, CONFIG).then(bindPlot);
      plotted = true;
    } else {
      Plotly.react(plotEl, traces, lay, CONFIG);
    }
    document.getElementById("m-note").textContent = colorNote();
    if (!P.points) message('<p class="muted">No structure with a position in the chosen rows.</p>');
    else message("");
  }

  function bindPlot() {
    plotEl.on("plotly_click", function (ev) {
      var pt = ev && ev.points && ev.points[0];
      if (!pt || pt.customdata == null || pt.customdata < 0) return;
      pick(P.columns.inchikey[pt.customdata]);
    });
    plotEl.on("plotly_selected", function (ev) {
      if (!ev || !ev.points) return;           // a click without a selection
      var seen = {}, keys = [];
      ev.points.forEach(function (pt) {
        var i = pt.customdata;
        if (i == null || i < 0) return;
        var k = P.columns.inchikey[i];
        if (!seen[k]) { seen[k] = 1; keys.push(k); }
      });
      view.selection = keys.length ? keys : null;
      renderSel();
    });
    plotEl.on("plotly_deselect", function () { view.selection = null; renderSel(); });
  }

  function pick(key) {
    view.picked = key;
    saveState();
    var t = pickTrace(), n = plotEl.data ? plotEl.data.length : 0;
    if (n) Plotly.restyle(plotEl, { x: [t.x], y: [t.y] }, [n - 1]);
    showDetail(key);
  }

  /* ---------------------------------------------------------------- selection -> data view */
  function renderSel() {
    var box = document.getElementById("selbar");
    if (!view.selection) {
      box.innerHTML = '<span class="small muted">Drag to pan, wheel to zoom; box or lasso select in the toolbar (top right); ' +
        "double click to reset the selection; camera icon: PNG.</span>";
      return;
    }
    var n = view.selection.length;
    box.innerHTML = "<span><b>" + n.toLocaleString("en") + "</b> structure" + (n === 1 ? "" : "s") + " selected</span>" +
      '<button id="sel-dv" class="primary">Show ' + n.toLocaleString("en") + " structure" + (n === 1 ? "" : "s") +
      ' in the data view</button><button id="sel-clear">Clear</button>';
    document.getElementById("sel-dv").onclick = function () { toDataView(view.selection); };
    document.getElementById("sel-clear").onclick = function () {
      view.selection = null; view.selRev++; renderSel(); draw();
    };
  }

  /* the data view shows the same rows the map summarised: the structures and the map's filters */
  function toDataView(keys) {
    store("exr.selection", { keys: keys, filters: spec(), from: "map" });
    location.href = "index.html";
  }

  /* ---------------------------------------------------------------- detail of a structure */
  function showDetail(key) {
    var box = document.getElementById("detail");
    box.innerHTML = '<p class="small muted">loading…</p>';
    var q = { inchikey: key, filters: spec() };
    if (view.share) q.share = view.share;
    if (ownWanted()) q.own = true;
    EXR.api("map/structure", q).then(function (d) {
      if (view.picked !== key) return;
      var h = [];
      if (d.smiles) h.push('<div class="structimg"><img src="' + EXR.svgSrc(d.smiles, "l") + '" alt="structure"></div>');
      h.push("<div><b>" + esc(d.name || "(no name)") + '</b></div><div class="mono">' + esc(d.smiles) + "</div>");
      h.push('<div class="small muted">InChIKey <span class="mono">' + esc(d.inchikey) + "</span> · compound_key " +
        '<span class="mono">' + esc(d.compound_key) + "</span></div>");
      var i = P ? P.columns.inchikey.indexOf(key) : -1;
      if (d.own_only) {
        h.push('<p class="small muted">Only in your samples, not in ExCorr 2.0: drawn as an open circle in a diamond at ' +
          "the mean position of its most similar structures.</p>");
      } else if (i >= 0 && P.columns[view.layout + "_placed"][i]) {
        h.push('<p class="small muted">Not part of the fitted layout (no row in value_ok): drawn as an open circle at ' +
          "the mean position of its most similar structures.</p>");
      }
      if (d.own_rows_all) {
        h.push('<p class="small"><span class="badge-own">yours</span> ' + plural(d.own_rows, "row") + " of your samples in " +
          "the chosen rows" + (d.own_rows_all !== d.own_rows ? " (" + d.own_rows_all.toLocaleString("en") + " in all)" : "") +
          "; the summary counts them like rows of ExCorr 2.0.</p>");
      }
      if (!d.summary) {
        h.push('<p class="warn small">No value of this structure in the chosen rows (' + d.n_rows_all +
          (d.own_rows_all != null ? " in ExCorr 2.0 and your samples" : " in the release") + ").</p>");
      } else {
        h.push(props(d));
        h.push(counts(d.counts));
        h.push(rows(d));
      }
      h.push('<p><button id="d-dv">Show its values in the data view</button></p>');
      box.innerHTML = h.join("");
      document.getElementById("d-dv").onclick = function () { toDataView([key]); };
    }).catch(function (e) { box.innerHTML = '<p class="warn">' + esc(e.message) + "</p>"; });
  }

  function props(d) {
    var s = d.summary, pct = function (v) { return v == null ? "—" : fmt(Math.round(v * 10) / 10) + " %"; };
    var eff = function (k) {            // IP, and the same value as IE in brackets (as the hover of the point does)
      var v = s["IP_" + k];
      return v == null ? "—" : EXR.fmtEff(v, "IP") + " (IE " + EXR.fmtEff(EXR.ieOf(v), "IE") + ")";
    };
    var list = [
      ["values", d.n_rows + (d.n_rows_all !== d.n_rows ? " of " + d.n_rows_all +
        (d.own_rows_all != null ? " in ExCorr 2.0 and your samples" : " in the release") : "")],
      ["papers", s.n_papers], ["IP median", eff("median")], ["IP max", eff("max")], ["IP min", eff("min")],
      ["main base metal", s.main_metal], ["base metals tested", s.metals]
    ];
    if (view.share && s.share !== undefined && PROPS.share) list.splice(5, 0, [PROPS.share.label, pct(s.share)]);
    return '<h4>Summary of the chosen rows</h4><table>' + list.map(function (r) {
      return '<tr><td class="pk">' + esc(r[0]) + "</td><td>" + esc(r[1]) + "</td></tr>";
    }).join("") + "</table>";
  }

  function counts(c) {
    return [["BaseMaterial", "Base metal"], ["medium_family", "Medium family"], ["Method", "Method"]].map(function (k) {
      return "<h4>" + esc(k[1]) + '</h4><div class="cnt">' + (c[k[0]] || []).map(function (p) {
        return "<span>" + esc(p[0] || "(empty)") + " <i>" + p[1] + "</i></span>";
      }).join("") + "</div>";
    }).join("");
  }

  function rows(d) {
    var h = ["<h4>Values (IP, with IE in brackets), highest first" + (d.truncated ? " (first " + d.rows.length + " of " + d.n_rows + ")" : "") +
      '</h4><table class="drows">'];
    d.rows.forEach(function (r) {
      var what = [r.material, r.medium, r.conc, r.method, r.T != null ? fmt(r.T) + " °C" : ""].filter(function (x) { return x; });
      h.push('<tr><td class="ie' + (r.IE != null && r.IE < 0 ? " acc" : "") + '">' +
        esc(r.IP == null ? "—" : EXR.fmtEff(r.IP, "IP")) +
        (r.IE == null ? "" : '<div class="small muted">(' + esc(EXR.fmtEff(r.IE, "IE")) + ")</div>") +
        "</td><td>" + esc(what.join(" · ")) + '<div class="small muted"><span class="mono">' + esc(r.sample_id) + "</span>" +
        (r.default_filter ? "" : " (outside the default filter)") + " · " +
        (r.own ? '<span class="badge-own">yours</span> your sample, ' + esc(r.own_label) + (r.DOI ? " · " + EXR.doiLink(r.DOI) : "") :
          (r.DOI ? EXR.doiLink(r.DOI) : "no DOI")) +
        (r.locator ? " · " + esc(r.locator) : "") + "</div></td></tr>");
    });
    h.push("</table>");
    if (d.truncated) h.push('<p class="small muted">All of them: “Show its values in the data view”.</p>');
    return h.join("");
  }
})();
