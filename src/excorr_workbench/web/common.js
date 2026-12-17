/* Shared helpers of the ExCorr Workbench pages: escaping, formatting, the API, the navigation bar and the footer.
   No libraries and nothing from the network: the pages talk only to the local server they came from. */
"use strict";
var EXR = window.EXR || {};
window.EXR = EXR;

/* pages of the application, in the order of the navigation bar; each part adds its own entry */
EXR.NAV = [
  ["index.html", "Data"],
  ["map.html", "Map"],
  ["predict.html", "Predict"],
  ["own.html", "Your data"],
  ["al.html", "Active learning"]
];

EXR.esc = function (s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
};

EXR.fmt = function (v) {
  if (v == null || (typeof v === "number" && isNaN(v))) return "";
  if (typeof v === "number") return String(Math.round(v * 1e6) / 1e6);
  if (typeof v === "boolean") return v ? "yes" : "no";
  return String(v);
};

/* GET when body is undefined, else POST as JSON; rejects with the server's message */
EXR.api = function (path, body) {
  var opt = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-ExCorr": "1" },
    body: JSON.stringify(body)
  };
  return fetch("/api/" + path, opt).then(function (r) {
    return r.text().then(function (t) {
      var j = null;
      try { j = t ? JSON.parse(t) : null; } catch (e) { /* not JSON */ }
      if (!r.ok) throw new Error((j && j.detail) || r.status + " " + r.statusText);
      return j;
    });
  });
};

EXR.svgSrc = function (smiles, size) {
  return smiles ? "/api/structure.svg?size=" + (size || "s") + "&smiles=" + encodeURIComponent(smiles) : "";
};

/* a drawing the server refuses (a structure above the size limit, 422) or cannot make (unreadable SMILES, 404):
   a short text in place of the broken image. Error events of images do not bubble, so they are caught on the way
   down; inline onerror handlers are not allowed by the pages' Content-Security-Policy. */
document.addEventListener("error", function (e) {
  var img = e.target;
  if (!img || img.tagName !== "IMG" || (img.getAttribute("src") || "").indexOf("/api/structure.svg") !== 0) return;
  var ph = document.createElement("span");
  ph.className = "nodraw small muted";
  ph.textContent = "no drawing";
  ph.title = "The structure is not drawn: too large (more than 200 heavy atoms or 2,000 characters) or not readable.";
  if (img.parentNode) img.parentNode.replaceChild(ph, img);
}, true);

/* the app window of the Windows start (launcher.py: Edge without address bar and tabs, a profile of its own) opens
   the first page with ?window=1; the mark stays for the window's later pages. There, links that leave the workbench
   (DOIs, any http or https address of another site, also through window.open) open in the default browser through
   the local server (/api/open-external) instead of a stripped window of that profile. In a normal browser nothing
   changes. */
(function () {
  try {
    if (/[?&]window=1(&|$)/.test(location.search)) window.sessionStorage.setItem("exr.window", "1");
    EXR.inWindow = window.sessionStorage.getItem("exr.window") === "1";
  } catch (e) { EXR.inWindow = false; }
  if (!EXR.inWindow) return;
  EXR.external = function (href) {
    var u;
    try { u = new URL(href, location.href); } catch (e) { return false; }
    if ((u.protocol !== "http:" && u.protocol !== "https:") || u.origin === location.origin) return false;
    /* the server refuses quotes in an address; a DOI may hold an apostrophe, which is sent percent-encoded */
    EXR.api("open-external", { url: u.href.replace(/'/g, "%27") }).catch(function (err) { alert(err.message); });
    return true;
  };
  function onLink(e) {
    var a = e.target && e.target.closest ? e.target.closest("a[href]") : null;
    if (a && EXR.external(a.getAttribute("href"))) e.preventDefault();
  }
  document.addEventListener("click", onLink, true);
  document.addEventListener("auxclick", onLink, true);
  var open = window.open;
  window.open = function (href) {
    if (href && EXR.external(String(href))) return null;
    return open.apply(window, arguments);
  };
})();

EXR.doiLink = function (doi) {
  return doi ? '<a href="https://doi.org/' + encodeURI(doi) + '" target="_blank" rel="noopener noreferrer">' +
    EXR.esc(doi) + "</a>" : "";
};

EXR.renderNav = function () {
  var el = document.getElementById("nav");
  if (!el) return;
  var here = location.pathname.split("/").pop() || "index.html";
  el.innerHTML = EXR.NAV.map(function (p) {
    return '<a href="' + p[0] + '"' + (p[0] === here ? ' class="active"' : "") + ">" + EXR.esc(p[1]) + "</a>";
  }).join("");
  EXR.headPad();
};

/* the height of the top bar (it wraps to a second line in a narrow window): the agent's notes start below it
   (agent.css), and on the scrolling pages, where the bar stays in view (app.css), what the page scrolls to (a
   section, a row) stops below it, not under it */
EXR.headPad = function () {
  var head = document.querySelector("header.top");
  if (!head || !document.body) return;
  document.documentElement.style.setProperty("--head-h", head.offsetHeight + "px");
  if (document.body.classList.contains("scroll")) {
    document.documentElement.style.scrollPaddingTop = (head.offsetHeight + 6) + "px";
  }
};
window.addEventListener("resize", function () { EXR.headPad(); });

EXR.renderFooter = function (meta) {
  var f = document.getElementById("footer");
  if (!f || !meta) return;
  var d = meta.data;
  f.innerHTML = "ExCorr Workbench " + EXR.esc(meta.version) + " · " + (d ? '<span title="' + EXR.esc(d.path) + '">' +
    EXR.esc(d.file) + "</span> · " + d.rows.toLocaleString("en") + " rows · sha256 " + d.sha256.slice(0, 12) +
    ' · <a href="#" id="data-change" title="choose another data file">change</a>' : "no data file") +
    ' · runs on this computer only · <a href="#" id="app-quit" title="stop the workbench on this computer">quit</a>';
  var quit = document.getElementById("app-quit");
  if (quit) quit.onclick = function (e) {
    e.preventDefault();
    if (!window.confirm("Stop the ExCorr Workbench? Start it again the way you started it.")) return;
    EXR.api("quit", {}).then(function () {
      document.body.innerHTML = '<div class="chooser"><h2>The ExCorr Workbench has stopped.</h2>' +
        (EXR.inWindow ? "<p>This window closes by itself.</p>" :
          '<p>You can close this tab. Start it again the way you started it (for example with the command ' +
          '<span class="mono">excorr-workbench</span>).</p>') + "</div>";
    }).catch(function (err) { alert(err.message); });
  };
  var ch = document.getElementById("data-change");
  if (ch) ch.onclick = function (e) {
    e.preventDefault();
    EXR.chooseFile({ purpose: "data", title: "Choose the ExCorr 2.0 data file (excorr_v2_0.parquet)" }).then(function (p) {
      if (!p) return null;
      return EXR.api("data", { path: p }).then(function () { location.reload(); });
    }).catch(function (err) { alert(err.message); });
  };
};

/* the operating system's file dialog, opened by the local server: resolves to the chosen path, or null when cancelled.
   opts: kind ("open", "save", "folder"), purpose (file types: data, table, smiles, export), title, initialdir,
   initialfile. Every file the workbench reads or writes is chosen this way; a typed path stays possible. */
EXR.chooseFile = function (opts) {
  return EXR.api("files/dialog", opts || {}).then(function (r) { return r && r.path ? r.path : null; });
};

/* panel shown when the server has no data: the download of the release (started by itself on a first start), the
   file dialog, or a typed path */
EXR.renderDataChooser = function (box, meta) {
  var rel = (meta && meta.release) || {}, dl = rel.download || {};
  var mb = function (b) { return (b / 1e6).toLocaleString("en", { maximumFractionDigits: 1 }) + " MB"; };
  box.innerHTML = '<div class="chooser"><h2>The data file</h2>' +
    '<p>The workbench reads the release table of ExCorr 2.0, <span class="mono">excorr_v2_0.parquet</span>. ' +
    'The installation downloads it to <span class="mono">' + EXR.esc(rel.default_path || "") + "</span>, where it " +
    "is found without asking.</p>" +
    (meta && meta.data_error ? '<p class="warn">' + EXR.esc(meta.data_error) + "</p>" : "") +
    '<div id="dl-box"></div>' +
    '<p><button id="data-browse">Choose the file…</button> <span class="small muted">or type its path:</span></p>' +
    '<p><input type="text" id="data-path" style="width:100%" placeholder="C:\\...\\excorr_v2_0.parquet"></p>' +
    '<p><button id="data-go">Load</button> <span id="data-msg" class="small"></span></p>' +
    '<p class="small muted">The file is only read, never changed. A file of your own choice is remembered for the ' +
    "next start; the link <i>change</i> at the bottom of every page chooses another one later.</p></div>";
  var msg = document.getElementById("data-msg");
  function load(path) {
    msg.textContent = "loading…"; msg.className = "small";
    return EXR.api("data", { path: path }).then(function () { location.reload(); })
      .catch(function (e) { msg.textContent = e.message; msg.className = "small warn"; });
  }
  document.getElementById("data-go").onclick = function () { load(document.getElementById("data-path").value); };
  document.getElementById("data-browse").onclick = function () {
    EXR.chooseFile({ purpose: "data", title: "Choose the ExCorr 2.0 data file (excorr_v2_0.parquet)" }).then(function (p) {
      if (p) { document.getElementById("data-path").value = p; load(p); }
    }).catch(function (e) { msg.textContent = e.message + " Type the path into the field instead."; msg.className = "small warn"; });
  };
  function showDownload(st) {
    var b = document.getElementById("dl-box");
    if (!b) return;
    if (st.state === "running") {
      var what = st.phase === "bundle" ? "the precomputed map and models of " + EXR.esc(rel.name || "ExCorr 2.0")
        : EXR.esc(rel.name || "ExCorr 2.0");
      b.innerHTML = "<p><b>Downloading " + what + "…</b> " + mb(st.done_bytes || 0) +
        (st.total_bytes ? " of " + mb(st.total_bytes) : "") + "</p>";
      setTimeout(function () { EXR.api("data/download").then(showDownload); }, 1000);
    } else if (st.state === "done") {
      location.reload();
    } else if (rel.sources && rel.sources.length) {
      b.innerHTML = (st.state === "failed" ? '<p class="warn">' + EXR.esc(st.error) + "</p>" : "") +
        '<p><button id="dl-go">Download ' + EXR.esc(rel.name || "ExCorr 2.0") + '</button> <span class="small muted">from ' +
        EXR.esc(rel.sources.join(", else ")) + "</span></p>";
      document.getElementById("dl-go").onclick = function () { EXR.api("data/download", {}).then(showDownload); };
    } else {
      b.innerHTML = '<p class="small muted">No download address is set: choose the file.</p>';
    }
  }
  showDownload(dl);
};

/* localStorage that never throws (it can be switched off) */
EXR.store = {
  get: function (k, dflt) {
    try { var s = window.localStorage.getItem(k); return s ? JSON.parse(s) : dflt; } catch (e) { return dflt; }
  },
  set: function (k, v) {
    try { window.localStorage.setItem(k, JSON.stringify(v)); return true; } catch (e) { return false; }
  }
};

/* ---------------------------------------------------------------- efficiency: IP, with IE beside it
   Every page shows the inhibition power IP = -log10(1 - IE/100) (IE capped at 99.99 %, as in the paper and
   scale.py) and, where it helps, the efficiency IE in percent in brackets beside it. */
EXR.SCALES = {
  IP: { label: "IP", title: "inhibition power IP = −log10(1 − IE/100): 1 = 90 %, 2 = 99 %, 3 = 99.9 %; 0 = no effect, negative = accelerator" },
  IE: { label: "IE %", title: "inhibition efficiency in percent, as printed; negative = accelerator" }
};
EXR.ipOf = function (ie) {
  if (ie == null || ie === "" || isNaN(ie)) return null;
  return -Math.log10(1 - Math.min(+ie, 99.99) / 100);
};
EXR.ieOf = function (ip) {
  if (ip == null || ip === "" || isNaN(ip)) return null;
  return 100 * (1 - Math.pow(10, -ip));
};
/* a value of the given scale (default: IP) as text: IP with two decimals, IE with one and "%" */
EXR.fmtEff = function (v, s) {
  if (v == null || isNaN(v)) return "";
  return (s || "IP") === "IP" ? (+v).toFixed(2) : String(Math.round(v * 10) / 10) + " %";
};
/* the IE of an IP as text with four significant figures ("99.99 %", "68.38 %", "−900 %"), more where four would
   print an IE below 100 % as 100 % (IP above 4: "99.999 %"): for limits, ticks and every IE beside an IP, where one
   decimal would turn 99.99 % into 100 % */
EXR.ieText = function (ip) {
  var ie = EXR.ieOf(ip);
  if (ie == null || !isFinite(ie)) return "";
  var p = 4, t = +ie.toPrecision(p);
  while (ie < 100 && t >= 100 && p < 15) { p++; t = +ie.toPrecision(p); }
  return String(t).replace("-", "−") + " %";
};
/* the IE of an IP rounded to d decimals ("72.4 %"; d = 0: "72 %"), for an IE in brackets beside its IP; more
   decimals only where the rounding would print an IE below 100 % as 100 % (IP 3.3: "99.95 %", not "100 %") */
EXR.ieShort = function (ip, d) {
  var ie = EXR.ieOf(ip);
  if (ie == null || !isFinite(ie)) return "";
  var n = d || 0, t = +ie.toFixed(n);
  while (ie < 100 && t >= 100 && n < 12) { n++; t = +ie.toFixed(n); }
  return String(t + 0) + " %";                         // + 0: no "-0"
};
EXR.renderNav();
