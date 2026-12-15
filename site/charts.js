// Benchmark data and bar charts, shared by the homepage (highlights) and
// benchmark/ (every redactor). Numbers: docs/TECHNICAL.md#benchmark.
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  // home: shown on the homepage charts. ms: per 1k characters (Agnost PII on
  // a laptop CPU; other rows on different hardware, so approximate).
  const ROWS = [
    { name: "Claude Haiku 5.5", note: "LLM reference", params: "—", r: 96, p: 75, f2: 0.88, clean: 0.88, agent: 1.00, ms: "~2,300", license: "proprietary", home: true },
    { name: "Claude Opus 5.5", note: "LLM reference", params: "—", r: 95, p: 75, f2: 0.87, clean: 0.87, agent: 1.00, ms: "~2,300", license: "proprietary", home: true },
    { name: "Agnost PII", params: "32M", r: 96, p: 78, f2: 0.89, clean: 0.86, agent: 0.99, ms: "~20", license: "MIT", us: true, home: true },
    { name: "OpenMed PII 434M", full: "OpenMed PII SuperClinical 434M", params: "434M", r: 91, p: 62, f2: 0.80, clean: 0.80, agent: 0.77, ms: "121", license: "Apache-2.0", home: true },
    { name: "NVIDIA GLiNER-PII", params: "~460M", r: 88, p: 63, f2: 0.79, clean: 0.79, agent: 0.75, ms: "228", license: "NVIDIA Open Model", home: true },
    { name: "OpenAI Privacy Filter", params: "—", r: 88, p: 59, f2: 0.77, clean: 0.77, agent: 0.71, ms: "212", license: "Apache-2.0", home: true },
    { name: "OpenMed multilingual", full: "OpenMed privacy-filter-multilingual-v2", params: "—", r: 93, p: 60, f2: 0.81, clean: 0.77, agent: 0.69, ms: "121", license: "Apache-2.0" },
    { name: "OpenMed nemotron", full: "OpenMed privacy-filter-nemotron-v2", params: "—", r: 91, p: 61, f2: 0.80, clean: 0.76, agent: 0.69, ms: "130", license: "Apache-2.0" },
    { name: "DeBERTa ai4privacy", full: "DeBERTa-v3 ai4privacy (Isotonic)", params: "—", r: 93, p: 49, f2: 0.75, clean: 0.75, agent: 0.72, ms: "51", license: "CC-BY-NC-4.0" },
    { name: "GLiNER2-PII", full: "GLiNER2-PII (Fastino)", params: "—", r: 80, p: 68, f2: 0.74, clean: 0.74, agent: 0.80, ms: "99", license: "Apache-2.0", home: true },
    { name: "Knowledgator PII", full: "Knowledgator GLiNER-PII large", params: "—", r: 80, p: 65, f2: 0.74, clean: 0.74, agent: 0.77, ms: "199", license: "Apache-2.0", home: true },
    { name: "Rampart (model)", full: "Rampart (model only)", params: "—", r: 72, p: 72, f2: 0.69, clean: 0.69, agent: 0.67, ms: "13", license: "CC-BY-4.0" },
    { name: "urchade GLiNER PII", full: "urchade gliner_multi_pii-v1", params: "—", r: 78, p: 54, f2: 0.68, clean: 0.68, agent: 0.71, ms: "107", license: "Apache-2.0" },
    { name: "Piiranha v1", params: "—", r: 62, p: 75, f2: 0.63, clean: 0.63, agent: 0.59, ms: "53", license: "CC-BY-NC-ND-4.0" },
    { name: "Presidio", full: "Presidio (default, spaCy lg)", params: "—", r: 69, p: 50, f2: 0.61, clean: 0.61, agent: 0.54, ms: "13", license: "MIT", home: true },
    { name: "Rampart (rules+model)", full: "Rampart (rules + model, as shipped)", params: "—", r: 70, p: 37, f2: 0.58, clean: 0.58, agent: 0.62, ms: "13", license: "CC-BY-4.0" },
    { name: "Regex baseline", params: "—", r: 45, p: 59, f2: 0.45, clean: 0.45, agent: 0.66, ms: "0", license: "—", home: true },
  ];
  const rowsFor = (set) => (set === "home" ? ROWS.filter((r) => r.home) : ROWS);

  // Full table (benchmark page)
  const tbody = $("#bench-table");
  if (tbody) {
    const metric = tbody.dataset.sort || "f2";
    [...rowsFor(tbody.dataset.set)].sort((a, b) => b[metric] - a[metric]).forEach((row) => {
      const tr = el("tr", row.us ? "us" : "");
      const cells = [(row.full || row.name) + (row.note ? ` (${row.note})` : ""), row.params, row.r + "%", row.p + "%",
        row.f2.toFixed(2), row.clean.toFixed(2), row.agent.toFixed(2), row.ms, row.license];
      cells.forEach((c, i) => tr.appendChild(el("td", i >= 2 && i <= 7 ? "num" : "", c)));
      tbody.appendChild(tr);
    });
  }

  const tip = $("#tooltip");
  const SVG = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs) => {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    return n;
  };

  function showTip(row, metric, evt) {
    if (!tip) return;
    tip.replaceChildren(el("strong", null, row[metric].toFixed(2)), el("span", null, row.full || row.name));
    tip.hidden = false;
    const r = evt.target.getBoundingClientRect ? evt.target.getBoundingClientRect() : null;
    const x = evt.clientX ?? (r ? r.right : 0);
    const y = evt.clientY ?? (r ? r.top : 0);
    tip.style.left = Math.min(x + 12, window.innerWidth - 220) + "px";
    tip.style.top = y + 12 + "px";
  }
  const hideTip = () => tip && (tip.hidden = true);

  function drawChart(fig) {
    const metric = fig.dataset.metric;
    const rows = [...rowsFor(fig.dataset.set)].sort((a, b) => b[metric] - a[metric]);
    const W = Math.max(300, Math.round(fig.clientWidth || 400)), labelW = Math.min(170, Math.round(W * 0.4)), valueW = 36, rowH = 26, barH = 14, top = 4;
    const H = top + rows.length * rowH + 22;
    const plotW = W - labelW - valueW;
    const x = (v) => labelW + v * plotW;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${fig.querySelector("figcaption").textContent} F2 by redactor` });

    [0, 0.5, 1].forEach((t) => {
      svg.appendChild(svgEl("line", { x1: x(t), x2: x(t), y1: top, y2: H - 18, stroke: "var(--line)", "stroke-width": 1 }));
      const lbl = svgEl("text", { x: x(t), y: H - 4, "text-anchor": "middle" });
      lbl.textContent = t.toFixed(1);
      svg.appendChild(lbl);
    });

    rows.forEach((row, i) => {
      const y = top + i * rowH;
      const g = svgEl("g", { class: "row", tabindex: "0", role: "listitem", "aria-label": `${row.full || row.name}: ${row[metric].toFixed(2)}` });
      g.appendChild(svgEl("rect", { class: "hit", x: 0, y, width: W, height: rowH, fill: "transparent" }));
      const name = svgEl("text", { x: labelW - 10, y: y + rowH / 2 + 4, "text-anchor": "end", class: row.us ? "label value" : "label" });
      name.textContent = row.name;
      g.appendChild(name);
      const w = Math.max(0, x(row[metric]) - labelW);
      const r = 4;
      const by = y + (rowH - barH) / 2;
      const d = `M${labelW},${by} h${Math.max(0, w - r)} a${r},${r} 0 0 1 ${r},${r} v${barH - 2 * r} a${r},${r} 0 0 1 -${r},${r} h-${Math.max(0, w - r)} z`;
      g.appendChild(svgEl("path", { class: "bar", d, fill: row.us ? "var(--bar-accent)" : "var(--bar-context)" }));
      const val = svgEl("text", { x: x(row[metric]) + 6, y: y + rowH / 2 + 4, class: row.us ? "value" : "" });
      val.textContent = row[metric].toFixed(2);
      g.appendChild(val);
      g.addEventListener("pointermove", (e) => showTip(row, metric, e));
      g.addEventListener("pointerleave", hideTip);
      g.addEventListener("focus", (e) => showTip(row, metric, { target: e.target, clientX: null, clientY: null }));
      g.addEventListener("blur", hideTip);
      svg.appendChild(g);
    });
    fig.querySelector(".chart-body").replaceChildren(svg);
  }
  const drawAll = () => $$(".chart").forEach(drawChart);
  drawAll();
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawAll, 100); });
})();
