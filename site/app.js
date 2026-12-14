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

  // Copy buttons
  $$(".copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(btn.dataset.copy);
        btn.textContent = "copied";
        setTimeout(() => (btn.textContent = "copy"), 1200);
      } catch {
        btn.textContent = "select";
      }
    });
  });

  // Examples
  const examples = window.EXAMPLES || [];
  const tabs = $("#example-tabs");
  const body = $("#example-body");
  const caption = $("#example-caption");
  let current = 0;
  let view = "redacted";

  function renderSegments(parent, segs, kept) {
    const wrap = kept ? el("span", "kept") : parent;
    if (kept) {
      wrap.title = "Kept: system ID or metric field";
      parent.appendChild(wrap);
    }
    for (const seg of segs) {
      if (!seg.cat) {
        wrap.appendChild(document.createTextNode(seg.t));
      } else {
        const m = el("mark", null, view === "redacted" ? seg.ph : seg.t);
        m.title = seg.cat;
        wrap.appendChild(m);
      }
    }
  }

  function renderJson(parent, node, indent) {
    const pad = "  ".repeat(indent);
    if (node.dict) {
      parent.appendChild(document.createTextNode("{\n"));
      node.dict.forEach(([k, v], i) => {
        parent.appendChild(document.createTextNode(pad + "  "));
        parent.appendChild(el("span", "key", JSON.stringify(k)));
        parent.appendChild(document.createTextNode(": "));
        renderJson(parent, v, indent + 1);
        parent.appendChild(document.createTextNode(i < node.dict.length - 1 ? ",\n" : "\n"));
      });
      parent.appendChild(document.createTextNode(pad + "}"));
    } else if (node.list) {
      parent.appendChild(document.createTextNode("["));
      node.list.forEach((v, i) => {
        renderJson(parent, v, indent);
        if (i < node.list.length - 1) parent.appendChild(document.createTextNode(", "));
      });
      parent.appendChild(document.createTextNode("]"));
    } else if (node.jsonstr) {
      renderJson(parent, node.jsonstr, indent);
    } else if (node.str) {
      parent.appendChild(document.createTextNode('"'));
      renderSegments(parent, node.str, node.kept);
      parent.appendChild(document.createTextNode('"'));
    } else {
      parent.appendChild(document.createTextNode(JSON.stringify(node.lit)));
    }
  }

  function renderExample() {
    const ex = examples[current];
    if (!ex) return;
    caption.textContent = ex.caption;
    body.replaceChildren();
    if (ex.kind === "json") renderJson(body, ex.body, 0);
    else renderSegments(body, ex.body.str, false);
    $$("button", tabs).forEach((b, i) => b.setAttribute("aria-selected", String(i === current)));
  }

  examples.forEach((ex, i) => {
    const b = el("button", null, ex.title);
    b.setAttribute("role", "tab");
    b.addEventListener("click", () => { current = i; renderExample(); });
    tabs.appendChild(b);
  });
  $$(".toggle button").forEach((b) => {
    b.addEventListener("click", () => {
      view = b.dataset.view;
      $$(".toggle button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderExample();
    });
  });
  renderExample();

  // Code tabs
  $$("#code-tabs button").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#code-tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      $$("pre.code").forEach((p) => (p.hidden = p.dataset.code !== b.dataset.code));
    });
  });

  // Benchmark
  const ROWS = [
    { name: "Claude Haiku 5.5", note: "LLM reference", params: "—", r: 96, p: 75, f2: 0.88, clean: 0.88, agent: 1.00, license: "proprietary" },
    { name: "Claude Opus 5.5", note: "LLM reference", params: "—", r: 95, p: 75, f2: 0.87, clean: 0.87, agent: 1.00, license: "proprietary" },
    { name: "Agnost PII", params: "32M", r: 96, p: 78, f2: 0.89, clean: 0.86, agent: 0.99, license: "MIT", us: true },
    { name: "OpenMed PII 434M", params: "434M", r: 91, p: 62, f2: 0.80, clean: 0.80, agent: 0.77, license: "Apache-2.0" },
    { name: "NVIDIA GLiNER-PII", params: "~460M", r: 88, p: 63, f2: 0.79, clean: 0.79, agent: 0.75, license: "NVIDIA Open Model" },
    { name: "OpenAI Privacy Filter", params: "—", r: 88, p: 59, f2: 0.77, clean: 0.77, agent: 0.71, license: "Apache-2.0" },
    { name: "GLiNER2-PII", params: "—", r: 80, p: 68, f2: 0.74, clean: 0.74, agent: 0.80, license: "Apache-2.0" },
    { name: "Knowledgator PII", params: "—", r: 80, p: 65, f2: 0.74, clean: 0.74, agent: 0.77, license: "Apache-2.0" },
    { name: "Presidio", params: "—", r: 69, p: 50, f2: 0.61, clean: 0.61, agent: 0.54, license: "MIT" },
    { name: "Regex baseline", params: "—", r: 45, p: 59, f2: 0.45, clean: 0.45, agent: 0.66, license: "—" },
  ];

  const tbody = $("#bench-table");
  ROWS.forEach((row) => {
    const tr = el("tr", row.us ? "us" : "");
    const cells = [row.name + (row.note ? ` (${row.note})` : ""), row.params, row.r + "%", row.p + "%",
      row.f2.toFixed(2), row.clean.toFixed(2), row.agent.toFixed(2), row.license];
    cells.forEach((c, i) => tr.appendChild(el("td", i >= 2 && i <= 6 ? "num" : "", c)));
    tbody.appendChild(tr);
  });

  const tip = $("#tooltip");
  const SVG = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs) => {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    return n;
  };

  function showTip(row, metric, evt) {
    tip.replaceChildren(el("strong", null, row[metric].toFixed(2)), el("span", null, row.name));
    tip.hidden = false;
    const r = evt.target.getBoundingClientRect ? evt.target.getBoundingClientRect() : null;
    const x = evt.clientX ?? (r ? r.right : 0);
    const y = evt.clientY ?? (r ? r.top : 0);
    tip.style.left = Math.min(x + 12, window.innerWidth - 180) + "px";
    tip.style.top = y + 12 + "px";
  }

  function drawChart(fig) {
    const metric = fig.dataset.metric;
    const rows = [...ROWS].sort((a, b) => b[metric] - a[metric]);
    const W = Math.max(300, Math.round(fig.clientWidth || 400)), labelW = Math.min(160, Math.round(W * 0.38)), valueW = 36, rowH = 26, barH = 14, top = 4;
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
      const g = svgEl("g", { class: "row", tabindex: "0", role: "listitem", "aria-label": `${row.name}: ${row[metric].toFixed(2)}` });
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
      g.addEventListener("pointerleave", () => (tip.hidden = true));
      g.addEventListener("focus", (e) => showTip(row, metric, { target: e.target, clientX: null, clientY: null }));
      g.addEventListener("blur", () => (tip.hidden = true));
      svg.appendChild(g);
    });
    fig.querySelector(".chart-body").replaceChildren(svg);
  }
  const drawAll = () => $$(".chart").forEach(drawChart);
  drawAll();
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawAll, 100); });
})();
