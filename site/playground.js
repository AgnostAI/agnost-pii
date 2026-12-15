// "Try it": runs agnost-pii in a Web Worker (playground-worker.js, built from
// js/src by `npm run build:site`). Text never leaves the page.
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  const SAMPLES = [
    {
      title: "Support chat",
      text: "Hi, this is Maya Patel. I moved last week, new address is 88 W Wacker Dr, Apt 1204, Chicago, IL 60601 and my number changed to (312) 555-0187.\nCan you update my account and send the confirmation to maya.p@fastmail.com? My date of birth is 07/19/1988 if you need to verify.",
    },
    {
      title: "Tool call",
      text: JSON.stringify({
        tool_call_id: "call_Q2x9vB7k",
        name: "send_email",
        arguments: JSON.stringify({
          to: "d.kim@hey.com",
          subject: "Your refund for order A-1182",
          body: "Hi Daniel, your refund of $84.20 to the Visa ending 4242 is on its way. Reply here or call 646-555-0123 with questions.",
        }),
        usage: { input_tokens: 412, output_tokens: 96 },
      }, null, 2),
    },
    {
      title: "Log line",
      text: "2026-12-14T09:12:44Z ERROR auth.login failed user=r.alvarez@corp.io ip=203.0.113.7 attempts=3\n2026-12-14T09:12:45Z WARN  github sync using token=ghp_8fK2mQx9LpR4tV7wZc1nB5yH3jD6sA0eU2iO for repo acme/billing\n2026-12-14T09:12:51Z INFO  request_id=req_7d1e2f trace_id=4bf92f3577b34da6 latency_ms=182",
    },
    {
      title: "Clinical note",
      text: "Pt. Gregory Hill, DOB 02/14/1962, MRN 00482913, presented with chest pain at 03:10.\nWife Ann Hill notified at 555-0142. Follow-up with Dr. Okafor on Friday. Insurance member ID: XJH 448 210 93.",
    },
    { title: "Blank", text: "" },
  ];

  const MODEL = "model.onnx"; // fp32: same spans as the npm package
  const PLACEHOLDER_RE = /\[(?:NAME|EMAIL|PHONE|ADDRESS|ID|SECRET|ONLINE_ID|DOB)_\d+\]/g;

  const section = $("#try");
  const input = $("#pg-input");
  const output = $("#pg-output");
  const status = $("#pg-status");
  const gate = $("#pg-gate");
  const loadBtn = $("#pg-load");
  const progress = $("#pg-progress");
  const summary = $("#pg-summary");
  const list = $("#pg-list");
  const timing = $("#pg-timing");
  const copyBtn = $("#pg-copy");
  const pop = $("#pg-pop");
  const tabs = $("#pg-samples");
  const viewBtns = $$("[data-pgview]");
  if (!section || !input) return;

  let worker = null;
  let ready = false;
  let view = "redacted";
  let last = null; // { kind, segs: [{t} | {t, ph, cat, score, s?, e?}], ms }
  let reqId = 0;
  let debounce = null;

  // --- Samples -------------------------------------------------------------
  function selectSample(i) {
    input.value = SAMPLES[i].text;
    input.scrollTop = 0;
    $$("button", tabs).forEach((b, j) => b.setAttribute("aria-selected", String(i === j)));
    run();
    if (i === SAMPLES.length - 1) input.focus();
  }
  SAMPLES.forEach((s, i) => {
    const b = el("button", null, s.title);
    b.type = "button";
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(i === 0));
    b.addEventListener("click", () => selectSample(i));
    tabs.appendChild(b);
  });
  input.value = SAMPLES[0].text;
  input.addEventListener("input", () => {
    $$("button", tabs).forEach((b) => b.setAttribute("aria-selected", "false"));
    clearTimeout(debounce);
    debounce = setTimeout(run, 150);
  });

  // --- Worker --------------------------------------------------------------
  const setStatus = (text) => (status.textContent = text);
  const mb = (n) => (n / 1e6).toFixed(1);

  function ensureWorker() {
    if (worker) return worker;
    worker = new Worker("playground-worker.js?v=8", { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data.type === "probe") {
        if (data.cached && !ready) load(); // already downloaded: no network, start right away
      } else if (data.type === "progress") {
        progress.firstChild.style.width = `${(100 * data.loaded) / data.total}%`;
        setStatus(`Downloading model… ${mb(data.loaded)} / ${mb(data.total)} MB`);
      } else if (data.type === "ready") {
        ready = true;
        gate.hidden = true;
        progress.hidden = true;
        section.classList.add("is-ready");
        setStatus(`Running in your browser · ${data.cached ? "loaded from cache" : "downloaded"} in ${(data.ms / 1000).toFixed(1)}s`);
        run();
      } else if (data.type === "result") {
        if (data.id !== reqId) return; // a newer request is in flight
        last = toResult(data);
        render();
        timing.textContent = `${data.ms < 10 ? data.ms.toFixed(1) : Math.round(data.ms)} ms`;
      } else if (data.type === "error") {
        if (data.op === "load" || data.op === "probe") {
          loadBtn.disabled = false;
          progress.hidden = true;
          loadBtn.textContent = "Retry";
        }
        setStatus(`Error: ${data.message}`);
      }
    };
    worker.onerror = (e) => {
      setStatus(`Error: could not start the model worker${e.message ? ` (${e.message})` : ""}. Try a recent Chrome, Firefox or Safari.`);
      loadBtn.disabled = false;
    };
    return worker;
  }

  /** Normalise worker results to one segment list for both text and JSON. */
  function toResult(data) {
    if (data.kind === "text") return { kind: "text", segs: data.segments };
    const segs = [];
    let i = 0;
    for (const m of data.output.matchAll(PLACEHOLDER_RE)) {
      if (m.index > i) segs.push({ t: data.output.slice(i, m.index) });
      const o = data.originals[m[0]];
      segs.push({ ph: m[0], t: o ? o.t : null, cat: o ? o.cat : m[0].slice(1, m[0].lastIndexOf("_")), score: o?.score });
      i = m.index + m[0].length;
    }
    if (i < data.output.length) segs.push({ t: data.output.slice(i) });
    return { kind: "json", segs };
  }

  function load() {
    loadBtn.disabled = true;
    progress.hidden = false;
    progress.firstChild.style.width = "0%";
    setStatus("Loading model…");
    ensureWorker().postMessage({ type: "load", model: MODEL });
  }

  function run() {
    if (!ready) return;
    const text = input.value;
    reqId += 1;
    if (!text.trim()) {
      last = { kind: "text", segs: [] };
      render();
      timing.textContent = "";
      return;
    }
    worker.postMessage({ type: "redact", id: reqId, text });
  }

  loadBtn.addEventListener("click", load);

  // Check for a cached model once the section is near the viewport, so a
  // returning visitor gets a working playground without clicking anything.
  const probe = () => ensureWorker().postMessage({ type: "probe", model: MODEL });
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        probe();
      }
    }, { rootMargin: "400px" });
    io.observe(section);
  } else {
    probe();
  }

  // --- Rendering -----------------------------------------------------------
  const catLabel = (cat) => (cat === "ID_NUMBER" ? "ID" : cat);

  function render() {
    hidePop();
    output.replaceChildren();
    list.replaceChildren();
    if (!last) return;
    const isJson = last.kind === "json";

    viewBtns.forEach((b) => {
      const unavailable = b.dataset.pgview === "detected" && isJson;
      b.disabled = unavailable;
      b.title = unavailable ? "JSON input is shown redacted only" : "";
    });
    if (isJson && view === "detected") {
      view = "redacted";
      viewBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pgview === view)));
    }

    // Output
    const byPh = new Map(); // placeholder -> { seg, count }
    for (const seg of last.segs) {
      if (!seg.ph) {
        output.appendChild(document.createTextNode(seg.t));
        continue;
      }
      const m = el("mark", null, view === "redacted" || seg.t == null ? seg.ph : seg.t);
      m.dataset.ph = seg.ph;
      m.tabIndex = 0;
      output.appendChild(m);
      const entry = byPh.get(seg.ph);
      if (entry) entry.count += 1;
      else byPh.set(seg.ph, { seg, count: 1 });
    }

    // Redactions list: one row per placeholder, in order of first appearance.
    const counts = {};
    for (const [ph, { seg, count }] of byPh) {
      const cat = catLabel(seg.cat);
      counts[cat] = (counts[cat] || 0) + 1;
      const li = el("li");
      const b = el("button");
      b.type = "button";
      b.dataset.ph = ph;
      b.append(
        el("span", "ph", ph),
        el("span", "orig", seg.t ?? "—"),
        el("span", "meta", [seg.score != null ? seg.score.toFixed(2) : null, count > 1 ? `×${count}` : null].filter(Boolean).join("  ")),
      );
      li.appendChild(b);
      list.appendChild(li);
    }
    const n = byPh.size;
    summary.textContent = !input.value.trim()
      ? ""
      : n === 0
        ? "No PII found"
        : `${n} redaction${n === 1 ? "" : "s"} · ${Object.entries(counts).map(([c, k]) => `${c} ${k}`).join(" · ")}`;
    list.hidden = n === 0;
    copyBtn.disabled = !output.textContent;
  }

  function setView(v) {
    view = v;
    viewBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pgview === v)));
    const top = output.scrollTop;
    render();
    output.scrollTop = top;
  }
  viewBtns.forEach((b) => b.addEventListener("click", () => setView(b.dataset.pgview)));

  // --- Linking output <-> input ------------------------------------------
  function segFor(ph) {
    return last?.segs.find((g) => g.ph === ph);
  }

  function showPop(mark) {
    const seg = segFor(mark.dataset.ph);
    if (!seg) return;
    pop.replaceChildren();
    const shown = view === "redacted" ? seg.t : seg.ph;
    pop.append(
      el("span", "pop-k", view === "redacted" ? "original" : "becomes"),
      el("code", "pop-v", shown ?? "unavailable"),
      el("span", "pop-meta", `${catLabel(seg.cat)}${seg.score != null ? ` · confidence ${seg.score.toFixed(2)}` : ""} · click to find in input`),
    );
    pop.hidden = false;
    const r = mark.getBoundingClientRect();
    const w = pop.offsetWidth;
    pop.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - w - 8))}px`;
    pop.style.top = `${r.bottom + 6}px`;
  }
  function hidePop() {
    pop.hidden = true;
  }

  output.addEventListener("pointerover", (e) => {
    const m = e.target.closest("mark");
    if (m) showPop(m);
  });
  output.addEventListener("pointerout", (e) => {
    if (e.target.closest("mark")) hidePop();
  });
  output.addEventListener("focusin", (e) => {
    if (e.target.matches("mark")) showPop(e.target);
  });
  output.addEventListener("focusout", hidePop);
  output.addEventListener("scroll", hidePop, { passive: true });
  output.addEventListener("click", (e) => {
    const m = e.target.closest("mark");
    if (m) activate(m.dataset.ph, m);
  });
  output.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target.matches("mark")) activate(e.target.dataset.ph, e.target);
  });
  list.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-ph]");
    if (b) activate(b.dataset.ph);
  });

  /** Highlight every occurrence of a placeholder, bring one into view in the
   * output, and select the original value in the input. */
  function activate(ph, mark) {
    const marks = $$("mark", output).filter((m) => m.dataset.ph === ph);
    $$("mark.active", output).forEach((m) => m.classList.remove("active"));
    marks.forEach((m) => m.classList.add("active"));
    $$("button.active", list).forEach((b) => b.classList.remove("active"));
    list.querySelector(`button[data-ph="${CSS.escape(ph)}"]`)?.classList.add("active");
    const target = mark || marks[0];
    if (target) scrollWithin(output, target.offsetTop - output.offsetTop);
    const range = inputRange(ph, target);
    if (range) selectInInput(...range);
  }

  /** Where the original value for a placeholder sits in the input textarea. */
  function inputRange(ph, mark) {
    const segs = last?.segs ?? [];
    if (last?.kind === "text") {
      // Prefer the occurrence that was clicked.
      const marks = $$("mark", output);
      const idx = mark ? marks.indexOf(mark) : -1;
      const seg = idx >= 0 ? segs.filter((g) => g.ph)[idx] : segs.find((g) => g.ph === ph);
      return seg && seg.s != null ? [seg.s, seg.e] : null;
    }
    // JSON: find the value in the raw input (plain, or escaped once or twice
    // when it sits inside a JSON-encoded string such as tool-call arguments).
    const seg = segs.find((g) => g.ph === ph);
    if (!seg?.t) return null;
    const raw = input.value;
    let v = seg.t;
    for (let k = 0; k < 3; k++) {
      const at = raw.indexOf(v);
      if (at >= 0) return [at, at + v.length];
      v = JSON.stringify(v).slice(1, -1);
    }
    return null;
  }

  let syncing = false;
  function scrollWithin(box, top) {
    syncing = true;
    box.scrollTop = Math.max(0, top - box.clientHeight / 3);
    requestAnimationFrame(() => requestAnimationFrame(() => (syncing = false)));
  }

  // A hidden copy of the textarea, used to find the pixel offset of a character.
  const mirror = el("div", "pg-mirror");
  mirror.setAttribute("aria-hidden", "true");
  document.body.appendChild(mirror);
  function selectInInput(s, e) {
    const cs = getComputedStyle(input);
    for (const p of ["font", "padding", "border", "boxSizing", "letterSpacing", "lineHeight", "tabSize"]) mirror.style[p] = cs[p];
    mirror.style.width = `${input.clientWidth}px`;
    mirror.replaceChildren(document.createTextNode(input.value.slice(0, s)), el("span", null, input.value.slice(s, e) || " "));
    const y = mirror.lastChild.offsetTop;
    input.focus({ preventScroll: true });
    input.setSelectionRange(s, e);
    scrollWithin(input, y);
  }

  // Keep the two panes roughly aligned while scrolling either one.
  function syncFrom(src, dst) {
    if (syncing) return;
    const max = src.scrollHeight - src.clientHeight;
    if (max <= 0) return;
    syncing = true;
    dst.scrollTop = (src.scrollTop / max) * (dst.scrollHeight - dst.clientHeight);
    requestAnimationFrame(() => (syncing = false));
  }
  input.addEventListener("scroll", () => syncFrom(input, output), { passive: true });
  output.addEventListener("scroll", () => syncFrom(output, input), { passive: true });

  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(output.textContent);
      copyBtn.textContent = "copied";
    } catch {
      copyBtn.textContent = "select";
    }
    setTimeout(() => (copyBtn.textContent = "copy"), 1200);
  });
})();
