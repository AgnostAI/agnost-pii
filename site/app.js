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

  // Install command: pip / npm switch and copy
  const installCmd = $("#install-cmd");
  $$(".pm button").forEach((b) => {
    b.addEventListener("click", () => {
      $$(".pm button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      installCmd.textContent = b.dataset.pm;
    });
  });
  const installCopy = $("#install-copy");
  if (installCopy) {
    installCopy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(installCmd.textContent);
        installCopy.classList.add("done");
        installCopy.title = "Copied";
        setTimeout(() => { installCopy.classList.remove("done"); installCopy.title = "Copy"; }, 1200);
      } catch { /* clipboard blocked; the text is selectable */ }
    });
  }

  // Hero before/after. Spans are real agnost-pii 0.5.2 output for these lines.
  const HERO = [
    ['send_email({"to": "liam.murphy@contoso.com", "body": "Hi Liam, your $129 refund is on its way."})',
      [[19, 42, "EMAIL", "[EMAIL_1]"], [57, 61, "NAME", "[NAME_1]"]]],
    ["ERROR billing: charge failed for Sofia Rossi, card 4111 1111 1111 1111, call_id=call_8f2k1xQm",
      [[33, 44, "NAME", "[NAME_1]"], [51, 70, "ID", "[ID_1]"]]],
    ["DATABASE_URL=postgres://admin:hunter2-Prod!@10.0.4.12:5432/core",
      [[24, 43, "SECRET", "[SECRET_1]"], [44, 53, "ONLINE_ID", "[ONLINE_ID_1]"]]],
  ];
  const heroDemo = $("#hero-demo");
  if (heroDemo) {
    const lines = el("span", "lines"); // as wide as the longest line, so rows line up when scrolled
    HERO.forEach(([text, spans], i) => {
      if (i) lines.appendChild(el("span", "ln gap"));
      for (const kind of ["in", "out"]) {
        const line = el("span", `ln ${kind}`);
        line.appendChild(el("span", "gutter", kind));
        let last = 0;
        for (const [s, e, cat, ph] of spans) {
          line.appendChild(document.createTextNode(text.slice(last, s)));
          const m = el("mark", null, kind === "in" ? text.slice(s, e) : ph);
          m.title = cat;
          line.appendChild(m);
          last = e;
        }
        line.appendChild(document.createTextNode(text.slice(last)));
        lines.appendChild(line);
      }
    });
    heroDemo.appendChild(lines);
  }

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
      $$("pre.code[data-code]").forEach((p) => (p.hidden = p.dataset.code !== b.dataset.code));
    });
  });

})();
