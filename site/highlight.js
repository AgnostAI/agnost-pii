// Minimal highlighting for <pre data-lang="py|ts|sh"> blocks: comments,
// strings and a few keywords. Works on textContent, so the HTML stays plain.
(() => {
  "use strict";
  const KW = {
    py: "from|import|as|def|return|True|False|None|await|async",
    ts: "import|from|const|let|await|async|new|return|true|false|null|export",
    sh: "export",
  };
  for (const pre of document.querySelectorAll("pre[data-lang]")) {
    const lang = pre.dataset.lang;
    const comment = lang === "ts" ? "\\/\\/.*$" : "#.*$";
    const re = new RegExp(`("(?:[^"\\\\]|\\\\.)*"|'(?:[^'\\\\]|\\\\.)*')|(${comment})|\\b(${KW[lang] || "$^"})\\b`, "gm");
    const code = pre.querySelector("code") || pre;
    const text = code.textContent;
    const out = document.createDocumentFragment();
    let last = 0;
    for (const m of text.matchAll(re)) {
      out.append(text.slice(last, m.index));
      const span = document.createElement("span");
      span.className = m[1] ? "s" : m[2] ? "c" : "k";
      span.textContent = m[0];
      out.append(span);
      last = m.index + m[0].length;
    }
    out.append(text.slice(last));
    code.replaceChildren(out);
  }
})();
