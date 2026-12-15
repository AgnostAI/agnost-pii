// Highlights the sidebar link for the section currently in view.
(() => {
  "use strict";
  const links = [...document.querySelectorAll(".toc a[href^='#']")];
  const sections = links.map((a) => document.getElementById(a.hash.slice(1))).filter(Boolean);
  if (!sections.length || !("IntersectionObserver" in window)) return;
  const visible = new Set();
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) (e.isIntersecting ? visible.add(e.target) : visible.delete(e.target));
    const current = sections.find((s) => visible.has(s));
    if (current) links.forEach((a) => a.classList.toggle("active", a.hash === `#${current.id}`));
  }, { rootMargin: "-10% 0px -70% 0px" });
  sections.forEach((s) => io.observe(s));
})();
