{
  // Hovering or focusing a reference such as (3) or Theorem 1 shows its target.
  let peek = null, timer = 0;
  const hide = () => { clearTimeout(timer); peek?.remove(); peek = null; };
  function show(link) {
    hide();
    const target = document.getElementById(decodeURIComponent(link.hash.slice(1)));
    if (!target || target.matches("section:not(.ltx_theorem)")) return;
    const r = target.getBoundingClientRect();
    if (r.top > 0 && r.bottom < innerHeight && !link.closest(".fnref")) return; // already on screen
    let copy = target.cloneNode(true);
    if (/^(TR|TBODY)$/.test(target.tagName)) {
      const table = target.closest("table").cloneNode(false);
      table.append(copy); copy = table;
    }
    peek = document.createElement("div");
    peek.className = "peek";
    peek.setAttribute("aria-hidden", "true");
    peek.append(copy);
    peek.querySelectorAll("[id]").forEach(e => e.removeAttribute("id"));
    peek.querySelectorAll("a[aria-label]").forEach(e => e.remove());
    peek.addEventListener("mouseenter", () => clearTimeout(timer));
    peek.addEventListener("mouseleave", hide);
    document.body.append(peek);
    const a = link.getBoundingClientRect(), p = peek.getBoundingClientRect();
    const left = Math.max(16, Math.min(a.left - 20, document.documentElement.clientWidth - p.width - 16));
    const top = a.bottom + p.height + 12 < innerHeight ? a.bottom + 6 : Math.max(8, a.top - p.height - 6);
    peek.style.left = left + scrollX + "px";
    peek.style.top = top + scrollY + "px";
  }
  for (const link of document.querySelectorAll('.body a[href^="#"]:not([aria-label])')) {
    link.addEventListener("mouseenter", () => { clearTimeout(timer); timer = setTimeout(show, 120, link); });
    link.addEventListener("mouseleave", () => { clearTimeout(timer); timer = setTimeout(hide, 200); });
    link.addEventListener("focus", () => link.matches(":focus-visible") && show(link));
    link.addEventListener("blur", hide);
    link.addEventListener("click", hide);
  }
  addEventListener("keydown", e => e.key === "Escape" && hide());

  // Contents: mark the section being read; start closed where it sits above the text.
  const toc = document.querySelector(".toc");
  if (toc) {
    const wide = matchMedia("(min-width: 68rem)"), fit = () => { toc.open = wide.matches; };
    fit(); wide.addEventListener("change", fit);
    const items = [...toc.querySelectorAll("a")].map(a => [a, document.getElementById(a.hash.slice(1))]).filter(i => i[1]);
    let queued = false;
    const mark = () => {
      queued = false;
      const now = items.filter(([, s]) => s.getBoundingClientRect().top < innerHeight * 0.25).pop();
      for (const [a] of items) now && a === now[0] ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current");
    };
    addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(mark); } }, { passive: true });
    mark();
  }
}
