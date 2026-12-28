// Notes page: #tag-kv-cache in the address shows only the notes with that tag.
{
  const chips = [...document.querySelectorAll(".tagbox .tag")], notes = document.querySelectorAll(".notelist > li");
  const show = () => {
    const chosen = chips.find(c => c.hash === location.hash) ?? chips[0];
    const slug = chosen.hash.replace(/^#tag-/, "");
    for (const c of chips) c === chosen ? c.setAttribute("aria-current", "true") : c.removeAttribute("aria-current");
    for (const n of notes) n.hidden = chosen !== chips[0] && !n.dataset.tags.split(" ").includes(slug);
  };
  // pressing the chosen tag again goes back to all notes
  for (const c of chips) c.addEventListener("click", e => {
    if (c !== chips[0] && c.hasAttribute("aria-current")) { e.preventDefault(); location.hash = "all"; }
  });
  addEventListener("hashchange", show);
  show();
}
