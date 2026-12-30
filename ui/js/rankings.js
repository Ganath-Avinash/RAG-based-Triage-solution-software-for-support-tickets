// Three ranked lists side by side. The merged list sits in the middle, with lines from both searches into it.
import { h, METHOD, sourceLink, sentence } from "./util.js";

const COLS = ["bm25", "fused", "dense"];

export function rankings(lists, top = 5, heading = "h3") {
  const have = COLS.filter((k) => lists[k]);
  const rank = Object.fromEntries(have.map((k) => [k, new Map(lists[k].map((x, i) => [x.id, x.rank ?? i + 1]))]));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true"); svg.classList.add("links");
  const rows = [];
  const light = (id) => {
    for (const r of rows) r.el.classList.toggle("same", id != null && r.id === id);
    for (const p of svg.children) p.classList.toggle("same", p.dataset.id === String(id));
  };
  const root = h("div", { class: "ranks", style: { "--n": have.length } }, svg, have.map((k) => h("section", { class: `rank-col c-${k}` },
    h(heading, {}, METHOD[k].name, h("small", {}, METHOD[k].tech)),
    lists[k].length ? h("ol", {}, lists[k].slice(0, top).map((x, i) => {
      const others = have.filter((o) => o !== k).map((o) => `${METHOD[o].name}: ${rank[o].has(x.id) ? "number " + rank[o].get(x.id) : "not found"}`);
      const el = h("li", { onmouseenter: () => light(x.id), onmouseleave: () => light(null), onfocusin: () => light(x.id), onfocusout: () => light(null) },
        h("b", { "aria-hidden": "true" }, x.rank ?? i + 1),
        h("div", {}, sourceLink(x), h("span", { class: "area" }, sentence(x.product_area)), others.length > 0 && h("span", { class: "others" }, others.join(". "))));
      rows.push({ id: x.id, col: k, el });
      return el;
    })) : h("p", {}, "Nothing found."))));

  let drawn = false;
  const draw = () => {
    svg.replaceChildren();
    if (!lists.fused || getComputedStyle(svg).display === "none") return;
    const box = root.getBoundingClientRect();
    if (!box.width) return;
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    for (const m of rows.filter((r) => r.col === "fused")) for (const o of rows.filter((r) => r.col !== "fused" && r.id === m.id)) {
      const a = o.el.getBoundingClientRect(), b = m.el.getBoundingClientRect(), left = o.col === "bm25";
      const x1 = (left ? a.right : a.left) - box.left, x2 = (left ? b.left : b.right) - box.left;
      const y1 = a.top + a.height / 2 - box.top, y2 = b.top + b.height / 2 - box.top, mid = (x1 + x2) / 2;
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("d", `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`);
      p.setAttribute("pathLength", "1"); p.dataset.id = m.id; p.classList.add(`l-${o.col}`);
      svg.append(p);
    }
    // The lines trace themselves once. A later resize only moves them.
    svg.classList.toggle("still", drawn); drawn = true;
  };
  new ResizeObserver(draw).observe(root);
  return root;
}
