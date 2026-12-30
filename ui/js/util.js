// Small helpers. All text goes through textContent, so ticket text can never run as HTML.
export const $ = (sel, root = document) => root.querySelector(sel);

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "cue") { el.dataset.cue = v; el.classList.add("cue"); }
    else if (k === "style") for (const [p, x] of Object.entries(v)) el.style.setProperty(p, x);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(9).filter((c) => c != null && c !== false));
  return el;
}

export const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export const plural = (n, one, many = one + "s") => `${Number(n).toLocaleString("en")} ${n === 1 ? one : many}`;
export const say = (text) => { $("#live").textContent = text; };

// Folder-style names ("general_support") read better as words.
export const words = (s) => String(s || "").replace(/[_-]+/g, " ").trim();
export const sentence = (s) => { const w = words(s); return w.charAt(0).toUpperCase() + w.slice(1); };

export const METHOD = {
  bm25: { name: "Word match", tech: "BM25", about: "Finds articles that use the same words as the ticket. Rare words count more." },
  dense: { name: "Meaning match", tech: "embeddings", about: "Finds articles that mean something similar, even in other words." },
  hybrid: { name: "Both together", tech: "hybrid", about: "Runs both searches and merges the two rankings." },
};
METHOD.fused = METHOD.hybrid;

const norm = (w) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
// Tokens may be stemmed ("invit" for "invite"), so a shared start counts as the same word.
export function sameWord(word, term) {
  const a = norm(word), b = norm(term);
  if (!a || !b) return false;
  if (a === b) return true;
  const [s, l] = a.length < b.length ? [a, b] : [b, a];
  return s.length >= 3 && l.startsWith(s) && l.length - s.length <= (s.length > 3 ? 4 : 2);
}

// Returns text with the matched words wrapped in <mark>.
export function highlight(text, terms = []) {
  if (!terms.length) return [text];
  return text.split(/([\p{L}\p{N}]+)/u).map((p, i) =>
    i % 2 && terms.includes(p.toLowerCase()) ? h("mark", {}, p) : p);
}

// A readable excerpt that starts near the first matched word.
export function excerpt(text = "", terms = [], len = 260) {
  const clean = text.replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/\\([*_])/g, "$1").replace(/\s+/g, " ").replace(/[#*]+/g, "").trim();
  if (clean.length <= len) return clean;
  let at = 0;
  if (terms.length) for (const m of clean.matchAll(/[\p{L}\p{N}]+/gu))
    if (terms.includes(m[0].toLowerCase())) { at = m.index; break; }
  let start = Math.max(0, Math.min(at - 60, clean.length - len));
  if (start) start = clean.indexOf(" ", start) + 1;
  let end = start + len;
  if (end < clean.length) end = clean.lastIndexOf(" ", end);
  return (start ? "… " : "") + clean.slice(start, end) + (end < clean.length ? " …" : "");
}

// "Article > Heading > Smaller heading" is long, so the last part leads and the rest sits under it.
export function titleParts(hit) {
  const parts = String(hit.title || hit.id).split(" > ").map((x) => x.replace(/[*_`]/g, "").trim()).filter(Boolean);
  return [parts.pop() || String(hit.id), parts.join(", ")];
}

// Articles are markdown. This drops the marks that would look like noise in plain text.
const MD_NOISE = [[/!\[[^\]]*\]\([^)]*\)/g, ""], [/\[([^\]]+)\]\(\/[^)]*\)/g, "$1"], [/\*{1,2}([^*\n]+)\*{1,2}/g, "$1"], [/^#+ /gm, ""]];
export const plainText = (text) => MD_NOISE.reduce((t, [a, b]) => t.replace(a, b), String(text || ""));
// Plain text with working links. Nothing in it can run as HTML.
export function richText(text) {
  const out = [], re = /\[([^\]]+)\]\((https?:[^)\s]+)\)|(https?:\/\/[^\s)<>"]+)/g;
  const plain = plainText(text);
  let at = 0;
  for (const m of plain.matchAll(re)) {
    const url = (m[2] || m[3]).replace(/[.,;:]+$/, "");
    out.push(plain.slice(at, m.index), h("a", { href: url, target: "_blank", rel: "noopener" }, m[1] || url, h("span", { class: "vh" }, " (opens in a new tab)")));
    at = m.index + (m[2] ? m[0].length : url.length);
  }
  return [...out, plain.slice(at)];
}

export function sourceLink(hit, extra = {}) {
  const [label, page] = titleParts(hit);
  return /^https?:\/\//.test(hit.source_url || "")
    ? h("a", { title: page || null, href: hit.source_url, target: "_blank", rel: "noopener", ...extra }, label, h("span", { class: "vh" }, " (opens in a new tab)"))
    : h("span", extra, label);
}
