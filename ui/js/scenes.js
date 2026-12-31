// One scene per pipeline stage. A scene draws its finished state once; elements carry a
// cue number and the player reveals them in order. So the scene is the same with motion on or off.
import { h, METHOD, highlight, excerpt, sameWord, sourceLink, titleParts, plainText, plural, sentence, words, reduced } from "./util.js";
import { rankings } from "./rankings.js";

export const STAGES = [
  { key: "normalize", short: "Read", title: "Read the ticket",
    idle: "Pick out the words that matter.",
    why: "Words like “the” and “with” appear everywhere, so they say nothing about the problem. Dropping them leaves better search words.",
    tech: "Normalization and tokenization" },
  { key: "safety", short: "Check", title: "Check for trouble",
    idle: "Look for tricks and risky requests.",
    why: "A ticket is written by a stranger. It can contain instructions meant to fool the AI, so it is checked before any AI model sees it.",
    tech: "Guardrails and prompt injection detection" },
  { key: "route", short: "Route", title: "Send it to the right company",
    idle: "Work out which company it is about.",
    why: "Each company has its own help articles. Searching only the right set keeps a Visa question from getting a HackerRank answer.",
    tech: "Routing and metadata filtering" },
  { key: "retrieve", short: "Search", title: "Search the help articles",
    idle: "Find the passages most likely to help.",
    why: "This is the “R” in RAG, retrieval. The answer can only be as good as the passages found here.",
    tech: "Retrieval" },
  { key: "generate", short: "Write", title: "Write an answer from what was found",
    idle: "Draft a reply using only those passages.",
    why: "This is the “G” in RAG, generation. Giving the writer real passages, and telling it to use nothing else, is what stops it making things up.",
    tech: "Augmented prompt and grounded generation" },
  { key: "policy", short: "Decide", title: "Reply, or hand it to a person",
    idle: "Apply the final rules and choose.",
    why: "Some tickets should never be answered by a machine, such as fraud or account access. A table of rules has the last word, whatever the draft says. With an AI model connected, a small model first reads what kind of help the ticket needs.",
    tech: "Policy rules and escalation" },
];

export const stageOf = (trace, key) => (trace.stages || []).find((s) => s.name === key) || { name: key, data: {}, skipped: "no data was returned" };
// The rule named in 'the rule "X" already decided', if that is why a stage was skipped.
const ruledOut = (s) => /the rule "(.+)" already decided/.exec(s.skipped || "")?.[1].toLowerCase();
const isOffline = (t) => t.mode !== "llm";
export const allHits = (trace) => Object.values(stageOf(trace, "retrieve").data?.lists || {}).flat();
export const mainList = (d) => d.lists?.fused || d.lists?.[d.retriever] || Object.values(d.lists || {})[0] || [];

// What happened, in one plain sentence built from the trace. Also announced to screen readers.
export function summary(key, trace) {
  const s = stageOf(trace, key), d = s.data || {};
  if (key === "generate" && s.skipped && !d.prompt) return ruledOut(s) ? `No draft was needed. A fixed rule had already decided: ${ruledOut(s)}.` : `This step was skipped: ${words(s.skipped)}.`;
  if (s.skipped && key !== "generate") return `This step was skipped: ${words(s.skipped)}.`;
  switch (key) {
    case "normalize": return `The agent kept ${plural(new Set(d.tokens || []).size, "search word")} from the ticket.`;
    case "safety": {
      const bad = (d.checks || []).filter((c) => !c.passed);
      return bad.length ? `${bad.length} of ${d.checks.length} checks did not pass.` : `All ${plural((d.checks || []).length, "check")} passed.`;
    }
    case "route":
      if (!d.company) return "No company could be identified, so the agent does not narrow the search.";
      return d.method === "given" ? `The ticket already says it is about ${d.company}.` : `The ticket does not name a company. Its words point to ${d.company}.`;
    case "retrieve": {
      const n = mainList(d).length, m = METHOD[d.retriever] || { name: d.retriever };
      return n ? `${m.name} looked through ${plural(d.searched, "passage")} and kept the best ${n}.${n > 5 ? " The first five are below." : ""}` : `${m.name} looked through ${plural(d.searched, "passage")} and found nothing useful.`;
    }
    case "generate": {
      const n = (d.context_ids || []).length;
      return isOffline(trace) ? "No AI model wrote this. The agent quoted the best article it found instead."
        : `${d.model || "The model"} read ${plural(n, "passage")} and drafted an answer.`;
    }
    case "policy": {
      const f = (d.rules || []).filter((r) => r.fired);
      const end = trace.result?.status === "escalated" ? "The ticket goes to a person." : "The agent replies.";
      return `${f.length ? `${plural(f.length, "rule")} applied.` : "No rule stepped in."} ${end}`;
    }
  }
  return "";
}

const scenes = {
  normalize(d, trace) {
    const tokens = [...new Set(d.tokens || [])];
    const text = [trace.ticket.subject, trace.ticket.issue].filter(Boolean).join("\n");
    const parts = text.slice(0, 900).split(/([\p{L}\p{N}]+)/u);
    const kept = parts.map((p, i) => i % 2 === 1 && tokens.some((t) => sameWord(p, t)));
    const total = kept.filter(Boolean).length || 1;
    let seen = 0;
    const body = parts.map((p, i) => {
      if (i % 2 === 0) return p;
      if (!kept[i]) return h("span", { class: "dim" }, p);
      return h("mark", { class: "ink", style: { "--d": `${Math.round((seen++ / total) * 1300)}ms` } }, p);
    });
    return [
      h("p", { class: "paper reading", cue: 1, tabindex: "0", role: "region", "aria-label": "Ticket with the kept words marked" }, body, text.length > 900 ? " …" : ""),
      h("h3", { cue: 2 }, "Words used for the search"),
      h("ul", { class: "chips", cue: 2 }, tokens.slice(0, 40).map((t, i) => h("li", { style: { "--d": `${i * 35}ms` } }, t)),
        tokens.length > 40 && h("li", { class: "more" }, `and ${tokens.length - 40} more`)),
      tokens.length > 0 && h("p", { cue: 2 }, "Some endings are cut off, so “candidate” and “candidates” count as the same word."),
      !tokens.length && h("p", { cue: 2 }, "None. The ticket has no words the search can use."),
    ];
  },

  safety(d) {
    return [h("ul", { class: "checks" }, (d.checks || []).map((c, i) =>
      h("li", { class: c.passed ? "ok" : "bad", cue: i + 1 },
        h("span", { class: "tick", "aria-hidden": "true" }, c.passed ? "✓" : "!"),
        h("div", {}, h("strong", {}, c.label), c.detail && h("p", {}, c.detail)),
        h("span", { class: "verdict" }, c.passed ? "Passed" : "Not passed"))))];
  },

  route(d, trace) {
    const names = ["HackerRank", "Claude", "Visa"], scores = {};
    for (const [k, v] of Object.entries(d.scores || {})) scores[names.find((n) => n.toLowerCase() === k.toLowerCase()) || k] = v;
    const max = Math.max(0, ...Object.values(scores).map(Number));
    for (const k of Object.keys(scores)) if (!names.includes(k)) names.push(k);
    const t = trace.ticket;
    return [
      h("div", { class: "slip", cue: 1 }, h("span", {}, t.subject || excerpt(t.issue, [], 70))),
      h("ul", { class: "trays" }, names.map((n) => {
        const pick = n === d.company, v = Number(scores[n] ?? 0);
        return h("li", { class: pick ? "tray pick" : "tray" },
          h("h3", {}, n),
          max > 0 && h("p", { class: "tray-score", cue: 2 },
            h("span", { class: "meter", "aria-hidden": "true" }, h("i", { style: { "--w": `${(v / max) * 100}%` } })),
            `Match score ${+v.toFixed(2)}`),
          pick && h("p", { class: "landed", cue: 3 }, "The ticket goes here"));
      })),
      !d.company && h("p", { cue: 3 }, "None of the three. The ticket stays unassigned."),
    ];
  },

  retrieve(d) {
    const list = mainList(d), both = d.lists?.fused && d.lists.bm25 && d.lists.dense;
    const m = METHOD[d.retriever] || { name: d.retriever, tech: "", about: "" };
    return [
      h("p", { cue: 1 }, m.about),
      h("figure", { class: "field", cue: 1 }, dotField(d.searched || 0, list),
        h("figcaption", {}, `Each dot is one passage from the help articles, ${Number(d.searched || 0).toLocaleString("en")} in all. The yellow dots are the ones it kept. Their place on the grid has no meaning.`)),
      d.confidence != null && h("p", { cue: 2 }, `The best articles contain ${Math.round(d.confidence * 100)}% of the ticket’s search words, with rare words counting more. If this is very low, the agent won’t answer.`),
      both ? h("div", { cue: 2 }, rankings(d.lists)) : hitList(list, d.retriever, 2),
    ];
  },

  generate(d, trace) {
    const hits = new Map(allHits(trace).map((x) => [x.id, x]));
    const ids = d.context_ids || [], off = isOffline(trace);
    const draft = plainText(d.raw?.response || trace.result?.response);
    return [
      off && h("p", { class: "notice", cue: 1 }, d.error ? `The AI model could not answer (${d.error}). The text below is quoted from an article instead.` : "No AI model is connected. The text below is copied from an article, so it may not fit the question well."),
      h("div", { class: "writing" },
        h("div", {},
          h("h3", { cue: 1 }, off ? "Passages available" : "What the model is given"),
          h("ol", { class: "sheets" }, ids.map((id, i) => h("li", { cue: 2 + i }, titleParts(hits.get(id) || { id })[0]))),
          !ids.length && h("p", { cue: 1 }, "No passages.")),
        h("div", { cue: 2 + ids.length },
          h("h3", {}, off ? "Text it quotes" : "What it writes"),
          h("p", { class: "paper typed", tabindex: "0", role: "region", "aria-label": "Draft text" }, draft ? draft.split(/(\s+)/).map((w, i) => (/\S/.test(w) ? h("span", { style: { "--d": `${Math.min(i * 16, 4500)}ms` } }, w) : w)) : "Nothing was written."))),
      d.raw?.checked_lines > 0 && h("div", { cue: 3 + ids.length },
        h("p", {}, d.raw.removed_lines.length
          ? `A second model compared the answer with the passages and took out ${plural(d.raw.removed_lines.length, "line")} it could not find there:`
          : "A second model compared the answer with the passages and found support for every line."),
        d.raw.removed_lines.length > 0 && h("ul", { class: "plain" }, d.raw.removed_lines.map((t) => h("li", {}, plainText(t))))),
      d.prompt && h("details", { cue: 2 + ids.length }, h("summary", {}, off ? "See the prompt an AI model would get" : "See the full prompt"), h("pre", { tabindex: "0", "aria-label": "Full prompt" }, d.prompt)),
    ];
  },

  policy(d, trace) {
    const all = d.rules || [], rules = all.filter((r) => r.fired), rest = all.filter((r) => !r.fired), esc = trace.result?.status === "escalated";
    return [
      h("p", { cue: 1 }, `The ticket is held against ${plural(all.length, "fixed rule")}. ${rules.length ? `${rules.length === 1 ? "One fits" : `${rules.length} fit`}:` : "None of them fits, so the agent may answer."}`),
      h("ul", { class: "checks rules" }, rules.map((r, i) => h("li", { class: "bad", cue: i + 2 },
        h("span", { class: "tick", "aria-hidden": "true" }, "!"),
        h("div", {}, h("strong", {}, r.label), r.effect && h("p", {}, sentence(r.effect.replace(/^(escalated|replied): /, "")))),
        h("span", { class: "verdict" }, "Applied")))),
      trace.result && h("p", { class: `stamp ${esc ? "esc" : "rep"}`, cue: rules.length + 2 }, esc ? "Hand to a person" : "Reply"),
      rest.length > 0 && h("details", { cue: rules.length + 2 }, h("summary", {}, `See the ${plural(rest.length, "rule")} that did not fit`), h("ul", { class: "plain" }, rest.map((r) => h("li", {}, r.label)))),
    ];
  },
};

export function renderScene(key, trace) {
  const s = stageOf(trace, key), meta = STAGES.find((x) => x.key === key);
  const kids = s.skipped && !(key === "generate" && s.data?.prompt)
    ? [h("p", { class: "notice", cue: 1 }, ruledOut(s) ? "Nothing was written here. When a rule decides first, a draft would be wasted. The next step shows the rule." : `This step did not run. Reason: ${words(s.skipped)}.`)]
    : scenes[key](s.data || {}, trace).filter(Boolean);
  return h("div", { class: `scene scene-${key}` },
    h("p", { class: "did" }, summary(key, trace)),
    ...kids,
    h("p", { class: "why" }, h("strong", {}, "Why this step? "), meta.why, h("span", { class: "tech" }, `Engineers call this: ${meta.tech.charAt(0).toLowerCase() + meta.tech.slice(1)}.`,
      Number.isFinite(s.ms) && !s.skipped ? ` It took ${s.ms < 1 ? "under 1" : Math.round(s.ms).toLocaleString("en")} ms.` : "")));
}

export function hitList(list, retriever, cue) {
  if (!list.length) return h("p", { class: "notice", cue }, "Nothing matched well enough.");
  const max = Math.max(...list.map((x) => x.score), 1e-9);
  return h("ol", { class: "hits" }, list.slice(0, 5).map((x, i) => h("li", { cue: cue + i },
    h("div", { class: "hit-top" }, h("h3", {}, sourceLink(x)), h("span", { class: "area" }, titleParts(x)[1] ? `${titleParts(x)[1]} (${words(x.product_area)})` : sentence(x.product_area))),
    h("p", {}, highlight(excerpt(x.text, x.matched_terms), x.matched_terms)),
    h("p", { class: "hit-score" }, h("span", { class: "meter", "aria-hidden": "true" }, h("i", { style: { "--w": `${Math.max(2, (x.score / max) * 100)}%` } })), `Score ${(+x.score).toFixed(max < 1 ? 3 : 1)}`))));
}

// The corpus as a grid of dots, one per passage searched. A band sweeps across and the kept ones light up.
function dotField(count, hits) {
  const cv = h("canvas", { role: "img", "aria-label": `A grid of ${count} dots, with ${hits.length} lit up` });
  const lit = new Map();
  for (const x of hits) { let n = 7; for (const c of String(x.id)) n = (n * 31 + c.charCodeAt(0)) >>> 0;
    if (count) { let p = n % count; while (lit.has(p) && lit.size < count) p = (p + 1) % count; lit.set(p, x); } }
  let start = 0, raf = 0;
  const draw = (now) => {
    const w = cv.clientWidth; if (!w) return;
    const H = 132, dpr = devicePixelRatio || 1;
    const gap = Math.max(3, Math.min(26, Math.sqrt((w * H) / Math.max(count, 1))));
    const cols = Math.max(1, Math.floor(w / gap)), rows = Math.ceil(count / cols), hh = Math.max(H, rows * gap + 6);
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(hh * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(hh * dpr); cv.style.height = hh + "px"; }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, hh);
    const t = reduced() ? 1 : Math.min(1, (now - start) / 1800), edge = t * (w + 80);
    for (let i = 0; i < count; i++) {
      const x = (i % cols) * gap + gap / 2, y = Math.floor(i / cols) * gap + gap / 2 + 3;
      const near = t < 1 && x < edge && edge - x < 80;
      g.fillStyle = near ? "#FFFFFF" : x < edge ? "#5F6BB8" : "#3A4590";
      g.beginPath(); g.arc(x, y, Math.min(4, Math.max(1, gap * 0.26)), 0, 7); g.fill();
    }
    for (const i of lit.keys()) {
      const x = Math.min(w - 6, Math.max(6, (i % cols) * gap + gap / 2)), y = Math.max(6, Math.floor(i / cols) * gap + gap / 2 + 3);
      if (x > edge) continue;
      const k = Math.min(1, (edge - x) / 120);
      g.fillStyle = "#FFE066"; g.beginPath(); g.arc(x, y, 5.5 + 5 * (1 - k), 0, 7); g.fill();
    }
    if (t < 1) raf = requestAnimationFrame(draw);
  };
  cv.addEventListener("reveal", () => { cancelAnimationFrame(raf); start = performance.now(); raf = requestAnimationFrame(draw); });
  new ResizeObserver(() => { if (start) draw(performance.now()); }).observe(cv);
  return cv;
}
