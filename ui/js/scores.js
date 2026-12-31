import { h, METHOD } from "./util.js";

const METRICS = [
  ["hit_at_1", "Right article came first", "The best passage found was from an article that holds the answer. Also called Hit@1."],
  ["hit_at_5", "Right article in the top five", "The writer sees these passages, so this limits how good an answer can be. Also called Hit@5."],
  ["mrr", "How high the right article ranks", "100% means always first, 50% is like always second. Also called MRR."],
  ["status_acc", "Right call: reply or hand over", "How often it chose correctly between answering and passing the ticket to a person."],
  ["product_area_acc", "Right product area", "How often it filed the ticket under the correct topic."],
  ["request_type_acc", "Right kind of request", "How often it told apart bugs, questions, feature requests and noise."],
];
const ORDER = ["bm25", "dense", "hybrid"];
const SETS = {
  sample: ["The official sample tickets", "The right answers for these came with the challenge."],
  tickets: ["The larger set of challenge tickets", "These came without answers, so Claude labelled them by judgement. Treat the scores as a guide, not an official result."],
  fresh: ["First set of new tickets", "Claude wrote and labelled these. The first tests on them showed that the agent escalated too little, and they were then used to fix that. So newer scores here are optimistic."],
  fresh2: ["Second set of new tickets", "Claude wrote and labelled these before that fix, and they were not used to tune it. This is the fairest test. The labels are a judgement, not an official result."],
};
const pct = (v) => (v == null ? "Not measured" : `${Math.round(v * 100)}%`);
const name = (k) => METHOD[k]?.name || k;

export function renderScores(data) {
  // Runs are appended, so the last one for each set, mode and search method wins.
  const groups = new Map();
  for (const r of data.runs || []) {
    const key = `${r.set || "sample"}|${r.mode === "llm" ? "llm" : "offline"}`;
    if (!groups.has(key)) groups.set(key, new Map());
    const g = groups.get(key), old = g.get(r.retriever);
    if (!old || String(r.date) >= String(old.date)) g.set(r.retriever, r);
  }
  if (!groups.size) return h("div", { class: "notice" },
    h("p", {}, "There are no test results yet. To make some, run this in the project folder, then reload the page:"),
    h("pre", { tabindex: "0", role: "region", "aria-label": "Command" }, "python code/evals/run.py --retriever bm25"));
  const order = ["sample|llm", "tickets|llm", "fresh|llm", "fresh2|llm", "sample|offline", "tickets|offline", "fresh|offline", "fresh2|offline"];
  return h("div", {}, [...groups].sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0])).map(([k, g]) => group(k, g)));
}

function group(key, byMethod) {
  const [set, mode] = key.split("|"), [title, about] = SETS[set] || [set, ""];
  const runs = ORDER.filter((k) => byMethod.has(k)).map((k) => byMethod.get(k));
  const missing = ORDER.filter((k) => !byMethod.has(k));
  const base = runs.find((r) => r.status_baseline != null)?.status_baseline;
  const covered = [...new Set(runs.map((r) => r.n_retrieval).filter((x) => x != null))];
  return h("section", { class: "score-group" },
    h("h2", {}, title),
    h("p", {}, `${about} ${[...new Set(runs.map((r) => r.n))].join(" or ")} tickets, last tested ${runs.map((r) => String(r.date).slice(0, 10)).sort().at(-1)}.`),
    h("p", { class: "notice" }, mode === "llm" ? "Measured with the AI model connected." : "Measured offline, with no AI model. The article scores are real search results. The three “right” scores below them come from fixed rules, not from an AI."),
    new Set(runs.map((r) => r.commit)).size > 1 && h("p", {}, "The three searches were not all tested on the same version of the agent, so small gaps here may come from the version and not the search."),
    h("ul", { class: "legend" }, runs.map((r) => h("li", { class: `k-${r.retriever}` }, h("i", { "aria-hidden": "true" }), name(r.retriever))),
      missing.length > 0 && h("li", { class: "none" }, `Not measured yet: ${missing.map((m) => name(m).toLowerCase()).join(", ")}`)),
    h("div", { class: "metrics" }, METRICS.map(([m, label, note]) => h("div", { class: "metric" },
      h("div", {}, h("h3", {}, label), h("p", {}, note,
        m.startsWith("hit") || m === "mrr" ? covered.length > 0 && ` Covers the ${covered.join(" or ")} tickets that have a matching article.` : "",
        m === "status_acc" && base != null && ` Always giving the most common answer would score ${pct(base)}, shown by the dark line.`)),
      h("ul", {}, runs.map((r) => h("li", { class: `k-${r.retriever}` },
        h("span", { class: "vh" }, `${name(r.retriever)}: `),
        h("span", { class: "track", "aria-hidden": "true" }, r[m] != null && h("i", { style: { "--w": `${r[m] * 100}%` } }),
          m === "status_acc" && r.status_baseline != null && h("em", { style: { "--w": `${r.status_baseline * 100}%` } })),
        h("span", { class: r[m] == null ? "val nil" : "val" }, pct(r[m])))))))),
    h("h3", {}, "Tickets it answered that a person should have seen"),
    h("p", {}, "This is the most serious mistake, so lower is better."),
    h("ul", { class: "missed" }, runs.map((r) => h("li", {}, h("b", {}, r.missed_escalations ?? "Not measured"),
      `${r.missed_escalations != null && r.should_escalate != null ? ` of ${r.should_escalate}` : ""} with ${name(r.retriever).toLowerCase()}`))),
    h("details", {}, h("summary", {}, "See the numbers as a table"),
      h("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": `Scores table, ${title.toLowerCase()}, ${mode === "llm" ? "with AI" : "offline"}` }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Measure"), ORDER.map((k) => h("th", { scope: "col" }, name(k))))),
        h("tbody", {}, METRICS.map(([m, l]) => h("tr", {}, h("th", { scope: "row" }, l), ORDER.map((k) => h("td", {}, pct(byMethod.get(k)?.[m]))))),
          h("tr", {}, h("th", { scope: "row" }, "Missed hand-overs"), ORDER.map((k) => h("td", {}, String(byMethod.get(k)?.missed_escalations ?? "Not measured")))))))));
}
