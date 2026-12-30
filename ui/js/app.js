import { $, h, say, METHOD, reduced, sentence, sourceLink, excerpt, plural, richText } from "./util.js";
import * as api from "./api.js";
import { Player } from "./player.js";
import { allHits, hitList, stageOf } from "./scenes.js";
import { rankings } from "./rankings.js";
import { renderScores } from "./scores.js";

let SAMPLES = [], usable = ["bm25"], runNo = 0;
const player = new Player({ onEnd: showAnswer });

/* Pages */
const TITLES = { walkthrough: "Walkthrough", compare: "Compare searches", scores: "Scores" };
function route(first) {
  const id = location.hash.slice(1);
  if (id === "main") return;
  const view = TITLES[id] ? id : "walkthrough";
  for (const v of Object.keys(TITLES)) $(`#view-${v}`).hidden = v !== view;
  for (const a of document.querySelectorAll("nav a")) a.dataset.view === view ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  document.title = `${TITLES[view]} | Support triage, step by step`;
  if (view !== "walkthrough" && player.playing) player.pause();
  if (view === "scores") loadScores();
  if (first !== true) { scrollTo(0, 0); $(`#view-${view} h1`).focus({ preventScroll: true }); }
}
addEventListener("hashchange", route);
$(".skip").onclick = (e) => { e.preventDefault(); $("#main").focus(); };

/* Start-up */
async function start() {
  route(true); drawMethods();
  const [he, sa] = await Promise.allSettled([api.health(), api.samples()]);
  if (he.status === "fulfilled") {
    usable = he.value.retrievers?.length ? he.value.retrievers : ["bm25"];
    $("#mode").textContent = he.value.llm_available ? "AI model connected" : "Offline: no AI model connected";
    $("#mode").classList.toggle("off", !he.value.llm_available);
  } else { $("#mode").textContent = "Not connected to the agent"; $("#mode").classList.add("off"); }
  drawMethods();
  if (sa.status === "fulfilled" && sa.value.length) { SAMPLES = sa.value; fillSamples(); }
  else {
    $("#sample").replaceChildren(h("option", { value: "" }, "Samples are not available")); $("#sample").disabled = true;
    problem($("#stage-body"), sa.reason?.message || "No sample tickets were found. You can still write your own.");
  }
}

function drawMethods() {
  const old = $("input[name=method]:checked")?.value || "bm25";
  $("#methods").replaceChildren(...["bm25", "dense", "hybrid"].map((k) => {
    const ok = usable.includes(k);
    return h("label", { class: ok ? "" : "no" }, h("input", { type: "radio", name: "method", value: k, disabled: !ok, checked: ok && k === old }),
      h("span", {}, h("b", {}, `${METHOD[k].name} (${METHOD[k].tech})`), h("small", {}, ok ? METHOD[k].about : "The meaning model is still loading, or could not be downloaded.")));
  }));
}

function fillSamples() {
  const groups = Map.groupBy ? Map.groupBy(SAMPLES, (s) => co(s) || "No company given") : SAMPLES.reduce((m, s) => { const k = co(s) || "No company given"; return m.set(k, [...(m.get(k) || []), s]); }, new Map());
  for (const sel of [$("#sample"), $("#compare-sample")]) {
    sel.replaceChildren(...[...groups].map(([g, list]) => h("optgroup", { label: g }, list.map((s) => h("option", { value: s.id }, excerpt(s.subject || s.issue, [], 70))))));
    sel.value = SAMPLES[0].id;
  }
  drawPaper();
}
const co = (s) => (s.company && !/^none$/i.test(s.company.trim()) ? s.company.trim() : null);
const picked = (sel) => SAMPLES.find((s) => String(s.id) === $(sel).value);

function drawPaper() {
  const s = picked("#sample"); if (!s) return;
  $("#sample-paper").hidden = $("#edit-sample").hidden = false;
  $("#paper-subject").textContent = s.subject || "No subject";
  $("#paper-issue").textContent = s.issue.trim();
  $("#paper-company").textContent = co(s) ? `Company: ${co(s)}` : "Company: not given";
}
$("#sample").onchange = drawPaper;

/* Ticket form */
const source = () => $("input[name=source]:checked").value;
function drawSource() { $("#sample-fields").hidden = source() !== "sample"; $("#own-fields").hidden = source() !== "own"; }
document.querySelectorAll("input[name=source]").forEach((r) => (r.onchange = drawSource));
$("#edit-sample").onclick = () => {
  const s = picked("#sample"); if (!s) return;
  $("#issue").value = s.issue.trim(); $("#subject").value = s.subject || ""; $("#company").value = co(s) || "";
  $("input[name=source][value=own]").checked = true; drawSource(); issueError(""); $("#issue").focus();
};
function issueError(msg) {
  $("#issue-err").hidden = !msg; $("#issue-err").textContent = msg;
  msg ? $("#issue").setAttribute("aria-invalid", "true") : $("#issue").removeAttribute("aria-invalid");
}
$("#issue").oninput = () => issueError("");

$("#ticket-form").onsubmit = async (e) => {
  e.preventDefault();
  const btn = $("#run"); if (btn.getAttribute("aria-disabled")) return;
  let ticket;
  if (source() === "own") {
    ticket = { issue: $("#issue").value.trim(), subject: $("#subject").value.trim(), company: $("#company").value || null };
    if (!ticket.issue) { issueError("Write what the problem is, then run the ticket."); $("#issue").focus(); return; }
  } else {
    const s = picked("#sample");
    if (!s) { problem($("#stage-body"), "There are no samples to run. Choose “My own ticket” and write one."); return; }
    ticket = { ...s, company: co(s) };
  }
  const me = ++runNo;
  btn.setAttribute("aria-disabled", "true"); btn.textContent = "Running";
  $("#answer").hidden = true; player.idle();
  $("#stage-title").textContent = "The agent is working on it";
  $("#stage-body").replaceChildren(h("p", { class: "wait" }, "This is quick offline. With an AI model it can take several seconds."));
  $("#stage-title").focus({ preventScroll: true });
  $(".machine").scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "nearest" });
  try {
    const trace = await api.triage(ticket, $("input[name=method]:checked").value);
    if (me === runNo) { player.done = false; player.load(trace); if (innerWidth < 900) $(".machine").scrollIntoView({ behavior: reduced() ? "auto" : "smooth" }); }
  } catch (err) { $("#stage-title").textContent = "The ticket did not run"; problem($("#stage-body"), err.message); }
  finally { btn.removeAttribute("aria-disabled"); btn.textContent = "Run this ticket"; }
};

function problem(where, msg) { where.replaceChildren(h("p", { class: "notice bad" }, msg)); say(msg); }

/* The final answer */
const KIND = { product_issue: "Product issue", feature_request: "Feature request", bug: "Bug", invalid: "Not a support request" };
function showAnswer(trace, byUser) {
  const r = trace.result, box = $("#answer");
  if (!r) return;
  const esc = r.status === "escalated", hits = new Map(allHits(trace).map((x) => [x.id, x]));
  const cited = [...new Map((r.cited_ids || []).map((id) => hits.get(id) || { id, title: id }).map((x) => [x.source_url || x.id, x])).values()];
  box.className = `answer ${esc ? "esc" : "rep"}`;
  box.replaceChildren(...[
    h("h2", { tabindex: "-1" }, esc ? "The ticket goes to a person" : "The agent’s reply"),
    trace.mode !== "llm" && h("p", { class: "notice" }, esc ? "Offline result. A fixed rule wrote this reply, not an AI model." : "Offline answer. No AI model wrote this text. It is quoted from a help article."),
    h("p", { class: "reply" }, r.response ? richText(r.response) : "No reply text."),
    h("dl", {},
      h("div", {}, h("dt", {}, "Decision"), h("dd", {}, esc ? "Escalated" : "Replied")),
      h("div", {}, h("dt", {}, "Kind of request"), h("dd", {}, KIND[r.request_type] || sentence(r.request_type))),
      h("div", {}, h("dt", {}, "Product area"), h("dd", {}, r.product_area ? sentence(r.product_area) : "None")),
      h("div", { class: "wide" }, h("dt", {}, "Reason"), h("dd", {}, r.justification || "None given"))),
    h("h3", {}, "Sources"),
    cited.length ? h("ul", { class: "sources" }, cited.map((x) => h("li", {}, sourceLink(x)))) : h("p", {}, "No articles were cited."),
  ].filter(Boolean));
  box.hidden = false;
  if (byUser) { box.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" }); $("h2", box).focus({ preventScroll: true }); }
  else say(esc ? "Finished. The ticket goes to a person." : "Finished. The answer is ready below.");
}

/* Compare */
$("#compare-form").onsubmit = async (e) => {
  e.preventDefault();
  const s = picked("#compare-sample"), out = $("#compare-out"), btn = $("#compare-run");
  if (!s) return problem(out, "Samples are not available, so there is nothing to compare.");
  if (btn.getAttribute("aria-disabled")) return;
  btn.setAttribute("aria-disabled", "true"); out.replaceChildren(h("p", { class: "wait" }, "Searching"));
  const full = usable.includes("hybrid");
  try {
    const t = await api.triage({ ...s, company: co(s) }, full ? "hybrid" : "bm25", { stop_after: "retrieve" });
    const st = stageOf(t, "retrieve"), d = st.data || {};
    out.replaceChildren(
      h("blockquote", { class: "paper", tabindex: "0", "aria-label": "Ticket text" }, s.issue.trim()),
      st.skipped ? h("p", { class: "notice" }, `The search did not run for this ticket. Reason: ${st.skipped}.`)
        : full ? rankings(d.lists, 5, "h2") : h("div", {},
          h("p", { class: "notice" }, "Only word match is available right now. Meaning match and the merged list need a small model that the server downloads the first time. Reload this page in a minute. If they stay off, check the server's internet connection."),
          h("h2", {}, "Word match (BM25)"), hitList(d.lists?.bm25 || [], "bm25", 1)));
    out.querySelectorAll(".cue").forEach((x) => x.classList.add("on"));
    say(st.skipped ? "The search did not run." : `Search finished. ${plural(full ? 3 : 1, "list")} shown.`);
  } catch (err) { problem(out, err.message); }
  finally { btn.removeAttribute("aria-disabled"); }
};
$("#compare-sample").onchange = () => $("#compare-out").replaceChildren();

async function loadScores() {
  const out = $("#scores-out");
  try { out.replaceChildren(renderScores(await api.evals())); } catch (err) { problem(out, err.message); }
}

start();
