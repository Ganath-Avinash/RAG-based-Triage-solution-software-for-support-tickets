"""run_pipeline: one ticket in, one Trace out.

normalize -> safety -> route -> retrieve -> generate -> policy

The Trace records what every stage saw and did. The website draws it, the
evals score it and the command line writes it to CSV, so all three show the
same run and none of them repeats any logic.
"""

from __future__ import annotations

import time

import config
import embeddings
import generator
import llm
import policy
import router
import safety
from retriever import RETRIEVERS, retrieve
from textutil import tokenize


class RetrieverUnavailable(RuntimeError):
    """Dense or hybrid search was asked for but the embedding model can't be loaded."""


class _Stages:
    def __init__(self):
        self.items: list[dict] = []
        self._start = time.perf_counter()

    def lap(self) -> float:
        """Milliseconds since the last lap or stage."""
        now = time.perf_counter()
        ms, self._start = (now - self._start) * 1000, now
        return ms

    def add(self, name: str, data: dict, skipped: str | None = None, ms: float | None = None) -> None:
        stage = {"name": name, "ms": round(self.lap() if ms is None else ms, 2), "data": data}
        if skipped:
            stage["skipped"] = skipped
        self.items.append(stage)


def run_pipeline(
    issue: str,
    subject: str | None = "",
    company: str | None = None,
    retriever: str = "bm25",
    stop_after: str | None = None,
) -> dict:
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}")
    llm_on = llm.available()
    if retriever != "bm25" and not embeddings.available():
        raise RetrieverUnavailable(f"{retriever} search is not available: the embedding model could not be loaded")

    stages = _Stages()
    issue, subject = (issue or "").strip(), (subject or "").strip()
    raw = "\n".join(t for t in (subject, issue) if t)

    # Safety runs on the raw text first, because the search query must be built
    # from the cleaned text. The trace keeps the reading order of the contract.
    report = safety.check(raw)
    safety_ms = stages.lap()
    query, translated = report.clean_text, False
    if report.language != "English" and llm_on and stop_after != "retrieve" and query:
        try:
            query, translated = llm.to_english(query), True
        except llm.LLMUnavailable:
            pass  # search the original words instead
    stages.add("normalize", {"query": query, "tokens": tokenize(query), "translated": translated})
    stages.add("safety", {"checks": report.checks}, ms=safety_ms)

    routed = router.route(report.clean_text, company)
    key = routed["key"]
    name = router.DISPLAY.get(key)
    stages.add("route", {"company": name, "method": routed["method"], "scores": routed["scores"]})

    found = retrieve(query, key, retriever, subject=subject)
    final = found["lists"]["fused" if retriever == "hybrid" else retriever]
    stages.add("retrieve", {"retriever": retriever, **found})

    ticket = {"issue": issue, "subject": subject, "company": name if routed["method"] == "given" else None}
    trace = {"mode": "llm" if llm_on else "offline", "ticket": ticket, "stages": stages.items, "result": None}
    if stop_after == "retrieve":
        stages.add("generate", {}, skipped="search only")
        stages.add("policy", {"rules": []}, skipped="search only")
        return trace

    case = policy.make_case(
        text=query, company=key, injection=report.injection, harmful=report.harmful, language=report.language,
        confidence=found["confidence"], similarity=found["similarity"], llm=llm_on,
    )
    rule = policy.decide(policy.BEFORE, case)
    if llm_on and (rule is None or rule.id not in ("harmful", "only_injection", "courtesy")):
        # Without a company the hits come from all three help centers and hint at nothing.
        titles = list(dict.fromkeys(h["title"] for h in final[: generator.CONTEXT_CHUNKS])) if key else []
        try:
            read = llm.sort_ticket(generator.clean_tags(report.clean_text), name, titles)
        except llm.LLMUnavailable as e:
            stages.items[2]["data"]["situation_error"] = str(e)  # the wording rules decide instead
        else:
            case.situation, case.staff_must_act = read["situation"], read["next_step_by"] == "our staff"
            stages.items[2]["data"].update(situation=read["situation"], next_step_by=read["next_step_by"], situation_why=read["why"])
            if case.situation == "question" and case.staff_must_act and key:
                case.situation = "case_work"  # the two answers disagree, so the careful one counts
            rule = policy.decide(policy.BEFORE, case)
    if rule is None and not final:
        rule = next(r for r in policy.BEFORE if r.id == "low_confidence")
    context = final[: generator.CONTEXT_CHUNKS]
    draft = None

    if rule:
        stages.add("generate", {}, skipped=f'the rule "{rule.label}" already decided')
    else:
        prompt = generator.build_prompt(report.clean_text, name or "unknown", context, report.language)
        data = {"model": None, "prompt": f"{generator.SYSTEM}\n\n{prompt}", "context_ids": [h["id"] for h in context], "raw": {}}
        if llm_on:
            try:
                draft = generator.write_with_llm(prompt, context, report.clean_text)
                data.update(model=config.provider().model, raw=draft)
            except llm.LLMUnavailable as e:
                data["error"] = str(e)
                trace["mode"] = "offline"  # never label a quoted article as a model answer
        if draft:
            case.draft, case.prompt = draft, prompt
            rule = policy.decide(policy.AFTER, case)
            stages.add("generate", data)
        else:
            stages.add("generate", data, skipped=data.get("error") or "no AI model connected: the best article is quoted instead")

    trace["result"] = _result(rule, case, draft, final, trace["mode"])
    stages.add("policy", {"rules": policy.rule_report(case, used_model=draft is not None)})
    return trace


def _result(rule: policy.Rule | None, case: policy.Case, draft: dict | None, hits: list[dict], mode: str) -> dict:
    top = hits[0] if hits else None
    by_id = {h["id"]: h for h in hits}
    escalated = rule is not None and rule.status == "escalated"

    if rule and rule.reply:
        # No article is involved, so there is no product area to name.
        return {"status": rule.status, "product_area": "", "response": rule.reply, "justification": rule.reason,
                "request_type": rule.request_type, "cited_ids": []}

    if draft and not escalated:
        cited = draft["cited_ids"]
        response, why, kind = draft["response"], draft["justification"], draft["request_type"]
    else:
        cited = [top["id"]] if top and case.company else []
        kind = (rule and rule.request_type) or (draft and draft["request_type"]) or policy.guess_request_type(case)
        if escalated:
            useful = top if case.company and rule.id not in ("vague", "low_confidence") else None
            response, why = generator.handover(useful), rule.reason
            if draft and rule.id == "model_escalates":
                response, why = draft["response"], draft["justification"]
            cited = [useful["id"]] if useful else []
        else:
            response = generator.quote_article(top)
            why = (f'Answered by quoting the best match, "{top["title"]}", which contains '
                   f"{case.confidence:.0%} of the ticket's search terms by weight. No model was used.")

    if case.injection:
        why += " Text that tried to control the agent was removed."
    source = by_id.get(cited[0]) if cited else (top if case.company else None)
    return {"status": "escalated" if escalated else "replied", "product_area": source["product_area"] if source else "",
            "response": response, "justification": why, "request_type": kind, "cited_ids": cited}
