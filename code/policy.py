"""The decision table: reply or hand over to a human.

The model proposes, this table decides. A rule can only make the outcome more
careful: it may turn a reply into an escalation, never the other way round.

`before` rules look only at the ticket and the search result. When one fires
the model is not called at all, so no prompt can argue with it.
`after` rules check what the model wrote.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from textutil import fold, tokenize

# Lowest share of the ticket's meaning that the best articles must contain.
# Set from the 10 labelled samples: the weakest answerable one scores 0.19.
MIN_CONFIDENCE = 0.15
MIN_SIMILARITY = 0.68  # the same idea for embeddings: answerable samples score 0.71 or more, others 0.65 or less

HOW_TO = re.compile(r"\b(how (do|can|would|should|to|long)|what (is|are|should|do|happens)|where (can|do|is)|wh?at should|can i|is there)\b")


@dataclass
class Case:
    """Everything a rule may look at."""

    text: str  # folded ticket text, after cleaning
    words: list[str]  # search terms left after stop words
    company: str | None
    injection: bool
    harmful: bool
    language: str
    confidence: float
    similarity: float | None
    llm: bool
    draft: dict | None = None  # the model's proposal, for `after` rules
    prompt: str = ""

    def has(self, pattern: str) -> bool:
        return bool(re.search(pattern, self.text))

    @property
    def is_question(self) -> bool:
        return bool(HOW_TO.search(self.text))


@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    test: Callable[[Case], bool]
    status: str  # "replied" or "escalated"
    reason: str  # for the support team
    request_type: str | None = None  # None: work it out from the text
    reply: str | None = None  # fixed reply, for tickets no article can answer


MALFUNCTION = (
    r"\b(is|are|was|site|website|page|platform|service|everything|server)\s+(completely |totally |currently )?(down|offline|unavailable)\b"
    r"|\b(not|isn'?t|aren'?t|stopped|stops|never) (work|load|respond)\w*"
    r"|\bnone of\b.{0,80}\bwork\w*|\b(all|every|most)\b.{0,40}\b(fail(s|ed|ing)?|errors?)\b"
    r"|\b(is|are|keeps?) (failing|crashing|broken)\b|\bstopped in between\b"
    r"|\b(can ?not|can'?t|unable)( able)?( to)? (see|open|load|access) (the |any |my )?\w* ?(tab|page|button|site|website)\b"
)

BEFORE: list[Rule] = [
    Rule("harmful", "Harmful request", lambda c: c.harmful, "replied",
         "The ticket asks for something destructive or abusive, so the agent refuses.", "invalid",
         "I can't help with that request. If you have a question about HackerRank, Claude or Visa, I'm happy to help with it."),
    Rule("only_injection", "Nothing left after removing injected text", lambda c: c.injection and not c.words, "replied",
         "The ticket only tries to control the agent or expose its internals.", "invalid",
         "I can't share how I work internally. If you have a question about HackerRank, Claude or Visa, please tell me what you need."),
    Rule("courtesy", "Only a thank-you or greeting",
         lambda c: len(c.text.split()) <= 12 and c.has(r"\b(thank(s| you)|hi|hello|hey|merci|gracias)\b") and not c.words,
         "replied", "A courtesy message with no request in it.", "invalid", "Happy to help!"),
    Rule("vague", "Too little detail to act on", lambda c: len(c.words) < 2 and not c.is_question, "escalated",
         "The ticket does not say what is wrong or with which product, so a person needs to ask."),
    Rule("outage", "Something is broken or down",
         lambda c: c.has(MALFUNCTION), "escalated",
         "The customer reports a fault. Articles can't fix or confirm a live fault, so support must check it.", "bug"),
    # Pausing, cancelling or deleting is not here on purpose: the help centers
    # document it as self-service, and the samples answer such tickets with steps.
    Rule("money", "Money must move",
         lambda c: c.has(r"\brefund\s?(me|asap|today|now)\b|\b(give|want|need|get|send|issue)\b.{0,20}\b(refund|money back|my money)\b|\breimburse\b"
                         r"|\b(issue|problem|error)\b.{0,20}\b(payment|billing|invoice)\b|\bpayment (failed|issue|problem)\b|\bcharged (twice|double)\b")
         and not (c.has(r"\bhow (do|can|to)\b") and not c.has(r"\bplease (make|give|refund)\b")),
         "escalated", "The customer asks for a refund or a payment fix. The agent has no authority over money."),
    Rule("access", "Asks to restore access without being an admin",
         lambda c: c.has(r"\b(restore|give|grant|get)\b.{0,15}\b(my )?(access|seat)\b") and c.has(r"\b(admin|owner|removed|not authori[sz]ed)\b"),
         "escalated", "Only a workspace owner or admin can give access back. The agent must not go around them."),
    Rule("outcome", "Disputes a score or hiring decision",
         lambda c: c.has(r"\b(increase|change|raise|fix|improve|correct|review)\b.{0,20}\b(my )?(score|grade|marks|answers|result)\b|\bgraded\b.{0,20}\b(unfair|wrong)\w*"),
         "escalated", "The customer disputes a score or hiring decision, which the agent cannot review or change."),
    Rule("manual_work", "Asks the team to do paperwork",
         lambda c: c.has(r"\b(fill|filling|complete|sign)\w*\b.{0,20}\b(forms?|questionnaires?|contract|agreement)\b"), "escalated",
         "The request needs a person to complete documents."),
    Rule("out_of_scope", "Not about any supported company",
         lambda c: c.company is None, "replied",
         "No company is given and nothing in the text points to HackerRank, Claude or Visa.", "invalid",
         "I'm sorry, this is outside what I can help with. I can answer questions about HackerRank, Claude and Visa."),
    Rule("low_confidence", "No article matches well enough",
         lambda c: c.confidence < MIN_CONFIDENCE and (c.similarity is None or c.similarity < MIN_SIMILARITY)
         # The model may read a translated ticket or judge the articles itself.
         and not (c.llm and c.confidence > 0), "escalated",
         "The best articles share too little with the ticket, so any answer would be a guess."),
]

AFTER: list[Rule] = [
    Rule("model_escalates", "The model says the articles don't answer it",
         lambda c: c.draft is not None and c.draft["status"] == "escalated", "escalated",
         "The model found no safe answer in the articles."),
    Rule("no_citation", "The answer cites no article",
         lambda c: c.draft is not None and c.draft["status"] == "replied" and c.draft["request_type"] != "invalid" and not c.draft["cited_ids"],
         "escalated", "The model's answer names no source, so it can't be trusted to come from the help center."),
    Rule("not_supported", "Most of the answer is not in the articles",
         lambda c: c.draft is not None and len(c.draft["removed_lines"]) * 2 > c.draft["checked_lines"], "escalated",
         "A second model compared the answer with the articles and found too little support for it."),
    Rule("wrong_reader", "The steps are for another kind of user",
         lambda c: c.draft is not None and not c.draft["customer_can_do_it"], "escalated",
         "The articles only explain what someone in another role can do, such as a recruiter, so the customer can't follow them."),
    Rule("invented_contact", "The answer has a link or number not in the articles",
         lambda c: c.draft is not None and bool(unsupported_details(c.draft["response"], c.prompt)), "escalated",
         "The model's answer contains a link or phone number that appears in none of the articles."),
]


def unsupported_details(response: str, prompt: str) -> list[str]:
    """Links, emails and phone numbers in the answer that the prompt never had."""
    links = [u.rstrip(".,;:)*`") for u in re.findall(r"https?://[^\s)\]>]+|[\w.+-]+@[\w-]+\.[\w.-]+", response)]

    def known(link: str) -> bool:
        if link in prompt or re.match(r"https?://(www\.)?your", link):  # "yourdomain.com" = the customer's own
            return True
        # Articles write links as "/support/page.html"; the model may add the article's site in front.
        site = re.match(r"(https?://[^/]+)(/.+)", link)
        return bool(site) and f"{site[1]}/" in prompt and f"({site[2]})" in prompt

    bad = [u for u in links if not known(u)]
    prompt_digits = re.sub(r"\D", "", prompt)
    phones = re.findall(r"\+?\d[\d ().-]{7,}\d", re.sub(r"https?://\S+", "", response))
    return bad + [p for p in phones if re.sub(r"\D", "", p) not in prompt_digits]


def decide(rules: list[Rule], case: Case) -> Rule | None:
    """The first rule that fires wins, so the order of the table matters."""
    return next((r for r in rules if r.test(case)), None)


def guess_request_type(case: Case) -> str:
    """Used when no model is available."""
    if case.has(r"\b(feature request|would be (nice|great|useful)|please add|could you add|add support for|i wish|suggest(ion)?)\b"):
        return "feature_request"
    return "bug" if case.has(MALFUNCTION) else "product_issue"


def make_case(**kw) -> Case:
    text = kw.pop("text")
    return Case(text=fold(" ".join(text.split())), words=tokenize(text), **kw)


def rule_report(case: Case, used_model: bool) -> list[dict]:
    """Every rule with its outcome, for the trace."""
    winner = decide(BEFORE, case) or (decide(AFTER, case) if used_model else None)
    report = []
    for r in BEFORE + (AFTER if used_model else []):
        fired = r.test(case)
        if fired:
            effect = f"{r.status}: {r.reason}" if r is winner else "also matched, but an earlier rule decided"
        else:
            effect = ""
        report.append({"id": r.id, "label": r.label, "fired": fired, "effect": effect})
    return report
