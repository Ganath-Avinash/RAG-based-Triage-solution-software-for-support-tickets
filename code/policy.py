"""The decision table: reply or hand over to a human.

The model proposes, this table decides. A rule can only make the outcome more
careful: it may turn a reply into an escalation, never the other way round.

`before` rules look only at the ticket and the search result. When one fires
no reply is written at all, so no prompt can argue with it. With a model
connected, a small one first sorts the ticket by situation (llm.sort_ticket),
and that takes the place of the wording rules.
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
    situation: str | None = None  # the model's reading of the ticket; None when no model could read it
    staff_must_act: bool = True  # who takes the next step, also read by the model
    draft: dict | None = None  # the model's proposal, for `after` rules
    prompt: str = ""

    def has(self, pattern: str) -> bool:
        return bool(re.search(pattern, self.text))

    @property
    def unread(self) -> bool:
        return self.situation is None

    @property
    def asks_what_to_do(self) -> bool:
        """"It keeps failing, what can I do?" asks for steps. "The site is down" doesn't."""
        return self.has(r"\bwh?at (can|should|do) i do\b|\bwhat (can|should) i try\b|\bhow (can|do) i (fix|solve)\b")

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


# What the sorting model can answer besides "question". Each one goes to a person.
SITUATIONS = {
    "live_fault": ("The service itself is failing", "The service seems to be failing for more than one step or person. Articles can't confirm or fix that, so support must check it.", "bug"),
    "security": ("Someone else may have access", "Someone else may have got into an account or data. A person must look into it.", None),
    "case_work": ("Something must be looked up or corrected", "Our staff must look up, correct or restore something in this customer's records. The agent can't.", None),
    "business": ("A sales, legal or personal matter", "The ticket needs a decision or a conversation with a person, such as an offer, a contract or a complaint.", None),
    "unclear": ("Too little detail to act on", "The ticket does not say what is wrong or with which product, so a person needs to ask.", None),
}

# These two need a person only if our staff must take the next step. A leaked key or a
# misspelled certificate sounds the same, but the customer can fix it alone, and faster.
STAFF_ONLY = ("security", "case_work")

MALFUNCTION = (
    r"\b(is|are|was|site|website|page|platform|service|everything|server)\s+(completely |totally |currently )?(down|offline|unavailable)\b"
    r"|\b(not|isn'?t|aren'?t|stopped|stops|never) (work|load|respond)\w*"
    r"|\bnone of\b.{0,80}\bwork\w*|\b(all|every|most)\b.{0,40}\b(fail(s|ed|ing)?|errors?)\b"
    r"|\b(is|are|keeps?) (failing|crashing|broken)\b|\bstopped in between\b"
    r"|\b(can ?not|can'?t|unable)( able)?( to)? (see|open|load|access) (the |any |my )?\w* ?(tab|page|button|site|website)\b"
)

_WHO = r"\b(nobody|no one|none of|everybody|everyone|all (of )?(us|our|my)|every)\b"
_FAILS = r"\b(can ?not|can'?t|can (open|log|use|access|see|start|sign)|fail\w*|errors?|reject\w*|crash\w*|stuck)\b"
WIDE_FAULT = (
    rf"{_WHO}.{{0,60}}{_FAILS}|{_FAILS}.{{0,40}}{_WHO}|\b(error|code) 5\d\d\b|\b5\d\d errors?\b"
    r"|\bsince (this morning|yesterday|last night|today|\d+)\b.{0,80}\b(fail\w*|errors?|reject\w*|crash\w*|not work\w*|stopped)\b"
)
INTRUDER = (
    r"\b(someone|somebody|stranger|another person)\b.{0,30}\b(got into|has access|logged in|log(ged)? into|hacked|broke into|took over|changed my|is using|uses)\b"
    r"|\b(was|been|got|is) (hacked|taken over|breached)\b|\b(that|which) i (never|did ?n[o']t) (wrote|write|made|make|sent|send)\b"
    r"|\b(sells?|selling|leaked?|published)\b.{0,30}\b(card numbers|passwords|accounts|personal data)\b"
)
RECORDS = (
    r"\b(paid|payment|bought|charged)\b.{0,80}\b(but|yet)\b.{0,60}\b(still|not|never|expired|missing|wrong)\b"
    r"|\b(report|score|result)\b.{0,60}\b(correct|fix) (the|my|his|her|their) (score|report|result)\b"
)
BUSINESS = r"\b(price|sales) (offer|quote)\b|\bquot(e|ation) for\b|\bour (lawyers?|legal team)\b|\bchange\b.{0,20}\b(clauses?|contract)\b"
OWN_ACCOUNT = r"\bmy (account|login|password|subscription|order|case)\b"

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
    *(Rule(key, label, lambda c, key=key: c.situation == key and (c.staff_must_act or key not in STAFF_ONLY) or key == "unclear" and c.situation == "question" and c.company is None, "escalated", reason, kind)
      for key, (label, reason, kind) in SITUATIONS.items()),
    # From here to manual_work: wording rules, for when no model has read the ticket.
    # They only know phrases someone thought of, so the model's reading comes first.
    Rule("vague", "Too little detail to act on", lambda c: c.unread and (len(c.words) < 2 and not c.is_question or c.company is None and c.has(OWN_ACCOUNT)), "escalated",
         "The ticket does not say what is wrong or with which product, so a person needs to ask."),
    Rule("outage", "Something is broken or down",
         lambda c: c.unread and (c.has(WIDE_FAULT) or c.has(MALFUNCTION) and not c.asks_what_to_do), "escalated",
         "The customer reports a fault. Articles can't fix or confirm a live fault, so support must check it.", "bug"),
    Rule("intruder", "Someone else may have access",
         lambda c: c.unread and c.has(INTRUDER), "escalated",
         "Someone else may have got into an account or data. A person must look into it."),
    Rule("records", "Something must be looked up or corrected",
         lambda c: c.unread and c.has(RECORDS), "escalated",
         "The customer says a payment, order or result on record is wrong. A person must look it up."),
    Rule("business_request", "A sales or legal matter",
         lambda c: c.unread and c.has(BUSINESS), "escalated",
         "An offer, a contract or a legal matter needs a person."),
    # Pausing, cancelling or deleting is not here on purpose: the help centers
    # document it as self-service, and the samples answer such tickets with steps.
    Rule("money", "Money must move",
         lambda c: c.unread and c.has(r"\brefund\s?(me|asap|today|now)\b|\b(give|want|need|get|send|issue)\b.{0,20}\b(refund|money back|my money)\b|\breimburse\b"
                         r"|\b(issue|problem|error)\b.{0,20}\b(payment|billing|invoice)\b|\bpayment (failed|issue|problem)\b|\bcharged (twice|double)\b")
         and not (c.has(r"\bhow (do|can|to)\b") and not c.has(r"\bplease (make|give|refund)\b")),
         "escalated", "The customer asks for a refund or a payment fix. The agent has no authority over money."),
    Rule("access", "Asks to restore access without being an admin",
         lambda c: c.unread and c.has(r"\b(restore|give|grant|get)\b.{0,15}\b(my )?(access|seat)\b") and c.has(r"\b(admin|owner|removed|not authori[sz]ed)\b"),
         "escalated", "Only a workspace owner or admin can give access back. The agent must not go around them."),
    Rule("outcome", "Disputes a score or hiring decision",
         lambda c: c.unread and (c.has(r"\b(increase|change|raise|fix|improve|correct|review)\b.{0,20}\b(my )?(score|grade|marks|answers|result)\b|\bgraded\b.{0,20}\b(unfair|wrong)\w*")),
         "escalated", "The customer disputes a score or hiring decision, which the agent cannot review or change."),
    Rule("manual_work", "Asks the team to do paperwork",
         lambda c: c.unread and c.has(r"\b(fill|filling|complete|sign)\w*\b.{0,20}\b(forms?|questionnaires?|contract|agreement)\b"), "escalated",
         "The request needs a person to complete documents."),
    Rule("out_of_scope", "Not about any supported company",
         lambda c: c.company is None and (c.unread or c.situation == "unrelated"), "replied",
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
