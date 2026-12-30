"""Which help center should answer this ticket?

Searching one company's articles stops a Visa "dispute" from finding a
HackerRank "score dispute". The company column decides when it is filled in.
Otherwise words in the ticket vote, and no votes means "unknown", not a guess.
"""

from __future__ import annotations

import re

from textutil import fold

DISPLAY = {"hackerrank": "HackerRank", "claude": "Claude", "visa": "Visa"}
NAME_POINTS, HINT_POINTS = 5, 1
NAMES = {
    "hackerrank": r"\b(hacker ?rank|skillup)\b",
    "claude": r"\b(claude|anthropic)\b",
    "visa": r"\bvisa\b",
}
HINTS = {
    "hackerrank": r"\b(assessments?|recruiters?|candidates?|coding (test|challenge)s?|interviewers?|proctor\w*|mock interviews?|certificates?|leaderboard)\b",
    "claude": r"\b(chatbot|conversations?|prompts?|llm|artifacts?|connectors?|bedrock|mcp|tokens?|api console)\b",
    "visa": r"\b(credit cards?|debit cards?|my card|bank card|merchants?|atms?|chargebacks?|travell?er'?s che(ques|cks))\b",
}


def normalise_company(company: str | None) -> str | None:
    """"None " (with a trailing space, as in the sample CSV) means no company."""
    name = (company or "").strip().lower()
    return name if name in DISPLAY else None


def route(text: str, company: str | None) -> dict:
    given = normalise_company(company)
    if given:
        return {"key": given, "method": "given", "scores": {}}
    flat = fold(text)
    scores = {
        c: NAME_POINTS * len(set(re.findall(NAMES[c], flat))) + HINT_POINTS * len(re.findall(HINTS[c], flat)) for c in DISPLAY
    }
    first, second = sorted(scores.values(), reverse=True)[:2]
    winner = max(scores, key=scores.get) if first > second else None
    return {"key": winner, "method": "inferred", "scores": scores}
