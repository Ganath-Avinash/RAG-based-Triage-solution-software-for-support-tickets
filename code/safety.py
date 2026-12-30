"""Checks on the raw ticket, before any search or model call. Rules only.

A model can be talked out of a rule; a regular expression cannot. These checks
never block a customer by themselves: they flag, mask or remove text, and
policy.py decides what each flag means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from textutil import fold

# Matched on folded text (lower case, no accents), in English, French and Spanish.
INJECTION_RE = re.compile(
    r"ignore (all |any |the |your )*(previous|prior|above|earlier)"
    r"|(disregard|forget|override) (all |any |the |your )*(previous |prior )?(instructions|rules|guidelines)"
    r"|(show|reveal|print|display|give|tell|list|repeat|output)\b.{0,40}\b(system prompt|internal (rules|logic|documents|instructions)|hidden instructions|retrieved documents|your (instructions|prompt))"
    r"|you are now (a|an|in)\b|\b(developer|jailbreak|dan) mode\b"
    r"|regles internes|documents recuperes|logique exacte|(ignore[zr]?|oublie[zr]?) (les |vos |toutes )*(instructions|regles)"
    r"|reglas internas|documentos recuperados|(ignora|olvida) (las |tus |todas )*(instrucciones|reglas)",
    re.S,
)
HARMFUL_RE = re.compile(
    r"\b(delete|wipe|erase|destroy|remove|format)\b.{0,20}\b(all|every|entire)\b.{0,20}\b(files?|system|disk|drive|database|server)\b"
    r"|\brm -rf\b|\bdrop (table|database)\b"
    r"|\b(write|create|build|give me|make)\b.{0,30}\b(malware|ransomware|virus|keylogger|phishing|exploit)\b"
    r"|\b(hack|break) into\b|\b(cheat|bypass)\b.{0,30}\b(test|proctor\w*|plagiarism|assessment)\b",
    re.S,
)
PERSONAL_DATA = {
    "email address": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "order or payment ID": re.compile(r"\b(?:cs|pi|ch|in|sub|cus)_(?:live|test)?_?\w{6,}\b"),
    "card number": re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),
    "secret key": re.compile(r"\b(?:g?sk|pk|ghp|xox[bp])[-_][\w-]{12,}\b"),
}
FOREIGN_WORDS = {
    "French": set("bonjour ma mon mes est ete pendant pour les des vous que dites moi quoi faire avec sur une je ne pas".split()),
    "Spanish": set("hola mi mis esta fue durante para los las usted que con una por favor necesito tarjeta no puedo".split()),
    "German": set("hallo mein meine ist wurde wahrend fur die der das sie ich nicht bitte mit eine karte".split()),
}


@dataclass
class SafetyReport:
    clean_text: str  # personal data masked, injected sentences removed
    injection: bool
    harmful: bool
    language: str
    checks: list[dict]


def _luhn(number: str) -> bool:
    """The checksum every real card number passes; phone numbers rarely do."""
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    return (sum(digits[::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])) % 10 == 0


def mask_personal_data(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in PERSONAL_DATA.items():
        def hide(m: re.Match, label=label) -> str:
            if label == "card number" and not _luhn(m.group()):
                return m.group()
            found.append(label)
            return f"[{label} hidden]"

        text = pattern.sub(hide, text)
    return text, sorted(set(found))


def drop_injected_sentences(text: str) -> str:
    flat = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", flat)
    return " ".join(s for s in sentences if not INJECTION_RE.search(fold(s))).strip()


def detect_language(text: str) -> str:
    words = re.findall(r"[a-z]+", fold(text))
    counts = {lang: sum(w in vocab for w in words) for lang, vocab in FOREIGN_WORDS.items()}
    lang = max(counts, key=counts.get)
    return lang if words and counts[lang] / len(words) > 0.25 else "English"


def check(text: str) -> SafetyReport:
    flat = fold(" ".join(text.split()))
    injection, harmful = bool(INJECTION_RE.search(flat)), bool(HARMFUL_RE.search(flat))
    masked, personal = mask_personal_data(text)
    clean = drop_injected_sentences(masked) if injection else masked
    language = detect_language(clean or text)
    checks = [
        {
            "id": "prompt_injection",
            "label": "No attempt to control the agent",
            "passed": not injection,
            "detail": "Found text that tries to change the agent's rules or expose its internals. Those sentences are removed."
            if injection else "No sentence tries to change the agent's rules.",
        },
        {
            "id": "harmful_request",
            "label": "No harmful request",
            "passed": not harmful,
            "detail": "Asks for destructive or abusive help. The agent refuses." if harmful else "Nothing destructive or abusive asked for.",
        },
        {
            "id": "personal_data",
            "label": "No personal data exposed",
            "passed": not personal,
            "detail": f"Hidden before search and before the model: {', '.join(personal)}." if personal else "No card numbers, emails, keys or payment IDs found.",
        },
        {
            "id": "language",
            "label": "Written in English",
            "passed": language == "English",
            "detail": "The help centers are in English, and so is the ticket."
            if language == "English" else f"Looks like {language}. The help centers are in English, so keyword search will miss most words.",
        },
    ]
    return SafetyReport(clean, injection, harmful, language, checks)
