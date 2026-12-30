"""Turning text into search terms. Shared by indexing and querying.

Both sides must use the same function: a word indexed as "invit" can only be
found if the query's "invited" also becomes "invit".
"""

from __future__ import annotations

import re
import unicodedata

WORD_RE = re.compile(r"[a-z0-9]+")

# Words that carry no search meaning, including support-ticket filler such as
# "please", "help" and "urgent", which would otherwise match random articles.
STOPWORDS = frozenset(
    """a about after all also am an and any are as asap at be because been being but by can cannot could
    did do does doing dont due each else etc for from further get give go got had has have having he hello her here
    hey hi him his how however i if im in into is isnt it its just kindly let ll me more most my need no not
    now of off ok on one only or other our out over please re really s same she should so some such t than
    thank thanks that the their them then there these they this those through to too under until up urgent
    urgently us ve very want wanted was we were what when where which while who why will with would you your
    help helped helpful helping hope regards sir madam dear issue problem question""".split()
)


def fold(text: str) -> str:
    """Lower-case and strip accents, so "bloquée" and "bloquee" are one word."""
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c))


def stem(word: str) -> str:
    """Cut common English endings so invite/invites/invited/inviting match.

    Deliberately small: about ten lines that can be explained, instead of a
    stemming library. It makes a few odd stems, which is harmless because
    documents and queries get the same ones.
    """
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for end in ("ing", "ed"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            word = word[: -len(end)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls":
                word = word[:-1]  # stopped -> stopp -> stop
            break
    else:
        if word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in WORD_RE.findall(fold(text)) if w not in STOPWORDS]


def surface_matches(text: str, terms: set[str]) -> list[str]:
    """The words as written in `text` whose stem is in `terms` (for highlighting)."""
    seen: dict[str, None] = {}
    for m in re.finditer(r"\w+", text):
        if any(t in terms for t in tokenize(m.group())):
            seen.setdefault(m.group().lower())
    return list(seen)
