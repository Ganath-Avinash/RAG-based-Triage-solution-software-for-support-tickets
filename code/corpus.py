"""Corpus loading and chunking.

Step 1 of the triage pipeline: turn the Markdown help-center export in
``data/`` into small, self-describing chunks that later steps can search.

Design choices (see code/README.md for the longer "why"):
- Split on Markdown headings, not on a fixed character count, so a chunk is
  one coherent section (and tables are not cut in half where avoidable).
- Keep each article's metadata (company, title, breadcrumbs, source URL,
  product_area) on every chunk, so retrieval can filter by company and the
  agent can cite and label from the top hit.
- Prefix every chunk's search text with "title > breadcrumbs > heading".
  A section like "Prerequisites" means nothing alone; with its title it does.
- Deterministic: files are read in sorted order and chunk ids are stable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

COMPANIES = ("hackerrank", "claude", "visa")

# Rough size limits, counted in words (about 0.75 words per token).
MAX_WORDS = 300  # sections longer than this get split into windows
OVERLAP_WORDS = 40  # overlap between windows of one long section
MIN_WORDS = 25  # sections shorter than this merge into the next one

# Folder names that the sample CSV labels differently.
PRODUCT_AREA_ALIASES = {
    "hackerrank_community": "community",
    "privacy-and-legal": "privacy",
}

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FRONT_MATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
# Lines like "_Last updated: ..._" carry no meaning for search.
BOILERPLATE_RE = re.compile(r"^_Last (updated|modified):.*_$", re.MULTILINE)
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")  # ![alt](url): no text value
HTML_TAG_RE = re.compile(r"<[^>]+>")
TABLE_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.I | re.S)
TABLE_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.I | re.S)


def _flatten_row(m: re.Match) -> str:
    cells = [" ".join(HTML_TAG_RE.sub(" ", c).split()) for c in TABLE_CELL_RE.findall(m.group(1))]
    return " | ".join(cells) + "\n"


def clean_markdown(text: str) -> str:
    """Make article text search-friendly without losing content.

    74 articles embed raw HTML tables; flatten each row to "cell | cell"
    so a row stays on one line and the window splitter keeps it whole.
    """
    text = BOILERPLATE_RE.sub("", text)
    text = IMAGE_RE.sub("", text)
    text = TABLE_ROW_RE.sub(_flatten_row, text)
    text = re.sub(r"</tr>|<br\s*/?>|</p>|</li>", "\n", text, flags=re.I)
    text = HTML_TAG_RE.sub("", text)
    text = text.replace("\xa0", " ").replace("&nbsp;", " ").replace("&amp;", "&")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"(\s*\|\s*)+$", "", text, flags=re.M)  # trailing cell bars
    return re.sub(r"\n{3,}", "\n\n", text).strip()


@dataclass
class Article:
    path: str  # relative to data/, e.g. "hackerrank/screen/....md"
    company: str  # "hackerrank" | "claude" | "visa"
    product_area: str
    title: str
    breadcrumbs: list[str]
    source_url: str
    body: str


@dataclass
class Chunk:
    chunk_id: str  # "<article path>#<n>", stable across runs
    company: str
    product_area: str
    title: str
    breadcrumbs: list[str]
    heading: str  # nearest section heading ("" for the intro)
    source_url: str
    text: str  # the section's own text, shown to the LLM
    search_text: str = field(repr=False, default="")  # text + context, indexed

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def product_area_for(rel_path: Path) -> str:
    """Derive the product_area label from where the article sits.

    The sample tickets use folder names as labels (screen, community,
    privacy, conversation_management, travel_support, general_support), so
    the folder is the most reliable source of this label.
    """
    parts = rel_path.parts  # ("hackerrank", "screen", ..., "file.md")
    company, folders = parts[0], parts[1:-1]

    if company == "visa":
        # Visa has 14 pages; travel pages vs everything else is what the
        # sample distinguishes.
        return "travel_support" if "travel" in rel_path.as_posix() else "general_support"

    if not folders:
        return "general_support"

    area = folders[0]
    # Claude nests its consumer-app docs one level deeper: claude/claude/<area>/
    if company == "claude" and area == "claude" and len(folders) > 1:
        area = folders[1]

    area = PRODUCT_AREA_ALIASES.get(area, area)
    return area.replace("-", "_")


def clean_title(title: str, article_slug: str, body: str = "") -> str:
    """Cut the section headings that the export glued onto many titles.

    "Manage Account FAQs Account sign-in Update or reset password ..." has the
    slug "1917106962-manage-account-faqs", which shows where the title ends.
    When the slug doesn't help, cut before the first of the article's own
    headings, if at least two of them appear in the title.
    Left in, those extra words make long articles match almost any query.
    """
    wanted = re.sub(r"^\d+-", "", article_slug)
    words = title.split()
    for n in range(1, len(words)):
        slug = re.sub(r"[^a-z0-9]+", "-", " ".join(words[:n]).lower()).strip("-")
        if slug == wanted:
            return " ".join(words[:n])
    headings = [m.group(2).strip("*_ ") for m in map(HEADING_RE.match, body.splitlines()) if m]
    glued = sorted({title.find(f" {h}") for h in headings if h and h != title} - {-1})
    return title[: glued[0]].strip() if len(glued) >= 2 else title


def parse_article(path: Path) -> Article | None:
    raw = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = raw
    m = FRONT_MATTER_RE.match(raw)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        body = raw[m.end():]

    rel = path.relative_to(DATA_DIR)
    body = clean_markdown(body)
    if not body:
        return None

    return Article(
        path=rel.as_posix(),
        company=rel.parts[0],
        product_area=product_area_for(rel),
        title=clean_title(str(meta.get("title", path.stem)).strip(), str(meta.get("article_slug", "")), body),
        breadcrumbs=[str(b) for b in (meta.get("breadcrumbs") or [])],
        source_url=str(meta.get("source_url", "")),
        body=body,
    )


def load_articles(data_dir: Path = DATA_DIR) -> list[Article]:
    """Read every article, skipping the generated index.md tables of contents."""
    articles = []
    for company in COMPANIES:
        for path in sorted((data_dir / company).rglob("*.md")):
            if path.name == "index.md":
                continue
            article = parse_article(path)
            if article:
                articles.append(article)
    return articles


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split a Markdown body into (heading, text) sections.

    The article's own H1 title is dropped (the title is already metadata).
    Text before the first sub-heading gets heading "".
    """
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_code = title_seen = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code  # never treat "# comment" in code as a heading
        m = None if in_code else HEADING_RE.match(line)
        if m and len(m.group(1)) == 1 and not title_seen:
            title_seen = True
            continue  # the H1 title line at the top
        if m:
            sections.append((m.group(2).strip("*_ "), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections]


def _merge_small(sections: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Fold tiny sections (e.g. a heading with one line) into the next one.

    The merged section is named after the first heading. The headings of the
    sections folded into it stay in the text, because a FAQ heading is often
    the exact question a customer asks.
    """
    merged: list[tuple[str, str]] = []
    name, held = "", ""  # the small sections waiting for a bigger one
    for heading, text in sections:
        if held:
            text = f"{held}\n\n{heading}\n{text}" if heading else f"{held}\n\n{text}"
            heading, held = name, ""
        elif name:  # a heading with no text of its own, such as a category title
            text = f"{heading}\n{text}" if heading else text
            heading = name
        name = ""
        if len(text.split()) < MIN_WORDS:
            name, held = heading, text.strip()
        else:
            merged.append((heading, text.strip()))
    if held:
        if merged:  # attach the leftover tail to the previous section
            h, t = merged[-1]
            merged[-1] = (h, f"{t}\n\n{name}\n{held}".strip())
        else:
            merged.append((name, held))
    return merged


def _windows(text: str) -> list[str]:
    """Split an over-long section into overlapping word windows.

    Breaks on line boundaries where possible so table rows and list items
    stay whole.
    """
    lines = text.splitlines()
    out, cur, cur_words = [], [], 0
    for line in lines:
        n = len(line.split())
        if cur and cur_words + n > MAX_WORDS:
            out.append("\n".join(cur).strip())
            # keep the last few lines as overlap
            tail, tail_words = [], 0
            for prev in reversed(cur):
                tail_words += len(prev.split())
                if tail_words > OVERLAP_WORDS:
                    break
                tail.insert(0, prev)
            cur, cur_words = tail, sum(len(t.split()) for t in tail)
        cur.append(line)
        cur_words += n
    if cur:
        out.append("\n".join(cur).strip())
    return [w for w in out if w]


def chunk_article(article: Article) -> list[Chunk]:
    chunks: list[Chunk] = []
    sections = _merge_small(_split_sections(article.body))
    context = " > ".join([article.title, *article.breadcrumbs])
    for heading, text in sections:
        pieces = [text] if len(text.split()) <= MAX_WORDS else _windows(text)
        for piece in pieces:
            n = len(chunks)
            prefix = f"{context} > {heading}" if heading else context
            chunks.append(
                Chunk(
                    chunk_id=f"{article.path}#{n}",
                    company=article.company,
                    product_area=article.product_area,
                    title=article.title,
                    breadcrumbs=article.breadcrumbs,
                    heading=heading,
                    source_url=article.source_url,
                    text=piece,
                    search_text=f"{prefix}\n{piece}",
                )
            )
    return chunks


def build_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    return [c for a in load_articles(data_dir) for c in chunk_article(a)]


if __name__ == "__main__":
    # Quick report: python code/corpus.py
    from collections import Counter
    from statistics import median

    articles = load_articles()
    chunks = [c for a in articles for c in chunk_article(a)]
    print(f"articles: {len(articles)}  chunks: {len(chunks)}")
    print("chunks per company:", dict(Counter(c.company for c in chunks)))
    sizes = [c.n_words for c in chunks]
    print(f"chunk words: min {min(sizes)}  median {median(sizes)}  max {max(sizes)}")
    print("product areas:")
    for area, n in sorted(Counter(a.product_area for a in articles).items()):
        print(f"  {area:35s} {n} articles")
