"""Checks for step 1. Run: python -m pytest code/tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from corpus import build_chunks, chunk_article, clean_markdown, product_area_for, Article  # noqa: E402


def test_product_area_matches_sample_labels():
    assert product_area_for(Path("hackerrank/screen/x/a.md")) == "screen"
    assert product_area_for(Path("hackerrank/hackerrank_community/x/a.md")) == "community"
    assert product_area_for(Path("claude/privacy-and-legal/a.md")) == "privacy"
    assert product_area_for(Path("claude/claude/conversation-management/a.md")) == "conversation_management"
    assert product_area_for(Path("visa/support/consumer/travelers-cheques.md")) == "travel_support"
    assert product_area_for(Path("visa/support/consumer.md")) == "general_support"


def test_html_table_rows_flatten_to_one_line():
    html = "<table><tr><td><p>C++</p></td><td><p>9</p></td></tr></table>"
    assert clean_markdown(html) == "C++ | 9"


def test_heading_split_keeps_context_prefix():
    body = "Intro text " * 30 + "\n\n## Steps\n" + "Do this. " * 30
    art = Article("hackerrank/screen/a.md", "hackerrank", "screen", "My Title", ["Screen"], "", body)
    chunks = chunk_article(art)
    assert [c.heading for c in chunks] == ["", "Steps"]
    assert chunks[1].search_text.startswith("My Title > Screen > Steps\n")


def test_full_corpus_chunks_are_unique_and_bounded():
    chunks = build_chunks()
    assert len(chunks) > 4000
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.company for c in chunks} == {"hackerrank", "claude", "visa"}
