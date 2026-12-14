# Support Triage Agent

One terminal agent that triages support tickets for **HackerRank**, **Claude** and **Visa**, answering only from the corpus in `data/`. For each ticket it decides to reply or escalate, labels the ticket and writes a grounded response.

Built step by step. Each step below records **what** it does, **why**, and **what I rejected**. Those notes double as interview prep.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
```

## Pipeline (planned)

| # | Module | Status |
|---|---|---|
| 1 | `corpus.py`: load articles, clean, heading-aware chunks with metadata | done |
| 2 | `retriever.py`: BM25 baseline + Recall@k eval | next |
| 3 | embeddings + hybrid fusion, filtered by company | |
| 4 | `safety.py` + `policy.py`: rule-based risk flags, escalation table | |
| 5 | `generator.py`: LLM, JSON schema output, citations, temperature 0 | |
| 6 | grounding check | |
| 7 | reranker | |
| 8 | `main.py`: CSV in → `support_tickets/output.csv` out | |

## Step 1: corpus loading and chunking (`corpus.py`)

```bash
python code/corpus.py            # prints corpus / chunk stats
python -m pytest code/tests -q   # checks
```

Result: 770 articles → ~5,060 chunks (HackerRank ~2.4k, Claude ~2.6k, Visa 89), median ~65 words, max ~320.

**What it does**
1. Reads every `.md` under `data/{hackerrank,claude,visa}` in sorted order (deterministic), skipping the generated `index.md` files.
2. Parses YAML front-matter for `title`, `breadcrumbs` and `source_url`.
3. Cleans text: drops "Last updated" lines and image links; flattens the raw HTML tables in 74 articles into `cell | cell` lines.
4. Splits each article on Markdown headings. Merges tiny sections (<25 words) into the next one. Splits long sections (>300 words) into overlapping windows on line boundaries.
5. Gives every chunk a stable id (`<path>#<n>`), its company and `product_area`, and a `search_text` prefixed with `Title > Breadcrumbs > Heading`.

**Why**
- *Heading-aware, not fixed-size*: a help-center section is already one idea. Fixed 500-character cuts split steps and tables mid-way.
- *Context prefix*: a section called "Prerequisites" is meaningless alone. With its article title it becomes findable.
- *`product_area` from the folder*: the sample labels (`screen`, `community`, `privacy`, `conversation_management`, `travel_support`, `general_support`) are folder names. Taking the label from the top retrieved chunk is deterministic and traceable, unlike asking the LLM to invent one.
- *Company on every chunk*: lets retrieval filter to one company, so a Visa "dispute" never pulls a HackerRank "score dispute" doc.

**Rejected alternatives**
- LangChain/LlamaIndex splitters: fine, but a 150-line splitter I can explain line by line beats a black box in an interview, and it handles this corpus's HTML tables.
- Token-exact sizing with a tokenizer: words (≈0.75 tokens) are close enough for chunk sizing and need no dependency.

**Known limitations**
- Table chunks after the first window lose the column header row, so "C++ | 9 | 12 …" doesn't say which plan each number is for. A fix would repeat the header in each window.
- Visa has only 14 pages (89 chunks), which are old and marketing-heavy. Expect low retrieval confidence there.
- The `product_area` mapping for Claude/Visa is inferred from the 10 samples only.
