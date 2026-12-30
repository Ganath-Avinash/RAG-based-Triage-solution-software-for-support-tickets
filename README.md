# Support ticket triage with RAG

An agent that reads a customer's support ticket, finds the right help article, and then either answers or hands the ticket to a person. It covers three help centers (HackerRank, Claude and Visa) and uses nothing but their 770 articles. A website shows every step it takes.

![A ticket going through the six steps](ui/screenshots/walkthrough.gif)

*Recorded from a real run in offline mode, without an AI model.*

> **What is tested so far.** Keyword search, the safety and hand-over rules, the website and the command line all work, and the scores below come from real runs. The OpenAI answers, dense search and hybrid search are written and tested with a stand-in model, but have **not yet run against OpenAI**. No result on this page comes from an AI model.

## Try it

You need Python 3.12 or newer. On Windows, in PowerShell:

```powershell
git clone -c core.longpaths=true https://github.com/Ganath-Avinash/RAG-based-Triage-solution-software-for-support-tickets.git C:\rag-triage
cd C:\rag-triage
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python code\server.py
```

Then open http://localhost:8000. Keep the short folder name: some article file names are so long that Windows can refuse them in a deeper folder. If Windows does not find `python`, use `py` in the first command instead.

On macOS or Linux use `python3 -m venv .venv` and `.venv/bin/python` instead.

**From the terminal**

```powershell
.venv\Scripts\python code\main.py --company Visa --ticket "How do I dispute a charge?"
.venv\Scripts\python code\main.py        # all 29 tickets -> support_tickets/output.csv
```

**With OpenAI.** Copy `.env.example` to `.env`, put your key after `OPENAI_API_KEY=`, and restart. This turns on written answers, dense search and hybrid search. The first dense search embeds all articles once and saves the result in `.cache/`. The key is read on the server only; `.env` is never committed.

## What happens to a ticket

| Step | What it does | Method |
|---|---|---|
| 1. Read | Cleans the text and picks the search words | Stop words, stemming |
| 2. Check | Removes injected instructions, hides card numbers and emails | Fixed patterns |
| 3. Route | Picks the help center | Company column, or votes by typical words |
| 4. Search | Finds the best of about 5,080 article sections | BM25, embeddings, or both merged (RRF) |
| 5. Write | Writes an answer from the five best sections, naming its sources | OpenAI with a fixed output format; offline, it quotes the best section |
| 6. Decide | Replies or hands over to a person | An ordered table of rules |

The rules have the last word. They can stop a reply, but never force one, so no wording in a ticket can talk the agent into a refund.

| An answer from an article | A ticket that asks for the agent's internal rules |
|---|---|
| ![The reply to a dispute question, with its source](docs/screenshots/answer.png) | ![The injected text is removed and the ticket goes to a person](docs/screenshots/injection.png) |

## Real results

Keyword search (BM25), offline mode, 30 December 2026. Every run is recorded in [`code/evals/results.json`](code/evals/results.json).

| | 10 sample tickets | 29 challenge tickets |
|---|---|---|
| Labelled by | The challenge (official) | Claude, by judgement |
| Used for tuning | Yes, so these scores are optimistic | Not the labels, but the rules were written after reading the tickets |
| Right article first | 43% | 54% |
| Right article in the top 5 | 100% | 73% |
| Right decision: reply or hand over | 100% | 72% |
| The same, if it always replied | 90% | 69% |
| Right product area | 50% | 63% |
| Right kind of request | 100% | 93% |
| Answered, but a person was needed | 0 of 1 | 2 of 9 |

What these numbers say:

- **Search tuning did not carry over.** It raised the top-5 score on the samples from 71% to 100%, and changed nothing on the 29 tickets.
- **The decision is barely better than always replying.** 72% against 69% is one ticket, and it comes from a rule changed with that ticket's text in view.
- **Keyword search has a clear weakness.** It fails when the customer and the article use different words. Dense and hybrid search are meant to fix that. They will be scored the same way and reported here even if they lose.
- Both sets are small, so one ticket moves a score by 3 to 10 points.

Dense, hybrid and AI-written answers: **not measured yet**.

Reproduce it:

```powershell
.venv\Scripts\python code\evals\run.py --retriever bm25 --no-save
.venv\Scripts\python -m pytest code -q
```

## Uses

- **A first pass over a support inbox:** clear questions get a sourced answer, and risky ones go to a person with a reason.
- **Learning RAG:** watch each stage work on your own text, and compare search methods on the same ticket.
- **A base for your own help center:** put Markdown articles under `data/<company>/`, then add the name in `corpus.py` and `router.py`.

It is a learning project, not a finished product. Don't connect it to real customers without your own tests.

## Where things are

```
code/        the agent, the API and the command line   -> code/README.md: what, why, and what was rejected
code/evals/  labelled tickets and the scoring script   -> code/evals/README.md
ui/          the website                               -> ui/README.md: how to use it and how it was made
data/        the help articles
support_tickets/  the tickets, output.csv and output_run.json (how that output was made)
```

## Background

The task and data come from the HackerRank Orchestrate challenge (May 2026): see [`problem_statement.md`](problem_statement.md). This was built after the challenge ended, as practice, with Claude Code writing the code.
