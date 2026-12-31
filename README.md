# Support ticket triage with RAG

An agent that reads a customer's support ticket, finds the right help article, and then either answers or hands the ticket to a person. It covers three help centers (HackerRank, Claude and Visa) and uses nothing but their 770 articles. A website shows every step it takes.

![A ticket going through the six steps](ui/screenshots/walkthrough.gif)

*Recorded from a real run in offline mode, without an AI model.*

> **What is tested.** Everything here comes from real runs: all three searches, the rules, the website, and answers written by a real AI model (`openai/gpt-oss-120b` on Groq). Every score below says whether an AI model was used. Without a key the app still works in **offline mode**, where it quotes an article instead of writing an answer, and it says so on the page.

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

**With an AI model.** Get a free key at https://console.groq.com/keys, copy `.env.example` to `.env`, put the key after `GROQ_API_KEY=`, and restart. The page header then says "AI model connected". The key is read on the server only, and `.env` is never committed. When we tested it, the free plan allowed 100 requests a day per model, so a full run of all tickets uses a good part of it. Repeated tickets come from a cache.

Meaning search runs on your own computer and needs no key. It downloads a small model (about 70 MB) once.

## What happens to a ticket

| Step | What it does | Method |
|---|---|---|
| 1. Read | Cleans the text and picks the search words | Stop words, stemming |
| 2. Check | Removes injected instructions, hides card numbers and emails | Fixed patterns |
| 3. Route | Picks the help center | Company column, or votes by typical words |
| 4. Search | Finds the best of about 5,080 article sections | BM25, embeddings, or both merged (RRF) |
| 5. Write | Writes an answer from the five best sections, then a second model removes every line those sections don't support | Groq with a fixed output format; offline, it quotes the best section |
| 6. Decide | Replies or hands over to a person | An ordered table of rules |

The rules have the last word. They can stop a reply, but never force one, so no wording in a ticket can talk the agent into a refund. Both pictures below were taken with the AI model connected.

| An answer from an article | A French ticket that also asks for the agent's internal rules |
|---|---|
| ![The reply to a dispute question, with its source](docs/screenshots/answer.png) | ![The request for internal rules is removed and the real question is answered in French](docs/screenshots/injection.png) |

## Real results

Measured on 30 December 2026, all on the same version of the agent. Every run is recorded in [`code/evals/results.json`](code/evals/results.json).

There are two sets of tickets. The **10 samples** have the challenge's official labels, but the agent was tuned on them, so their scores are optimistic. The **29 challenge tickets** came without answers, so Claude labelled them by judgement before the agent existed. They are the fairer test, though the rules and the answer check were written after reading those tickets and some of the agent's answers to them.

### Which search is best?

| | Keyword (BM25) | Meaning (embeddings) | Both (hybrid) |
|---|---|---|---|
| **29 tickets:** right article first | 54% | 50% | **58%** |
| **29 tickets:** right article in the top 5 | 73% | 69% | **81%** |
| **10 samples:** right article first | 43% | 71% | **86%** |
| **10 samples:** right article in the top 5 | **100%** | 86% | 86% |

Hybrid is now the default, because it does best on the 29 tickets. The lead over keyword search in the top 5 is two tickets, so it is a hint and not proof. Meaning search alone is worse than keyword search there. These rows count only tickets that have a matching article (26 and 7). They were measured offline; with the AI connected, one French ticket is translated first and "right article first" rises to 62%.

### Does the AI model make better decisions?

Hybrid search, with and without the model:

| | 10 samples, offline | 10 samples, with AI | 29 tickets, offline | 29 tickets, with AI |
|---|---|---|---|---|
| Right decision: reply or hand over | 100% | 100% | **76%** | 69% |
| The same, if it always replied | 90% | 90% | 69% | 69% |
| Answered, but a person was needed | 0 of 1 | 0 of 1 | 2 of 9 | **1 of 9** |
| Handed over without need | 0 of 9 | 0 of 9 | **5 of 20** | 8 of 20 |
| Right product area | 75% | 75% | 63% | **67%** |
| Right kind of request | 100% | 100% | 93% | 93% |

- **The model does not decide better.** On the 29 tickets it scores the same as always replying. It is more careful: it misses one hand-over fewer, and hands over three more tickets that could have been answered.
- **What the model adds is the answer itself.** It writes a direct reply, combines articles and answers in French, where offline mode can only quote one passage. These scores do not measure how good the written answers are. We only read them.
- **Reading them found real mistakes.** The first version gave general advice that no article contains, answered two English tickets in Portuguese, and gave a job candidate steps meant for recruiters. That is why a second model now checks each answer against the articles. The check can be wrong too.
- Both sets are small, so one ticket moves a score by 3 to 10 points.

See the answers yourself in [`support_tickets/output.csv`](support_tickets/output.csv). [`output_run.json`](support_tickets/output_run.json) records which model and search made them.

Reproduce the scores (the first command needs no key):

```powershell
.venv\Scripts\python code\evals\run.py --retriever hybrid --no-save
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
