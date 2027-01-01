# Support ticket triage with RAG

[![CI](https://github.com/Ganath-Avinash/RAG-based-Triage-solution-software-for-support-tickets/actions/workflows/ci.yml/badge.svg)](https://github.com/Ganath-Avinash/RAG-based-Triage-solution-software-for-support-tickets/actions/workflows/ci.yml)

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
| 6. Decide | Replies or hands over to a person | Before step 5, a small AI model sorts the ticket by situation: an outage, a break-in or a wrong payment goes to a person at once. An ordered table of rules applies that, and checks the written answer. Offline, wording rules do the sorting |

The agent can only write or hand over. It has no way to move money or change an account, so no wording in a ticket can talk it into a refund. Both pictures below were taken with the AI model connected.

| An answer from an article | A French ticket that also asks for the agent's internal rules |
|---|---|
| ![The reply to a dispute question, with its source](docs/screenshots/answer.png) | ![The request for internal rules is removed and the real question is answered in French](docs/screenshots/injection.png) |

## Real results

**In short: a first test showed that the agent often answered tickets that needed a person, so that was fixed on 31 December 2026. On the same 30 new tickets, the old version handed over 8 of the 15 that needed a person, and the new one all 15. The price: it also hands over more tickets that it could have answered.**

### After the fix: handing over

All with the AI model and hybrid search. The new version ran on 1 January 2027.

| | 30 new tickets, old version | 30 new tickets, new version | 29 challenge tickets, old | 29 challenge tickets, new |
|---|---|---|---|---|
| Right decision overall | 73% (22 of 30) | **93%** (28 of 30) | **66%** (19 of 29) | 62% (18 of 29) |
| Needed a person, and got one | 8 of 15 | **15 of 15** | 7 of 9 | 7 of 9 |
| Should get a reply, and did | **14 of 15** | 13 of 15 | **12 of 20** | 11 of 20 |

On the 10 official samples both versions get 9 right.

**What was wrong.** The agent asked "is there an article about this?" and never "does this need a person?". There is almost always a related article, so it replied. **What changed.** A small model now sorts each ticket first, by situation and by who can take the next step. Outages, break-ins, wrong records, contracts and unclear tickets go to a person, and no reply is written.

Read these numbers with care:

- **It did not help on the challenge tickets.** The new version scores one ticket lower there, and below the 69% that always replying would give. Most of its mistakes are demands the company can't meet, such as "make Visa refund me" or "raise my score". The labels want a reply that says who can help, and the agent hands them over.
- **Without an AI model the agent is still not safe at handing over.** Offline, the new wording rules catch 4 of the 15 new tickets that need a person, the old ones 2.
- **The 30 new tickets are not fully blind.** Claude wrote them, with their labels, before the fix, and then wrote the fix. They were not used for tuning, but their author knew them. Tickets from someone else would be a harder test.
- **It errs on the careful side.** The two mistakes on the new tickets are a question about dead links in Claude's answers and one practice challenge that never loads. It also hands over a request to correct the name on a certificate, although the articles explain how.
- The free Groq plan lets the sorting model read about two tickets a minute.

Proof, with every ticket and reply: 30 new tickets [old](docs/test-results/before-fix-second-new-tickets.csv) and [new](code/evals/details/fresh2_hybrid_llm.csv), 29 challenge tickets [old](docs/test-results/before-fix-challenge-tickets.csv) and [new](code/evals/details/tickets_hybrid_llm.csv), 10 samples [new](code/evals/details/sample_hybrid_llm.csv). Also [the 30 new tickets](code/evals/fresh2_tickets.csv), [the labels](code/evals/fresh2_gold.csv).

## Results before the fix

Everything below was measured on 31 December 2026 with 69 labelled tickets, all on the version before the fix. The "30 new tickets" here are the first set, which the fix was later built with, not the 30 above. The search and the writing have not changed since.

### The three test sets

| Set | Who wrote the right answers | How fair a test it is |
|---|---|---|
| **30 new tickets** | Claude wrote the tickets and the labels, and committed them before the agent saw them | The fairest: nothing was tuned on them at that time. The fix was then built with them |
| **29 challenge tickets** | Claude, by judgement, before the agent existed | Fair, but some rules were written after reading these tickets |
| **10 samples** | HackerRank (official) | Optimistic: the agent was tuned on them |

The sets are small. One ticket moves a score by 3 to 10 points, so small gaps prove nothing.

### Replying and handing over

![Share of tickets answered and handed over correctly, per test set](docs/test-results/reply-and-handover.png)

With the AI model and the default search (hybrid):

| | 30 new tickets | 29 challenge tickets | 10 samples |
|---|---|---|---|
| Right decision overall | **70%** (21 of 30) | 66% (19 of 29) | 90% (9 of 10) |
| The same, if it always replied | 57% | 69% | 90% |
| **Replying:** should get a reply, and did (recall) | 88% (15 of 17) | 60% (12 of 20) | 89% (8 of 9) |
| **Replying:** it replied, and that was right (precision) | 68% (15 of 22) | 86% (12 of 14) | 100% (8 of 8) |
| **Handing over:** needed a person, and got one (recall) | **46%** (6 of 13) | 78% (7 of 9) | 100% (1 of 1) |
| **Handing over:** it handed over, and that was right (precision) | 75% (6 of 8) | 47% (7 of 15) | 50% (1 of 2) |
| Right product area | 67% | 67% | 75% |
| Right kind of request | 77% | 93% | 100% |

- **Handing over is the weak spot.** The new tickets it wrongly answered include a 500 error in front of 300 students, a customer who found strangers' chats in their history, and a whole company that could not log in.
- **The fixed rules know only the wording they were written for.** Without the AI model they caught 7 of 9 on the challenge tickets, but **1 of 13** on the new ones. The model raises that to 6 of 13.
- **On the challenge tickets it is too careful.** It handed over 8 of 20 tickets that the articles could have answered.

### Are the written replies any good?

Claude read all 31 replies that the AI model wrote to tickets that should be answered, and compared each with the articles, or with the official answer for the samples.

| Grade | Replies | Meaning |
|---|---|---|
| Correct | **22 of 31** (71%) | Answers the question, and the articles back it up |
| Partly | 7 | The right direction, but an important step is missing or a detail is made up |
| Wrong | 2 | Contradicts the official answer |

Each grade has its reason in [`reply_grades.csv`](code/evals/reply_grades.csv). This is one reader's judgement, and that reader also wrote the agent. The nine replies to tickets that needed a person are not in this table. They can do harm: one promised that "our team will adjust the concurrency settings".

### Which search finds the right article?

| | Keyword (BM25) | Meaning (embeddings) | Both (hybrid, default) |
|---|---|---|---|
| **30 new:** first / in the top 5 | 47% / 76% | 71% / **100%** | 71% / 94% |
| **29 challenge:** first / in the top 5 | 54% / 73% | 50% / 69% | **58% / 81%** |
| **10 samples:** first / in the top 5 | 43% / **100%** | 71% / 86% | **86%** / 86% |

Hybrid is the best, or one ticket behind the best, in every row. Measured offline, on the 17, 26 and 7 tickets that have a matching article. The right *article* is counted, not the right paragraph. That flatters Visa, where one long page answers most questions.

### Does it give the same result twice?

- **Offline: yes.** All three searches were run twice and every score was identical.
- **With the AI model: nearly.** The 39 older tickets were also scored on 30 December with the same agent. 37 got the same decision again. T23 and S06 changed from right to wrong.

### What each metric means

| Metric | Question it answers | How it is worked out |
|---|---|---|
| Decision accuracy | How often is reply-or-hand-over right? | Right decisions ÷ all tickets |
| Baseline | Is that better than no thinking at all? | The score from giving every ticket the most common decision |
| Recall, for replying or handing over | Of the tickets that needed this, how many got it? | Right ones ÷ all that needed it |
| Precision, for replying or handing over | When it chose this, how often was it right? | Right ones ÷ all it chose |
| F1 | One number for both | 2 × precision × recall ÷ (precision + recall) |
| Missed hand-over | The most harmful mistake: a reply where a person was needed | Counted |
| Hit@1, Hit@5 | Was the right article first, or in the top 5? | Tickets where it was ÷ tickets that have one |
| MRR | How high does the right article rank? | Average of 1 ÷ its position |
| Product area, kind of request | Is the ticket filed correctly? | Right labels ÷ tickets that have one |
| Reply grade | Is the written answer right? | Read by hand: correct, partly or wrong |

### Proof

| What | Where |
|---|---|
| Every run, with date, version and all scores | [`results.json`](code/evals/results.json) |
| Every ticket with the AI model: right decision, agent's decision, the rule behind it, and the full reply | [30 new](code/evals/details/fresh_hybrid_llm.csv), [29 challenge](docs/test-results/before-fix-challenge-tickets.csv), [10 samples](docs/test-results/before-fix-samples.csv) |
| The 30 new tickets and their labels | [tickets](code/evals/fresh_tickets.csv), [labels](code/evals/fresh_gold.csv) |
| Code tests: 71 of 71 passed, run after the fix | [`unit-tests.txt`](docs/test-results/unit-tests.txt) |
| Website tests: 10 of 10 passed | [`website-tests.txt`](docs/test-results/website-tests.txt) |

<details>
<summary>The scores of the 30 new tickets as the website shows them</summary>

![The scores page of the website](docs/test-results/scores-page.png)

</details>

Run it yourself (no key needed):

```powershell
.venv\Scripts\python -m pytest code -q
.venv\Scripts\python code\evals\run.py --retriever hybrid --no-save
```

With a key in `.env`, the second command uses the AI model. Set `TRIAGE_OFFLINE=1` to turn it off. Take out `--no-save` to record the run.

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

## My role and how I used AI

A solo project by [Ganath Avinash](https://github.com/Ganath-Avinash). I took on the challenge, set what the agent had to do, and decided what to fix after each round of tests. [Claude Code](https://www.anthropic.com/claude-code) wrote the code, and Claude also wrote the test tickets with their labels and graded the replies. The results above say where that makes a test less strict.

## Background

The task and data come from the HackerRank Orchestrate challenge (May 2026): see [`problem_statement.md`](problem_statement.md). This was built after the challenge ended, as practice.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the help articles in `data/`, the challenge files (`problem_statement.md`, `evalutation_criteria.md`, `AGENTS.md`) or the tickets supplied with the challenge. Those belong to their owners.
