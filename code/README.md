# How the agent works

One ticket goes through six stages. `run_pipeline()` in `pipeline.py` runs them and returns a **Trace**: a record of what every stage saw and did. The website draws the Trace, the evals score it and the command line writes it to CSV, so all three show the same run.

```
normalize -> safety -> route -> retrieve -> generate -> policy
```

```bash
pip install -r requirements.txt
python code/server.py                                    # website on http://localhost:8000
python code/main.py                                      # all tickets -> support_tickets/output.csv
python code/main.py --company Visa --ticket "How do I dispute a charge?"
python code/evals/run.py --retriever bm25                # scores
python -m pytest code -q                                 # tests, no key or network needed
```

Set `GROQ_API_KEY` (or copy `.env.example` to `.env`) to turn on written answers. Without a key the agent runs in **offline** mode: all three searches, the same rules, and a reply that quotes the best article. Set `TRIAGE_OFFLINE=1` to force offline mode, for example to compare searches without a model in the way.

## The modules

| File | Job |
|---|---|
| `corpus.py` | Reads the articles and cuts them into chunks |
| `textutil.py` | Turns text into search terms |
| `safety.py` | Flags injected instructions and harmful requests, hides personal data |
| `router.py` | Picks the help center: HackerRank, Claude or Visa |
| `retriever.py` | BM25, dense and hybrid search |
| `generator.py` | Builds the prompt; writes or quotes the reply |
| `policy.py` | The table of rules that decides reply or escalate |
| `embeddings.py` | Turns text into vectors, on this computer |
| `llm.py` | The only file that talks to a language model (Groq, or OpenAI) |
| `pipeline.py` | Runs the stages and records the Trace |
| `server.py`, `main.py` | Website and API; command line |
| `evals/` | Labelled tickets and the scoring script |

## What, why, and what was rejected

### 1. Chunking (`corpus.py`)
- **What:** 770 articles become about 5,080 chunks, split at headings, with a limit of about 300 words. Each chunk starts with its article title and breadcrumbs.
- **Why:** a help-center section is already one idea. A section called "Prerequisites" means nothing alone, but does with its title in front.
- **Rejected:** fixed-size cuts, which split steps and tables in half; LangChain splitters, which hide the logic and don't handle this corpus's HTML tables.
- **Bugs found on the way:** the export glued every section heading onto many article titles, which made long articles match almost anything. Merging small sections also lost some FAQ questions. Both are fixed and tested.

### 2. Safety (`safety.py`)
- **What:** regular expressions find injected instructions and harmful requests. Injected sentences are removed, and the rest of the ticket is still answered. Card numbers, emails, keys and payment IDs are hidden before anything leaves the computer.
- **Why:** a model can be talked out of a rule. A regular expression can't.
- **Rejected:** asking a model "is this an attack?", because the attack would then be in that model's prompt too.
- **Limit:** new wording can get past patterns. That is why the prompt also marks the ticket as untrusted, and `policy.py` checks the answer afterwards.

### 3. Routing (`router.py`)
- **What:** uses the company column. If it is empty, product names and typical words vote.
- **Why:** searching one help center stops a Visa "dispute" from finding a HackerRank "score dispute".
- **Rejected:** always choosing the most likely company. With no evidence the answer is "unknown".

### 4. Search (`retriever.py`)
- **BM25** scores shared words: rare words count more, repeats count less each time, long chunks are penalised. It is about 30 lines here, so each part can be explained. It is strong on exact terms such as "LTI", and blind to paraphrases.
- **Dense** compares meaning, using a small open model (`bge-small-en-v1.5`) that runs on this computer. It can match different words with the same meaning. It only knows English well, so tickets in other languages are translated first when a model is connected.
- **Why a local model:** Groq's API has no embeddings that we could find, a second paid service would need a second key, and this way searching sends no ticket text anywhere. A larger hosted model may well rank better. The article vectors are stored in `code/vectors/`, so starting up is quick.
- **Hybrid** merges both lists with Reciprocal Rank Fusion: each chunk gets `1 / (60 + rank)` from each list. Only ranks are used, because BM25 scores and cosines have different scales.
- **Rejected:** a vector database. Comparing 5,000 vectors directly takes milliseconds and is exact.
- **Confidence** is the share of the ticket's search terms, weighted by rarity, that the best chunks contain. Raw BM25 scores have no fixed scale, so no threshold on them would make sense.

### 5. Answering (`generator.py`, `llm.py`)
- **What:** the model gets the five best chunks, labelled S1 to S5, and must return JSON that matches a schema, including the labels it used.
- **Why:** the schema makes invalid labels impossible. The source labels make each answer checkable.
- **A second model checks the answer.** `llm.review` gives a smaller model the articles, the ticket and the numbered reply. Lines with no support are removed. If more than half have none, or a candidate got steps for company staff, a person takes over.
- **Why a second model:** the prompt already forbids outside advice, but the first model still added some. A checker that must quote its evidence line by line catches more. It can be wrong too: its first version held back three good sample replies, which is why the "wrong reader" test now covers only the clear case.
- **Rejected:** checking by shared words, because a correct rewording or translation shares few of them.
- **Repeatable:** the temperature is 0, and every model response is saved under `.cache/`, keyed by the exact request.

### 6. Policy (`policy.py`)
- **What:** an ordered table of rules; the first that fires decides. Most look only at the ticket, and when one fires the model isn't called. The rest check the model's answer: it must cite a source, have support in the articles, fit the customer, and not contain a link or phone number that the articles don't have.
- **Why:** rules can only make the outcome more careful. They can turn a reply into an escalation, never the reverse.
- **Who sorts the ticket.** With a model connected, `llm.sort_ticket` reads the ticket first and names its situation (outage, break-in, wrong record, business, unclear, or a plain question) and who can take the next step. The table then sends everything that needs our staff to a person. It sees the titles of the articles found, not their text, because a related passage tempts a model to reply.
- **Why not wording rules only:** they know only phrases someone thought of. They caught 7 of 9 on the tickets they were written for and 1 of 13 on new ones. They remain for offline mode and for when the sorting model fails.
- **Why ask who acts:** a leaked key sounds like a break-in, but the customer can revoke it alone, and faster.
- **What this gives up:** the wording rules could not be argued with, and a model can. The harm is limited: the worst case is a reply taken from the articles, because the agent can't act on an account.
- **Rejected:** letting any model carry out a refund or restore access.

## What the BM25 tuning did, and didn't, improve

Offline mode, before (`21e5a8f`) and after (`abd5f60`):

| | 10 samples (official labels, used for tuning) | 29 tickets (labelled by Claude) |
|---|---|---|
| Right article first (hit@1) | 0.43 -> 0.43 | 0.54 -> 0.54 |
| Right article in the top 5 (hit@5) | 0.71 -> 1.00 | 0.73 -> 0.73 |
| MRR | 0.55 -> 0.69 | 0.63 -> 0.61 |
| Reply or escalate | 1.00 -> 1.00 | 0.69 -> 0.72 |
| Missed escalations | 0 of 1 | 2 of 9, unchanged |

- The search tuning (subject weight, release-note weight) helped only the samples it was tuned on. It did not carry over to the 29 tickets.
- The gain from 0.69 to 0.72 is **one ticket**, "please pause our subscription". It comes from no longer escalating pause and cancel requests. That rule was changed with this ticket's text in view, so the gain is not evidence that the agent generalises. The message of commit `3cb9dad` says "tuned on the 10 labelled samples only"; that is wrong for this rule.
- Always replying would score 0.69 on the 29 tickets, so 0.72 is barely better.

## BM25, dense or hybrid?

Offline mode, all at commit `323c40b`:

| | BM25 | Dense | Hybrid |
|---|---|---|---|
| 10 samples: hit@1 / hit@5 / MRR | 0.43 / 1.00 / 0.69 | 0.71 / 0.86 / 0.79 | 0.86 / 0.86 / 0.88 |
| 29 tickets: hit@1 / hit@5 / MRR | 0.54 / 0.73 / 0.61 | 0.50 / 0.69 / 0.61 | 0.58 / 0.81 / 0.69 |
| 29 tickets: reply or escalate | 0.72 | 0.76 | 0.76 |

Hybrid wins on the 29 tickets, so `main.py` and the website use it when the embedding model can load. With Groq writing, hybrid scores 0.62 to 0.69 on reply or escalate, no better than always replying (see the root README). BM25 and dense were scored with Groq only on an earlier version (`03345d0`), because the free plan allows 100 requests a day. The runs are in `evals/results.json`, but don't compare them with the newer hybrid run.

## Known limits
- The written answers have no score. We read them and fixed what we found, which is not a measurement.
- Without a model, the wording rules still miss most tickets that need a person: they caught 4 of 15 on the second set of new tickets.
- Offline replies quote one passage. They can't combine articles or answer in another language.
- Visa has only 14 short pages, so many Visa questions have no good article.
