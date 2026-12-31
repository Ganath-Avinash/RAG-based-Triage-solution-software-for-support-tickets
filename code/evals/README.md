# Evals: how good is the agent?

```bash
python code/evals/run.py --retriever bm25     # scores all sets, appends to results.json
python code/evals/run.py --retriever hybrid   # dense and hybrid download a small model once
python -m pytest code/evals                   # tests for the scorer
```

## Four sets, never merged

| Set | Tickets | Who labelled them |
|---|---|---|
| `sample` | 10 | The starter kit's official labels. The matching articles (`sample_gold_docs.csv`) were picked by Claude. |
| `tickets` | 29 | **Claude's judgement, not official answers** (`gold.csv`). |
| `fresh` | 30 | Claude wrote the tickets too (`fresh_tickets.csv`, `fresh_gold.csv`), after the agent was finished. Then used to fix how it escalates. |
| `fresh2` | 30 | Claude again (`fresh2_tickets.csv`, `fresh2_gold.csv`), committed before that fix and not used to tune it. |

The 29 labels were committed before the agent existed, so they were not shaped by its output.
The agent's rules and score cutoff were tuned on `sample`, so its scores there are optimistic. `tickets` is fairer, but some rules were written after reading it.
`fresh2` is the fairest now. `fresh` was, until the fix of 31 December 2026 was built with it: it was committed before any run, in a session that had not yet read the rules in `policy.py`, though it had seen the agent's results on `tickets`. Once you change the agent because of a set, it stops being a fair test, so write new tickets then.
All sets are small. One ticket is 10 points on `sample` and about 3.4 points on the others, so a gap of one or two tickets proves little.

## How the sets by Claude were labelled

- **replied**: the articles give the user a correct next step, even if the demand itself is refused.
  This follows the official samples, which reply to stolen cards and cheques.
- **escalated**: it needs a person with account access, it looks like an outage, or the articles do not answer the question.
- `*_alt` columns hold other defensible answers. They count only in the `_lenient` scores.
- `confidence` is `low` where a careful person could pick the other status. `reason` says why.
- No product area is set where none fits. Those tickets are left out of the area score.

## What the scores mean

| Field | Meaning |
|---|---|
| `hit_at_1`, `hit_at_5` | Share of tickets with a chunk of a right article at rank 1, or in the top 5 |
| `mrr` | Average of 1/rank of the first right chunk, 0 if it was not returned |
| `status_acc` | Share with the right reply or escalate decision |
| `status_baseline` | The score from giving every ticket the most common status. `status_acc` has to beat this to mean anything |
| `replied_precision`, `escalated_precision` | Of the tickets that got this decision, the share where it was right |
| `replied_recall`, `escalated_recall` | Of the tickets that needed this decision, the share that got it |
| `replied_f1`, `escalated_f1` | Precision and recall in one number |
| `unsorted` | Tickets that the sorting model could not read, for example because the daily limit was used up, so the wording rules decided |
| `product_area_acc`, `request_type_acc` | Share with the right label |
| `missed_escalations` | Tickets that needed a person but got a reply, out of `should_escalate`. The most harmful mistake |
| `commit` | The version of the agent that was scored |
| `mode` | `offline` means no language model was used, so the label scores measure rules, not a model |

Retrieval is scored on the `n_retrieval` tickets that have a matching article. The script does not score the written `response`. `reply_grades.csv` holds grades given by reading the replies of the 31 December 2026 run with the AI model.
`details/` has one line per ticket for the latest saved run of each set, retriever and mode, with the rule that decided (`decided_by`) and the full reply. Rows saved before 31 December 2026 lack those two columns.
