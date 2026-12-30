# Evals: how good is the agent?

```bash
python code/evals/run.py --retriever bm25     # scores both sets, appends to results.json
python code/evals/run.py --retriever hybrid   # dense and hybrid download a small model once
python -m pytest code/evals                   # tests for the scorer
```

## Two sets, never merged

| Set | Tickets | Who labelled them |
|---|---|---|
| `sample` | 10 | The starter kit's official labels. The matching articles (`sample_gold_docs.csv`) were picked by Claude. |
| `tickets` | 29 | **Claude's judgement, not official answers** (`gold.csv`). |

The 29 labels were committed before the agent existed, so they were not shaped by its output.
The agent's rules and score cutoff were tuned on `sample`, so its scores there are optimistic. `tickets` is the fairer test.
Both sets are small. One ticket is 10 points on `sample` and about 3.4 points on `tickets`, so a gap of one or two tickets proves little.

## How the 29 were labelled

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
| `product_area_acc`, `request_type_acc` | Share with the right label |
| `missed_escalations` | Tickets that needed a person but got a reply, out of `should_escalate`. The most harmful mistake |
| `commit` | The version of the agent that was scored |
| `mode` | `offline` means no language model was used, so the label scores measure rules, not a model |

Retrieval is scored on the `n_retrieval` tickets that have a matching article. The quality of the written `response` is not scored.
`details/` has one line per ticket for the latest saved run of each set, retriever and mode.
