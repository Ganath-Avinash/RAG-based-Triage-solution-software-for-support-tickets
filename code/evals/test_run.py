"""Tests for the scorer. Run from the repo root: python -m pytest code/evals"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import run  # noqa: E402


def gold(**kw):
    base = dict(id="T01", status="replied", areas=["screen"], types=["product_issue"], docs=["hackerrank/a.md"])
    return {**base, **kw}


def trace(ids=("hackerrank/a.md#0",), status="replied", area="screen", rtype="product_issue",
          retriever="bm25", mode="offline", list_name=None):
    hits = [{"id": i, "rank": n} for n, i in enumerate(ids, 1)]
    return {"mode": mode,
            "stages": [{"name": "retrieve", "ms": 1,
                        "data": {"retriever": retriever, "lists": {list_name or retriever: hits}}}],
            "result": {"status": status, "product_area": area, "request_type": rtype}}


def summary(pairs, retriever="bm25"):
    return run.summarise([run.score_ticket(g, t, retriever) for g, t in pairs])


def test_rank_is_the_first_chunk_from_any_gold_document():
    t = trace(ids=["x.md#1", "y.md#0", "hackerrank/b.md#7"])
    assert run.score_ticket(gold(docs=["hackerrank/a.md", "hackerrank/b.md"]), t, "bm25")["rank"] == 3


def test_retrieval_metrics():
    s = summary([(gold(), trace()),
                 (gold(), trace(ids=["x#0", "y#0", "z#0", "hackerrank/a.md#2"])),
                 (gold(), trace(ids=["x#0"] * 5 + ["hackerrank/a.md#2"])),
                 (gold(), trace(ids=["x#0"]))])
    assert s["hit_at_1"] == 0.25
    assert s["hit_at_5"] == 0.5
    assert s["mrr"] == pytest.approx((1 + 1 / 4 + 1 / 6) / 4, abs=1e-4)


def test_tickets_without_a_gold_document_do_not_count_for_retrieval():
    s = summary([(gold(), trace()), (gold(docs=[]), trace(ids=["x#0"]))])
    assert (s["n"], s["n_retrieval"], s["hit_at_1"]) == (2, 1, 1.0)


def test_retrieval_that_never_ran_is_a_miss():
    t = trace()
    t["stages"] = [{"name": "retrieve", "ms": 0, "skipped": "unsafe", "data": {}}]
    assert summary([(gold(), t)])["hit_at_5"] == 0.0


def test_hybrid_is_scored_on_the_fused_list():
    t = trace(retriever="hybrid", list_name="fused")
    assert run.score_ticket(gold(), t, "hybrid")["rank"] == 1


def test_a_silent_fallback_to_another_retriever_is_refused():
    with pytest.raises(run.WrongRetriever):
        run.score_ticket(gold(), trace(retriever="bm25"), "dense")


def test_area_aliases_match_the_sample_names():
    for name in ("privacy-and-legal", "Privacy and Legal", "privacy"):
        assert run.canonical_area(name) == "privacy"
    assert run.canonical_area("hackerrank_community") == "community"


def test_an_alternative_area_only_counts_in_the_lenient_score():
    s = summary([(gold(areas=["interviews", "screen"]), trace(area="screen"))])
    assert (s["product_area_acc"], s["product_area_acc_lenient"]) == (0.0, 1.0)


def test_blank_gold_area_is_left_out_of_area_accuracy():
    s = summary([(gold(), trace(area="wrong")), (gold(areas=[]), trace(area="anything"))])
    assert (s["n_area"], s["product_area_acc"]) == (1, 0.0)


def test_missed_and_unneeded_escalations_are_counted_separately():
    s = summary([(gold(status="escalated"), trace(status="replied")),
                 (gold(status="escalated"), trace(status="Escalated")),
                 (gold(status="replied"), trace(status="escalated"))])
    assert (s["missed_escalations"], s["should_escalate"], s["unneeded_escalations"]) == (1, 2, 1)
    assert s["status_acc"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["status_baseline"] == pytest.approx(2 / 3, abs=1e-4)


def test_each_decision_gets_its_own_precision_and_recall():
    replied, escalated = gold(), gold(status="escalated")
    s = summary([(replied, trace()), (replied, trace()), (replied, trace(status="escalated")),
                 (escalated, trace(status="escalated")), (escalated, trace())])
    assert (s["replied_precision"], s["replied_recall"]) == (0.6667, 0.6667)
    assert (s["escalated_precision"], s["escalated_recall"], s["escalated_f1"]) == (0.5, 0.5, 0.5)


def test_the_deciding_rule_is_recorded():
    t = trace(status="escalated")
    assert run.score_ticket(gold(), t, "bm25")["decided_by"] == "answer"
    t["stages"].append({"name": "policy", "ms": 0, "data": {"rules": [
        {"id": "vague", "fired": False, "effect": ""}, {"id": "outage", "fired": True, "effect": "escalated: x"},
        {"id": "money", "fired": True, "effect": "also matched, but an earlier rule decided"}]}})
    assert run.score_ticket(gold(), t, "bm25")["decided_by"] == "outage"


def test_an_exception_on_one_ticket_is_scored_wrong_and_reported():
    def broken(*_):
        raise ValueError("boom")
    rows = run.evaluate([{**gold(status="escalated"), "issue": "i", "subject": "", "company": None}], broken, "bm25")
    s = run.summarise(rows)
    assert (s["errors"], s["status_acc"], s["missed_escalations"]) == (1, 0.0, 1)


def test_mixed_modes_are_reported_as_mixed():
    s = summary([(gold(), trace(mode="llm")), (gold(), trace(mode="offline"))])
    assert s["mode"] == "mixed"


def test_sets_load_with_every_gold_document_on_disk():
    sample, tickets, fresh, fresh2 = (run.load_set(name) for name in run.SETS)
    assert (len(sample), len(tickets), len(fresh), len(fresh2)) == (10, 29, 30, 30)
    for t in sample + tickets + fresh + fresh2:
        assert t["status"] in ("replied", "escalated")
        assert t["types"][0] in ("product_issue", "feature_request", "bug", "invalid")
        assert all((run.ROOT / "data" / d).is_file() for d in t["docs"])
    assert next(t for t in tickets if t["id"] == "T12")["company"] is None
    assert sample[0]["areas"] == ["screen"]


def test_results_are_appended(tmp_path):
    path = tmp_path / "results.json"
    run.append_run(path, {"retriever": "bm25"})
    run.append_run(path, {"retriever": "dense"})
    assert [r["retriever"] for r in json.loads(path.read_text())["runs"]] == ["bm25", "dense"]
