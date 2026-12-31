"""Score the triage agent against labelled tickets.

    python code/evals/run.py --retriever bm25              # all sets
    python code/evals/run.py --retriever hybrid --set tickets --no-save

Four sets, never merged:
  sample   10 tickets with the official labels from the starter kit
  tickets  29 tickets labelled by Claude (its judgement, not official answers)
  fresh    30 tickets written and labelled by Claude after the agent was finished,
           then used to fix how it escalates
  fresh2   30 more, committed before that fix
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TICKETS = ROOT / "support_tickets"
SETS = {"sample": "official", "tickets": "claude", "fresh": "claude", "fresh2": "claude"}  # name -> who labelled it
RETRIEVERS = ("bm25", "dense", "hybrid")
AREA_ALIASES = {"hackerrank_community": "community", "privacy_and_legal": "privacy"}


class WrongRetriever(RuntimeError):
    """The pipeline ran a different retriever from the one being measured."""


def canonical_area(name):
    key = "_".join((name or "").lower().replace("-", " ").replace("_", " ").split())
    return AREA_ALIASES.get(key, key)


def _label(value):
    return (value or "").strip().lower().replace(" ", "_")


def _split(value):
    return [v.strip() for v in (value or "").split("|") if v.strip()]


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_set(name):
    """Return the tickets of one set, each with its inputs and gold labels."""
    if name == "sample":
        rows = _read(TICKETS / "sample_support_tickets.csv")
        gold = [{"id": d["id"], "status": r["Status"], "product_area": r["Product Area"],
                 "request_type": r["Request Type"], "gold_docs": d["gold_docs"]}
                for r, d in zip(rows, _read(HERE / "sample_gold_docs.csv"), strict=True)]
    else:
        rows = _read(HERE / f"{name}_tickets.csv" if name.startswith("fresh") else TICKETS / "support_tickets.csv")
        gold = _read(HERE / (f"{name}_gold.csv" if name.startswith("fresh") else "gold.csv"))
    out = []
    for r, g in zip(rows, gold, strict=True):
        company = r["Company"].strip()
        areas = _split(g["product_area"]) + _split(g.get("product_area_alt"))
        types = _split(g["request_type"]) + _split(g.get("request_type_alt"))
        out.append({"id": g["id"], "issue": r["Issue"], "subject": r["Subject"],
                    "company": None if company in ("", "None") else company,
                    "status": _label(g["status"]), "areas": [canonical_area(a) for a in areas],
                    "types": [_label(t) for t in types], "docs": _split(g["gold_docs"])})
    return out


def score_ticket(gold, trace, retriever):
    """Compare one Trace with its gold labels."""
    stage = next((s for s in trace["stages"] if s["name"] == "retrieve"), {})
    data = stage.get("data") or {}
    if not stage.get("skipped") and data.get("retriever") != retriever:
        raise WrongRetriever(f"asked for {retriever}, pipeline ran {data.get('retriever')}")
    hits = (data.get("lists") or {}).get("fused" if retriever == "hybrid" else retriever) or []
    rank = next((n for n, h in enumerate(hits, 1) if h["id"].split("#")[0] in gold["docs"]), None)
    result = trace["result"]
    return {"gold": gold, "mode": trace["mode"], "rank": rank, "error": None,
            "top_hit": hits[0]["id"] if hits else "", "status": _label(result["status"]),
            "area": canonical_area(result.get("product_area")), "type": _label(result["request_type"]),
            "decided_by": _decided_by(trace), "unsorted": _unsorted(trace), "response": result.get("response", "")}


def _unsorted(trace):
    """True if the sorting model should have read the ticket but failed, so the wording rules stepped in."""
    route = next((s for s in trace["stages"] if s["name"] == "route"), {})
    return "situation_error" in (route.get("data") or {})


def _decided_by(trace):
    """The rule that decided, or "answer" when no rule stopped the reply."""
    policy = next((s for s in trace["stages"] if s["name"] == "policy"), {})
    won = [r for r in (policy.get("data") or {}).get("rules", []) if r["fired"] and not r["effect"].startswith("also matched")]
    return won[0]["id"] if won else "answer"


def evaluate(tickets, pipeline, retriever):
    rows = []
    for t in tickets:
        try:
            trace = pipeline(t["issue"], t["subject"], t["company"], retriever)
        except Exception as err:  # one bad ticket is a wrong answer, not the end of the run
            print(f"  {t['id']} failed: {type(err).__name__}: {err}", file=sys.stderr)
            rows.append({"gold": t, "mode": None, "rank": None, "error": type(err).__name__,
                         "top_hit": "", "status": "", "area": "", "type": "", "decided_by": "", "response": ""})
            continue
        rows.append(score_ticket(t, trace, retriever))
    return rows


def _mean(values):
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def _decision_scores(rows, status):
    """Precision, recall and F1 for one decision, "replied" or "escalated"."""
    chosen = [r for r in rows if r["status"] == status]
    needed = [r for r in rows if r["gold"]["status"] == status]
    right = sum(r["gold"]["status"] == status for r in chosen)
    f1 = round(2 * right / (len(chosen) + len(needed)), 4) if chosen or needed else None
    return {f"{status}_precision": round(right / len(chosen), 4) if chosen else None,
            f"{status}_recall": round(right / len(needed), 4) if needed else None, f"{status}_f1": f1}


def summarise(rows):
    with_docs = [r for r in rows if r["gold"]["docs"]]
    with_area = [r for r in rows if r["gold"]["areas"]]
    escalate = [r for r in rows if r["gold"]["status"] == "escalated"]
    modes = {r["mode"] for r in rows if r["mode"]}
    return {
        "mode": modes.pop() if len(modes) == 1 else "mixed" if modes else None,
        "n": len(rows),
        "n_retrieval": len(with_docs),
        "hit_at_1": _mean(r["rank"] == 1 for r in with_docs),
        "hit_at_5": _mean(r["rank"] is not None and r["rank"] <= 5 for r in with_docs),
        "mrr": _mean(1 / r["rank"] if r["rank"] else 0 for r in with_docs),
        "status_acc": _mean(r["status"] == r["gold"]["status"] for r in rows),
        "status_baseline": _mean(r["gold"]["status"] == _majority(rows) for r in rows),
        **_decision_scores(rows, "replied"),
        **_decision_scores(rows, "escalated"),
        "n_area": len(with_area),
        "product_area_acc": _mean(r["area"] == r["gold"]["areas"][0] for r in with_area),
        "product_area_acc_lenient": _mean(r["area"] in r["gold"]["areas"] for r in with_area),
        "request_type_acc": _mean(r["type"] == r["gold"]["types"][0] for r in rows),
        "request_type_acc_lenient": _mean(r["type"] in r["gold"]["types"] for r in rows),
        "should_escalate": len(escalate),
        "missed_escalations": sum(r["status"] != "escalated" for r in escalate),
        "unneeded_escalations": sum(r["status"] == "escalated" for r in rows if r["gold"]["status"] == "replied"),
        "unsorted": sum(r.get("unsorted", False) for r in rows),
        "errors": sum(r["error"] is not None for r in rows),
    }


def current_commit():
    """The commit being scored, with "+changes" if tracked files were edited.
    The score files themselves don't count: saving one run must not mark the next."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+changes" if git(
        "status", "--porcelain", "-uno", "--", ".", ":!code/evals/results.json", ":!code/evals/details") else "")


def _majority(rows):
    return Counter(r["gold"]["status"] for r in rows).most_common(1)[0][0]


def append_run(path, entry):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    data["runs"].append(entry)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_details(path, rows):
    """One line per ticket, so every score can be checked by hand."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "gold_status", "status", "gold_area", "area", "gold_type", "type",
                    "gold_doc_rank", "top_hit", "error", "decided_by", "response"])
        for r in rows:
            g = r["gold"]
            rank = "n/a" if not g["docs"] else r["rank"] or "not found"
            w.writerow([g["id"], g["status"], r["status"], "|".join(g["areas"]), r["area"],
                        "|".join(g["types"]), r["type"], rank, r["top_hit"], r["error"] or "",
                        r["decided_by"], r["response"]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    p.add_argument("--set", choices=(*SETS, "all"), default="all")
    p.add_argument("--no-save", action="store_true", help="print the scores without recording them")
    args = p.parse_args()

    sys.path.insert(0, str(ROOT / "code"))
    from pipeline import run_pipeline

    for name in SETS if args.set == "all" else (args.set,):
        rows = evaluate(load_set(name), run_pipeline, args.retriever)
        entry = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "set": name,
                 "labels": SETS[name],
                 "commit": current_commit(), "retriever": args.retriever, **summarise(rows)}
        print(f"\n{name} ({entry['labels']} labels)")
        for key, value in entry.items():
            print(f"  {key:26} {value}")
        if entry["errors"] == entry["n"]:
            sys.exit("Every ticket failed, so nothing was recorded.")
        if not args.no_save:
            append_run(HERE / "results.json", entry)
            write_details(HERE / "details" / f"{name}_{args.retriever}_{entry['mode']}.csv", rows)


if __name__ == "__main__":
    main()
