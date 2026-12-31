"""Triage tickets from the terminal.

python code/main.py                          all tickets -> support_tickets/output.csv
python code/main.py --ticket "..."           one ticket, printed step by step
python code/main.py --retriever hybrid       words and meaning together
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import embeddings
import llm
from pipeline import RetrieverUnavailable, run_pipeline
from retriever import RETRIEVERS

TICKETS_DIR = config.REPO_ROOT / "support_tickets"
COLUMNS = ["issue", "subject", "company", "response", "product_area", "status", "request_type", "justification"]


def show(trace: dict) -> None:
    for s in trace["stages"]:
        note = f"skipped: {s['skipped']}" if "skipped" in s else ""
        if s["name"] == "safety":
            note = ", ".join(c["id"] for c in s["data"]["checks"] if not c["passed"]) or "all checks passed"
        elif s["name"] == "route":
            note = f"{s['data']['company'] or 'unknown'} ({s['data']['method']})"
        elif s["name"] == "retrieve":
            hits = list(s["data"]["lists"].values())[-1]
            note = f"{s['data']['searched']} chunks searched, best: {hits[0]['title'] if hits else 'none'}"
        elif s["name"] == "policy":
            note = ", ".join(r["id"] for r in s["data"]["rules"] if r["fired"]) or "no rule fired"
        print(f"  {s['name']:<10}{s['ms']:>8.1f} ms  {note}")
    r = trace["result"]
    print(f"\nmode: {trace['mode']}\nstatus: {r['status']}\nrequest_type: {r['request_type']}\nproduct_area: {r['product_area']}")
    print(f"justification: {r['justification']}\n\n{r['response']}")


def run_csv(source: Path, target: Path, retriever: str) -> None:
    with source.open(encoding="utf-8", newline="") as f:
        rows = [{k.strip().lower(): v or "" for k, v in r.items()} for r in csv.DictReader(f)]
    traces = []
    for i, r in enumerate(rows, 1):
        t = run_pipeline(r["issue"], r.get("subject"), r.get("company"), retriever)
        traces.append(t)
        print(f"{i:>3}/{len(rows)}  {t['result']['status']:<10}{t['result']['request_type']:<16}{t['result']['product_area']}")
    with target.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, **t["result"]} for r, t in zip(rows, traces))
    modes = Counter(t["mode"] for t in traces)
    # Kept beside the CSV, so nobody mistakes an offline run for a model run.
    info = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "retriever": retriever, "modes": dict(modes),
            "model": config.provider().model if modes["llm"] else None, "tickets": len(rows),
            "status": dict(Counter(t["result"]["status"] for t in traces))}
    target.with_name(target.stem + "_run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {target}  (mode: {', '.join(modes)}, search: {retriever})")
    if modes["offline"]:
        print("Offline replies quote the best article. Set GROQ_API_KEY for written answers.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=TICKETS_DIR / "support_tickets.csv")
    ap.add_argument("--output", type=Path, default=TICKETS_DIR / "output.csv")
    ap.add_argument("--retriever", choices=RETRIEVERS,
                    help="default: hybrid, or bm25 if the embedding model can't be loaded")
    ap.add_argument("--ticket", help="triage this one text instead of a CSV")
    ap.add_argument("--subject", default="")
    ap.add_argument("--company", default=None)
    a = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # old Windows terminals can't print every character
        stream.reconfigure(errors="replace")
    if a.retriever is None:
        a.retriever = "hybrid" if embeddings.available() else "bm25"
        if a.retriever == "bm25":
            print("The embedding model can't be loaded, so this run uses keyword search (bm25).", file=sys.stderr)
    try:
        if a.ticket is not None:
            show(run_pipeline(a.ticket, a.subject, a.company, a.retriever))
        else:
            run_csv(a.input, a.output, a.retriever)
    except (RetrieverUnavailable, llm.LLMUnavailable) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
