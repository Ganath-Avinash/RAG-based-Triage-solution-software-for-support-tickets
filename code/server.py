"""The website and its API, from one command:  python code/server.py"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import llm
import retriever as search
import router
from config import REPO_ROOT
from corpus import COMPANIES
from pipeline import RetrieverUnavailable, run_pipeline

UI_DIR = REPO_ROOT / "ui"
EVALS_FILE = REPO_ROOT / "code" / "evals" / "results.json"
TICKETS = REPO_ROOT / "support_tickets" / "support_tickets.csv"


@asynccontextmanager
async def lifespan(_: FastAPI):
    for company in (None, *COMPANIES):  # build the indexes now, so the first ticket is fast
        search.bm25_index(company)
    threading.Thread(target=search.warm_up, daemon=True).start()  # may download the model
    yield


app = FastAPI(title="Support ticket triage", lifespan=lifespan)


class TicketIn(BaseModel):
    issue: str = Field(max_length=8000)
    subject: str | None = Field(default="", max_length=500)
    company: str | None = Field(default=None, max_length=40)
    retriever: Literal["bm25", "dense", "hybrid"] = "bm25"
    stop_after: Literal["retrieve"] | None = None


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "llm_available": llm.available(), "retrievers": search.usable()}


@app.get("/api/samples")
def samples() -> list[dict]:
    with TICKETS.open(encoding="utf-8", newline="") as f:
        return [
            {"id": i, "company": router.DISPLAY.get(router.normalise_company(r["Company"])),
             "subject": r["Subject"].strip(), "issue": r["Issue"].strip()}
            for i, r in enumerate(csv.DictReader(f), 1)
        ]


@app.post("/api/triage")
def triage(t: TicketIn) -> dict:
    if not t.issue.strip() and not (t.subject or "").strip():
        raise HTTPException(422, "Write the ticket first: the issue is empty.")
    try:
        return run_pipeline(t.issue, t.subject, t.company, t.retriever, t.stop_after)
    except (RetrieverUnavailable, llm.LLMUnavailable) as e:
        raise HTTPException(503, str(e)) from None


@app.get("/api/evals")
def evals() -> dict:
    return json.loads(EVALS_FILE.read_text(encoding="utf-8")) if EVALS_FILE.exists() else {"runs": []}


if UI_DIR.is_dir():  # last, because it answers every path the API does not
    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="default: this computer only")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"Open http://localhost:{a.port} in your browser")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
