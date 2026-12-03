"""Retrieval eval: for each question in evals/retrieval.jsonl, is the expected FAQ entry in the top 3?

    uv run python evals/run_retrieval.py                 # prints recall@3 for English, Arabic and overall
    uv run python evals/run_retrieval.py --min 0.8       # exits with code 1 below the gate (used in CI)

It builds a throw-away SQLite database, so it needs no running services. Set EMBEDDER=openai to measure
a real embedding model on the same questions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from app import rag
from app.config import get_settings
from app.db import create_schema, make_engine, make_sessionmaker
from app.seed import read_faq

QUESTIONS = Path(__file__).with_name("retrieval.jsonl")


async def measure(sessions, embedder: rag.Embedder, k: int = 3) -> dict:
    """recall@k per language and overall, plus the questions that missed."""
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    found: dict[str, list[bool]] = {"en": [], "ar": []}
    misses = []
    async with sessions() as session:
        for row in rows:
            hits = await rag.search(session, embedder, row["question"], k=k)
            ok = row["expected"] in [h.faq_id for h in hits]
            found[row["language"]].append(ok)
            if not ok:
                misses.append({"id": row["id"], "expected": row["expected"], "got": [h.faq_id for h in hits]})
    every = found["en"] + found["ar"]
    return {
        "embedder": embedder.name,
        "questions": len(every),
        "recall_at_3": round(sum(every) / len(every), 3),
        "recall_at_3_en": round(sum(found["en"]) / len(found["en"]), 3),
        "recall_at_3_ar": round(sum(found["ar"]) / len(found["ar"]), 3),
        "misses": misses,
    }


async def main(min_recall: float | None) -> int:
    settings = get_settings()
    embedder = rag.build_embedder(settings.embedder, settings.embed_model, settings.embed_base_url)
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(f"sqlite+aiosqlite:///{tmp}/retrieval.db")
        await create_schema(engine)
        sessions = make_sessionmaker(engine)
        async with sessions() as session:
            await rag.load_faq(session, embedder, read_faq(settings.faq_source))
        report = await measure(sessions, embedder)
        await engine.dispose()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if min_recall is not None and report["recall_at_3"] < min_recall:
        print(f"FAIL: recall@3 {report['recall_at_3']} is below {min_recall}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAQ retrieval eval (recall@3)")
    parser.add_argument("--min", type=float, default=None, help="fail below this overall recall@3")
    sys.exit(asyncio.run(main(parser.parse_args().min)))
