"""Load the synthetic applicants and the FAQ into the database.

    uv run python -m app.seed            # fill an empty database (used by the Docker entrypoint)
    uv run python -m app.seed --reset    # delete the case data and load it again

The FAQ can come from a local file or from S3 (FAQ_SOURCE=s3://bucket/faq.json). On AWS the EC2 instance role
gives read access to that one bucket, so no keys are stored anywhere.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import date
from pathlib import Path

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from . import rag
from .config import get_settings
from .db import Applicant, Case, CaseDocument, make_engine, make_sessionmaker
from .rag import Embedder


def read_faq(source: str) -> list[dict]:
    if source.startswith("s3://"):
        import boto3

        bucket, _, key = source.removeprefix("s3://").partition("/")
        body = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
        return json.loads(body)
    return json.loads(Path(source).read_text(encoding="utf-8"))


async def is_empty(sessions: async_sessionmaker) -> bool:
    async with sessions() as session:
        return (await session.scalar(select(func.count()).select_from(Case))) == 0


async def seed(sessions: async_sessionmaker, embedder: Embedder, data_dir: Path, faq_source: str) -> None:
    applicants = json.loads((data_dir / "applicants.json").read_text(encoding="utf-8"))
    async with sessions() as session:
        for model in (CaseDocument, Case, Applicant):  # children first, because of the foreign keys
            await session.execute(delete(model))
        for a in applicants:
            c = a["case"]
            case = Case(ref=c["ref"], institution=c["institution"], degree=c["degree"], status=c["status"],
                        opened_on=date.fromisoformat(c["opened_on"]),
                        expected_by=date.fromisoformat(c["expected_by"]) if c["expected_by"] else None,
                        fee_due_usd=c["fee_due_usd"],
                        documents=[CaseDocument(**d) for d in c["documents"]])
            session.add(Applicant(id=a["id"], full_name=a["full_name"],
                                  date_of_birth=date.fromisoformat(a["date_of_birth"]),
                                  passport_number=a["passport_number"], email=a["email"],
                                  preferred_language=a["preferred_language"], cases=[case]))
        await session.commit()
        await rag.load_faq(session, embedder, read_faq(faq_source))


async def main(reset: bool) -> None:
    settings = get_settings()
    engine = make_engine(settings.database_url)
    sessions = make_sessionmaker(engine)
    if reset or await is_empty(sessions):
        embedder = rag.build_embedder(settings.embedder, settings.embed_model, settings.embed_base_url)
        await seed(sessions, embedder, settings.data_dir, settings.faq_source)
        print("loaded synthetic data")
    else:
        print("database already has data; use --reset to reload")
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true")
    asyncio.run(main(parser.parse_args().reset))
