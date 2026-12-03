"""Retrieval over the FAQ: embed the text, store the vectors, find the closest entries to a question.

On Postgres the search runs inside the database (pgvector cosine distance). On SQLite, used by tests,
the same search runs in Python over the stored JSON vectors.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Float, delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from .db import EMBED_DIM, FaqChunk

_ARABIC_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # tashkeel, superscript alef, tatweel
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize(text: str) -> str:
    """Lower-case, and fold Arabic letter variants so that spelling differences still match."""
    text = _ARABIC_DIACRITICS.sub("", text.lower())
    text = re.sub("[إأآٱ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


class Embedder(Protocol):
    """Anything that turns texts into vectors of length EMBED_DIM."""

    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Offline, deterministic embedder: feature hashing of words and character trigrams.

    It matches shared words and word parts, not meaning, so it is a baseline: a real embedding model must beat it
    on evals/retrieval.jsonl before it replaces it. It needs no network, so tests and CI always work.
    """

    name = "hashing"

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in _WORD.findall(normalize(text)):
            if len(word) < 2:
                continue
            features = [("w:" + word, 1.0)]
            padded = f"#{word}#"
            features += [("c:" + padded[i : i + 3], 0.5) for i in range(len(padded) - 2)]
            for feature, weight in features:
                h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
                sign = 1.0 if h & 1 else -1.0  # a random sign keeps collisions from always adding up
                vec[(h >> 1) % self.dim] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class OpenAIEmbedder:
    """Any OpenAI-compatible embeddings endpoint. `dimensions` keeps the vectors at EMBED_DIM."""

    def __init__(self, model: str, base_url: str | None = None) -> None:
        import openai

        self.client = openai.AsyncOpenAI(base_url=base_url)
        self.model = model
        self.name = f"openai:{model}"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        resp = await self.client.embeddings.create(model=self.model, input=texts, dimensions=EMBED_DIM)
        return [item.embedding for item in resp.data]


def build_embedder(kind: str, model: str = "", base_url: str | None = None) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "openai":
        return OpenAIEmbedder(model, base_url)
    raise ValueError(f"unknown EMBEDDER {kind!r} (hashing | openai)")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


@dataclass
class FaqHit:
    faq_id: str
    language: str
    question: str
    answer: str
    score: float  # cosine similarity, 1.0 = same direction


async def load_faq(session: AsyncSession, embedder: Embedder, entries: list[dict]) -> int:
    """Replace the FAQ table with `entries` (the format of data/faq.json). Returns the number of chunks stored."""
    chunks = [
        FaqChunk(id=f"{e['id']}-{lang}", faq_id=e["id"], topic=e["topic"], language=lang,
                 question=e[lang]["question"], answer=e[lang]["answer"], embedding=[])
        for e in entries
        for lang in ("en", "ar")
    ]
    # Embed question and answer together: questions carry the user's wording, answers the facts.
    vectors = await embedder.embed([f"{c.question}\n{c.answer}" for c in chunks])
    for chunk, vector in zip(chunks, vectors, strict=True):
        chunk.embedding = vector
    await session.execute(delete(FaqChunk))
    session.add_all(chunks)
    await session.commit()
    return len(chunks)


async def search(session: AsyncSession, embedder: Embedder, question: str, k: int = 3) -> list[FaqHit]:
    """The k best FAQ entries for a question, one hit per faq_id (the closer language version wins)."""
    [query] = await embedder.embed([question])
    if session.bind.dialect.name == "postgresql":
        # `<=>` is pgvector's cosine distance operator (0 = same direction); an index can serve this ORDER BY.
        distance = FaqChunk.embedding.op("<=>", return_type=Float)(query)
        rows = (await session.execute(select(FaqChunk, distance).order_by(distance).limit(k * 2))).all()
        scored = [(chunk, 1.0 - float(dist)) for chunk, dist in rows]
    else:
        chunks = (await session.execute(select(FaqChunk))).scalars().all()
        scored = sorted(((c, cosine(query, c.embedding)) for c in chunks), key=lambda pair: pair[1], reverse=True)

    hits: list[FaqHit] = []
    for chunk, score in scored:
        if any(h.faq_id == chunk.faq_id for h in hits):
            continue  # both language versions of one entry are near each other; keep one
        hits.append(FaqHit(chunk.faq_id, chunk.language, chunk.question, chunk.answer, round(score, 4)))
        if len(hits) == k:
            break
    return hits
