import asyncio

from app import rag
from app.rag import HashingEmbedder, normalize
from evals.run_retrieval import measure


def embed(text: str) -> list[float]:
    return asyncio.run(HashingEmbedder().embed([text]))[0]


def test_hashing_embedder_is_deterministic_and_normalised():
    a, b = embed("How much is the fee?"), embed("How much is the fee?")
    assert a == b and len(a) == 256
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9


def test_arabic_normalisation_folds_letter_forms_and_diacritics():
    assert normalize("أَحْمَد") == normalize("احمد")
    assert normalize("المدرسة") == normalize("المدرسه")
    assert normalize("مستشفى") == normalize("مستشفي")


def test_similar_texts_are_closer_than_unrelated_ones():
    q = embed("verification fee price")
    assert rag.cosine(q, embed("How much does a verification cost? The fee is 120 dollars.")) > rag.cosine(
        q, embed("Upload your consent form"))


async def test_search_returns_distinct_entries_with_scores(sessions):
    async with sessions() as s:
        hits = await rag.search(s, HashingEmbedder(), "كم رسوم التحقق؟", k=3)
    assert len({h.faq_id for h in hits}) == 3
    assert hits[0].faq_id == "faq-01" and hits[0].language == "ar"
    assert hits[0].score >= hits[1].score >= hits[2].score


async def test_retrieval_recall_at_3_meets_the_gate(sessions):
    report = await measure(sessions, HashingEmbedder())
    assert report["questions"] == 40
    assert report["recall_at_3"] >= 0.8, report["misses"]
