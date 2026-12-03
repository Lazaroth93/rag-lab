import json
from pathlib import Path

from rag_lab.ingestion import ingest_text
from rag_lab.retrieval import TfidfRetriever
from rag_lab.store import InMemoryStore

ROOT = Path(__file__).resolve().parents[2]


def evaluate(top_k: int = 3, min_score: float = 0.2) -> dict[str, float | int]:
    store = InMemoryStore()
    corpus = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))
    questions = [
        json.loads(line)
        for line in (ROOT / "data" / "eval" / "questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    for document in corpus:
        ingest_text(store, document["source"], document["text"])

    retriever = TfidfRetriever(store, min_score=min_score)
    reciprocal_ranks: list[float] = []
    answerable_hits = 0
    answerable_count = 0
    unanswerable_count = 0
    unanswerable_retrievals = 0
    for item in questions:
        ranked = retriever.search(item["question"], top_k)
        expected_source = item["expected_source"]
        if expected_source is None:
            unanswerable_count += 1
            if ranked:
                unanswerable_retrievals += 1
            continue

        answerable_count += 1
        relevant_rank = next(
            (
                index
                for index, (chunk, _) in enumerate(ranked, start=1)
                if chunk.source == expected_source
            ),
            None,
        )
        if relevant_rank is not None:
            answerable_hits += 1
            reciprocal_ranks.append(1 / relevant_rank)
        else:
            reciprocal_ranks.append(0.0)

    if not answerable_count:
        raise ValueError("Evaluation set must contain at least one answerable question.")
    if not unanswerable_count:
        raise ValueError("Evaluation set must contain at least one unanswerable question.")
    return {
        "questions": len(questions),
        "answerable_questions": answerable_count,
        f"answerable_hit@{top_k}": round(answerable_hits / answerable_count, 3),
        f"answerable_mrr@{top_k}": round(sum(reciprocal_ranks) / answerable_count, 3),
        "unanswerable_questions": unanswerable_count,
        f"unanswerable_retrieval_rate@{top_k}": round(
            unanswerable_retrievals / unanswerable_count, 3
        ),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
