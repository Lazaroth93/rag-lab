import json
from pathlib import Path

from rag_lab.ingestion import ingest_text
from rag_lab.retrieval import TfidfRetriever
from rag_lab.store import InMemoryStore

ROOT = Path(__file__).resolve().parents[2]


def evaluate(top_k: int = 3) -> dict[str, float | int]:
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

    retriever = TfidfRetriever(store)
    reciprocal_ranks: list[float] = []
    hits = 0
    for item in questions:
        ranked = retriever.search(item["question"], top_k)
        relevant_rank = next(
            (
                index
                for index, (chunk, _) in enumerate(ranked, start=1)
                if chunk.source == item["expected_source"]
            ),
            None,
        )
        if relevant_rank is not None:
            hits += 1
            reciprocal_ranks.append(1 / relevant_rank)
        else:
            reciprocal_ranks.append(0.0)

    total = len(questions)
    if not total:
        raise ValueError("Evaluation set must contain at least one question.")
    return {
        "questions": total,
        f"hit@{top_k}": round(hits / total, 3),
        f"mrr@{top_k}": round(sum(reciprocal_ranks) / total, 3),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
