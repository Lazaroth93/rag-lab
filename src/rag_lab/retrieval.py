from sklearn.feature_extraction.text import TfidfVectorizer

from rag_lab.store import Chunk, InMemoryStore


class TfidfRetriever:
    """Lexical baseline; later milestones can implement the same interface with pgvector."""

    def __init__(self, store: InMemoryStore, min_score: float = 0.2) -> None:
        self.store = store
        self.min_score = min_score

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        chunks = self.store.chunks()
        if not chunks:
            return []

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
        matrix = vectorizer.fit_transform([chunk.text for chunk in chunks])
        query_vector = vectorizer.transform([query])
        scores = (matrix @ query_vector.T).toarray().ravel()
        ranked = sorted(
            zip(chunks, scores, strict=True),
            key=lambda item: (-float(item[1]), item[0].id),
        )
        return [
            (chunk, float(score))
            for chunk, score in ranked[:top_k]
            if score >= self.min_score
        ]
