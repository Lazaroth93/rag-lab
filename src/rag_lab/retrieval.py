import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer

from rag_lab.store import Chunk, InMemoryStore

STOP_WORDS = {
    "a", "al", "de", "del", "el", "en", "es", "esta", "fue", "la", "las", "lo", "los",
    "o", "para", "por", "que", "se", "su", "un", "una", "y", "con", "como", "cuando",
    "donde", "quien", "quienes", "cual", "cuales", "the", "an", "and", "or", "of", "to",
    "in", "on", "for", "by", "is", "are", "was", "were", "it", "this", "that", "who",
    "what", "how", "when", "which", "where", "does", "do", "did", "can", "with", "from",
    "should", "without",
}


def _terms(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
    tokens = set()
    for token in re.findall(r"\w+", ascii_text):
        if token.endswith("ized") and len(token) > 6:
            token = token[:-4]
        elif token.endswith("ing") and len(token) > 6:
            token = token[:-3]
            if token.endswith("ag"):
                token += "e"
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        tokens.add(token)
    content = {token for token in tokens if token not in STOP_WORDS and len(token) > 1}
    return content or tokens


class TfidfRetriever:
    """Lexical baseline with a high-precision cutoff and a focused-query fallback."""

    def __init__(
        self,
        store: InMemoryStore,
        min_score: float = 0.2,
        fallback_min_score: float = 0.05,
        fallback_min_coverage: float = 0.6,
    ) -> None:
        self.store = store
        self.min_score = min_score
        self.fallback_min_score = fallback_min_score
        self.fallback_min_coverage = fallback_min_coverage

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
        query_terms = _terms(query)
        relevant = []
        for chunk, raw_score in ranked:
            score = float(raw_score)
            chunk_terms = _terms(chunk.text)
            coverage = len(query_terms & chunk_terms) / len(query_terms) if query_terms else 0
            enough_lexical_coverage = coverage >= self.fallback_min_coverage
            passes_primary = score >= self.min_score and enough_lexical_coverage
            passes_focused_fallback = (
                score >= self.fallback_min_score and enough_lexical_coverage
            )
            if passes_primary or passes_focused_fallback:
                relevant.append((chunk, score))
            if len(relevant) == top_k:
                break
        return relevant
