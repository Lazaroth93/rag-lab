from rag_lab.ingestion import ingest_text
from rag_lab.retrieval import TfidfRetriever
from rag_lab.store import InMemoryStore


def test_focused_accented_query_can_match_below_primary_cutoff() -> None:
    text = (
        "DOCUMENTO HISTORICO CRISTOBAL COLON. En 1492 Cristóbal Colón dirigió "
        "una expedición al continente americano. "
        + " ".join(
            "hecho historia documento investigacion periodo sociedad gobierno cultura "
            "territorio archivo cronica fuente estudio analisis contexto region poblacion "
            "cambio epoca relato"
            for _ in range(25)
        )
    )
    store = InMemoryStore()
    ingest_text(store, "history.txt", text)

    results = TfidfRetriever(store, min_score=0.99).search("Cristóbal Colón")

    assert results
    assert results[0][0].source == "history.txt"
    assert results[0][1] < 0.99


def test_focused_fallback_does_not_accept_weak_keyword_overlap() -> None:
    store = InMemoryStore()
    ingest_text(
        store,
        "cloud-run.md",
        "Cloud Run runs containerized services without requiring server management.",
    )

    results = TfidfRetriever(store).search("What is the monthly price of this cloud service?")

    assert results == []
