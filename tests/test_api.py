from pathlib import Path

from fastapi.testclient import TestClient

from rag_lab.main import app, store

PDF_FIXTURE = Path(__file__).parent / "fixtures" / "sample-selectable-text.pdf"


def setup_function() -> None:
    store.clear()


def test_home_serves_the_rag_lab_interface() -> None:
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Añade una fuente" in response.text
    assert ".pdf (10 MB)" in response.text
    assert "Fragmentos recuperados" in response.text
    assert "Escribe al menos una palabra, frase o término para buscar." in response.text


def test_ingest_and_query_returns_a_source_citation() -> None:
    with TestClient(app) as client:
        ingested = client.post(
            "/v1/documents/text",
            json={
                "source": "pgvector.md",
                "text": "PostgreSQL can store vector embeddings with the pgvector extension.",
            },
        )
        result = client.post(
            "/v1/query",
            json={"question": "How does PostgreSQL store vector embeddings?"},
        )

    assert ingested.status_code == 201
    assert ingested.json()["status"] == "created"
    assert result.status_code == 200
    assert "pgvector" in result.json()["answer"]
    assert result.json()["citations"][0].startswith("[1] pgvector.md")


def test_pdf_upload_ingests_extracted_text_for_search() -> None:
    with TestClient(app) as client:
        ingested = client.post(
            "/v1/documents/pdf?filename=pgvector-guide.pdf",
            content=PDF_FIXTURE.read_bytes(),
            headers={"content-type": "application/pdf"},
        )
        result = client.post(
            "/v1/query",
            json={"question": "Where are pgvector embeddings stored?"},
        )

    assert ingested.status_code == 201
    assert ingested.json()["source"] == "pgvector-guide.pdf"
    assert result.status_code == 200
    assert "PostgreSQL" in result.json()["answer"]
    assert result.json()["citations"][0].startswith("[1] pgvector-guide.pdf")


def test_pdf_upload_rejects_other_file_types() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/v1/documents/pdf?filename=notes.txt",
            content=b"plain text",
        )

    assert response.status_code == 415


def test_reingesting_identical_source_and_text_is_idempotent() -> None:
    payload = {"source": "notes.txt", "text": "Pub/Sub delivers messages asynchronously."}
    with TestClient(app) as client:
        first = client.post("/v1/documents/text", json=payload)
        second = client.post("/v1/documents/text", json=payload)

    assert first.json()["document_id"] == second.json()["document_id"]
    assert first.json()["status"] == "created"
    assert second.json()["status"] == "unchanged"


def test_query_without_relevant_documents_returns_404() -> None:
    store.add(
        "known.txt",
        "This document discusses cloud services and database migrations.",
        ["This document discusses cloud services and database migrations."],
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/query", json={"question": "How are customer credit cards encrypted?"}
        )

    assert response.status_code == 404


def test_invalid_top_k_is_rejected() -> None:
    with TestClient(app) as client:
        response = client.post("/v1/search", json={"question": "vector", "top_k": 0})

    assert response.status_code == 422


def test_whitespace_only_query_is_rejected_with_helpful_message() -> None:
    with TestClient(app) as client:
        response = client.post("/v1/query", json={"question": "   \t  "})

    assert response.status_code == 422
    assert "Escribe al menos una palabra, frase o término para buscar." in str(
        response.json()["detail"]
    )
