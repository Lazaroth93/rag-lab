# RAG Lab

An evaluated retrieval-augmented generation service, built in small, testable milestones. The first milestone is a deterministic retrieval baseline: ingest text, split it into chunks, find relevant passages, and return source-linked excerpts. It deliberately does not call an LLM yet.

**Status:** Local retrieval baseline with a simple web interface.
**Demo:** Run locally; no hosted demo yet.

## Why this project

Many RAG demos show a chat response but do not show whether retrieval found the right evidence. RAG Lab starts with a measurable baseline, then will compare lexical, vector, and hybrid retrieval before adding generated answers.

## My contribution

Personal project by [Andrés Lázaro](https://github.com/Lazaroth93).

## Features

- Text ingestion with content-hash deduplication.
- Paragraph-aware chunking with source metadata.
- TF-IDF retrieval baseline with ranked results and a conservative minimum relevance threshold.
- Extractive answer that quotes a retrieved chunk and includes a citation.
- Browser UI to upload `.txt` or `.pdf` files, paste text, ask questions, and inspect cited passages.
- A versioned evaluation set with answerable and unanswerable queries.
- API tests that run locally without API keys or cloud services.

## Architecture

```mermaid
flowchart LR
    Browser[Web UI] --> API[FastAPI]
    Client --> API
    API --> Ingest[Ingestion and chunking]
    Ingest --> Store[(In-memory document store)]
    API --> Search[TF-IDF retrieval baseline]
    Search --> Store
    Search --> Cite[Extractive answer and source citation]
    Cite --> Client
```

The in-memory store is an intentional first milestone, not the final architecture. Later milestones will add PostgreSQL/pgvector persistence, dense and hybrid retrieval, a golden evaluation set, and only then an optional LangGraph flow if measurements justify it.

## Tech stack

| Area | Technologies |
|---|---|
| API / UI | Python 3.11+, FastAPI, Pydantic, HTML/CSS/JavaScript |
| Baseline retrieval | scikit-learn TF-IDF |
| Tests | pytest, HTTPX |

## Requirements

- Python 3.11+
- pip

## Configuration

No API key or external service is required for Milestone 1. `.env.example` is a placeholder for later configuration; never put real credentials in the repository.

## Run locally

```bash
git clone https://github.com/Lazaroth93/rag-lab.git
cd rag-lab
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and start:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
uvicorn rag_lab.main:app --reload
```

Open `http://127.0.0.1:8000/` for the web interface or `/docs` for the API documentation.

The interface uploads plain-text content to the local API; it does not store files on disk. The API's current in-memory store is shared with the UI and is cleared when the server restarts.

## Quick API example

```bash
curl -X POST http://127.0.0.1:8000/v1/documents/text \
  -H "Content-Type: application/json" \
  -d "{\"source\":\"sample.txt\",\"text\":\"PostgreSQL supports full-text search and vector similarity through pgvector.\"}"
```

```bash
curl -X POST http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"How can PostgreSQL search vectors?\",\"top_k\":3}"
```

The query endpoint returns a quoted passage and its source citation; it does not claim to generate a novel answer.

The API also accepts a raw PDF upload (maximum 10 MB and 100 pages):

```bash
curl -X POST "http://127.0.0.1:8000/v1/documents/pdf?filename=manual.pdf" \
  -H "Content-Type: application/pdf" \
  --data-binary "@manual.pdf"
```

Only PDFs with selectable text are supported. Scanned/image-only documents require OCR and are rejected with an explanatory error. Extracted text is limited to 200,000 characters.

## Tests and verification

```bash
python -m pytest
python -m rag_lab.evaluate
```

The tests cover chunking, PDF text extraction, duplicate ingestion, API validation, retrieval, and citation references. Retrieval combines a TF-IDF score threshold with a minimum 60% overlap of meaningful, accent-normalized query terms in the same chunk; this lets focused names match even when a long chunk dilutes cosine similarity, while rejecting weak keyword coincidences. This is a lexical heuristic, not calibrated confidence, and cannot infer synonyms. The evaluation reports answerable Hit@k/MRR@k separately from the unanswerable retrieval rate; its small synthetic corpus is a regression smoke test, not a general benchmark or a measure of answer quality.

## Evaluation

The checked-in synthetic corpus and questions make local regression checks reproducible. The corpus is deliberately small and hand-authored; its metrics are only a smoke baseline, not evidence of general retrieval quality. Queries and expected sources should be reviewed before expanding the set, and results should be split by query type before vector search is introduced.

## Limitations

- Documents are held in memory and disappear when the process restarts.
- TF-IDF is a lexical baseline; it does not understand semantic paraphrases.
- Relevance cutoffs need continued calibration with a larger, reviewed question set; lexical matching can miss synonyms and paraphrases.
- The answer is extractive, not LLM-generated.
- This local demo has no authentication and must not be exposed as a public service.
- The browser UI accepts `.txt` and `.pdf`; Word and other formats are not parsed.
- PDF extraction does not perform OCR, preserve layout, or reliably extract complex tables.

## Roadmap

1. **M1 — Retrieval baseline:** text ingestion, chunking, TF-IDF, citations, tests.
2. **M2 — Reproducible evaluation:** expand the golden questions, add answerable/unanswerable cases and compare retrieval configurations. *(Initial small set added; needs broader human review.)*
3. **M3 — Persistence and semantic retrieval:** PostgreSQL/pgvector and embedding-provider interface.
4. **M4 — Hybrid retrieval:** compare lexical, vector, and fused results.
5. **M5 — Optional generation/orchestration:** cited answers, refusal checks, and LangGraph only if it adds measurable value.

## License

MIT. See [LICENSE](LICENSE).
