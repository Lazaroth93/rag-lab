# Instructions for coding agents

## Project scope

RAG Lab is a local, measurable retrieval prototype. It currently uses TF-IDF and an in-memory store; answers are extractive and cited. There is no LLM, persistent database, authentication, or production deployment.

Do not describe planned capabilities as implemented. Keep the README, API behavior, evaluation, and these instructions consistent with the code.

## Repository map

- `src/rag_lab/main.py`: FastAPI routes and application lifecycle.
- `src/rag_lab/ingestion.py`: text splitting and chunk creation.
- `src/rag_lab/pdf.py`: bounded PDF text extraction; no OCR.
- `src/rag_lab/retrieval.py`: TF-IDF retrieval and lexical relevance checks.
- `src/rag_lab/static/index.html`: same-origin HTML/CSS/JavaScript UI.
- `src/rag_lab/store.py`: in-memory document and chunk store.
- `data/corpus.json`, `data/eval/questions.jsonl`: smoke-evaluation data.
- `tests/`: offline unit and API tests.
- `.opencode/skills/`: repository-specific OpenCode workflows.

## Development rules

1. Keep changes small and follow the existing `src/` layout and Python 3.11+ style.
2. Keep API and retrieval behavior deterministic and testable without network access, API keys, or cloud services.
3. Add or update tests for behavior changes, including failures and unanswerable queries where relevant.
4. Treat TF-IDF scores as heuristic relevance signals, never as calibrated confidence.
5. Preserve source identifiers and citations. Keep numbered document headings together in their own chunks.
6. Bound uploads and parsing work. PDF extraction supports selectable text only; do not imply scanned-PDF OCR support.
7. In browser JavaScript, render document/query content with safe DOM APIs such as `textContent`; do not interpolate untrusted content into HTML.
8. Never commit secrets, user-provided documents, private data, generated caches, or build artifacts. Use small synthetic fixtures unless a public fixture has clear provenance and a license.
9. Update `README.md` when supported formats, run instructions, limitations, or evaluation methodology change.
10. Do not claim browser interaction was tested unless it was actually exercised in a browser; API tests do not verify visual behavior.

## Verification

From the repository root, install development dependencies if needed and run:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check --no-cache .
python -m rag_lab.evaluate
```

All automated tests must pass and lint must be clean before considering a change complete. Report evaluation counts and limitations alongside metrics; the checked-in evaluation set is a small smoke test, not a general benchmark.

## OpenCode skills

Use the matching workflow when it applies:

- `rag-evaluation`: change retrieval evaluation questions, corpus, or metrics.
- `rag-document-ingestion`: add or modify a document format or parser.
- `rag-feature-development`: implement an API/UI feature across the app.
