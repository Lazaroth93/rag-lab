---
name: RAG Feature Development
description: Implement a RAG Lab capability across FastAPI, retrieval, the browser UI, documentation, and tests.
---

# Feature development workflow

Use this workflow for end-to-end product changes that touch the API, retrieval, or local web interface.

1. Read `AGENTS.md`, the relevant route/model/service code, `src/rag_lab/static/index.html`, and current tests.
2. State the actual user-visible behavior and limits. Preserve the local-first, no-secret workflow unless the request explicitly expands scope.
3. Keep responsibilities separate: request validation in API/models, parsing or retrieval in focused modules, UI requests to same-origin API routes.
4. Treat all user/document text as untrusted. Use `textContent` for browser output, validate uploads server-side, and keep resource usage bounded.
5. Add automated tests for API success and failure behavior. Add unit tests for the core logic; do not treat an HTTP status test as a complete browser/visual test.
6. Update README setup, supported features, architecture, and limitations when behavior changes.
7. Run:

   ```bash
   python -m pytest -q
   python -m ruff check --no-cache .
   python -m rag_lab.evaluate
   ```

8. Confirm no secrets, user documents, caches, or build outputs were added. Summarize changed behavior, test results, and anything not verified manually.

