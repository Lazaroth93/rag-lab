---
name: RAG Document Ingestion
description: Add or review a RAG document format, parser, chunking behavior, citations, and ingestion tests.
---

# Document ingestion workflow

Use this workflow when adding a file type, changing extraction, normalization, provenance, or chunking.

1. Inspect the current API routes, `ingestion.py`, `pdf.py`, models, UI upload behavior, limits, and existing tests.
2. Define supported input and explicit limits before parsing. Reject unsupported, malformed, encrypted, oversized, or empty content with a useful client-facing error.
3. Preserve the original source name and stable source identifiers in retrieved results and citations.
4. Keep chunk boundaries meaningful: respect paragraphs and explicit numbered-document headings; avoid merging distinct records or sections. Keep chunks within configured limits.
5. Add offline tests using a minimal synthetic fixture. Test successful extraction, malformed input, empty/no-text input, limits, and a query that retrieves the expected source.
6. Do not add OCR or claim scanned-document support unless OCR is actually implemented, configured, and tested. Do not fetch remote documents in unit tests.
7. Update the UI's accepted formats and size guidance, API documentation, README requirements, and limitations together.
8. Run:

   ```bash
   python -m pytest -q
   python -m ruff check --no-cache .
   ```

9. Never commit user-provided documents or sensitive data. Use generated fixtures or properly licensed public samples with documented provenance.

