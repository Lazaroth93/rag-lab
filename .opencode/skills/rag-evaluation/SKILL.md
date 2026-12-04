---
name: RAG Evaluation
description: Extend or review RAG retrieval evaluation data, relevance metrics, and unanswerable-query behavior.
---

# RAG evaluation workflow

Use this workflow when changing the corpus, evaluation questions, ranking behavior, thresholds, or retrieval metrics.

1. Read the current retrieval implementation, `data/corpus.json`, `data/eval/questions.jsonl`, and the evaluation notes in `README.md`.
2. Keep answerable and unanswerable questions explicit. Each answerable case must identify its expected source; use `null` for unanswerable cases.
3. Prefer realistic paraphrases and multiple query lengths. Include focused entity/name lookups and queries with plausible keyword overlap but no answer.
4. Keep test data small, synthetic, and deterministic. Do not copy a user's private documents into the repository.
5. Do not tune a threshold solely to make the same evaluation set look good. Describe any threshold as heuristic, and call out evaluation leakage or a need for a held-out set.
6. Run:

   ```bash
   python -m pytest -q
   python -m ruff check --no-cache .
   python -m rag_lab.evaluate
   ```

7. Report answerable Hit@k/MRR@k and unanswerable retrieval rate with the number and nature of examples. Never present the small smoke set as a general benchmark or a measure of generated-answer quality.

