import re

from rag_lab.store import IngestResult, InMemoryStore


def split_text(text: str, max_chars: int = 800) -> list[str]:
    """Split on paragraph and numbered-document headings before wrapping long passages."""
    sections = re.split(r"(?im)(?=^\s*(?:DOCUMENTO|DOCUMENT)\s+\d+\s*:)", text)
    chunks: list[str] = []
    for section in sections:
        paragraphs = [
            re.sub(r"\s+", " ", paragraph).strip()
            for paragraph in section.split("\n\n")
        ]
        paragraphs = [paragraph for paragraph in paragraphs if paragraph]
        current = ""

        for paragraph in paragraphs:
            while len(paragraph) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                split_at = paragraph.rfind(" ", 0, max_chars + 1)
                if split_at <= 0:
                    split_at = max_chars
                chunks.append(paragraph[:split_at].strip())
                paragraph = paragraph[split_at:].strip()

            if not paragraph:
                continue
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = paragraph

        if current:
            chunks.append(current)
    return chunks


def ingest_text(store: InMemoryStore, source: str, text: str) -> IngestResult:
    chunks = split_text(text)
    return store.add(source=source, text=text, chunks=chunks)
