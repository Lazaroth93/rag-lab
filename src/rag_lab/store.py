from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    text: str


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    source: str
    status: str
    chunks: tuple[Chunk, ...]


class InMemoryStore:
    """Small in-memory implementation used by the first milestone and tests."""

    def __init__(self) -> None:
        self._documents: dict[str, IngestResult] = {}

    @staticmethod
    def document_id(source: str, text: str) -> str:
        return sha256(f"{source}\0{text}".encode()).hexdigest()[:16]

    def add(self, source: str, text: str, chunks: list[str]) -> IngestResult:
        document_id = self.document_id(source, text)
        if document_id in self._documents:
            previous = self._documents[document_id]
            return IngestResult(document_id, source, "unchanged", previous.chunks)

        stored_chunks = tuple(
            Chunk(
                id=f"{document_id}-{index:04d}",
                document_id=document_id,
                source=source,
                text=chunk,
            )
            for index, chunk in enumerate(chunks, start=1)
        )
        result = IngestResult(document_id, source, "created", stored_chunks)
        self._documents[document_id] = result
        return result

    def chunks(self) -> list[Chunk]:
        return [chunk for document in self._documents.values() for chunk in document.chunks]

    def clear(self) -> None:
        self._documents.clear()
