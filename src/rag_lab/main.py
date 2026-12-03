from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from rag_lab.ingestion import ingest_text
from rag_lab.models import (
    IngestTextRequest,
    IngestTextResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)
from rag_lab.retrieval import TfidfRetriever
from rag_lab.store import InMemoryStore

store = InMemoryStore()
retriever = TfidfRetriever(store)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    store.clear()


app = FastAPI(
    title="RAG Lab",
    description="Milestone 1: a local, measurable lexical retrieval baseline with source citations.",
    version="0.1.0",
    lifespan=lifespan,
)

UI_PATH = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(UI_PATH)


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/documents/text", response_model=IngestTextResponse, status_code=201)
def add_text(request: IngestTextRequest) -> IngestTextResponse:
    result = ingest_text(store, request.source, request.text)
    return IngestTextResponse(
        document_id=result.document_id,
        source=result.source,
        status=result.status,
        chunks=len(result.chunks),
    )


@app.post("/v1/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    results = retriever.search(request.question, request.top_k)
    if not results:
        raise HTTPException(status_code=404, detail="No relevant passages found.")

    retrieved = [
        RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            source=chunk.source,
            text=chunk.text,
            score=score,
            citation=f"[{index}] {chunk.source} (chunk {chunk.id})",
        )
        for index, (chunk, score) in enumerate(results, start=1)
    ]
    answer = f"{retrieved[0].text} [1]"
    return QueryResponse(
        question=request.question,
        answer=answer,
        citations=[item.citation for item in retrieved],
        retrieved=retrieved,
    )


@app.post("/v1/search", response_model=list[RetrievedChunk])
def search(request: QueryRequest) -> list[RetrievedChunk]:
    results = retriever.search(request.question, request.top_k)
    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            source=chunk.source,
            text=chunk.text,
            score=score,
            citation=f"{chunk.source} (chunk {chunk.id})",
        )
        for chunk, score in results
    ]
