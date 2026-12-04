from pydantic import BaseModel, Field, field_validator


class IngestTextRequest(BaseModel):
    source: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=200_000)


class IngestTextResponse(BaseModel):
    document_id: str
    source: str
    status: str
    chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("question", mode="before")
    @classmethod
    def question_must_contain_text(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("Escribe al menos una palabra, frase o término para buscar.")
        return value


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    text: str
    score: float
    citation: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[str]
    retrieved: list[RetrievedChunk]
