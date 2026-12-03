from rag_lab.ingestion import split_text


def test_split_text_preserves_content_and_respects_chunk_limit() -> None:
    text = "First paragraph.\n\n" + ("Long sentence " * 20)
    chunks = split_text(text, max_chars=50)

    assert len(chunks) > 1
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert "First paragraph." in chunks[0]
    rebuilt = " ".join(chunks)
    assert rebuilt.startswith("First paragraph.")
    assert rebuilt.count("Long sentence") == 20


def test_split_text_drops_empty_paragraphs() -> None:
    assert split_text("\n\nOne paragraph.\n\n") == ["One paragraph."]
