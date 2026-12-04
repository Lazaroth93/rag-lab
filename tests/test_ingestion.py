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


def test_split_text_keeps_numbered_documents_in_separate_chunks() -> None:
    text = (
        "DOCUMENTO 1: ROMA\nRómulo Augústulo fue depuesto en el año 476.\n"
        "DOCUMENTO 2: HASTINGS\nLa batalla tuvo lugar en 1066.\n"
        "DOCUMENTO 3: COLÓN\nCristóbal Colón llegó a América en 1492."
    )

    chunks = split_text(text)

    assert len(chunks) == 3
    assert "DOCUMENTO 1" in chunks[0]
    assert "DOCUMENTO 2" in chunks[1]
    assert "DOCUMENTO 3" in chunks[2]
    assert all(not ("DOCUMENTO 1" in c and "DOCUMENTO 3" in c) for c in chunks)
