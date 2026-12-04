from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag_lab.pdf import PdfExtractionError, extract_pdf_text

FIXTURE = Path(__file__).parent / "fixtures" / "sample-selectable-text.pdf"


def test_extracts_selectable_text_from_pdf_fixture() -> None:
    text = extract_pdf_text(FIXTURE.read_bytes())

    assert "pgvector stores embeddings in PostgreSQL" in text


def test_rejects_non_pdf_bytes() -> None:
    with pytest.raises(PdfExtractionError, match="not a valid PDF"):
        extract_pdf_text(b"this is a text file")


def test_explains_scanned_pdf_requires_ocr() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    pdf = BytesIO()
    writer.write(pdf)

    with pytest.raises(PdfExtractionError, match="require OCR"):
        extract_pdf_text(pdf.getvalue())
