"""Text extraction and validation for selectable-text PDF documents."""

from io import BytesIO

from pypdf import PdfReader

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 100
MAX_EXTRACTED_CHARS = 200_000


class PdfExtractionError(ValueError):
    """The uploaded file is not a supported, readable text PDF."""


class PdfTooLargeError(PdfExtractionError):
    """The PDF exceeds a configured size or page limit."""


def extract_pdf_text(content: bytes) -> str:
    """Extract selectable text from a bounded PDF; OCR is intentionally unsupported."""
    if not content:
        raise PdfExtractionError("The PDF is empty.")
    if len(content) > MAX_PDF_BYTES:
        raise PdfTooLargeError("The PDF exceeds the 10 MB upload limit.")
    if not content.startswith(b"%PDF-"):
        raise PdfExtractionError("The uploaded file is not a valid PDF.")

    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            raise PdfExtractionError("Password-protected PDFs are not supported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise PdfTooLargeError("The PDF exceeds the 100-page limit.")

        pages = []
        total_chars = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total_chars += len(text)
            if total_chars > MAX_EXTRACTED_CHARS:
                raise PdfTooLargeError("Extracted text exceeds the 200,000-character limit.")
            if text.strip():
                pages.append(text.strip())
    except PdfExtractionError:
        raise
    except Exception as error:
        raise PdfExtractionError("The PDF could not be read.") from error

    extracted = "\n\n".join(pages).strip()
    if not extracted:
        raise PdfExtractionError(
            "No selectable text was found. Scanned/image-only PDFs require OCR and are not "
            "supported yet."
        )
    return extracted
