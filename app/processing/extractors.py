"""Document text extraction with OCR fallback for scanned PDFs."""

from collections import Counter
from io import BytesIO
import logging
import os
import re

from PIL import Image
import pymupdf
import pytesseract

from app.config import OCR_MIN_CHARS

logger = logging.getLogger(__name__)

# Zero-width formatting characters and Unicode Private Use Area markers
# (commonly emitted by Google Docs plain-text exports).
INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\ue000-\uf8ff]")
STANDALONE_PAGE_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Clean extracted document text without dropping meaningful content."""
    text = text.replace("\x00", "")
    text = INVISIBLE_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse repeated horizontal spaces inside each line while keeping line breaks.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _normalize_margin_line(line: str) -> str:
    """Normalize a candidate header/footer line for repetition detection."""
    return re.sub(r"\s+", " ", line).strip().lower()


def remove_repeated_headers_footers(pages: list[dict]) -> list[dict]:
    """
    Remove repeated PDF headers and footers across multi-page documents.

    Only runs when a document has at least 3 pages so short documents
    never risk losing real content.
    """
    if len(pages) < 3:
        return pages

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    split_pages = []
    for page in pages:
        lines = [line for line in page["text"].splitlines() if line.strip()]
        split_pages.append((page, lines))
        if lines:
            top_counts[_normalize_margin_line(lines[0])] += 1
            if len(lines) > 1:
                bottom_counts[_normalize_margin_line(lines[-1])] += 1

    min_repeats = max(2, int(len(pages) * 0.6))
    repeated_tops = {
        line for line, count in top_counts.items()
        if count >= min_repeats and len(line) <= 120
    }
    repeated_bottoms = {
        line for line, count in bottom_counts.items()
        if count >= min_repeats and len(line) <= 120
    }

    cleaned_pages = []
    for page, lines in split_pages:
        if lines and (
            _normalize_margin_line(lines[0]) in repeated_tops
            or STANDALONE_PAGE_RE.match(lines[0].strip())
        ):
            lines = lines[1:]

        if lines and (
            _normalize_margin_line(lines[-1]) in repeated_bottoms
            or STANDALONE_PAGE_RE.match(lines[-1].strip())
        ):
            lines = lines[:-1]

        cleaned_text = clean_text("\n".join(lines))
        if cleaned_text:
            cleaned_pages.append({
                "page": page["page"],
                "text": cleaned_text,
            })

    # Safety fallback: never wipe out the entire document.
    return cleaned_pages if cleaned_pages else pages


def _ocr_page(page, page_number: int) -> str:
    """Run Tesseract OCR on a rendered PDF page, failing gracefully."""
    try:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image_bytes = pix.tobytes("png")
        with Image.open(BytesIO(image_bytes)) as image:
            return pytesseract.image_to_string(image, config="--psm 3").strip()
    except Exception as error:
        logger.warning("OCR failed on page %d: %s", page_number, error)
        return ""


def extract_pdf(file_path: str) -> list[dict]:
    """Extract PDF text page by page, falling back to OCR for image-only pages."""
    pages = []
    doc = None

    try:
        doc = pymupdf.open(file_path)

        if doc.is_encrypted:
            raise ValueError("PDF is password-protected.")

        for page_number, page in enumerate(doc, start=1):
            embedded_text = page.get_text("text").strip()
            text = embedded_text

            # If normal text extraction yields very little text, try OCR.
            if len(embedded_text) < OCR_MIN_CHARS:
                ocr_text = _ocr_page(page, page_number)
                if len(ocr_text) >= len(embedded_text):
                    text = ocr_text

            text = clean_text(text)

            if text:
                pages.append({
                    "page": page_number,
                    "text": text,
                })

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(f"PDF extraction failed: {error}") from error

    finally:
        if doc is not None:
            doc.close()

    if not pages:
        raise ValueError("PDF contains no extractable text, even after OCR.")

    return remove_repeated_headers_footers(pages)


def extract_txt(file_path: str) -> list[dict]:
    """Extract text from a TXT or exported Google Doc file."""
    encodings = ["utf-8-sig", "utf-16", "cp1252", "latin-1"]
    text = None

    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as file:
                text = file.read()
            break
        except UnicodeError:
            continue

    if text is None:
        raise ValueError("Unable to decode text file.")

    text = clean_text(text)

    if not text:
        raise ValueError("Text document is empty.")

    return [{"page": 1, "text": text}]


def extract_document(file_path: str, mime_type: str) -> list[dict]:
    """Extract document text based on MIME type."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    if os.path.getsize(file_path) == 0:
        raise ValueError("Document is empty (0 bytes).")

    if mime_type == "application/pdf":
        return extract_pdf(file_path)

    if mime_type in ("text/plain", "application/vnd.google-apps.document"):
        return extract_txt(file_path)

    raise ValueError(f"Unsupported document type: {mime_type}")
