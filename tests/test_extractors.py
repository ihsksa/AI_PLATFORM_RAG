"""Unit tests for document text extraction and OCR fallback."""

import pymupdf
import pytest

from app.processing.extractors import (
    clean_text,
    extract_document,
    extract_pdf,
    extract_txt,
    remove_repeated_headers_footers,
)


def _make_blank_pdf(path, pages=1):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    doc.save(path)
    doc.close()


def test_clean_text_removes_invisible_and_normalizes_whitespace():
    raw = "\ufeffHello\u200b\x00   world\uec03\r\n\r\n\r\nNext   line\t!"
    assert clean_text(raw) == "Hello world\n\nNext line !"


def test_empty_txt_zero_bytes(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        extract_document(str(empty_file), "text/plain")


def test_empty_txt_whitespace_only(tmp_path):
    ws_file = tmp_path / "whitespace.txt"
    ws_file.write_text("   \n\t\r\n  ", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        extract_txt(str(ws_file))


def test_extract_txt_handles_utf8_bom_and_latin1(tmp_path):
    bom_file = tmp_path / "bom.txt"
    bom_file.write_bytes("Hello BOM document.".encode("utf-8-sig"))
    pages = extract_txt(str(bom_file))
    assert pages == [{"page": 1, "text": "Hello BOM document."}]

    latin_file = tmp_path / "cafe.txt"
    latin_file.write_bytes("Café Nimbus: crème brûlée £2.".encode("latin-1"))
    pages_latin = extract_txt(str(latin_file))
    assert "Café Nimbus" in pages_latin[0]["text"]
    assert "£2" in pages_latin[0]["text"]


def test_corrupt_pdf_raises_value_error(tmp_path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4 this is not a valid pdf binary")

    with pytest.raises(ValueError, match="PDF extraction failed"):
        extract_pdf(str(corrupt_pdf))


def test_password_protected_pdf_raises_value_error(tmp_path):
    locked_pdf = tmp_path / "locked.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential minutes.")
    doc.save(
        str(locked_pdf),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(ValueError, match="password-protected"):
        extract_pdf(str(locked_pdf))


def test_ocr_fallback_for_image_only_pdf(tmp_path, monkeypatch):
    scanned_pdf = tmp_path / "scanned.pdf"
    _make_blank_pdf(str(scanned_pdf), pages=1)

    called = {"count": 0}

    def fake_ocr(image, config="--psm 3"):
        called["count"] += 1
        return "Payment terms: 45 days from invoice date."

    monkeypatch.setattr("app.processing.extractors.pytesseract.image_to_string", fake_ocr)

    pages = extract_pdf(str(scanned_pdf))
    assert called["count"] == 1
    assert pages == [{"page": 1, "text": "Payment terms: 45 days from invoice date."}]


def test_ocr_failure_handled_gracefully(tmp_path, monkeypatch):
    scanned_pdf = tmp_path / "scanned_fail.pdf"
    _make_blank_pdf(str(scanned_pdf), pages=1)

    def failing_ocr(image, config="--psm 3"):
        raise RuntimeError("tesseract binary error")

    monkeypatch.setattr("app.processing.extractors.pytesseract.image_to_string", failing_ocr)

    with pytest.raises(ValueError, match="no extractable text"):
        extract_pdf(str(scanned_pdf))


def test_remove_repeated_headers_footers():
    pages = [
        {"page": 1, "text": "Nimbus Confidential\nBody content page one.\nPage 1"},
        {"page": 2, "text": "Nimbus Confidential\nBody content page two.\nPage 2"},
        {"page": 3, "text": "Nimbus Confidential\nBody content page three.\nPage 3"},
    ]
    cleaned = remove_repeated_headers_footers(pages)
    assert cleaned[0]["text"] == "Body content page one."
    assert cleaned[1]["text"] == "Body content page two."
    assert cleaned[2]["text"] == "Body content page three."


def test_unsupported_mime_and_missing_file(tmp_path):
    unknown = tmp_path / "data.csv"
    unknown.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document type"):
        extract_document(str(unknown), "text/csv")

    with pytest.raises(FileNotFoundError):
        extract_document(str(tmp_path / "missing.txt"), "text/plain")
