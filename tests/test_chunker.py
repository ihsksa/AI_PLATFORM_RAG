"""Unit tests for metadata-aware document chunking."""

import pytest

from app.processing.chunker import chunk_pages, is_heading


def test_chunk_metadata_and_section_detection():
    pages = [
        {
            "page": 1,
            "text": (
                "Section 1: Overview\n"
                "Nimbus Retail maintains clear operational policies for all employees.\n"
                "1. Report a lost or stolen laptop to the IT helpdesk within 2 hours.\n"
                "2. Education\n"
                "B.Tech in Computer Science and AI with focus on distributed systems."
            ),
        },
        {
            "page": 2,
            "text": (
                "All graduating students complete a capstone project and internship."
            ),
        },
    ]

    chunks = chunk_pages(
        pages=pages,
        doc_id="doc-123",
        file_name="Policy.pdf",
        source="gdrive",
        target_words=100,
        overlap_words=20,
    )

    assert len(chunks) == 2
    assert chunks[0]["doc_id"] == "doc-123"
    assert chunks[0]["file_name"] == "Policy.pdf"
    assert chunks[0]["source"] == "gdrive"
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["section"] == "Section 1: Overview"
    assert chunks[0]["pages"] == [1]
    assert "IT helpdesk within 2 hours" in chunks[0]["text"]

    assert chunks[1]["chunk_index"] == 1
    assert chunks[1]["section"] == "2. Education"
    assert chunks[1]["pages"] == [1, 2]


def test_is_heading_avoids_numbered_list_sentences():
    assert is_heading("Section 7: Remote work") is True
    assert is_heading("3.1 Problem & Objective") is True
    assert is_heading("## Security Rules") is True
    assert is_heading("1. Report a lost or stolen laptop to the IT helpdesk within 2 hours.") is False


def test_chunk_overlap_and_long_sentence_splitting():
    long_sentence = " ".join(f"word{i}" for i in range(60))
    pages = [{"page": 1, "text": long_sentence}]

    chunks = chunk_pages(
        pages=pages,
        doc_id="doc-long",
        file_name="Long.txt",
        target_words=25,
        overlap_words=5,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk["chunk_index"] == idx
        assert chunk["id"] == f"doc-long_c{idx:04d}"


def test_tiny_closing_tail_merges_and_duplicate_lines_skipped():
    pages = [
        {
            "page": 1,
            "text": (
                "Repeated header line.\n"
                "Repeated header line.\n"
                "This document defines security requirements for all staff members.\n"
                "End note."
            ),
        }
    ]
    chunks = chunk_pages(
        pages=pages,
        doc_id="doc-dup",
        file_name="Dup.txt",
        target_words=100,
        overlap_words=10,
    )
    assert len(chunks) == 1
    assert chunks[0]["text"].count("Repeated header line.") == 1
    assert "End note." in chunks[0]["text"]


def test_invalid_target_words_raises():
    with pytest.raises(ValueError):
        chunk_pages([], doc_id="d", file_name="f.txt", target_words=0)
