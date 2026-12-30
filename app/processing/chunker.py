"""Metadata-aware, sentence-oriented document chunker."""

import re

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

SECTION_HEADING = re.compile(
    r"^(?:#{1,4}\s+.{2,80}|Section\s+\d+[:.]?\s*.{0,80})$",
    re.IGNORECASE,
)

# Numbered headings like "3.1 Problem & Objective" or "2. Education".
# Intentionally avoids full sentences that end with punctuation.
NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s+([A-Za-z][^\n.!?]{1,75})$")

SEPARATOR_LINE = re.compile(r"^[\s_\-=*•]{3,}$")


def count_words(text: str) -> int:
    """Count whitespace-separated words in text."""
    return len(text.split())


def is_heading(line: str) -> bool:
    """Return True when a line looks like a document section heading."""
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 90:
        return False

    if SECTION_HEADING.match(cleaned):
        return True

    match = NUMBERED_HEADING.match(cleaned)
    if match:
        heading_body = match.group(1).strip()
        # Numbered list sentences tend to have many words; headings are concise.
        if count_words(heading_body) <= 8 and not cleaned.endswith((".", "!", "?")):
            return True

    return False


def _clean_heading(line: str) -> str:
    """Normalize a heading label (strip leading markdown hashes)."""
    return re.sub(r"^#{1,4}\s+", "", line.strip())


def chunk_pages(
    pages: list,
    doc_id: str,
    file_name: str,
    source: str = "gdrive",
    target_words: int = 140,
    overlap_words: int = 30,
    min_words: int = 5,
) -> list:
    """
    Convert extracted document pages into metadata-aware chunks.

    Each chunk stores:
    - id, doc_id, file_name, source, chunk_index
    - text, pages, section
    """
    if target_words < 1:
        raise ValueError("target_words must be positive.")

    overlap_words = max(0, min(overlap_words, target_words - 1))

    chunks = []
    current_section = "Introduction"
    buffer = []
    buffer_pages = set()
    previous_line = None

    def append_chunk(text: str, pages_set: set, section: str) -> None:
        chunks.append({
            "id": f"{doc_id}_c{len(chunks):04d}",
            "doc_id": doc_id,
            "file_name": file_name,
            "source": source,
            "chunk_index": len(chunks),
            "text": text,
            "pages": sorted(pages_set),
            "section": section,
        })

    def save_chunk(reset_overlap: bool = False) -> None:
        nonlocal buffer, buffer_pages

        if not buffer:
            return

        text = " ".join(item["text"] for item in buffer).strip()

        if count_words(text) >= min_words:
            append_chunk(text, buffer_pages, current_section)

        if reset_overlap or overlap_words == 0:
            buffer = []
            buffer_pages = set()
            return

        # Preserve recent sentences for sliding-window overlap.
        tail = []
        tail_words = 0

        for item in reversed(buffer):
            item_words = count_words(item["text"])
            if tail and tail_words + item_words > overlap_words:
                break
            tail.insert(0, item)
            tail_words += item_words
            if tail_words >= overlap_words:
                break

        buffer = tail
        buffer_pages = {item["page"] for item in tail}

    for page in pages:
        page_number = page["page"]
        lines = page["text"].splitlines()

        for line in lines:
            line = line.strip()

            if not line or SEPARATOR_LINE.match(line):
                continue

            # Skip consecutive identical lines caused by layout artifacts.
            if line == previous_line:
                continue
            previous_line = line

            # Detect section headings.
            if is_heading(line):
                save_chunk(reset_overlap=True)
                current_section = _clean_heading(line)
                continue

            sentences = SENTENCE_SPLIT.split(line)

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue

                # Split unusually long sentences into word-bounded pieces.
                words = sentence.split()
                if len(words) > target_words:
                    parts = [
                        " ".join(words[i:i + target_words])
                        for i in range(0, len(words), target_words)
                    ]
                else:
                    parts = [sentence]

                for part in parts:
                    buffer.append({"text": part, "page": page_number})
                    buffer_pages.add(page_number)

                    combined = " ".join(item["text"] for item in buffer)
                    if count_words(combined) >= target_words:
                        save_chunk(reset_overlap=False)

    # Flush remaining text, merging tiny closing tails when possible.
    if buffer:
        text = " ".join(item["text"] for item in buffer).strip()
        word_count = count_words(text)

        if word_count >= min_words:
            append_chunk(text, buffer_pages, current_section)
        elif word_count > 0 and chunks and chunks[-1]["section"] == current_section:
            chunks[-1]["text"] = f"{chunks[-1]['text']} {text}".strip()
            chunks[-1]["pages"] = sorted(set(chunks[-1]["pages"]) | buffer_pages)
        elif word_count > 0 and not chunks:
            # Preserve short single-chunk documents (e.g., concise notices).
            append_chunk(text, buffer_pages, current_section)

    return chunks
