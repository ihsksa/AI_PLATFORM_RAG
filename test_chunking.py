
from app.processing.extractors import extract_document
from app.processing.chunker import chunk_pages

file_path = (
    "data/raw/"
    "1x5vbMjg79qXXnuolxEAtA4aM50TJQr_A.pdf"
)

pages = extract_document(
    file_path,
    "application/pdf"
)

chunks = chunk_pages(
    pages=pages,
    doc_id="1x5vbMjg79qXXnuolxEAtA4aM50TJQr_A",
    file_name="Employee_Handbook.pdf",
    source="gdrive"
)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

for chunk in chunks[:3]:

    print("\n--------------------------")

    print("Chunk ID:", chunk["id"])
    print("File:", chunk["file_name"])
    print("Section:", chunk["section"])
    print("Pages:", chunk["pages"])
    print("Text:", chunk["text"][:250])
