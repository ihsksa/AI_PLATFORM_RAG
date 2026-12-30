
from app.processing.extractors import extract_document

documents = [
    {
        "name": "Employee Handbook",
        "path": "data/raw/1x5vbMjg79qXXnuolxEAtA4aM50TJQr_A.pdf",
        "mime_type": "application/pdf"
    },
    {
        "name": "Empty Notes",
        "path": "data/raw/1Gm1lxOR65VjJ1dnSmPaVahNo9qkVbj2n.txt",
        "mime_type": "text/plain"
    }
]

for document in documents:

    print("\nTesting:", document["name"])

    try:
        pages = extract_document(
            document["path"],
            document["mime_type"]
        )

        print("Extraction successful!")
        print("Pages:", len(pages))

        for page in pages[:2]:
            print("Page:", page["page"])
            print("Text:", page["text"][:300])

    except Exception as error:
        print("Extraction handled:", error)
