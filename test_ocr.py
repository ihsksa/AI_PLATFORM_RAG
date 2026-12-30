from app.connectors.gdrive import list_files, download_file
from app.config import RAW_DIR
from app.processing.extractors import extract_pdf
import os

os.makedirs(RAW_DIR, exist_ok=True)

files = list_files()

scanned_file = next(
    (f for f in files if f["name"] == "Vendor_Agreement_Scanned.pdf"),
    None
)

if not scanned_file:
    print("Scanned PDF not found in Google Drive.")
else:
    data = download_file(
        scanned_file["id"],
        scanned_file["mimeType"]
    )

    path = os.path.join(
        RAW_DIR,
        f"{scanned_file['id']}.pdf"
    )

    with open(path, "wb") as file:
        file.write(data)

    pages = extract_pdf(path)

    print("OCR successful!")
    print(f"Pages extracted: {len(pages)}")
    print("\nExtracted text preview:")
    print(pages[0]["text"][:1000])