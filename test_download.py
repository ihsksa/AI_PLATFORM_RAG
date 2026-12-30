
import os

from app.connectors.gdrive import list_files, download_file

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

files = list_files()

# Download just one PDF and one TXT for the first test.
selected_files = []

for file in files:
    if file["mimeType"] == "application/pdf":
        selected_files.append(file)
        break

for file in files:
    if file["mimeType"] == "text/plain":
        selected_files.append(file)
        break

for file in selected_files:
    print(f"\nDownloading: {file['name']}")

    try:
        content = download_file(
            file["id"],
            file["mimeType"]
        )

        # Use the Drive file ID to avoid filename collisions.
        extension = (
            ".txt"
            if file["mimeType"] == "text/plain"
            else ".pdf"
        )

        path = os.path.join(
            DATA_DIR,
            file["id"] + extension
        )

        with open(path, "wb") as output:
            output.write(content)

        print(f"Saved successfully: {path}")
        print(f"Size: {len(content)} bytes")

    except Exception as error:
        print(f"Download failed: {error}")
