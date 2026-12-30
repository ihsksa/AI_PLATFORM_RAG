
from app.connectors.gdrive import list_files

try:
    files = list_files()

    print("\nGoogle Drive connected successfully!")
    print("\nSupported documents:")

    for file in files:
        print(
            f"Name: {file['name']} | "
            f"ID: {file['id']} | "
            f"Type: {file['mimeType']}"
        )

    if not files:
        print("No supported documents found.")

except Exception as e:
    print("Google Drive connection failed:")
    print(e)
