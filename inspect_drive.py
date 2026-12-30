from app.connectors.gdrive import get_drive_service

service = get_drive_service()

file_ids = [
    "1F1N55KW69SY4vJxJIp530csuhXPKGny5",
    "1XkffcViVMLpomSZxu3hYPoc9pvbXmqvw4Ci9U5K7Tk4"
]

for file_id in file_ids:
    file = service.files().get(
        fileId=file_id,
        fields="id,name,mimeType,modifiedTime"
    ).execute()

    print("\n" + "=" * 60)
    print("FILE NAME:", file["name"])
    print("FILE ID:", file["id"])
    print("MODIFIED:", file["modifiedTime"])
    print("MIME TYPE:", file["mimeType"])
    print("=" * 60)

    if file["mimeType"] == "application/vnd.google-apps.document":
        content = service.files().export_media(
            fileId=file_id,
            mimeType="text/plain"
        ).execute()
    else:
        content = service.files().get_media(
            fileId=file_id
        ).execute()

    print(content.decode("utf-8", errors="replace"))