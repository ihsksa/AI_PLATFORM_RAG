
from app.services.ingestion import ingest_drive_documents

if __name__ == "__main__":
    result = ingest_drive_documents()

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Files found: {result['total_files_found']}")
    print(f"Successfully ingested: {result['successfully_ingested']}")
    print(f"Failed: {result['failed']}")

    for document in result["documents"]:
        print(document)
