"""Google Drive API client for listing and downloading supported files."""

from io import BytesIO
import logging

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from .auth import DriveAuthError, get_credentials

logger = logging.getLogger(__name__)

SUPPORTED_MIME_TYPES = (
    "application/pdf",
    "text/plain",
    "application/vnd.google-apps.document",
)


class DriveAPIError(RuntimeError):
    """Raised when a Google Drive API call fails."""


def get_drive_service():
    """Create an authenticated Google Drive v3 service."""
    credentials = get_credentials()
    return build("drive", "v3", credentials=credentials)


def list_files(service=None):
    """
    List all non-trashed supported files from Google Drive with pagination.

    Raises DriveAuthError or DriveAPIError if listing cannot complete so
    callers never mistake a partial listing for deleted files.
    """
    if service is None:
        service = get_drive_service()

    files = []
    seen_ids = set()
    page_token = None

    try:
        while True:
            results = service.files().list(
                pageSize=100,
                pageToken=page_token,
                fields=(
                    "nextPageToken,"
                    "files(id,name,mimeType,modifiedTime,webViewLink)"
                ),
                q="trashed = false",
            ).execute()

            if not isinstance(results, dict):
                raise DriveAPIError("Google Drive returned an invalid file listing response.")

            for file_info in results.get("files", []):
                file_id = file_info.get("id")
                mime_type = file_info.get("mimeType")

                if not file_id or mime_type not in SUPPORTED_MIME_TYPES:
                    continue

                if file_id in seen_ids:
                    logger.warning("Ignoring duplicate Drive file ID in listing: %s", file_id)
                    continue

                seen_ids.add(file_id)
                files.append(file_info)

            page_token = results.get("nextPageToken")
            if not page_token:
                break

    except HttpError as error:
        status = getattr(getattr(error, "resp", None), "status", None)
        logger.error("Google Drive list_files failed with HTTP status %s", status)
        if status in (401, 403):
            raise DriveAuthError("Google Drive access was denied. Check OAuth permissions.") from error
        raise DriveAPIError("Failed to list files from Google Drive.") from error

    logger.info("Listed %d supported files from Google Drive.", len(files))
    return files


def download_file(file_id: str, mime_type: str, service=None) -> bytes:
    """
    Download a Drive file's bytes.

    Google Docs are exported as plain text.
    PDF and TXT files are downloaded in their original format.
    """
    if service is None:
        service = get_drive_service()

    try:
        if mime_type == "application/vnd.google-apps.document":
            request = service.files().export_media(
                fileId=file_id,
                mimeType="text/plain",
            )
        else:
            request = service.files().get_media(fileId=file_id)

        file_buffer = BytesIO()
        downloader = MediaIoBaseDownload(file_buffer, request)

        done = False
        while not done:
            _status, done = downloader.next_chunk()

        return file_buffer.getvalue()

    except HttpError as error:
        status = getattr(getattr(error, "resp", None), "status", None)
        logger.error("Google Drive download failed for %s (HTTP %s)", file_id, status)
        if status in (401, 403):
            raise DriveAuthError("Google Drive access was denied while downloading a file.") from error
        raise DriveAPIError(f"Failed to download Drive file {file_id}.") from error
