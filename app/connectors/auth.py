"""Google OAuth 2.0 authentication helpers for read-only Drive access."""

import logging
import os

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from app.config import GOOGLE_CREDENTIALS_FILE, GOOGLE_TOKEN_FILE

logger = logging.getLogger(__name__)

# Read-only access to Google Drive.
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Keep module-level names for backward compatibility.
CREDENTIALS_FILE = GOOGLE_CREDENTIALS_FILE
TOKEN_FILE = GOOGLE_TOKEN_FILE


class DriveAuthError(RuntimeError):
    """Raised when Google Drive authentication fails safely."""


def get_credentials():
    """Authenticate the user and return valid Google OAuth credentials."""
    creds = None

    # Load previously saved credentials if present.
    if os.path.exists(TOKEN_FILE):
        try:
            creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
        except Exception as error:
            logger.warning("Stored OAuth token could not be loaded: %s", type(error).__name__)
            raise DriveAuthError(
                "Stored Google OAuth token is invalid. Re-authenticate locally."
            ) from error

    # Refresh expired credentials when a refresh token is available.
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError as error:
            logger.warning("Failed to refresh Google OAuth token: %s", type(error).__name__)
            raise DriveAuthError(
                "Google OAuth token refresh failed. Re-authenticate locally."
            ) from error

    # Start interactive OAuth login only if valid credentials are unavailable.
    if not creds or not creds.valid:
        if not os.path.exists(CREDENTIALS_FILE):
            raise FileNotFoundError(
                "Google OAuth client credentials file not found."
            )

        try:
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_FILE,
                SCOPES,
            )
            creds = flow.run_local_server(port=0)
        except Exception as error:
            logger.error("Google OAuth login failed: %s", type(error).__name__)
            raise DriveAuthError(
                "Google OAuth authorization failed."
            ) from error

    # Persist credentials locally for future runs.
    try:
        with open(TOKEN_FILE, "w", encoding="utf-8") as token:
            token.write(creds.to_json())
    except OSError as error:
        logger.warning("Could not persist refreshed OAuth token: %s", type(error).__name__)

    return creds
