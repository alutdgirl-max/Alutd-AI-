"""
tryon/config.py
---------------
GCP configuration for the virtual try-on package and the shared
access-token provider. Credentials are loaded once and refreshed
per call (the google-auth library caches until expiry).
"""

import os

import google.auth
import google.auth.transport.requests
from dotenv import load_dotenv
from google.oauth2 import service_account

load_dotenv()

CREDS_FILE = os.getenv(
    "GOOGLE_APPLICATION_CREDENTIALS",
    "precise-window-495108-q2-620a2e3d7804.json",
)
PROJECT_ID = os.getenv("GCP_PROJECT_ID", "precise-window-495108-q2")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")
MODEL = "virtual-try-on-001"

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

_credentials = None


def _load_credentials():
    """Service-account key file if present, else Application Default Credentials.

    ADC covers `gcloud auth application-default login` — so no JSON key is
    needed when the org blocks service-account key creation.
    """
    if CREDS_FILE and os.path.exists(CREDS_FILE):
        return service_account.Credentials.from_service_account_file(CREDS_FILE, scopes=_SCOPES)
    creds, _ = google.auth.default(scopes=_SCOPES)
    return creds


def get_access_token() -> str:
    """Return a fresh Vertex AI bearer token (blocking — call via to_thread)."""
    global _credentials
    if _credentials is None:
        _credentials = _load_credentials()
    _credentials.refresh(google.auth.transport.requests.Request())
    return _credentials.token
