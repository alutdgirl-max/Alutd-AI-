"""
seller/config.py
----------------
Shared configuration, auth helpers, and in-process data stores used across
all seller modules. Import from here rather than duplicating env-var reads.
"""

import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# ---------------------------------------------------------------------------
# API config
# ---------------------------------------------------------------------------
SELLER_API_BASE_URL: str = os.getenv("SELLER_API_BASE_URL", "https://api.yourplatform.com")
REQUEST_TIMEOUT: int = 30  # seconds

# ---------------------------------------------------------------------------
# In-process session stores
# token → list[(bytes, mime_type)]   — raw image files for the current turn
# token → str                        — listing ID; set by create_draft / resume_draft
# ---------------------------------------------------------------------------
_IMAGE_STORE: dict = {}
_LISTING_STORE: dict = {}


def _auth_headers(token: str) -> dict:
    """Return standard Authorization + JSON headers for a given Bearer token."""
    token = token.strip() if token else ""
    if token.startswith("Bearer "):
        token = token[7:].strip()
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
