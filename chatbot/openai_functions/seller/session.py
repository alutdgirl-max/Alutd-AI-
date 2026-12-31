"""
seller/session.py
-----------------
In-memory session store for the seller chatbot.

Session shape (keyed by seller token):
  {
    "listing_id":           str | None,
    "image_analysis":       dict | None,
    "drafts":               list[dict],
    "conversation_history": list[{"role": str, "content": str}],
    "collected": {
      "condition_id":   str | None,
      "condition_note": str | None,
      "size":           str | None,
      "price":          float | None,
      "address_id":     str | None,
    }
  }
"""

_SESSION_STORE: dict = {}


def get_session(token: str) -> dict:
    """Return the existing session for this token, or create a fresh one."""
    if token not in _SESSION_STORE:
        _SESSION_STORE[token] = {
            "listing_id": None,
            "image_analysis": None,
            "drafts": [],
            "conversation_history": [],
            "user_name": None,   # fetched once from GET /api/v1/users/{id}
            "user_id": None,
            "collected": {
                "condition_id": None,
                "condition_note": None,
                "size": None,
                "price": None,
                "address_id": None,
            },
        }
    return _SESSION_STORE[token]


def save_session(token: str, session: dict) -> None:
    """Persist an updated session object."""
    _SESSION_STORE[token] = session


def reset_session(token: str) -> None:
    """Delete the session for this token (e.g. when the seller starts fresh)."""
    _SESSION_STORE.pop(token, None)
