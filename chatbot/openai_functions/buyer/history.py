"""
buyer/history.py
----------------
Rolling in-process chat history, keyed by user id.

Kept in memory on purpose: it only steers conversational tone between
consecutive turns. Durable transcripts live in chatbot_buyer_messages
(see buyer_history_db.py).
"""

from .config import MAX_HISTORY_MESSAGES

_HISTORIES: dict[str, list[dict]] = {}


def get_history(user_id: str) -> list[dict]:
    """Return the mutable message list for a user (created on first use)."""
    return _HISTORIES.setdefault(user_id, [])


def append_exchange(user_id: str, user_message: str, assistant_reply: str) -> None:
    """Record one user/assistant turn, trimming to the rolling window."""
    history = get_history(user_id)
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": assistant_reply})
    if len(history) > MAX_HISTORY_MESSAGES:
        _HISTORIES[user_id] = history[-MAX_HISTORY_MESSAGES:]


def get_last_assistant_message(user_id: str) -> str:
    """Most recent assistant reply for a user, or "" if none exists."""
    for entry in reversed(_HISTORIES.get(user_id, [])):
        if entry.get("role") == "assistant":
            return entry.get("content", "")
    return ""
