"""
buyer/tryon_state.py
--------------------
Tiny in-process store for the product a user has chosen to try on, held
between the turn they pick it ("the second one") and the turn they upload
their photo. Keyed by user id.
"""

_PENDING: dict[str, str] = {}


def set_pending(user_id: str, product_id: str) -> None:
    _PENDING[user_id] = product_id


def pop_pending(user_id: str) -> str | None:
    return _PENDING.pop(user_id, None)


def peek_pending(user_id: str) -> str | None:
    return _PENDING.get(user_id)
