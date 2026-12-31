"""
seller/history_db.py
--------------------
Thin async helpers for persisting seller chat history to Postgres.

Tables (created in database._create_tables):
  chatbot_seller_conversations  — one row per chat session
  chatbot_seller_messages       — one row per user/assistant turn

All UUIDs are generated in Python (uuid.uuid4) because the RDS user does
not have the privilege to enable the pgcrypto extension.
"""

import json
import uuid
from typing import Optional

from database import get_pool


async def create_conversation(user_id: str) -> uuid.UUID:
    """Insert a fresh conversation row and return its id."""
    conv_id = uuid.uuid4()
    await get_pool().execute(
        "INSERT INTO chatbot_seller_conversations (id, user_id) VALUES ($1, $2)",
        conv_id, user_id,
    )
    return conv_id


async def conversation_belongs_to_user(conv_id: uuid.UUID, user_id: str) -> bool:
    """Owner check — used before hydrating or appending to a conversation."""
    row = await get_pool().fetchrow(
        "SELECT 1 FROM chatbot_seller_conversations WHERE id = $1 AND user_id = $2",
        conv_id, user_id,
    )
    return row is not None


async def append_message(
    conv_id: uuid.UUID,
    role: str,
    content: Optional[str],
    ui_json: Optional[dict] = None,
    tool_calls_json: Optional[list] = None,
) -> None:
    """Insert one row into chatbot_seller_messages."""
    await get_pool().execute(
        """
        INSERT INTO chatbot_seller_messages
            (conversation_id, role, content, ui_json, tool_calls_json)
        VALUES ($1, $2, $3, $4::jsonb, $5::jsonb)
        """,
        conv_id,
        role,
        content,
        json.dumps(ui_json) if ui_json is not None else None,
        json.dumps(tool_calls_json) if tool_calls_json is not None else None,
    )


async def touch_conversation(
    conv_id: uuid.UUID,
    listing_id: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """
    Bump updated_at. Sets listing_id / title only when currently NULL
    (COALESCE) so the first save wins and later turns don't overwrite.
    """
    await get_pool().execute(
        """
        UPDATE chatbot_seller_conversations
           SET updated_at = NOW(),
               listing_id = COALESCE(listing_id, $2),
               title      = COALESCE(title, $3)
         WHERE id = $1
        """,
        conv_id, listing_id, title,
    )


async def list_conversations(user_id: str, limit: int = 20, offset: int = 0) -> list[dict]:
    """
    Return this user's conversations newest-first, with a short last-message
    preview for the history pane. One SQL round-trip thanks to the
    (user_id, updated_at DESC) index.
    """
    rows = await get_pool().fetch(
        """
        SELECT c.id,
               c.title,
               c.listing_id,
               c.created_at,
               c.updated_at,
               (SELECT m.content
                  FROM chatbot_seller_messages m
                 WHERE m.conversation_id = c.id
                 ORDER BY m.created_at DESC
                 LIMIT 1)                                  AS last_preview,
               (SELECT count(*) FROM chatbot_seller_messages m2
                 WHERE m2.conversation_id = c.id)          AS message_count
          FROM chatbot_seller_conversations c
         WHERE c.user_id = $1
         ORDER BY c.updated_at DESC
         LIMIT $2 OFFSET $3
        """,
        user_id, limit, offset,
    )
    return [dict(r) for r in rows]


async def get_conversation(conv_id: uuid.UUID, user_id: str) -> Optional[dict]:
    """Owner-scoped SELECT of one conversation. Returns None if missing or not owned."""
    row = await get_pool().fetchrow(
        """
        SELECT id, user_id, title, listing_id, created_at, updated_at
          FROM chatbot_seller_conversations
         WHERE id = $1 AND user_id = $2
        """,
        conv_id, user_id,
    )
    return dict(row) if row else None


async def get_messages(conv_id: uuid.UUID) -> list[dict]:
    """All messages of one conversation, oldest-first. Caller must verify ownership first."""
    rows = await get_pool().fetch(
        """
        SELECT id, role, content, ui_json, tool_calls_json, created_at
          FROM chatbot_seller_messages
         WHERE conversation_id = $1
         ORDER BY created_at ASC, id ASC
        """,
        conv_id,
    )
    out = []
    for r in rows:
        d = dict(r)
        # asyncpg returns JSONB as a JSON string — decode for the client.
        if isinstance(d.get("ui_json"), str):
            try:
                d["ui_json"] = json.loads(d["ui_json"])
            except (json.JSONDecodeError, TypeError):
                pass
        if isinstance(d.get("tool_calls_json"), str):
            try:
                d["tool_calls_json"] = json.loads(d["tool_calls_json"])
            except (json.JSONDecodeError, TypeError):
                pass
        out.append(d)
    return out


async def delete_conversation(conv_id: uuid.UUID, user_id: str) -> bool:
    """Owner-scoped DELETE. ON DELETE CASCADE drops the messages. Returns True if a row was deleted."""
    result = await get_pool().execute(
        "DELETE FROM chatbot_seller_conversations WHERE id = $1 AND user_id = $2",
        conv_id, user_id,
    )
    # asyncpg returns a status string like "DELETE 1"
    return result.endswith(" 1")


def parse_conversation_id(raw) -> Optional[uuid.UUID]:
    """
    Accept either a uuid.UUID, a stringified UUID, or None/empty and return
    a uuid.UUID or None. Invalid input returns None (caller decides what to do).
    """
    if raw is None:
        return None
    if isinstance(raw, uuid.UUID):
        return raw
    s = str(raw).strip()
    if not s:
        return None
    try:
        return uuid.UUID(s)
    except (ValueError, TypeError):
        return None
