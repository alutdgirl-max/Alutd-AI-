"""
buyer_history_db.py
-------------------
Persistence helpers for the buyer-side /chat endpoint.

Tables (created in database._create_tables):
  chatbot_buyer_conversations  — one row per chat session
  chatbot_buyer_messages       — one row per user/assistant turn

Mirrors chatbot/openai_functions/seller/history_db.py but writes to the
buyer tables and stores `products_json` instead of `ui_json` on each
assistant turn.
"""

import json
import uuid
from typing import Optional

from database import get_pool


async def create_conversation(user_id: str) -> uuid.UUID:
    """Insert a fresh buyer conversation row and return its id."""
    conv_id = uuid.uuid4()
    await get_pool().execute(
        "INSERT INTO chatbot_buyer_conversations (id, user_id) VALUES ($1, $2)",
        conv_id, user_id,
    )
    return conv_id


async def conversation_belongs_to_user(conv_id: uuid.UUID, user_id: str) -> bool:
    row = await get_pool().fetchrow(
        "SELECT 1 FROM chatbot_buyer_conversations WHERE id = $1 AND user_id = $2",
        conv_id, user_id,
    )
    return row is not None


async def append_message(
    conv_id: uuid.UUID,
    role: str,
    content: Optional[str],
    products_json: Optional[list] = None,
) -> None:
    await get_pool().execute(
        """
        INSERT INTO chatbot_buyer_messages
            (conversation_id, role, content, products_json)
        VALUES ($1, $2, $3, $4::jsonb)
        """,
        conv_id, role, content,
        json.dumps(products_json) if products_json is not None else None,
    )


async def touch_conversation(
    conv_id: uuid.UUID,
    title: Optional[str] = None,
) -> None:
    """Bump updated_at; only set title if currently NULL (COALESCE)."""
    await get_pool().execute(
        """
        UPDATE chatbot_buyer_conversations
           SET updated_at = NOW(),
               title      = COALESCE(title, $2)
         WHERE id = $1
        """,
        conv_id, title,
    )


async def list_conversations(user_id: str, limit: int = 20, offset: int = 0) -> list[dict]:
    rows = await get_pool().fetch(
        """
        SELECT c.id,
               c.title,
               c.created_at,
               c.updated_at,
               (SELECT m.content
                  FROM chatbot_buyer_messages m
                 WHERE m.conversation_id = c.id
                 ORDER BY m.created_at DESC
                 LIMIT 1)                                  AS last_preview,
               (SELECT count(*) FROM chatbot_buyer_messages m2
                 WHERE m2.conversation_id = c.id)          AS message_count
          FROM chatbot_buyer_conversations c
         WHERE c.user_id = $1
         ORDER BY c.updated_at DESC
         LIMIT $2 OFFSET $3
        """,
        user_id, limit, offset,
    )
    return [dict(r) for r in rows]


async def get_conversation(conv_id: uuid.UUID, user_id: str) -> Optional[dict]:
    row = await get_pool().fetchrow(
        """
        SELECT id, user_id, title, created_at, updated_at
          FROM chatbot_buyer_conversations
         WHERE id = $1 AND user_id = $2
        """,
        conv_id, user_id,
    )
    return dict(row) if row else None


async def get_messages(conv_id: uuid.UUID) -> list[dict]:
    rows = await get_pool().fetch(
        """
        SELECT id, role, content, products_json, created_at
          FROM chatbot_buyer_messages
         WHERE conversation_id = $1
         ORDER BY created_at ASC, id ASC
        """,
        conv_id,
    )
    out = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("products_json"), str):
            try:
                d["products_json"] = json.loads(d["products_json"])
            except (json.JSONDecodeError, TypeError):
                pass
        out.append(d)
    return out


async def delete_conversation(conv_id: uuid.UUID, user_id: str) -> bool:
    result = await get_pool().execute(
        "DELETE FROM chatbot_buyer_conversations WHERE id = $1 AND user_id = $2",
        conv_id, user_id,
    )
    return result.endswith(" 1")


def parse_conversation_id(raw) -> Optional[uuid.UUID]:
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


def auto_title_from_message(message: str) -> Optional[str]:
    """Generate a short title from the first user message (≤60 chars)."""
    if not message:
        return None
    text = " ".join(message.strip().split())
    if not text:
        return None
    return text[:60] + ("…" if len(text) > 60 else "")
