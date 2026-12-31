"""
buyer/memory.py
---------------
Long-term user memory persisted in the chatbot_user_memory table.

The chat model calls the `update_user_memory` tool after each
recommendation. Array fields (interests, colors, ...) are merged
case-insensitively rather than overwritten, so the profile accumulates
across sessions; scalar fields keep their last known value unless a new
one is supplied (COALESCE).

Both functions are fail-soft: a DB problem must never break the chat.
"""

from database import get_pool

_ARRAY_FIELDS = (
    "interests",
    "disliked",
    "favorite_colors",
    "favorite_brands",
    "favorite_styles",
    "occasions",
)


def _merged(existing: list, new_items: list) -> list:
    """Append new items to existing, deduplicated and lower-cased."""
    merged = list(existing)
    for item in new_items:
        item = item.strip().lower()
        if item and item not in merged:
            merged.append(item)
    return merged


async def load_user_memory(user_id: str) -> dict:
    """Return the user's memory profile, or {} if none exists / DB is down."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT interests, disliked, favorite_colors, favorite_brands,
                       favorite_styles, occasions, price_min, price_max,
                       last_searched, interaction_count
                FROM chatbot_user_memory
                WHERE user_id = $1
                """,
                user_id,
            )
        if row is None:
            return {}
        return {
            **{field: list(row[field] or []) for field in _ARRAY_FIELDS},
            "price_min": float(row["price_min"]) if row["price_min"] is not None else None,
            "price_max": float(row["price_max"]) if row["price_max"] is not None else None,
            "last_searched": row["last_searched"],
            "interaction_count": row["interaction_count"],
        }
    except Exception as e:
        print(f"[memory] load failed for {user_id}: {e}")
        return {}


async def update_user_memory(user_id: str, signals: dict) -> None:
    """Merge new session signals into the user's profile (insert or update)."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM chatbot_user_memory WHERE user_id = $1", user_id
        )

        array_values = [
            _merged(list(row[field] or []) if row else [], signals.get(field, []))
            for field in _ARRAY_FIELDS
        ]

        if row is None:
            await conn.execute(
                """
                INSERT INTO chatbot_user_memory
                    (user_id, interests, disliked, favorite_colors, favorite_brands,
                     favorite_styles, occasions, price_min, price_max, last_searched,
                     interaction_count)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 1)
                """,
                user_id,
                *array_values,
                signals.get("price_min"),
                signals.get("price_max"),
                signals.get("last_searched"),
            )
        else:
            await conn.execute(
                """
                UPDATE chatbot_user_memory SET
                    interests         = $2,
                    disliked          = $3,
                    favorite_colors   = $4,
                    favorite_brands   = $5,
                    favorite_styles   = $6,
                    occasions         = $7,
                    price_min         = COALESCE($8, price_min),
                    price_max         = COALESCE($9, price_max),
                    last_searched     = COALESCE($10, last_searched),
                    interaction_count = interaction_count + 1,
                    updated_at        = NOW()
                WHERE user_id = $1
                """,
                user_id,
                *array_values,
                signals.get("price_min"),
                signals.get("price_max"),
                signals.get("last_searched"),
            )

    print(f"[memory] updated for {user_id}: {signals}")
