import re
from database import get_pool


async def _ensure_user(user_id: str) -> None:
    """Insert a default profile row if this user_id doesn't exist yet."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO chatbot_ai_user_preferences (user_id)
            VALUES ($1)
            ON CONFLICT (user_id) DO NOTHING
            """,
            user_id,
        )


async def load_preferences(user_id: str) -> dict:
    """Load user's saved style profile from DB."""
    await _ensure_user(user_id)
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM chatbot_ai_user_preferences WHERE user_id = $1",
            user_id,
        )
    return {
        "profiling_complete": row["profiling_complete"],
        "style_preferences": list(row["style_preferences"] or []),
        "preferred_colors": list(row["preferred_colors"] or []),
        "budget_range": {
            "min": row["budget_min"],
            "max": row["budget_max"],
        },
        "liked_product_ids": list(row["liked_product_ids"] or []),
    }


async def complete_profiling(user_id: str, style: str, color: str, budget: str) -> None:
    """Save user's profiling answers and mark profiling as complete."""
    await _ensure_user(user_id)

    styles = [s.strip() for s in re.split(r"[,\s]+", style) if s.strip()] if style else []
    colors = [c.strip() for c in re.split(r"[,\s]+", color) if c.strip()] if color else []
    budget_range = _parse_budget(budget)

    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE chatbot_ai_user_preferences
            SET profiling_complete = TRUE,
                style_preferences  = $2,
                preferred_colors   = $3,
                budget_min         = $4,
                budget_max         = $5,
                updated_at         = NOW()
            WHERE user_id = $1
            """,
            user_id,
            styles,
            colors,
            budget_range.get("min", 0),
            budget_range.get("max", 9999),
        )


async def add_interaction(
    user_id: str, context: str, query: str, recommended_ids: list
) -> None:
    """Record a recommendation session."""
    await _ensure_user(user_id)
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO chatbot_ai_interaction_history
                (user_id, context, query, recommended_product_ids)
            VALUES ($1, $2, $3, $4)
            """,
            user_id,
            context,
            query,
            [str(r) for r in recommended_ids],
        )


async def get_interaction_history(user_id: str, keywords: list) -> list:
    """Return past interactions matching any of the given keywords."""
    await _ensure_user(user_id)
    pool = get_pool()
    async with pool.acquire() as conn:
        if not keywords:
            rows = await conn.fetch(
                """
                SELECT context, query, recommended_product_ids, created_at
                FROM chatbot_ai_interaction_history
                WHERE user_id = $1
                ORDER BY created_at DESC LIMIT 3
                """,
                user_id,
            )
        else:
            pattern = "|".join(re.escape(k) for k in keywords)
            rows = await conn.fetch(
                """
                SELECT context, query, recommended_product_ids, created_at
                FROM chatbot_ai_interaction_history
                WHERE user_id = $1 AND context ~* $2
                ORDER BY created_at DESC LIMIT 5
                """,
                user_id,
                pattern,
            )
    return [
        {
            "context": r["context"],
            "query": r["query"],
            "recommended_product_ids": list(r["recommended_product_ids"] or []),
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]


def _parse_budget(budget_str: str) -> dict:
    s = budget_str.lower().replace("$", "").replace(",", "").strip()

    under = re.match(r"(?:under|<|less than)\s*(\d+)", s)
    if under:
        return {"min": 0, "max": int(under.group(1))}

    over = re.match(r"(\d+)\s*\+|(?:over|>|more than)\s*(\d+)", s)
    if over:
        val = int(over.group(1) or over.group(2))
        return {"min": val, "max": 9999}

    range_match = re.match(r"(\d+)\s*[-–to]+\s*(\d+)", s)
    if range_match:
        return {"min": int(range_match.group(1)), "max": int(range_match.group(2))}

    plain = re.match(r"(\d+)", s)
    if plain:
        return {"min": 0, "max": int(plain.group(1))}

    return {"min": 0, "max": 9999}
