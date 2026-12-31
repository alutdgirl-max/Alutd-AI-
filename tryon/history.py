"""
tryon/history.py
----------------
Read/write access to the chatbot_tryon_history table. Saving is
fail-soft: a DB outage must never cost the user their generated image.
"""

from database import get_pool


async def save_tryon_history(record_id: str, user_id: str, product_id: str, image_url: str) -> None:
    """Record one try-on result. Logs and swallows DB errors."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO chatbot_tryon_history (id, user_id, product_id, image_url)
                VALUES ($1, $2, $3, $4)
                """,
                record_id, user_id, product_id, image_url,
            )
        print(f"[try-on] History saved — id={record_id} user={user_id} product={product_id}")
    except Exception as db_err:
        print(f"[try-on] History save failed (non-fatal): {db_err}")


async def fetch_tryon_history(
    user_id: str,
    product_id: str | None = None,
    page: int = 1,
    limit: int = 20,
) -> tuple[list[dict], int]:
    """Return (records, total) for a user, newest first.

    When product_id is given, results are filtered to that product;
    otherwise the user's entire history is returned (paginated).
    Records omit user_id — the caller reports it once at the top level.

    Raises RuntimeError when the DB pool is not initialized — the caller
    decides how to surface that (the API maps it to 503).
    """
    filters = ["user_id = $1"]
    params: list = [user_id]
    if product_id:
        params.append(product_id)
        filters.append(f"product_id = ${len(params)}")
    where = " AND ".join(filters)

    offset = (page - 1) * limit
    pool = get_pool()
    async with pool.acquire() as conn:
        total = await conn.fetchval(
            f"SELECT COUNT(*) FROM chatbot_tryon_history WHERE {where}", *params
        )
        rows = await conn.fetch(
            f"""
            SELECT id, product_id, image_url, created_at
            FROM chatbot_tryon_history
            WHERE {where}
            ORDER BY created_at DESC
            LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}
            """,
            *params, limit, offset,
        )

    records = [
        {
            "id": str(r["id"]),
            "product_id": r["product_id"],
            "image_url": r["image_url"],
            "created_at": r["created_at"].isoformat(),
        }
        for r in rows
    ]
    return records, total
