"""
visual_index.py
---------------
Storage helpers for the DB-backed visual-search index
(chatbot_visual_index).

A product's "fingerprint" is a 2048-dim float32 vector from ResNet50.
We pack it to raw bytes for the BYTEA column (~8 KB/row) and unpack it
back to a numpy array when loading the index into memory.

  sync_visual_index.py  → writes rows (upsert_embedding / delete_products)
  main.py startup       → reads rows (load_index)
  /recommend            → maps matched product_ids to full cards (fetch_product_cards)
"""

import numpy as np

from database import get_pool

EMBEDDING_DTYPE = np.float32


def pack_embedding(vector) -> bytes:
    """numpy vector → raw bytes for the BYTEA column."""
    return np.asarray(vector, dtype=EMBEDDING_DTYPE).tobytes()


def unpack_embedding(blob: bytes) -> np.ndarray:
    """BYTEA bytes → 1-D float32 numpy vector."""
    return np.frombuffer(blob, dtype=EMBEDDING_DTYPE)


# ── write side (used by the sync job) ──────────────────────────────────────

async def upsert_embedding(conn, product_id: str, image_url: str, vector) -> None:
    """Insert or refresh one product's fingerprint."""
    await conn.execute(
        """
        INSERT INTO chatbot_visual_index (product_id, image_url, embedding, indexed_at)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (product_id)
        DO UPDATE SET image_url = EXCLUDED.image_url,
                      embedding = EXCLUDED.embedding,
                      indexed_at = NOW()
        """,
        product_id, image_url, pack_embedding(vector),
    )


async def delete_products(conn, product_ids: list[str]) -> None:
    """Remove index rows for products that are gone / no longer visible."""
    if product_ids:
        await conn.execute(
            "DELETE FROM chatbot_visual_index WHERE product_id = ANY($1::text[])",
            product_ids,
        )


async def load_indexed_map(conn) -> dict[str, str]:
    """{product_id: image_url} for everything currently indexed (sync diff)."""
    rows = await conn.fetch("SELECT product_id, image_url FROM chatbot_visual_index")
    return {r["product_id"]: r["image_url"] for r in rows}


# ── read side (used by the API) ────────────────────────────────────────────

async def fetch_embedding(product_id: str) -> np.ndarray | None:
    """The stored fingerprint for one product, or None if it isn't indexed.

    Used by /recommend when the caller passes a product_id instead of an
    image — we reuse the exact embedding built at index time so results are
    consistent with an image query.
    """
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT embedding FROM chatbot_visual_index WHERE product_id = $1",
            product_id,
        )
    return unpack_embedding(row["embedding"]) if row else None


async def save_embedding(product_id: str, image_url: str, vector) -> None:
    """Persist a freshly-computed embedding so future queries skip inference."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await upsert_embedding(conn, product_id, image_url, vector)


async def fetch_cover_image(product_id: str) -> str | None:
    """Cover image URL for a product, used to extract a fingerprint on the fly
    when the product isn't in the visual index yet."""
    pool = get_pool()
    async with pool.acquire() as conn:
        r = await conn.fetchrow(
            'SELECT li."imageUrl" AS url FROM "Listing" l '
            'JOIN "ListingImage" li ON li."listingId" = l.id AND li."isCover" = true '
            "WHERE l.id::text = $1 LIMIT 1",
            product_id,
        )
    return r["url"] if r else None


async def load_index() -> tuple[np.ndarray, list[str], list[str]] | None:
    """Load the whole index into memory.

    Returns (embeddings NxD, product_ids, image_urls) or None if empty.
    """
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT product_id, image_url, embedding FROM chatbot_visual_index"
        )
    if not rows:
        return None

    embeddings = np.vstack([unpack_embedding(r["embedding"]) for r in rows])
    product_ids = [r["product_id"] for r in rows]
    image_urls = [r["image_url"] for r in rows]
    return embeddings, product_ids, image_urls


async def fetch_product_cards(product_ids: list[str]) -> dict[str, dict]:
    """Fresh product cards for the matched ids, keyed by id.

    Only currently-visible published listings are returned, so matches for
    products that were hidden/deleted since indexing are silently dropped.
    """
    if not product_ids:
        return {}

    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                l.id::text AS id,
                COALESCE(l.title, LEFT(l.description, 60)) AS name,
                l.title, l.description, l.price, l.currency,
                b.name   AS brand_name,
                cat.name AS category_name,
                (SELECT li."imageUrl" FROM "ListingImage" li
                 WHERE li."listingId" = l.id AND li."isCover" = true LIMIT 1) AS cover_image,
                (SELECT li."thumbnailUrl" FROM "ListingImage" li
                 WHERE li."listingId" = l.id AND li."isCover" = true LIMIT 1) AS thumbnail_url
            FROM  "Listing" l
            LEFT JOIN "Brand"    b   ON b.id   = l."brandId"
            LEFT JOIN "Category" cat ON cat.id = l."categoryId"
            WHERE l.id::text = ANY($1::text[])
              AND l.status = 'published' AND l."isVisible" = true
            """,
            product_ids,
        )

    return {
        r["id"]: {
            "id": r["id"],
            "listingId": r["id"],
            "name": r["name"] or "",
            "title": r["title"] or "",
            "description": (r["description"] or "")[:300],
            "price": float(r["price"]) if r["price"] is not None else 0.0,
            "currency": r["currency"] or "USD",
            "brand": r["brand_name"] or "",
            "category": r["category_name"] or "",
            "image_url": r["cover_image"] or "",
            "thumbnailUrl": r["thumbnail_url"] or "",
        }
        for r in rows
    }
