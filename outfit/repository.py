"""
outfit/repository.py
--------------------
All database access for the outfit builder: fetch the anchor product,
pull candidate pieces for a complementary group, and find same-category
alternatives. Every product is returned in the same shape the buyer
chat uses, so the frontend renders them identically.
"""

from database import get_pool

from .config import CANDIDATE_POOL_PER_SLOT
from .pairing import GROUP_KEYWORDS

_DESCRIPTION_PREVIEW_CHARS = 300

_BASE_SELECT = """
    SELECT
        l.id,
        l.title,
        l.description,
        l.price,
        l.currency,
        l."conditionNote"  AS condition_note,
        l."isVisible"      AS is_visible,
        l."createdAt"      AS created_at,
        l."updatedAt"      AS updated_at,
        b.id               AS brand_id,
        b.name             AS brand_name,
        cat.id             AS category_id,
        cat.name           AS category_name,
        con.id             AS condition_id,
        con.name           AS condition_name,
        li."imageUrl"      AS cover_image,
        li."thumbnailUrl"  AS thumbnail_url
    FROM  "Listing" l
    LEFT JOIN "Brand"        b   ON b.id   = l."brandId"
    LEFT JOIN "Category"     cat ON cat.id = l."categoryId"
    LEFT JOIN "Condition"    con ON con.id = l."conditionId"
    LEFT JOIN "ListingImage" li  ON li."listingId" = l.id AND li."isCover" = true
"""


def _row_to_product(row) -> dict:
    description = row["description"] or ""
    return {
        "id": str(row["id"]),
        "listingId": str(row["id"]),
        "name": row["title"] or description[:60],
        "title": row["title"] or "",
        "description": description[:_DESCRIPTION_PREVIEW_CHARS],
        "price": float(row["price"]) if row["price"] is not None else 0.0,
        "currency": row["currency"] or "USD",
        "conditionNote": row["condition_note"],
        "isVisible": row["is_visible"],
        "brand": {
            "id": str(row["brand_id"]) if row["brand_id"] else None,
            "name": row["brand_name"] or "",
        },
        "category": {
            "id": str(row["category_id"]) if row["category_id"] else None,
            "name": row["category_name"] or "",
        },
        "condition": {
            "id": str(row["condition_id"]) if row["condition_id"] else None,
            "name": row["condition_name"] or "",
        },
        "image_url": row["cover_image"] or "",
        "coverImage": row["cover_image"] or "",
        "thumbnailUrl": row["thumbnail_url"] or "",
        "createdAt": row["created_at"].isoformat() if row["created_at"] else None,
        "updatedAt": row["updated_at"].isoformat() if row["updated_at"] else None,
    }


async def get_product(product_id: str) -> dict | None:
    """Fetch a single product by id, or None if it doesn't exist."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(f"{_BASE_SELECT} WHERE l.id::text = $1", product_id)
    return _row_to_product(row) if row else None


def _group_category_clause(group: str, params: list) -> str:
    """Build an OR-of-ILIKE clause matching a group's category keywords."""
    conditions = []
    for keyword in GROUP_KEYWORDS.get(group, ()):
        params.append(f"%{keyword}%")
        conditions.append(f"(cat.name ILIKE ${len(params)} OR l.title ILIKE ${len(params)})")
    return f"({' OR '.join(conditions)})" if conditions else "TRUE"


async def fetch_candidates(
    group: str,
    *,
    exclude_ids: list[str],
    max_price: float | None,
    min_price: float | None = None,
    exclude_keywords: tuple[str, ...] = (),
    limit: int = CANDIDATE_POOL_PER_SLOT,
) -> list[dict]:
    """Pull visible, published listings belonging to a group.

    `exclude_keywords` drops candidates whose title or category matches any of
    them — used to keep the anchor's own type (e.g. jackets) out of the combo
    even when an item is miscategorised (a jacket filed under "Tops").
    """
    filters = ["l.status = 'published'", 'l."isVisible" = true']
    params: list = []

    filters.append(_group_category_clause(group, params))

    # Exclude the anchor's type by keyword across title, description, and
    # category — catches mislabelled items so a jacket-anchor combo never pairs
    # with another jacket. COALESCE keeps rows whose title is NULL (common here);
    # without it, `NULL NOT ILIKE ...` is NULL and would drop every candidate.
    for kw in exclude_keywords:
        params.append(f"%{kw}%")
        ph = f"${len(params)}"
        filters.append(
            f"(COALESCE(l.title, '') NOT ILIKE {ph} "
            f"AND COALESCE(l.description, '') NOT ILIKE {ph} "
            f"AND COALESCE(cat.name, '') NOT ILIKE {ph})"
        )

    if max_price is not None:
        params.append(float(max_price))
        filters.append(f"l.price <= ${len(params)}")
    if min_price is not None:
        params.append(float(min_price))
        filters.append(f"l.price >= ${len(params)}")
    if exclude_ids:
        placeholders = ", ".join(f"${len(params) + i + 1}" for i in range(len(exclude_ids)))
        params.extend(exclude_ids)
        filters.append(f"l.id::text NOT IN ({placeholders})")

    params.append(limit)
    query = (
        f"{_BASE_SELECT} WHERE {' AND '.join(filters)} "
        f'ORDER BY l."updatedAt" DESC LIMIT ${len(params)}'
    )
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *params)
    return [_row_to_product(r) for r in rows]
