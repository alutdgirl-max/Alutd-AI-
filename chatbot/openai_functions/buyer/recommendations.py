"""
buyer/recommendations.py
------------------------
Live product search against the marketplace Listing table.

Results come exclusively from the database — there is no mock fallback.
The search runs up to three progressively relaxed rounds, but the
clothing-type keyword is never dropped: a user who asked for a jacket
must not receive bags as filler.

  Round 1 — category + max price + clothing type + style/color keywords
  Round 2 — category + max price + clothing type
  Round 3 — clothing type only (runs only when a clothing type was given)
"""

import random

from database import get_pool

from .config import RECOMMENDATION_COUNT

# Long marketplace descriptions blow up the tool payload; the model only
# needs a preview to write its one-line reply.
_DESCRIPTION_PREVIEW_CHARS = 300

_BASE_FILTERS = ("l.status = 'published'", 'l."isVisible" = true')

_LISTING_SELECT = """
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


class _Params(list):
    """Positional-parameter list that hands out its own $N placeholders."""

    def add(self, value) -> str:
        self.append(value)
        return f"${len(self)}"


def _keyword_filter(params: _Params, keyword: str) -> str:
    placeholder = params.add(f"%{keyword}%")
    return f"(l.title ILIKE {placeholder} OR l.description ILIKE {placeholder})"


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


async def _fetch_round(
    pool,
    *,
    keywords: tuple[str, ...],
    scoped: bool,
    category: str,
    max_price: float | None,
    exclude_ids: list[str],
    limit: int,
) -> list[dict]:
    """Run one search round. `scoped` applies the category/price filters."""
    filters = list(_BASE_FILTERS)
    params = _Params()

    if scoped:
        if max_price is not None:
            filters.append(f"l.price <= {params.add(float(max_price))}")
        if category:
            filters.append(f"cat.name ILIKE {params.add(f'%{category}%')}")

    for keyword in keywords:
        filters.append(_keyword_filter(params, keyword))

    if exclude_ids:
        placeholders = ", ".join(params.add(pid) for pid in exclude_ids)
        filters.append(f"l.id::text NOT IN ({placeholders})")

    query = (
        f"{_LISTING_SELECT} WHERE {' AND '.join(filters)} "
        f'ORDER BY l."updatedAt" DESC LIMIT {params.add(limit)}'
    )
    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *params)
    return [_row_to_product(r) for r in rows]


async def search_listings(
    *,
    category: str = "",
    style: str = "",
    color: str = "",
    clothing_type: str = "",
    max_price: float | None = None,
    limit: int = RECOMMENDATION_COUNT,
) -> list[dict]:
    """Search visible published listings, relaxing filters until `limit` is met."""
    category = category.strip().lower()
    style = style.strip().lower()
    color = color.strip().lower()
    clothing_type = clothing_type.strip().lower()

    strict = tuple(k for k in (clothing_type, style, color) if k)
    typed = (clothing_type,) if clothing_type else ()

    plans: list[tuple[tuple[str, ...], bool]] = [(strict, True)]
    if typed != strict:
        plans.append((typed, True))
    if typed:  # never relax past the clothing type — no unrelated filler
        plans.append((typed, False))

    # Gather a larger pool of matches, then randomly sample `limit` from it so
    # the same query returns different (but still relevant) items each time.
    pool_target = max(limit * 5, 20)
    pool = get_pool()
    results: list[dict] = []
    for keywords, scoped in plans:
        if len(results) >= pool_target:
            break
        results.extend(
            await _fetch_round(
                pool,
                keywords=keywords,
                scoped=scoped,
                category=category,
                max_price=max_price,
                exclude_ids=[p["id"] for p in results],
                limit=pool_target - len(results),
            )
        )

    if len(results) > limit:
        results = random.sample(results, limit)
    _log_results(results, category, style, color, clothing_type, max_price)
    return results[:limit]


def _log_results(results, category, style, color, clothing_type, max_price) -> None:
    print(
        f"[recommend] Returning {len(results)} DB products for "
        f"category={category!r} style={style!r} color={color!r} "
        f"clothing_type={clothing_type!r} max_price={max_price}"
    )
    for i, p in enumerate(results, 1):
        print(
            f"  [{i}] id={p['id']} | name={p['name']!r} | "
            f"brand={p['brand']['name']!r} | price={p['price']} | "
            f"image={p['image_url']!r}"
        )
