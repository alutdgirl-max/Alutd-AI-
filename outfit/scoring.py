"""
outfit/scoring.py
-----------------
Rank candidate pieces by how well they match the user's saved
preferences. Preferences rank rather than filter, so a thin inventory
still yields a valid outfit — the user's favourites just float up.
"""

# Weight per matched preference signal.
_BRAND_WEIGHT = 4
_COLOR_WEIGHT = 3
_STYLE_WEIGHT = 2


def _searchable_text(product: dict) -> str:
    return (
        f"{product.get('name', '')} "
        f"{product.get('description', '')} "
        f"{product.get('brand', {}).get('name', '')}"
    ).lower()


def preference_score(product: dict, memory: dict) -> int:
    """Score a product against the user's memory (0 when no memory)."""
    if not memory:
        return 0

    text = _searchable_text(product)
    score = 0
    for brand in memory.get("favorite_brands", []):
        if brand and brand.lower() in text:
            score += _BRAND_WEIGHT
    for color in memory.get("favorite_colors", []):
        if color and color.lower() in text:
            score += _COLOR_WEIGHT
    for style in memory.get("favorite_styles", []):
        if style and style.lower() in text:
            score += _STYLE_WEIGHT
    return score


def rank_by_preference(products: list[dict], memory: dict) -> list[dict]:
    """Return products sorted by preference score (stable: DB order breaks ties)."""
    return sorted(products, key=lambda p: preference_score(p, memory), reverse=True)
