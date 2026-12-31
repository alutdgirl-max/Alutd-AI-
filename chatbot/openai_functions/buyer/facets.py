"""
buyer/facets.py
---------------
Answers "what can this shopper actually be offered?" from the live database.

The profiling questions used to come from lists hard-coded in the system
prompt, so the assistant would happily ask "Maxi / Bodycon / Wrap / A-line?"
for a catalog that contains none of those. The shopper picks one, the search
finds nothing, and the conversation dead-ends.

This module keeps those lists, but demotes them to *candidates*: each one is
counted against the visible listings and only the values with real inventory
behind them are returned. Price bands are derived the same way, from the
actual price distribution rather than invented brackets.

Styles are not a column -- they live in listing titles and descriptions -- so
matching is the same ILIKE the recommender uses, which keeps the options the
shopper is offered consistent with what the search can find.
"""

from database import get_pool

# Candidate styles per clothing type. Being here does not mean a style is
# offered -- it only means it is checked against the catalog.
_STYLE_VOCAB: dict[str, tuple[str, ...]] = {
    "dress": ("maxi", "midi", "mini", "bodycon", "wrap", "a-line", "slip",
              "cocktail", "shirt dress", "gown", "sundress", "pleated"),
    "jacket": ("blazer", "leather", "trench", "puffer", "cropped", "bomber",
               "denim", "cape", "coat", "parka"),
    "bag": ("tote", "clutch", "crossbody", "shoulder", "mini bag", "bucket",
            "satchel", "hobo", "backpack"),
    "shoes": ("stiletto", "block heel", "ankle boot", "knee-high", "sandal",
              "mule", "ballet flat", "loafer", "sneaker", "platform"),
    "jeans": ("high-waist", "wide-leg", "skinny", "flared", "mom", "straight-leg",
              "bootcut", "cropped"),
    "top": ("corset", "off-shoulder", "wrap", "crop top", "silk", "knit",
            "blouse", "camisole", "bodysuit"),
    "skirt": ("mini", "midi", "maxi", "pleated", "satin", "denim", "asymmetric",
              "pencil", "wrap"),
    "jumpsuit": ("tailored", "strapless", "wide-leg", "belted", "romper", "playsuit"),
    "swimwear": ("bikini", "one-piece", "cut-out", "high-waist", "bandeau", "tankini"),
    "activewear": ("yoga", "legging", "sports bra", "shorts", "co-ord", "track"),
    "jewellery": ("minimalist", "statement", "gold", "pearl", "chunky", "layered",
                  "hoop", "pendant"),
    "knitwear": ("cardigan", "sweater", "jumper", "turtleneck", "cashmere", "wool"),
}

# Aliases so the model's clothing_type lands on the right vocabulary.
_TYPE_ALIASES: dict[str, str] = {
    "gown": "dress", "frock": "dress",
    "coat": "jacket", "outerwear": "jacket", "blazer": "jacket",
    "purse": "bag", "handbag": "bag", "bags": "bag",
    "heels": "shoes", "boots": "shoes", "sandals": "shoes", "footwear": "shoes",
    "sneakers": "shoes", "flats": "shoes", "shoe": "shoes",
    "pants": "jeans", "trousers": "jeans", "denim": "jeans",
    "blouse": "top", "shirt": "top", "tops": "top", "t-shirt": "top",
    "skirts": "skirt", "romper": "jumpsuit", "playsuit": "jumpsuit",
    "bikini": "swimwear", "swimsuit": "swimwear",
    "gym": "activewear", "sportswear": "activewear", "athleisure": "activewear",
    "jewelry": "jewellery", "accessories": "jewellery", "necklace": "jewellery",
    "sweater": "knitwear", "cardigan": "knitwear", "jumper": "knitwear",
}

_COLOR_VOCAB: tuple[str, ...] = (
    "black", "white", "cream", "ivory", "beige", "nude", "brown", "tan", "camel",
    "grey", "navy", "blue", "denim", "red", "burgundy", "pink", "blush", "purple",
    "green", "emerald", "olive", "yellow", "orange", "gold", "silver", "metallic",
    "floral", "animal print", "striped", "printed",
)

# Never overwhelm the shopper -- offer a handful of the best-stocked values.
_MAX_OPTIONS = 8


class _Params(list):
    """Positional-parameter list that hands out its own $N placeholders."""

    def add(self, value) -> str:
        self.append(value)
        return f"${len(self)}"


def _canonical_type(clothing_type: str) -> str:
    """Map whatever the model said onto a vocabulary key, or '' if unknown."""
    ct = (clothing_type or "").strip().lower()
    if not ct:
        return ""
    if ct in _STYLE_VOCAB:
        return ct
    if ct in _TYPE_ALIASES:
        return _TYPE_ALIASES[ct]
    # "party dress" / "leather jackets" -> match on any contained word.
    for word in ct.replace("-", " ").split():
        if word in _STYLE_VOCAB:
            return word
        if word in _TYPE_ALIASES:
            return _TYPE_ALIASES[word]
    return ""


def _text_match(params: _Params, keyword: str) -> str:
    ph = params.add(f"%{keyword}%")
    return f"(l.title ILIKE {ph} OR l.description ILIKE {ph})"


def _price_bands(p33, p66) -> list[dict]:
    """Three budget brackets taken from the real price distribution."""
    if p33 is None or p66 is None:
        return []
    lo, hi = int(p33), int(p66)
    if lo <= 0 or hi <= lo:
        return []
    return [
        {"label": f"Under ${lo}", "max_price": lo},
        {"label": f"${lo}-${hi}", "max_price": hi},
        {"label": f"${hi}+", "max_price": None},
    ]


async def available_options(clothing_type: str = "", category: str = "") -> dict:
    """
    Return the styles, colours and budget bands that exist in the catalog.

    Only values with at least one matching visible listing are returned, so
    every option offered to the shopper leads to real results.
    """
    ct_raw = (clothing_type or "").strip().lower()
    ct_key = _canonical_type(ct_raw)
    styles = _STYLE_VOCAB.get(ct_key, ())
    category = (category or "").strip().lower()

    params = _Params()
    filters = ["l.status = 'published'", 'l."isVisible" = true']
    if ct_raw:
        filters.append(_text_match(params, ct_raw))
    if category:
        filters.append(f"cat.name ILIKE {params.add(f'%{category}%')}")

    selects = [
        "COUNT(*) AS total",
        "MIN(l.price) AS min_price",
        "MAX(l.price) AS max_price",
        "percentile_cont(0.33) WITHIN GROUP (ORDER BY l.price) AS p33",
        "percentile_cont(0.66) WITHIN GROUP (ORDER BY l.price) AS p66",
    ]
    for i, s in enumerate(styles):
        selects.append(f"SUM(CASE WHEN {_text_match(params, s)} THEN 1 ELSE 0 END) AS s{i}")
    for i, c in enumerate(_COLOR_VOCAB):
        selects.append(f"SUM(CASE WHEN {_text_match(params, c)} THEN 1 ELSE 0 END) AS c{i}")

    query = (
        f'SELECT {", ".join(selects)} '
        f'FROM "Listing" l LEFT JOIN "Category" cat ON cat.id = l."categoryId" '
        f'WHERE {" AND ".join(filters)}'
    )

    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(query, *params)

    total = int(row["total"] or 0)
    if total == 0:
        print(f"[facets] no listings for clothing_type={ct_raw!r} category={category!r}")
        return {
            "clothing_type": ct_raw,
            "total_matching": 0,
            "styles": [],
            "colors": [],
            "price_bands": [],
            "note": (
                "Nothing in the catalog matches this. Do NOT ask a style, colour or "
                "budget question. Tell the shopper you do not have this right now and "
                "offer something you do have instead."
            ),
        }

    found_styles = sorted(
        ((s, int(row[f"s{i}"] or 0)) for i, s in enumerate(styles)),
        key=lambda kv: kv[1], reverse=True,
    )
    found_colors = sorted(
        ((c, int(row[f"c{i}"] or 0)) for i, c in enumerate(_COLOR_VOCAB)),
        key=lambda kv: kv[1], reverse=True,
    )

    result = {
        "clothing_type": ct_raw,
        "total_matching": total,
        "styles": [s for s, n in found_styles if n > 0][:_MAX_OPTIONS],
        "colors": [c for c, n in found_colors if n > 0][:_MAX_OPTIONS],
        "price_bands": _price_bands(row["p33"], row["p66"]),
        "price_range": {
            "min": float(row["min_price"]) if row["min_price"] is not None else None,
            "max": float(row["max_price"]) if row["max_price"] is not None else None,
        },
        "note": (
            "These are the ONLY values that exist in the catalog. Offer options from "
            "these lists and nothing else. If a list is empty, skip that question."
        ),
    }
    print(
        f"[facets] clothing_type={ct_raw!r} total={total} "
        f"styles={result['styles']} colors={result['colors']}"
    )
    return result
