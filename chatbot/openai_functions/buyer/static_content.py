"""
buyer/static_content.py
-----------------------
Curated content the assistant serves verbatim: website policies and
seasonal fashion-trend write-ups. Pure data + lookup helpers, no I/O.
"""

WEBSITE_POLICIES = {
    "privacy": (
        "Privacy Policy: We strictly protect your data and do not share it with "
        "third parties. All transactions are securely encrypted."
    ),
    "terms": (
        "Terms and Conditions: By using our platform, you agree to our terms. "
        "You must be 18 or older to make a purchase."
    ),
    "returns": (
        "Return Policy: You can return items within 30 days of delivery for a "
        "full refund, provided the items are unworn and have original tags."
    ),
}

_POLICY_FALLBACK = (
    "We have standard e-commerce policies. Please specify if you need "
    "Privacy, Terms, or Returns information."
)

FASHION_TRENDS = {
    "general": {
        "season": "Spring/Summer 2026",
        "trending_styles": [
            "Quiet Luxury — understated, logo-free elegance (Bottega Veneta, The Row)",
            "Mob Wife Aesthetic — bold furs, animal prints, oversized silhouettes",
            "Coastal Grandmother — linen, neutral tones, relaxed sophistication",
            "Ballet Core — soft pinks, wrap cardigans, satin ribbons, feminine cuts",
            "Office Siren — tailored blazers, pencil skirts, bold power dressing",
        ],
        "trending_colors": [
            "Mocha Mousse — warm brown tones (Pantone Color of 2025)",
            "Butter Yellow — soft, creamy yellows",
            "Cherry Red — bold, vibrant reds",
            "Powder Blue — soft pastel blues",
            "Forest Green — deep, rich greens",
            "Metallics — silver and gold everywhere",
        ],
        "trending_pieces": [
            "Trench coats — the forever classic, back stronger than ever",
            "Wide-leg trousers — replacing skinny jeans completely",
            "Sheer fabrics — mesh tops, see-through layers",
            "Maxi skirts — floor-length in silk and satin",
            "Oversized blazers — worn as dresses or over mini skirts",
            "Knee-high boots — paired with everything",
            "Mini bags — tiny but mighty accessories",
        ],
        "trending_brands": [
            "Bottega Veneta — minimalist luxury taking over",
            "Miu Miu — the hottest brand right now, ultra-feminine",
            "The Row — quiet luxury at its finest",
            "Jacquemus — playful Mediterranean vibes",
            "Toteme — Scandinavian minimalism",
        ],
    },
    "party": {
        "season": "2026",
        "trending_styles": [
            "Feather trim dresses — dramatic and festive",
            "Cut-out bodycon dresses — architectural details are huge",
            "Sequin everything — head-to-toe shimmer is back",
            "Velvet mini dresses — luxurious texture for evening",
            "One-shoulder gowns — asymmetric necklines dominating red carpets",
        ],
        "trending_colors": ["Midnight black", "Champagne gold", "Hot red", "Deep emerald", "Silver chrome"],
        "trending_pieces": ["Feather-hem mini dress", "Sequin co-ord sets", "Velvet slip dress", "Metallic pleated skirt"],
    },
    "casual": {
        "season": "2026",
        "trending_styles": [
            "Quiet Luxury — expensive-looking basics, no logos",
            "Coastal Grandmother — linen sets, relaxed silhouettes",
            "Ballet Core — soft cardigans, ballet flats, feminine touches",
            "Athleisure 2.0 — elevated sportswear with luxury fabrics",
        ],
        "trending_colors": ["Butter yellow", "Powder blue", "Oatmeal beige", "Sage green", "Lavender"],
        "trending_pieces": ["Wide-leg linen trousers", "Oversized linen shirt", "Slip midi skirt", "Knit tank tops", "Ballet flats"],
    },
    "formal": {
        "season": "2026",
        "trending_styles": [
            "Office Siren — powerful, polished, confidence-forward",
            "Old Money aesthetic — classic cuts, heritage fabrics",
            "Minimalist Power Dressing — structured silhouettes, neutral tones",
        ],
        "trending_colors": ["Camel", "Charcoal grey", "Ivory white", "Navy blue", "Burgundy"],
        "trending_pieces": ["Oversized blazer as a dress", "Wide-leg tailored trousers", "Longline trench coat", "Silk blouses"],
    },
    "streetwear": {
        "season": "2026",
        "trending_styles": [
            "Gorpcore — technical outdoor wear made fashionable",
            "Y2K Revival — low-rise jeans, butterfly clips, chrome accessories",
            "Luxury Streetwear — designer hoodies, premium sneakers",
            "Dark Academia — structured coats, plaid, moody tones",
        ],
        "trending_colors": ["All black", "Neon green", "Cobalt blue", "Vintage wash grey", "Camo"],
        "trending_pieces": ["Cargo pants", "Oversized hoodies", "Puffer jackets", "Chunky sneakers", "Graphic tees"],
    },
    "wedding": {
        "season": "2026",
        "trending_styles": [
            "Minimalist Bride — clean lines, simple silhouettes, no fuss",
            "Romantic Maximalism — big skirts, floral details, drama",
            "Coloured Wedding Dresses — blush, champagne, sage green brides",
            "Micro Wedding Elegance — intimate, personal, unique styling",
        ],
        "trending_colors": ["Blush pink", "Champagne", "Sage green", "Dusty blue", "Classic ivory"],
        "trending_pieces": ["Detachable skirt gowns", "Floral appliqué dresses", "Slip wedding dresses", "Cape veils"],
    },
}


def get_policy(policy_type: str) -> str:
    """Match a free-text policy request to the closest policy text."""
    policy_type = policy_type.lower()
    if "privacy" in policy_type:
        return WEBSITE_POLICIES["privacy"]
    if "terms" in policy_type or "condition" in policy_type:
        return WEBSITE_POLICIES["terms"]
    if "return" in policy_type:
        return WEBSITE_POLICIES["returns"]
    return _POLICY_FALLBACK


def get_trends(category: str = "") -> dict:
    """Trend data for a category, falling back to the general report."""
    category = category.lower().strip()
    data = FASHION_TRENDS.get(category, FASHION_TRENDS["general"])
    return {"category": category or "general", "trends": data}
