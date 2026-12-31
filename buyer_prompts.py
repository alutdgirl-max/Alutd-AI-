"""
buyer_prompts.py
----------------
Quick-start prompt cards for the buyer chatbot, grouped by category and
served by the /buyer-prompts API.

Each card has a `category` (Style, Deal, Fit, Try On, Outfit, Occasion), a
short `title` (the text shown on the card), the `prompt` that is sent to
/chat when the shopper taps "Use Prompt", and an optional `image_url`.

The list below seeds the chatbot_buyer_prompts table once; the DB is then the
source of truth (so cards / images can be edited or added without a code
change). image_url ships empty — set it in the table or via
PUT/POST /buyer-prompts/{id}/image once the images are uploaded to S3.
"""

# category, id (stable slug the client sends back), title, prompt
BUYER_PROMPTS: list[dict] = [
    # ── Style ──────────────────────────────────────────────────────────────
    {
        "id": "style-match",
        "category": "Style",
        "title": "Find items that match my style",
        "prompt": "Find items that match my personal style. Use my saved style, colour and size preferences and recommend real pieces I'd love.",
    },
    {
        "id": "style-new-arrivals",
        "category": "Style",
        "title": "Show me new arrivals in my size",
        "prompt": "Show me the newest arrivals available in my size, matched to my style and budget.",
    },
    {
        "id": "style-surprise",
        "category": "Style",
        "title": "Surprise me with something new",
        "prompt": "Surprise me — recommend a few standout pieces outside my usual picks that still fit my style, size and budget.",
    },
    # ── Deal ───────────────────────────────────────────────────────────────
    {
        "id": "deal-under-200",
        "category": "Deal",
        "title": "Find me the best deal under $200",
        "prompt": "Find me the best deals under $200 right now, matched to my style and size.",
    },
    {
        "id": "deal-best-for-me",
        "category": "Deal",
        "title": "Show me some best deals for me",
        "prompt": "Show me the best deals for me based on my saved style, size and budget preferences.",
    },
    # ── Fit ────────────────────────────────────────────────────────────────
    {
        "id": "fit-my-size",
        "category": "Fit",
        "title": "Find it in my size",
        "prompt": "Find this item in my size. I'll attach the item — match my saved size and show me the options that are actually available.",
    },
    {
        "id": "fit-designer-size",
        "category": "Fit",
        "title": "Help me find my size in this designer",
        "prompt": "Help me find my size in this designer. I'll name the brand (or attach an item) — show pieces from that designer available in my size.",
    },
    # ── Try On ─────────────────────────────────────────────────────────────
    {
        "id": "tryon-this",
        "category": "Try On",
        "title": "Try this on for me",
        "prompt": "Try this on for me. I'll upload a photo of myself and the item — show me how it looks on me.",
    },
    {
        "id": "tryon-how-looks",
        "category": "Try On",
        "title": "Show me how this looks on me",
        "prompt": "Show me how this looks on me. I'll share a photo of myself and the piece I want to try on.",
    },
    # ── Outfit ─────────────────────────────────────────────────────────────
    {
        "id": "outfit-around-this",
        "category": "Outfit",
        "title": "Build an outfit around this",
        "prompt": "Build a complete outfit around this piece. I'll attach it — recommend real catalog items that complete the look, matched to my preferences.",
    },
    {
        "id": "outfit-style-this",
        "category": "Outfit",
        "title": "Style this for me",
        "prompt": "Style this for me — take this item and put together a full, cohesive outfit from the catalog.",
    },
    # ── Occasion ───────────────────────────────────────────────────────────
    {
        "id": "occasion-what-to-wear",
        "category": "Occasion",
        "title": "What should I wear to this?",
        "prompt": "What should I wear to this? Ask me the occasion, then recommend a complete outfit for it from the catalog.",
    },
    {
        "id": "occasion-pack-trip",
        "category": "Occasion",
        "title": "Help me pack for a trip",
        "prompt": "Help me pack for a trip. Ask about the destination and how long I'm going, then recommend a capsule of pieces to bring.",
    },
]

# Category display order for the grouped response.
CATEGORY_ORDER = ["Style", "Deal", "Fit", "Try On", "Outfit", "Occasion"]

# id -> card, for O(1) lookup and the hardcoded fallback.
BUYER_PROMPTS_BY_ID: dict[str, dict] = {p["id"]: p for p in BUYER_PROMPTS}


# ---------------------------------------------------------------------------
# Database — the cards above seed the table once; the DB is then the source of
# truth (so cards / images can be edited or added without a code change).
# ---------------------------------------------------------------------------

async def seed_buyer_prompts() -> None:
    """Insert the built-in cards once. ON CONFLICT DO NOTHING preserves later
    DB edits (e.g. an image_url you set), so this is safe every startup."""
    from database import get_pool

    pool = get_pool()
    async with pool.acquire() as conn:
        for order, p in enumerate(BUYER_PROMPTS):
            await conn.execute(
                """
                INSERT INTO chatbot_buyer_prompts (id, category, title, prompt, image_url, sort_order)
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (id) DO NOTHING
                """,
                p["id"], p["category"], p["title"], p["prompt"], p.get("image_url", ""), order,
            )
    print(f"[buyer-prompts] seeded {len(BUYER_PROMPTS)} card(s) (existing rows kept).")


def _row(r) -> dict:
    return {
        "id": r["id"],
        "category": r["category"],
        "title": r["title"],
        "prompt": r["prompt"],
        "image_url": r["image_url"] or "",
    }


def _group(cards: list[dict]) -> list[dict]:
    """Group a flat card list into [{category, prompts:[...]}] in display order."""
    by_cat: dict[str, list[dict]] = {}
    for c in cards:
        by_cat.setdefault(c["category"], []).append(c)
    ordered = CATEGORY_ORDER + [c for c in by_cat if c not in CATEGORY_ORDER]
    return [{"category": cat, "prompts": by_cat[cat]} for cat in ordered if cat in by_cat]


async def fetch_all_buyer_prompts() -> list[dict]:
    """All cards (flat) from the DB, falling back to the built-in list."""
    try:
        from database import get_pool

        pool = get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, category, title, prompt, image_url FROM chatbot_buyer_prompts "
                "ORDER BY sort_order, title"
            )
        if rows:
            return [_row(r) for r in rows]
    except Exception as e:
        print(f"[buyer-prompts] DB read failed, using built-in cards: {e}")
    return BUYER_PROMPTS


async def fetch_buyer_prompts_grouped() -> list[dict]:
    """All cards grouped by category, in display order."""
    return _group(await fetch_all_buyer_prompts())


async def fetch_buyer_prompt(prompt_id: str) -> dict | None:
    """One card by id from the DB, falling back to the hardcoded map."""
    try:
        from database import get_pool

        pool = get_pool()
        async with pool.acquire() as conn:
            r = await conn.fetchrow(
                "SELECT id, category, title, prompt, image_url FROM chatbot_buyer_prompts WHERE id = $1",
                prompt_id,
            )
        if r:
            return _row(r)
    except Exception as e:
        print(f"[buyer-prompts] DB read failed, using built-in cards: {e}")
    return BUYER_PROMPTS_BY_ID.get(prompt_id)


async def set_buyer_prompt_image(prompt_id: str, image_url: str) -> bool:
    """Set the image_url for a card. False if the id doesn't exist."""
    from database import get_pool

    pool = get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            "UPDATE chatbot_buyer_prompts SET image_url = $2, updated_at = NOW() WHERE id = $1",
            prompt_id, image_url,
        )
    return result.endswith("1")
