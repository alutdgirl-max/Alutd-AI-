"""
look_prompts.py
---------------
"Shop the look" presets for the buyer chatbot, served by the /looks API.

Each look is a curated outfit — an inspiration image, a title, and a
recommendation prompt. When a shopper taps a look, the buyer chatbot uses
its `prompt` to recommend real catalog items that recreate that outfit.

The `prompt` is written as an instruction the chatbot can act on directly:
it names each piece of the look so the assistant can call
get_product_recommendations for each and assemble the full outfit.

`image_url` is the hosted inspiration image; it ships empty here — set it in
the chatbot_looks table (or via PUT /looks/{id}/image) once the images are
uploaded to S3.
"""

_EFFORTLESS_DENIM = """Recommend a complete outfit that recreates this effortless denim look for the shopper.

THE LOOK:
A relaxed, everyday outfit built around denim — an oversized light-blue striped button-down shirt worn loose, high-waisted wide-leg blue jeans, finished with a soft tan utility jacket. Neutral, easy, casual-chic.

RECOMMEND these pieces from the catalog (one recommendation call per piece), matching the shopper's saved size, colour, and budget preferences where known:
- an oversized striped or light-blue button-down shirt
- high-waisted wide-leg or relaxed straight jeans (mid blue wash)
- a lightweight tan / beige jacket or overshirt
- optional finishers: simple flat sandals or mules, and a slouchy neutral shoulder bag

Keep the palette soft and neutral (blue denim, tan, white). Briefly explain why the picks work together, and present the outfit as one cohesive look."""


_STREET_LUXE = """Recommend a complete outfit that recreates this elevated street-style look for the shopper.

THE LOOK:
An expensive-looking street outfit — a black leather bomber/jacket layered over a plain black top, tucked into high-waisted beige wide-leg tailored trousers with a leather belt, finished with a brown suede shoulder bag and slim sunglasses. Polished but effortless.

RECOMMEND these pieces from the catalog (one recommendation call per piece), matching the shopper's saved preferences where known:
- a black leather jacket (bomber or moto)
- a simple black top or tee
- high-waisted wide-leg trousers in beige / stone / camel
- a brown suede or leather shoulder / hobo bag
- optional finishers: a leather belt and heeled sandals

Lean into a rich neutral palette (black, beige, cognac). Briefly explain why the picks work together, and present it as one cohesive elevated look."""


_MINIMAL_TAILORED = """Find items that match my style — a clean, minimal, quiet-luxury look.

THE STYLE (from the inspiration image):
A refined tonal outfit — a crisp white shirt, a relaxed khaki / camel tailored blazer, and pointed-toe black leather flats. Polished, understated, versatile.

RECOMMEND catalog items that match this style (one recommendation call per piece), using the shopper's saved size, colour, and budget preferences where known:
- a crisp white button-down or poplin shirt
- a relaxed khaki / camel / beige tailored blazer
- pointed-toe black leather flats (or low court shoes)
- optional finishers: tailored neutral trousers and a structured handbag

Keep it minimal and tonal (white, khaki, black). Briefly say why the picks match the look, and present them as one cohesive outfit."""


# Ordered list of looks. `id` is a stable slug the client sends back.
LOOKS: list[dict] = [
    {
        "id": "Find-items-that-match-my-style",
        "title": "Find items that match my style",
        "description": "Relaxed everyday look — oversized striped shirt, wide-leg jeans, tan jacket.",
        "prompt": _EFFORTLESS_DENIM,
        "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/dummy/ai-testing/Find+item+that+match+my+style.png",
    },
    {
        "id": "Show-me-new-arrivals-in-my-size",
        "title": "Show me new arrivals in my size",
        "description": "Elevated street style — black leather jacket, beige wide trousers, suede bag.",
        "prompt": _STREET_LUXE,
        "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/dummy/ai-testing/show+me+new+arrival.png",
    },
    {
        "id": "Surprise-me-with-something-new",
        "title": "Surprise me with something new",
        "description": "Clean quiet-luxury look — white shirt, khaki blazer, pointed black flats.",
        "prompt": _MINIMAL_TAILORED,
        "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/dummy/ai-testing/suprise+me+with+new+something.png",
    },
]

# id -> look, for O(1) lookup and the hardcoded fallback.
LOOKS_BY_ID: dict[str, dict] = {p["id"]: p for p in LOOKS}


# ---------------------------------------------------------------------------
# Database — the looks above seed the table once; the DB is then the source of
# truth (so looks / images can be edited or added without a code change).
# ---------------------------------------------------------------------------

async def seed_looks() -> None:
    """Insert the built-in looks once. ON CONFLICT DO NOTHING preserves later
    DB edits (e.g. an image_url you set), so this is safe every startup."""
    from database import get_pool

    pool = get_pool()
    async with pool.acquire() as conn:
        for order, p in enumerate(LOOKS):
            await conn.execute(
                """
                INSERT INTO chatbot_looks (id, title, description, prompt, image_url, sort_order)
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (id) DO NOTHING
                """,
                p["id"], p["title"], p["description"], p["prompt"], p["image_url"], order,
            )
    print(f"[looks] seeded {len(LOOKS)} look(s) (existing rows kept).")


def _row(r) -> dict:
    return {
        "id": r["id"],
        "title": r["title"],
        "description": r["description"],
        "prompt": r["prompt"],
        "image_url": r["image_url"] or "",
    }


async def fetch_all_looks() -> list[dict]:
    """All looks from the DB, falling back to the built-in list if the DB is
    unavailable."""
    try:
        from database import get_pool

        pool = get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, title, description, prompt, image_url FROM chatbot_looks "
                "ORDER BY sort_order, title"
            )
        if rows:
            return [_row(r) for r in rows]
    except Exception as e:
        print(f"[looks] DB read failed, using built-in looks: {e}")
    return LOOKS


async def fetch_look(look_id: str) -> dict | None:
    """One look by id from the DB, falling back to the hardcoded map."""
    try:
        from database import get_pool

        pool = get_pool()
        async with pool.acquire() as conn:
            r = await conn.fetchrow(
                "SELECT id, title, description, prompt, image_url FROM chatbot_looks WHERE id = $1",
                look_id,
            )
        if r:
            return _row(r)
    except Exception as e:
        print(f"[looks] DB read failed, using built-in looks: {e}")
    return LOOKS_BY_ID.get(look_id)


async def set_look_image(look_id: str, image_url: str) -> bool:
    """Set the inspiration image_url for a look. False if the id doesn't exist."""
    from database import get_pool

    pool = get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            "UPDATE chatbot_looks SET image_url = $2, updated_at = NOW() WHERE id = $1",
            look_id, image_url,
        )
    return result.endswith("1")
