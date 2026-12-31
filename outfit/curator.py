"""
outfit/curator.py
-----------------
The AI styling step: given the anchor product and a shortlist of
candidates per slot, GPT picks the best MAX_OUTFIT_PIECES pieces overall
(each from a different slot) that form the most cohesive outfit, and
writes a short "why it works" reason for each.

The model only ever selects from the real shortlist (it returns ids),
so it cannot invent products. If it fails or returns an unknown id, the
caller falls back to the top preference-ranked candidates.
"""

import json

from .config import CURATION_MODEL, MAX_CURATION_TOKENS, MAX_OUTFIT_PIECES, REASONING_EFFORT, openai_client

_SYSTEM_PROMPT = (
    "You are a professional women's fashion stylist. You build one cohesive outfit "
    "around an anchor piece, choosing complementary items that harmonise in colour, "
    "style, and occasion. You only choose from the candidates provided."
)


def _compact(product: dict) -> dict:
    """Minimal fields the stylist needs to decide — keeps the prompt small."""
    return {
        "id": product["id"],
        "name": product["name"],
        "brand": product["brand"]["name"],
        "category": product["category"]["name"],
        "price": product["price"],
        "description": (product["description"] or "")[:150],
    }


async def curate_outfit(anchor: dict, shortlists: dict[str, list[dict]], memory: dict) -> list[dict]:
    """Return the best pieces to pair with the anchor, best-first.

    The stylist chooses the single best-suited outfit of at most
    MAX_OUTFIT_PIECES items — each from a different slot — rather than one
    item per available slot. Each entry is
    {"slot": ..., "product_id": ..., "reason": ...}.

    Raises on API failure — the service layer decides the fallback.
    """
    prompt = {
        "anchor": _compact(anchor),
        "user_preferences": {
            "favorite_colors": memory.get("favorite_colors", []),
            "favorite_styles": memory.get("favorite_styles", []),
            "favorite_brands": memory.get("favorite_brands", []),
        } if memory else "none — style with your own taste",
        "candidates_by_slot": {
            slot: [_compact(p) for p in products]
            for slot, products in shortlists.items()
        },
        "instructions": (
            f"Choose the single best outfit: pick the {MAX_OUTFIT_PIECES} pieces overall "
            f"(each from a DIFFERENT slot) that together best complete the look around the "
            f"anchor for THIS user. Do not fill every slot — only the {MAX_OUTFIT_PIECES} that "
            f"suit the user best. Order them best-first. Write a warm 1-sentence reason for "
            f"each that names the colour, style, or price fit. "
            'Respond as JSON: {"picks": [{"slot": "top", "product_id": "...", "reason": "..."}]}'
        ),
    }

    response = await openai_client.chat.completions.create(
        model=CURATION_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt)},
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=MAX_CURATION_TOKENS,
        reasoning_effort=REASONING_EFFORT,
    )

    data = json.loads(response.choices[0].message.content)
    # Accept "picks" (new) or "slots" (older shape) for resilience.
    entries = data.get("picks") or data.get("slots") or []
    return [
        {"slot": e["slot"], "product_id": e["product_id"], "reason": e.get("reason", "")}
        for e in entries
        if e.get("slot") and e.get("product_id")
    ]
