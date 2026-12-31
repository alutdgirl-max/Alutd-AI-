"""
outfit/service.py
-----------------
Outfit builder orchestration — the package's main entry point.

Pipeline for build_outfit(product_id, user_id):
  1. Load the anchor product; bail with None if it doesn't exist.
  2. Load the user's saved preferences (personalize when present).
  3. Decide which groups complete the look (pairing map).
  4. Pull + preference-rank a shortlist of candidates per slot.
  5. Let the stylist model pick the best 2-piece set + reasons, with a
     deterministic fallback to the top preference-ranked candidates.
"""

import random

from chatbot.openai_functions.buyer.memory import load_user_memory

from .config import MAX_OUTFIT_PIECES, PRICE_BAND, SHORTLIST_PER_SLOT
from .curator import curate_outfit
from .pairing import GROUP_KEYWORDS, classify_group, complementary_groups
from .repository import fetch_candidates, get_product
from .scoring import preference_score, rank_by_preference


def _budget_bounds(anchor: dict, memory: dict) -> tuple[float | None, float | None]:
    """Price window for combo pieces: the user's budget, else a band around the anchor."""
    if memory and memory.get("price_max") is not None:
        return memory.get("price_min"), memory.get("price_max")
    price = anchor.get("price") or 0
    if price > 0:
        low, high = PRICE_BAND
        return price * low, price * high
    return None, None


async def _shortlist_per_slot(
    slots: tuple[str, ...],
    anchor: dict,
    memory: dict,
    min_price: float | None,
    max_price: float | None,
    exclude_keywords: tuple[str, ...] = (),
) -> dict[str, list[dict]]:
    """Fetch and preference-rank candidates for each complementary slot."""
    exclude = [anchor["id"]]
    shortlists: dict[str, list[dict]] = {}
    for slot in slots:
        pool = await fetch_candidates(
            slot, exclude_ids=exclude, max_price=max_price, min_price=min_price,
            exclude_keywords=exclude_keywords,
        )
        if not pool:
            continue
        ranked = rank_by_preference(pool, memory)[:SHORTLIST_PER_SLOT]
        shortlists[slot] = ranked
        exclude.extend(p["id"] for p in ranked)  # no item appears in two slots
    return shortlists


def _slot_of(product_id: str, shortlists: dict) -> str | None:
    for slot, products in shortlists.items():
        if any(p["id"] == product_id for p in products):
            return slot
    return None


def _fallback_picks(shortlists: dict, memory: dict, used_slots: set, needed: int) -> list[dict]:
    """Top preference-scored candidates across unused slots, best-first."""
    pool = [
        (preference_score(p, memory), slot, p)
        for slot, products in shortlists.items()
        if slot not in used_slots
        for p in products
    ]
    pool.sort(key=lambda t: t[0], reverse=True)

    picks, seen_slots = [], set()
    for _, slot, product in pool:
        if len(picks) >= needed:
            break
        if slot in seen_slots:  # one piece per slot
            continue
        seen_slots.add(slot)
        picks.append({
            "slot": slot,
            "product": product,
            "reason": "A complementary piece that rounds out the look.",
        })
    return picks


async def _curate(anchor: dict, shortlists: dict, memory: dict) -> list[dict]:
    """Assemble the best MAX_OUTFIT_PIECES-piece outfit chosen by the stylist.

    The stylist picks the strongest combo overall; on failure or a short
    answer we top up with the highest preference-scored pieces so the
    outfit is never empty when candidates exist.
    """
    by_id = {p["id"]: p for products in shortlists.values() for p in products}

    try:
        selections = await curate_outfit(anchor, shortlists, memory)
    except Exception as e:
        print(f"[outfit] curation failed, using ranked fallback: {e}")
        selections = []

    look: list[dict] = []
    used_slots: set = set()
    for choice in selections:
        if len(look) >= MAX_OUTFIT_PIECES:
            break
        product = by_id.get(choice["product_id"])
        slot = choice.get("slot") or _slot_of(choice["product_id"], shortlists)
        if product is None or slot in used_slots:  # unknown id or duplicate slot
            continue
        used_slots.add(slot)
        look.append({"slot": slot, "product": product, "reason": choice["reason"]})

    if len(look) < MAX_OUTFIT_PIECES:
        look.extend(_fallback_picks(shortlists, memory, used_slots, MAX_OUTFIT_PIECES - len(look)))

    return look


async def build_outfit(product_id: str, user_id: str) -> dict | None:
    """Build a personalized outfit around product_id. Returns None if not found."""
    anchor = await get_product(product_id)
    if anchor is None:
        return None

    memory = await load_user_memory(user_id)
    personalized = bool(memory)

    anchor_group = classify_group(anchor["category"]["name"], anchor["name"])
    slots = complementary_groups(anchor_group)
    min_price, max_price = _budget_bounds(anchor, memory)

    # Keep the anchor's own type out of the combo, even for mislabelled items.
    exclude_keywords = GROUP_KEYWORDS.get(anchor_group, ()) if anchor_group else ()

    shortlists = await _shortlist_per_slot(
        slots, anchor, memory, min_price, max_price, exclude_keywords=exclude_keywords
    )
    complete_the_look = await _curate(anchor, shortlists, memory) if shortlists else []

    print(
        f"[outfit] anchor={anchor['id']} group={anchor_group} "
        f"slots_filled={[s['slot'] for s in complete_the_look]} "
        f"personalized={personalized}"
    )

    return {
        "success": True,
        "personalized": personalized,
        "anchor": anchor,
        "complete_the_look": complete_the_look,
    }


async def build_combo(user_id: str, slots: tuple[str, ...] = ("top", "bottom", "shoes")) -> list[dict]:
    """Build a from-scratch outfit combo (no anchor) personalized to the user.

    Picks the top preference-ranked catalog item for each slot (default a
    3-piece top/bottom/shoes outfit), within the user's saved budget.
    Returns a list of product dicts, each tagged with its `slot`.
    """
    memory = await load_user_memory(user_id)
    max_price = memory.get("price_max") if memory else None
    min_price = memory.get("price_min") if memory else None

    # Default outfit slots, then fallbacks so we still reach 3 when inventory
    # is thin (e.g. no bottoms in stock → add a bag / outerwear instead).
    ordered_slots = list(slots) + [g for g in ("bag", "outerwear", "one_piece") if g not in slots]

    combo: list[dict] = []
    exclude: list[str] = []
    used_categories: set[str] = set()
    for slot in ordered_slots:
        if len(combo) >= 3:
            break
        pool = await fetch_candidates(
            slot, exclude_ids=exclude, max_price=max_price, min_price=min_price
        )
        # From the preference-ranked candidates, keep those in a not-yet-used
        # category, then pick RANDOMLY among the top few so the combo varies
        # between requests instead of always returning the same item.
        ranked = [
            c for c in rank_by_preference(pool, memory)
            if (c["category"]["name"] or "").strip().lower() not in used_categories
        ]
        if not ranked:
            continue
        best = random.choice(ranked[:5])
        used_categories.add((best["category"]["name"] or "").strip().lower())
        exclude.append(best["id"])
        combo.append({**best, "slot": slot})

    print(f"[combo] user={user_id} built {len(combo)}-piece combo: {[c['slot'] for c in combo]}")
    return combo
