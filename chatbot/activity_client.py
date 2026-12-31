import os
from collections import Counter
import httpx
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

ALUTD_API_BASE_URL = os.getenv("ALUTD_API_BASE_URL", "http://13.57.166.247")
API_TOKEN = os.getenv("API_TOKEN", "")


def _headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    return headers


async def get_user_activity(
    user_id: str,
    event_type: str = None,
    limit: int = 20,
) -> list:
    """
    Fetch user activity events from the backend.

    GET /api/v1/user-activity-events
        ?userId=<user_id>
        &eventType=listing_liked
        &limit=20
    """
    params = {"userId": user_id, "limit": limit}
    if event_type:
        params["eventType"] = event_type

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                f"{ALUTD_API_BASE_URL}/api/v1/user-activity-events",
                params=params,
                headers=_headers(),
            )
            if response.status_code == 200:
                data = response.json()
                # Handle both list and paginated response shapes
                if isinstance(data, list):
                    return data
                return data.get("data", data.get("items", []))
    except Exception as e:
        print(f"[activity_client] Error fetching activity: {e}")

    return []


async def get_behaviour_summary(user_id: str) -> dict:
    """
    Fetch liked, viewed, and searched events for the user.
    Extract patterns: top colors, brands, price range, occasions.

    Returns a summary dict the AI uses to make personalized recommendations.
    """
    # Fetch all three event types in parallel
    import asyncio
    liked_events, viewed_events, search_events = await asyncio.gather(
        get_user_activity(user_id, event_type="listing_liked", limit=30),
        get_user_activity(user_id, event_type="listing_viewed", limit=30),
        get_user_activity(user_id, event_type="search_performed", limit=20),
    )

    has_activity = bool(liked_events or viewed_events or search_events)

    # ── Extract liked listings ──────────────────────────────────────────────
    liked_listings = []
    liked_colors = []
    liked_brands = []
    liked_prices = []

    for event in liked_events:
        meta = event.get("metadata", {})
        listing = meta.get("listing", {})
        if listing:
            liked_listings.append({
                "id": listing.get("id"),
                "title": listing.get("title", ""),
                "price": listing.get("price"),
                "brandName": listing.get("brandName", ""),
            })
            if listing.get("price"):
                liked_prices.append(float(listing["price"]))
            if listing.get("brandName"):
                liked_brands.append(listing["brandName"])

    # ── Extract viewed listings ─────────────────────────────────────────────
    viewed_brands = []
    viewed_prices = []

    for event in viewed_events:
        meta = event.get("metadata", {})
        listing = meta.get("listing", {})
        if listing:
            if listing.get("price"):
                viewed_prices.append(float(listing["price"]))
            if listing.get("brandName"):
                viewed_brands.append(listing["brandName"])

    # ── Extract searches ────────────────────────────────────────────────────
    recent_searches = []
    for event in search_events:
        meta = event.get("metadata", {})
        query = meta.get("query") or meta.get("searchQuery") or meta.get("keyword", "")
        if query:
            recent_searches.append(query)

    # ── Build price range ───────────────────────────────────────────────────
    all_prices = liked_prices + viewed_prices
    price_range = {}
    if all_prices:
        price_range = {
            "min": int(min(all_prices) * 0.8),   # 20% buffer below
            "max": int(max(all_prices) * 1.2),   # 20% buffer above
        }

    # ── Top brands (liked weighted 2x over viewed) ──────────────────────────
    brand_counts = Counter(liked_brands * 2 + viewed_brands)
    top_brands = [b for b, _ in brand_counts.most_common(5)]

    # ── Top colors from search queries and listing titles ───────────────────
    COMMON_COLORS = [
        "black", "white", "red", "blue", "green", "pink", "beige",
        "brown", "grey", "gray", "navy", "cream", "gold", "silver",
        "yellow", "orange", "purple", "champagne", "emerald", "olive",
    ]
    color_hits = Counter()
    all_text = " ".join(
        [e.get("metadata", {}).get("listing", {}).get("title", "") for e in liked_events + viewed_events]
        + recent_searches
    ).lower()
    for color in COMMON_COLORS:
        if color in all_text:
            color_hits[color] += all_text.count(color)
    top_colors = [c for c, _ in color_hits.most_common(3)]

    # ── Top occasions from searches ─────────────────────────────────────────
    OCCASIONS = ["party", "casual", "formal", "wedding", "office", "streetwear", "beach", "date"]
    occasion_hits = Counter()
    for term in recent_searches:
        for occ in OCCASIONS:
            if occ in term.lower():
                occasion_hits[occ] += 1
    top_occasions = [o for o, _ in occasion_hits.most_common(3)]

    return {
        "has_activity": has_activity,
        "liked_listings": liked_listings[:5],
        "top_colors": top_colors,
        "top_brands": top_brands,
        "price_range": price_range,
        "top_occasions": top_occasions,
        "recent_searches": recent_searches[:5],
        "total_likes": len(liked_events),
        "total_views": len(viewed_events),
    }
