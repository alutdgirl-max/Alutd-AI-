"""
buyer/dispatcher.py
-------------------
Routes OpenAI tool calls to their implementations. Every handler takes
(args, user_id) and returns a JSON string for the tool message.
"""

import json

from .facets import available_options
from .memory import update_user_memory
from .recommendations import search_listings
from .static_content import get_policy, get_trends


async def _recommend(args: dict, user_id: str) -> str:
    products = await search_listings(
        category=args.get("category") or "",
        style=args.get("style") or "",
        color=args.get("color") or "",
        clothing_type=args.get("clothing_type") or "",
        max_price=args.get("max_price"),
    )
    return json.dumps(products)


async def _available_options(args: dict, user_id: str) -> str:
    return json.dumps(await available_options(
        clothing_type=args.get("clothing_type") or "",
        category=args.get("category") or "",
    ))


async def _website_policies(args: dict, user_id: str) -> str:
    return json.dumps({"policy": get_policy(args.get("policy_type", ""))})


async def _trending_fashion(args: dict, user_id: str) -> str:
    return json.dumps(get_trends(args.get("category", "")))


async def _user_activity(args: dict, user_id: str) -> str:
    from chatbot.activity_client import get_behaviour_summary

    return json.dumps(await get_behaviour_summary(user_id))


async def _save_interaction(args: dict, user_id: str) -> str:
    from chatbot.user_preferences import add_interaction

    await add_interaction(
        user_id=user_id,
        context=args.get("context", ""),
        query=args.get("query", ""),
        recommended_ids=args.get("recommended_ids", []),
    )
    return json.dumps({"status": "interaction saved"})


async def _select_tryon_product(args: dict, user_id: str) -> str:
    pid = (args.get("product_id") or "").strip()
    if not pid:
        return json.dumps({"error": "product_id is required"})
    from .tryon_state import set_pending

    set_pending(user_id, pid)
    return json.dumps({"status": "ready", "message": "Ask the user to upload a photo of themselves to try it on."})


async def _create_combo(args: dict, user_id: str) -> str:
    from outfit import build_combo

    combo = await build_combo(user_id)
    return json.dumps(combo)


async def _update_memory(args: dict, user_id: str) -> str:
    try:
        await update_user_memory(user_id, args)
        return json.dumps({"status": "memory updated"})
    except Exception as e:
        # Memory is an enhancement — never let it break the chat turn.
        print(f"[memory] update failed for {user_id}: {e}")
        return json.dumps({"status": "memory update failed", "error": str(e)})


_HANDLERS = {
    "get_product_recommendations": _recommend,
    "get_available_options": _available_options,
    "get_website_policies": _website_policies,
    "get_trending_fashion": _trending_fashion,
    "get_user_activity": _user_activity,
    "save_interaction": _save_interaction,
    "update_user_memory": _update_memory,
    "create_combo": _create_combo,
    "select_tryon_product": _select_tryon_product,
}


async def dispatch_buyer_tool(name: str, args: dict, user_id: str) -> str:
    """Execute the named tool and return its JSON result."""
    handler = _HANDLERS.get(name)
    if handler is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    return await handler(args, user_id)
