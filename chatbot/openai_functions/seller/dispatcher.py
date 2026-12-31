"""
seller/dispatcher.py
--------------------
Routes an OpenAI tool-call by name to the correct async handler.
This is the single place that maps tool names → handler functions,
so adding a new tool only requires changes here and in handlers.py.
"""

import json

# Raised when the backend API returns 401 or 403
class TokenExpiredError(Exception):
    pass

from .handlers import (
    handle_start_new_item,
    handle_check_draft_listings,
    handle_create_draft,
    handle_resume_draft,
    handle_get_listing,
    handle_fetch_brands,
    handle_fetch_categories,
    handle_fetch_conditions,
    handle_fetch_category_attributes,
    handle_save_category,
    handle_save_brand,
    handle_save_details,
    handle_save_description,
    handle_save_price,
    handle_fetch_user_addresses,
    handle_save_address,
    handle_create_user_address,
    handle_upload_images,
    handle_submit_listing,
)


async def dispatch_seller_tool(tool_name: str, args: dict, token: str) -> str:
    """
    Dispatch a tool call to its handler.

    Args:
        tool_name: Name of the OpenAI function that was called.
        args:      Parsed JSON arguments from the function call.
        token:     Seller Bearer token — forwarded to every API call.

    Returns:
        JSON string to feed back to the AI as a tool result.
    """
    handlers = {
        # Session control
        "start_new_item":       lambda: handle_start_new_item(token),
        # Draft management
        "check_draft_listings": lambda: handle_check_draft_listings(token),
        "create_draft":         lambda: handle_create_draft(token, args),
        "resume_draft":         lambda: handle_resume_draft(token, args),
        "get_listing":          lambda: handle_get_listing(token, args),
        # Catalog lookups
        "fetch_brands":                lambda: handle_fetch_brands(token),
        "fetch_categories":            lambda: handle_fetch_categories(token),
        "fetch_conditions":            lambda: handle_fetch_conditions(token),
        "fetch_category_attributes":   lambda: handle_fetch_category_attributes(token, args),
        # Listing field saves
        "save_category":        lambda: handle_save_category(token, args),
        "save_brand":           lambda: handle_save_brand(token, args),
        "save_details":         lambda: handle_save_details(token, args),
        "save_package_details": lambda: handle_save_details(token, args),
        "save_description":     lambda: handle_save_description(token, args),
        "save_price":           lambda: handle_save_price(token, args),
        # Address management
        "fetch_user_addresses": lambda: handle_fetch_user_addresses(token),
        "save_address":         lambda: handle_save_address(token, args),
        "create_user_address":  lambda: handle_create_user_address(token, args),
        # Images & submission
        "upload_images":        lambda: handle_upload_images(token, args),
        "submit_listing":       lambda: handle_submit_listing(token, args),
    }

    handler = handlers.get(tool_name)
    if not handler:
        return json.dumps({"error": f"Unknown seller tool: {tool_name}"})

    result = await handler()

    # Check for 401/403 in the raw response and surface it immediately
    try:
        parsed = json.loads(result)
        status = parsed.get("statusCode") or parsed.get("status_code") or parsed.get("status")
        message = (parsed.get("message") or "").lower()
        if status in (401, 403) or "unauthorized" in message or "forbidden" in message:
            print(f"[dispatcher] 401/403 from {tool_name} — token may be invalid")
            raise TokenExpiredError(f"{tool_name} returned {status or 'auth error'}")
    except TokenExpiredError:
        raise
    except Exception:
        pass  # Non-JSON or unrelated parse error — let caller handle

    return result
