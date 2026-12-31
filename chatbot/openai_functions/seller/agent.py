"""
seller/agent.py
---------------
The GPT-4o agentic tool-calling loop and related helpers.

_run_agentic_loop:
  Sends the conversation to GPT-4o with SELLER_TOOLS available.
  Executes every tool the AI requests, feeds results back, and loops
  until the AI returns a plain-text reply (no more tool calls).
  Safety cap: max 10 rounds per turn.

_sync_session:
  Keeps the in-memory session up-to-date with side-effects of each tool call
  (new listing ID, collected field values, draft list cache, etc.).

infer_step:
  Maps the set of tools called in a turn to a numeric step number that is
  included in the response for the frontend to display progress.
"""

import json
import os
from openai import AsyncOpenAI
from dotenv import load_dotenv, find_dotenv

from .tool_definitions import SELLER_TOOLS
from .dispatcher import dispatch_seller_tool, TokenExpiredError

load_dotenv(find_dotenv())
_openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Cost tunables (env-overridable so the seller flow can be tuned without a
# GPT-6 Luna is the default for the 16-tool seller flow.
# Chat Completions tool calling requires reasoning_effort="none".
SELLER_MODEL = os.getenv("SELLER_MODEL", "gpt-6-luna")
SELLER_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "none")

# Per-turn tool-round cap.
#   SELLER_MAX_ROUNDS_ENABLED=true  → cap each turn at SELLER_MAX_ROUNDS (cheaper)
#   SELLER_MAX_ROUNDS_ENABLED=false → cap "off": let complex flows run longer
# A hard ceiling ALWAYS applies so the loop can never run unbounded, even when
# the cap is off — protects against runaway cost / a hung turn.
SELLER_MAX_ROUNDS_ENABLED = os.getenv("SELLER_MAX_ROUNDS_ENABLED", "true").lower() in ("1", "true", "yes", "on")
SELLER_MAX_ROUNDS = int(os.getenv("SELLER_MAX_ROUNDS", "10"))
SELLER_HARD_ROUND_LIMIT = int(os.getenv("SELLER_HARD_ROUND_LIMIT", "25"))


def _seller_round_limit() -> int:
    """Effective per-turn round cap — the configured cap, or the hard ceiling when off."""
    return SELLER_MAX_ROUNDS if SELLER_MAX_ROUNDS_ENABLED else SELLER_HARD_ROUND_LIMIT


# ---------------------------------------------------------------------------
# Agentic tool-calling loop
# ---------------------------------------------------------------------------

async def run_agentic_loop(
    messages: list,
    token: str,
    session: dict,
) -> tuple[str, list[str], dict[str, str]]:
    """
    Run GPT-4o with SELLER_TOOLS until the AI returns a plain text reply.

    Args:
        messages: Full conversation including system prompt.
        token:    Seller Bearer token forwarded to every tool call.
        session:  Current session dict — updated in place via _sync_session.

    Returns:
        (reply, tools_called, tool_results)
          reply        — AI's final text message to the seller
          tools_called — ordered list of tool names that were invoked
          tool_results — dict of tool_name → last raw result JSON string
    """
    tools_called: list[str] = []
    tool_results: dict[str, str] = {}

    for _ in range(_seller_round_limit()):  # per-turn tool-round cap (toggle + hard ceiling)
        response = await _openai_client.chat.completions.create(
            model=SELLER_MODEL,
            messages=messages,
            tools=SELLER_TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_completion_tokens=800,
            reasoning_effort=SELLER_REASONING_EFFORT,
        )

        msg = response.choices[0].message

        # No tool calls → AI produced its final text reply
        if not msg.tool_calls:
            return msg.content or "I'm here to help you list your item!", tools_called, tool_results

        # Append the assistant's tool-call turn to the conversation
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })

        # Execute each tool call and append results
        for tool_call in msg.tool_calls:
            tool_name = tool_call.function.name
            try:
                args = json.loads(tool_call.function.arguments)
            except Exception:
                args = {}

            tools_called.append(tool_name)
            print(f"[agent] → tool={tool_name}  args={args}")

            # HARD GUARD: while the detected category isn't in our catalog, the
            # AI must NOT auto-save a guessed subcategory. Legitimate category
            # saves only come from the seller's widget tap (handled outside this
            # loop in _handle_ui_selection). Block + no-op any agent save_category
            # so a sneaker never gets silently filed as "Boots".
            if tool_name == "save_category" and session.get("_category_save_failed"):
                print("[agent] BLOCKED save_category — category not in catalog; waiting for seller's pick")
                result = json.dumps({
                    "success": False,
                    "error": "blocked",
                    "message": "Do not save a category. Ask the seller to pick one from the list.",
                })
                tool_results[tool_name] = result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
                continue

            try:
                result = await dispatch_seller_tool(tool_name, args, token)
            except TokenExpiredError:
                raise  # bubble up to call_seller_openai
            tool_results[tool_name] = result

            _sync_session(session, tool_name, args, result)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    # Reached the safety cap — return a safe fallback
    return "Something went wrong internally. Please try again.", tools_called, tool_results


# ---------------------------------------------------------------------------
# Session synchronisation
# ---------------------------------------------------------------------------

def _sync_session(session: dict, tool_name: str, args: dict, result: str) -> None:
    """
    Update session state based on the side-effects of a completed tool call.
    Called after every tool invocation inside run_agentic_loop.
    """
    try:
        data = json.loads(result)
    except Exception:
        return

    # Wipe session so the seller starts a completely fresh listing
    if tool_name == "start_new_item":
        session["listing_id"]   = None
        session["image_analysis"] = None
        session["drafts"]       = []
        session["conversation_history"] = []
        session["collected"] = {
            "condition_id":   None,
            "condition_note": None,
            "size":           None,
            "price":          None,
            "address_id":     None,
        }
        return

    if tool_name in ("create_draft", "resume_draft"):
        lid = (
            (data.get("data") or {}).get("listing", {}).get("id")
            or (data.get("data") or {}).get("id")
            or data.get("listingId")
            or data.get("id")
        )
        if lid:
            session["listing_id"] = str(lid)

    elif tool_name == "check_draft_listings":
        session["drafts"] = data.get("_summary", {}).get("drafts", [])

    elif tool_name == "fetch_categories":
        # Cache the tree so widget-tap handlers can resolve category names
        # and re-show the picker without another API call.
        session["category_tree"] = data.get("data", {}).get("categories", [])

    elif tool_name == "fetch_category_attributes":
        # Cache the fetched attributes so the UI widget can show real values.
        session["category_attributes"] = data.get("attributes", [])

    elif tool_name == "save_category":
        # Only on SUCCESS: clear the not-in-catalog state and record the
        # saved category so the preview and system prompt reflect it.
        if data.get("success") is True:
            session.pop("_category_save_failed", None)
            cat_id = args.get("leafCategoryId") or args.get("categoryId")
            ia = session.get("image_analysis")
            if ia is not None and cat_id:
                ia["leafCategoryId"] = cat_id
                ia.pop("_category_not_in_catalog", None)
                ia.pop("_detected_category_name", None)
                for cat in session.get("category_tree") or []:
                    if cat.get("id") == cat_id:
                        ia["leafCategoryName"] = cat.get("name")
                        break
                    for sub in cat.get("subcategories", []):
                        if sub.get("id") == cat_id:
                            ia["leafCategoryName"] = sub.get("name")
                            break

    elif tool_name == "save_price":
        session["collected"]["price"] = args.get("price")

    elif tool_name == "save_address":
        session["collected"]["address_id"] = args.get("userAddressId")

    elif tool_name == "save_details":
        if args.get("conditionId"):
            session["collected"]["condition_id"] = args["conditionId"]
        if args.get("conditionNote"):
            session["collected"]["condition_note"] = args["conditionNote"]
        for attr in args.get("attributes", []):
            if attr.get("valueText"):
                session["collected"]["size"] = attr["valueText"]
                break

    elif tool_name == "save_package_details":
        if args.get("packageWeight") is not None:
            session["collected"]["package_weight"] = (
                f"{args.get('packageWeight')} {args.get('packageWeightUnit', 'LB')}"
            )
        if args.get("packageLength") is not None:
            session["collected"]["package_dimensions"] = (
                f"{args.get('packageLength')} x {args.get('packageWidth')} x "
                f"{args.get('packageHeight')} {args.get('packageDimensionUnit', 'IN')}"
            )


# ---------------------------------------------------------------------------
# Step inference
# ---------------------------------------------------------------------------

def infer_step(tools_called: list[str], session: dict) -> int:
    """
    Map the set of tools called in a turn to a numeric step number
    (0–6) for the frontend progress indicator.
    """
    if "submit_listing" in tools_called:
        return 6
    if any(t in tools_called for t in ("save_price", "save_address", "fetch_user_addresses")):
        return 4
    if "save_details" in tools_called:
        return 3
    if any(t in tools_called for t in ("upload_images", "save_category", "save_brand", "save_description")):
        return 2
    if any(t in tools_called for t in ("create_draft", "resume_draft")):
        return 1
    if "check_draft_listings" in tools_called:
        return 0
    if session.get("listing_id"):
        return 3  # mid-flow with an existing listing
    return 0
