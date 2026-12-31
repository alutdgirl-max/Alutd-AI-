"""
seller/ui.py
------------
UI widget constants, widget builders, and the UI detector.

The detector (_detect_ui) inspects which tools were just called and the AI's
reply text to decide which UI widget the frontend should render.

Widget types (as sent to the frontend):
  draft_selection        — list of draft listings + "Start New" option
  image_upload           — photo upload prompt
  confirmation_preview   — AI-detected brand / category / description cards
  brand_selection        — searchable brand picker
  category_selection     — searchable category picker
  condition_selection    — condition chip list
  text_input             — free-text / numeric input (condition note, price)
  attribute_selection    — size picker
  address_selection      — saved addresses + "Add New" + "Skip"
  add_address_form       — new-address form fields
  submit_confirmation    — Submit Now / Save as Draft chips
  message                — plain text; no interactive widget
"""

import json
import re
from .dispatcher import dispatch_seller_tool


# ---------------------------------------------------------------------------
# Static widget definitions
# ---------------------------------------------------------------------------

UI_IMAGE_UPLOAD = {
    "type": "image_upload",
    "title": "Upload Product Photos",
    "items": [],
    "input": {
        "minFiles": 1,
        "maxFiles": 2,
        "accept": "image/*",
        "hint": "Front view + label/logo shot gives best brand detection",
    },
}

UI_MESSAGE = {"type": "message", "title": None, "items": [], "input": None}

UI_SUBMIT_ITEMS = [
    {
        "id": "submit", "label": "Submit Now", "subtitle": "Send for review",
        "imageUrl": None, "value": "submit", "editable": False,
    },
    {
        "id": "draft", "label": "Save as Draft", "subtitle": "Submit it later",
        "imageUrl": None, "value": "draft", "editable": False,
    },
]

# Shown after a listing is successfully submitted
UI_POST_SUBMIT = {
    "type": "post_submit",
    "title": "What would you like to do next?",
    "items": [
        {
            "id": "add_new_item", "label": "Add New Item",
            "subtitle": "List another product",
            "imageUrl": None, "value": "add_new_item", "editable": False,
        },
        {
            "id": "view_drafts", "label": "Continue with Drafts",
            "subtitle": "Pick up where you left off",
            "imageUrl": None, "value": "view_drafts", "editable": False,
        },
    ],
    "input": None,
}

UI_DRAFT_ACTION = {
    "type": "draft_action_selection",
    "title": "Continue with drafts or start a new item",
    "items": [
        {
            "id": "continue_drafts",
            "label": "Continue with drafts",
            "subtitle": "Pick up where you left off",
            "imageUrl": None,
            "value": "continue_drafts",
            "editable": False,
        },
        {
            "id": "new_listing",
            "label": "Add a new item",
            "subtitle": "Start a fresh listing",
            "imageUrl": None,
            "value": "new_listing",
            "editable": False,
        },
    ],
    "input": None,
}


def build_draft_action_ui(session: dict) -> dict:
    drafts = session.get("drafts", [])
    count = len(drafts)
    subtitle = f"{count} draft{'s' if count != 1 else ''} found" if count else "No drafts found yet"
    return {
        "type": "draft_action_selection",
        "title": "Would you like to continue with your drafts or add a new item?",
        "items": [
            {
                "id": "continue_drafts",
                "label": "Continue with drafts",
                "subtitle": subtitle,
                "imageUrl": None,
                "value": "continue_drafts",
                "editable": False,
            },
            {
                "id": "new_listing",
                "label": "Add a new item",
                "subtitle": "Start a fresh listing",
                "imageUrl": None,
                "value": "new_listing",
                "editable": False,
            },
        ],
        "input": None,
    }


def build_draft_selection_ui(session: dict) -> dict:
    drafts = session.get("drafts", [])
    items = []
    for d in drafts:
        category_name = (d.get("category") or {}).get("name", "Unknown category")
        step          = d.get("currentStep", "?")
        description   = d.get("description") or ""
        # Derive a short label: prefer explicit title, then first ~35 chars of description
        raw_title = d.get("title") or ""
        if raw_title:
            label = raw_title
        elif description:
            label = (description[:35] + "…") if len(description) > 35 else description
        else:
            label = f"{category_name} Draft" if category_name != "Unknown category" else "Draft listing"
        desc_snippet  = (description[:60] + "…") if len(description) > 60 else description
        subtitle      = f"Step {step} — {category_name}"
        if desc_snippet:
            subtitle += f"  ·  {desc_snippet}"
        items.append({
            "id":       d["id"],
            "label":    label,
            "subtitle": subtitle,
            "imageUrl": d.get("imageUrl"),
            "value":    d["id"],
            "editable": False,
        })
    items.append({
        "id":       "new",
        "label":    "Start New Listing",
        "subtitle": "Upload new photos",
        "imageUrl": None,
        "value":    "new",
        "editable": False,
    })
    return {"type": "draft_selection", "title": "Your Draft Listings", "items": items, "input": None}


def build_condition_ui(conditions: list) -> dict:
    """
    Build a condition_selection UI from the real API response.
    conditions: list of { id, name, score } from GET /api/v1/conditions
    Falls back to a static placeholder if the list is empty.
    """
    if not conditions:
        # Fallback if API failed
        return {
            "type": "condition_selection",
            "title": "Item Condition",
            "items": [
                {"id": "skip", "label": "Skip", "subtitle": "I'll add this later", "imageUrl": None, "value": "skip", "editable": False},
            ],
            "input": None,
        }

    # Score descriptions shown as subtitle
    score_hints = {
        1: "Heavily worn or damaged",
        2: "Visible wear, priced accordingly",
        3: "Minor signs of wear",
        4: "Light use, well maintained",
        5: "Almost perfect condition",
        6: "Never worn, perfect condition",
    }

    items = [
        {
            "id": c["id"],
            "label": c["name"],
            "subtitle": score_hints.get(c.get("score", 0), ""),
            "imageUrl": None,
            "value": c["id"],
            "editable": False,
        }
        for c in conditions
    ]

    return {
        "type": "condition_selection",
        "title": "Item Condition",
        "items": items,
        "input": None,
    }


# Static fallback used before fetch_conditions is called
UI_CONDITION = build_condition_ui([])

UI_CONDITION_NOTE = {
    "type": "text_input",
    "title": "Condition Note (Optional)",
    "items": [],
    "input": {
        "fieldName": "conditionNote",
        "inputType": "textarea",
        "placeholder": "e.g. Minor wear on sleeves",
        "hint": "Say 'skip' to leave blank",
    },
}

UI_PRICE = {
    "type": "text_input",
    "title": "Set Your Price",
    "items": [],
    "input": {
        "fieldName": "price",
        "inputType": "number",
        "placeholder": "Enter price (e.g. 3200)",
        "hint": "Numbers only",
        "suggestedPrice": None,
    },
}


def _build_price_ui(reply: str) -> dict:
    """
    Build the price widget with 2-3 suggested price chips + a free-text input.
    Parses [SUGGESTED_PRICES: 100|Quick Sale, 130|Fair Market, 160|Premium] from the AI reply.
    Backward-compatible with the legacy numeric-only format [SUGGESTED_PRICES: 100, 130, 160].
    """
    suggestions: list[tuple[int, str]] = []

    # Primary: parse [SUGGESTED_PRICES: <price>|<label>, ...] (label optional)
    match = re.search(r"\[SUGGESTED_PRICES?:\s*([^\]]+)\]", reply, re.IGNORECASE)
    if match:
        for part in match.group(1).split(","):
            chunk = part.strip()
            if not chunk:
                continue
            price_str, _, label = chunk.partition("|")
            try:
                price = int(float(price_str.strip()))
            except ValueError:
                continue
            suggestions.append((price, label.strip()))

    # Build chip items from suggestions
    items = [
        {
            "id":       f"price_{price}",
            "label":    f"${price}",
            "subtitle": label,
            "imageUrl": None,
            "value":    str(price),
            "editable": False,
        }
        for price, label in suggestions[:3]
    ]

    prices = [price for price, _ in suggestions[:3]]

    return {
        "type":  "suggestion_input",
        "title": "Set Your Price",
        "items": items,
        "input": {
            "fieldName":        "price",
            "inputType":        "number",
            "placeholder":      str(prices[0]) if prices else "Enter price (e.g. 3200)",
            "hint":             "Tap a suggestion or enter your own price",
            "suggestedPrices":  prices,
        },
    }


# ---------------------------------------------------------------------------
# Dynamic widget builders
# ---------------------------------------------------------------------------

def build_address_item(a: dict) -> dict:
    """Convert a raw API address dict into a UI list item."""
    # Handle different ID field names from different API shapes
    addr_id = (
        a.get("id") or a.get("_id") or a.get("addressId") or a.get("address_id") or ""
    )
    addr_line = a.get("addressLine1", "")
    addr2 = a.get("addressLine2", "")
    if addr2:
        addr_line = f"{addr_line}, {addr2}"
    subtitle = ", ".join(filter(None, [
        addr_line, a.get("city", ""), a.get("state", ""),
        a.get("postalCode", ""), a.get("country", ""),
    ]))
    return {
        "id":           addr_id,
        "label":        a.get("fullName", "Saved Address"),
        "subtitle":     subtitle,
        "imageUrl":     None,
        "value":        addr_id,
        "editable":     False,
        "isDefault":    a.get("isDefault", False),
        "fullName":     a.get("fullName"),
        "phoneNumber":  a.get("phoneNumber"),
        "addressLine1": a.get("addressLine1"),
        "addressLine2": a.get("addressLine2"),
        "city":         a.get("city"),
        "state":        a.get("state"),
        "postalCode":   a.get("postalCode"),
        "country":      a.get("country"),
    }


def build_attributes_ui(attributes: list) -> dict:
    """
    Build an attribute_selection widget from real API attribute data.
    Shows the first attribute's values as selectable chips.
    If no attributes returned, falls back to a plain text input.
    """
    if not attributes:
        return {
            "type": "text_input",
            "title": "Size / Details",
            "items": [],
            "input": {
                "fieldName":   "size",
                "inputType":   "text",
                "placeholder": "Enter size (e.g. 9, M, 32x30)",
                "hint":        "Type your size or 'skip' to continue",
            },
        }

    attr = attributes[0]  # Show one attribute at a time
    items = [
        {
            "id":       v["id"],
            "label":    v["value"],
            "subtitle": None,
            "imageUrl": None,
            "value":    v["id"],
            "editable": False,
        }
        for v in attr.get("values", [])
    ]
    items.append({
        "id": "skip", "label": "Skip", "subtitle": "I'll add this later",
        "imageUrl": None, "value": "skip", "editable": False,
    })
    return {
        "type": "attribute_selection",
        "title": attr.get("name", "Select Size"),
        "items": items,
        "input": {
            "attributeId":        attr.get("attributeId"),
            "categoryAttributeId": attr.get("categoryAttributeId"),
            "attributeName":      attr.get("name"),
        },
    }


def build_size_widget(image_analysis) -> dict:
    """Fallback size widget when no API attributes available."""
    attributes = (image_analysis or {}).get("attributes", [])
    size_attr = next(
        (a for a in attributes if "size" in a.get("attributeName", "").lower()), None
    )
    return {
        "type": "attribute_selection",
        "title": "Select Size",
        "items": [
            {
                "id": "skip", "label": "Skip", "subtitle": "I'll add this later",
                "imageUrl": None, "value": "skip", "editable": False,
            }
        ],
        "input": {
            "attributeId":   size_attr.get("attributeId") if size_attr else None,
            "attributeName": "Size",
        },
    }


def build_category_list_ui(cats: list) -> dict:
    """
    Flat category_selection widget: leaf subcategories (with parent name as
    subtitle) plus top-level categories that have no subcategories.
    """
    items = []
    for cat in cats:
        subs = cat.get("subcategories", [])
        if subs:
            for sub in subs:
                items.append({
                    "id": sub["id"], "label": sub["name"], "subtitle": cat["name"],
                    "imageUrl": None, "value": sub["id"], "editable": False,
                })
        else:
            items.append({
                "id": cat["id"], "label": cat["name"], "subtitle": "",
                "imageUrl": None, "value": cat["id"], "editable": False,
            })
    return {
        "type": "category_selection",
        "title": "Select Category",
        "items": items[:50],
        "input": {
            "fieldName":   "categorySearch",
            "inputType":   "search",
            "placeholder": "Search categories...",
            "hint":        "Type to filter the list",
        },
    }


def _build_confirmation_preview(ia: dict) -> dict:
    """Build the confirmation_preview widget from an image_analysis dict."""
    brand       = ia.get("brandName") or "Not detected"
    if ia.get("_category_not_in_catalog"):
        detected = ia.get("_detected_category_name")
        category = (
            f"{detected} — this type isn't in our catalog yet, please choose the closest"
            if detected else "Not in our catalog — please choose the closest"
        )
    else:
        category = ia.get("leafCategoryName") or ia.get("categoryName") or "Not detected"
    description = ia.get("description") or "Not detected"
    return {
        "type": "confirmation_preview",
        "title": "AI Detected",
        "items": [
            {
                "id": "brand",
                "label": "Brand",
                "subtitle": brand,
                "imageUrl": None,
                "value": ia.get("brandId") or brand,
                "editable": True,
            },
            {
                "id": "category",
                "label": "Category",
                "subtitle": category,
                "imageUrl": None,
                "value": ia.get("leafCategoryId") or ia.get("categoryId") or category,
                "editable": True,
            },
            {
                "id": "description",
                "label": "Description",
                "subtitle": description,
                "imageUrl": None,
                "value": description,
                "editable": True,
            },
        ],
        "input": None,
    }


async def _build_address_selection_ui(tool_results: dict, token: str) -> dict:
    """Build the address_selection widget from cached tool results or a fresh API call."""
    addresses = []
    try:
        raw_result = tool_results.get("fetch_user_addresses")
        if raw_result:
            raw = json.loads(raw_result)
        else:
            raw = json.loads(await dispatch_seller_tool("fetch_user_addresses", {}, token))

        addresses = raw.get("_summary", {}).get("addresses", [])
        print(f"[address_ui] building widget with {len(addresses)} addresses")
    except Exception as e:
        print(f"[address_ui] ERROR building address list: {e}")

    items = [build_address_item(a) for a in addresses if isinstance(a, dict) and (a.get("id") or a.get("_id") or a.get("addressId"))]
    print(f"[address_ui] {len(items)} valid address items built")
    items.append({
        "id": "add_new", "label": "Add New Address",
        "subtitle": "Save a new pickup address",
        "imageUrl": None, "value": "add_new", "editable": False,
    })
    items.append({
        "id": "skip", "label": "Skip",
        "subtitle": "I'll add this later",
        "imageUrl": None, "value": "skip", "editable": False,
    })
    return {
        "type": "address_selection",
        "title": "Select Pickup Address",
        "items": items,
        "input": {
            "fieldName":   "addressSearch",
            "inputType":   "search",
            "placeholder": "Search your addresses...",
            "hint":        "Type to filter by name or city",
        },
    }


# ---------------------------------------------------------------------------
# UI detector — determines which widget to show after each AI turn
# ---------------------------------------------------------------------------

async def detect_ui(
    tools_called: list[str],
    tool_results: dict[str, str],
    reply: str,
    session: dict,
    token: str,
) -> dict:
    """
    Inspect the tools just called and the AI's reply text to pick a UI widget.

    Priority order (first match wins):
      1. Draft selection
      2. Image upload
      3. Analysis confirmation preview
      4. Brand / category selection
      5. Condition / condition note / size / price
      6. Address selection
      7. Submit confirmation
      8. Plain message (fallback)
    """
    r          = reply.lower()
    listing_id = session.get("listing_id")

    # 0. New item — skip drafts entirely, go straight to image upload
    if "start_new_item" in tools_called:
        return UI_IMAGE_UPLOAD

    # 1. Draft choice — ask the seller whether to continue with drafts or start new.
    #    This avoids immediately exposing draft details until the user chooses it.
    if "check_draft_listings" in tools_called:
        return build_draft_action_ui(session)

    # 2. Image upload
    if (
        "please upload" in r
        or ("upload" in r and ("photo" in r or "image" in r))
        or (
            # No listing and no image yet AND the AI is actually asking for photos
            not listing_id
            and not session.get("image_analysis")
            and ("photo" in r or "image" in r or "upload" in r or "picture" in r)
        )
    ):
        return UI_IMAGE_UPLOAD

    # 3. Analysis confirmation preview
    #    Triggered by two flags set in main.py (both cleared here after use):
    #      _image_just_saved          — images were just uploaded this turn
    #      _show_confirmation_preview — brand or category was just edited via ui_selection
    ia = session.get("image_analysis")
    image_just_saved   = session.pop("_image_just_saved", False)
    show_confirmation  = session.pop("_show_confirmation_preview", False)
    if (image_just_saved or show_confirmation) and ia:
        return _build_confirmation_preview(ia)

    # 3b. Detected category was rejected by the API (not in catalog) — after
    #     the preview turn, force the category picker until a valid category
    #     is saved. The flag is cleared on a successful save_category (here or
    #     in the category_selected widget-tap handler in main.py).
    if session.get("_category_save_failed"):
        if "save_category" in tools_called:
            try:
                if json.loads(tool_results.get("save_category", "{}")).get("success") is True:
                    session.pop("_category_save_failed", None)
            except Exception:
                pass
        if session.get("_category_save_failed"):
            cats = None
            if "fetch_categories" in tools_called:
                try:
                    cats = json.loads(tool_results.get("fetch_categories", "{}")).get("data", {}).get("categories", [])
                except Exception:
                    cats = None
            if not cats:
                cats = session.get("category_tree")
            if not cats:
                try:
                    raw = json.loads(await dispatch_seller_tool("fetch_categories", {}, token))
                    cats = raw.get("data", {}).get("categories", [])
                    session["category_tree"] = cats
                except Exception:
                    cats = []
            if cats:
                return build_category_list_ui(cats)

    # 4a. Brand selection — only show if brand was NOT already saved this turn
    if "fetch_brands" in tools_called and "save_brand" not in tools_called:
        try:
            raw    = json.loads(tool_results.get("fetch_brands", "{}"))
            brands = raw.get("_summary", {}).get("brands", [])
            items  = [
                {"id": b["id"], "label": b["name"], "subtitle": "", "imageUrl": None, "value": b["id"], "editable": False}
                for b in brands
            ]
            return {
                "type": "brand_selection",
                "title": "Select Brand",
                "items": items,
                "input": {
                    "fieldName":   "brandSearch",
                    "inputType":   "search",
                    "placeholder": "Search brands...",
                    "hint":        "Type to filter the list",
                },
            }
        except Exception:
            pass

    # 4b. Category selection — skip when a save_category SUCCEEDED this same
    #     turn: the fetch was part of a lookup/recovery (e.g. slug → UUID),
    #     not a question to the seller. Let later branches (conditions, etc.)
    #     pick the widget instead.
    if "fetch_categories" in tools_called:
        category_saved_this_turn = False
        if "save_category" in tools_called:
            try:
                category_saved_this_turn = (
                    json.loads(tool_results.get("save_category", "{}")).get("success") is True
                )
            except Exception:
                pass
        if not category_saved_this_turn:
            try:
                raw  = json.loads(tool_results.get("fetch_categories", "{}"))
                cats = raw.get("data", {}).get("categories", [])
                return build_category_list_ui(cats)
            except Exception:
                pass

    # 4c. Condition selection — real conditions from API
    #     Skip if condition already collected (AI re-calls fetch_conditions after selection)
    if "fetch_conditions" in tools_called and not session.get("collected", {}).get("condition_id"):
        try:
            raw        = json.loads(tool_results.get("fetch_conditions", "{}"))
            conditions = raw.get("data", {}).get("conditions", [])
            return build_condition_ui(conditions)
        except Exception:
            pass

    # 4d. Address selection — tool-name check takes priority over any text matching
    #     so a turn that calls both save_price + fetch_user_addresses always shows
    #     the address widget (not the price widget).
    if "fetch_user_addresses" in tools_called and not session.get("collected", {}).get("address_id"):
        return await _build_address_selection_ui(tool_results, token)

    # 4e. Just saved the price → jump straight to address selection.
    #     The agent often acknowledges the price and asks about address in the
    #     same turn without calling fetch_user_addresses; without this branch the
    #     text-fallback below would re-render an empty price widget.
    if "save_price" in tools_called and not session.get("collected", {}).get("address_id"):
        return await _build_address_selection_ui(tool_results, token)

    # 5. Condition / condition note / size / price  (text-based fallbacks)
    condition_already_set = bool(session.get("collected", {}).get("condition_id"))
    if "condition" in r and not condition_already_set and ("?" in reply or "what" in r or "select" in r or "tap" in r):
        # Try to fetch real conditions from API even if the agent forgot to call fetch_conditions
        try:
            raw_result = await dispatch_seller_tool("fetch_conditions", {}, token)
            raw = json.loads(raw_result)
            conditions = raw.get("data", {}).get("conditions", [])
            if conditions:
                return build_condition_ui(conditions)
        except Exception:
            pass
        return UI_CONDITION

    if (
        ("condition note" in r or ("note" in r and "condition" in r))
        and ("?" in reply or "optional" in r or "any" in r or "skip" in r or "add" in r)
    ) or (
        # Condition was just selected this turn and AI is asking for a note
        condition_already_set
        and ("note" in r or "wear" in r or "detail" in r or "anything" in r)
        and "?" in reply
    ):
        return UI_CONDITION_NOTE

    # Price suggestion takes priority — check for the tag before any other text matching
    if re.search(r"\[SUGGESTED_PRICES?:", reply, re.IGNORECASE):
        return _build_price_ui(reply)

    if "fetch_category_attributes" in tools_called:
        return build_attributes_ui(session.get("category_attributes", []))

    collected = session.get("collected", {})
    attrs_done = bool(collected.get("attributes") or collected.get("attributes_skipped"))
    if not attrs_done and "size" in r and ("?" in reply or "what" in r or "which" in r or "select" in r):
        cat_attrs = session.get("category_attributes", [])
        if not cat_attrs:
            # Cache miss — fetch now using the leaf category from image analysis
            cat_id = (session.get("image_analysis") or {}).get("leafCategoryId")
            if cat_id:
                try:
                    raw = json.loads(await dispatch_seller_tool(
                        "fetch_category_attributes", {"categoryId": cat_id}, token
                    ))
                    cat_attrs = raw.get("attributes", [])
                    session["category_attributes"] = cat_attrs
                    print(f"[detect_ui] on-demand attribute fetch → {len(cat_attrs)} attr(s) for {cat_id}")
                except Exception as _e:
                    print(f"[detect_ui] on-demand attribute fetch failed: {_e}")
        return build_attributes_ui(cat_attrs) if cat_attrs else build_size_widget(session.get("image_analysis"))

    price_already_set = session.get("collected", {}).get("price") is not None
    if (
        not price_already_set
        and "price" in r
        and ("?" in reply or "enter" in r or "how much" in r or "list" in r or "number" in r or "suggest" in r)
    ):
        return _build_price_ui(reply)

    # 6. Address selection — text-based fallback (when fetch_user_addresses wasn't called
    #    but the AI is talking about addresses)
    if "address" in r and not session.get("collected", {}).get("address_id") and ("?" in reply or "which" in r or "select" in r or "pickup" in r or "choose" in r):
        return await _build_address_selection_ui(tool_results, token)

    # 7a. Post-submit — only when the submit actually SUCCEEDED. A 400 here
    #     (e.g. listing missing a valid category) must NOT show the success
    #     widget; fall through so the seller sees what still needs fixing.
    if "submit_listing" in tools_called:
        submit_ok = False
        try:
            submit_ok = json.loads(tool_results.get("submit_listing", "{}")).get("success") is True
        except Exception:
            pass
        if submit_ok:
            return UI_POST_SUBMIT

    # 7b. Pre-submit confirmation — AI is asking the seller if they want to submit
    if (
        ("submit" in r and ("review" in r or "confirm" in r))
        or (listing_id and ("save" in r and "draft" in r) and "?" in reply)
        or (listing_id and ("would you like to submit" in r or "ready to submit" in r))
    ):
        return {"type": "submit_confirmation", "title": "What Next?", "items": UI_SUBMIT_ITEMS, "input": None}

    # 8. Fallback — plain message
    return dict(UI_MESSAGE)
