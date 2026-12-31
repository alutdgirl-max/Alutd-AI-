"""
seller/main.py
--------------
Public entry point for the seller chatbot.

call_seller_openai() is the single function called by the FastAPI route.
It orchestrates:
  1. Session retrieval / creation
  2. Image-analysis pipeline (create_draft → upload → save_category/brand/desc)
  3. UI widget-tap handling (bypasses the AI)
  4. The GPT-4o agentic loop for text turns
  5. UI widget detection based on tool calls + reply text
"""

import json
import re

from .config import _IMAGE_STORE
from .session import get_session, save_session, reset_session
from .prompts import build_system_prompt
from .agent import run_agentic_loop, infer_step
from . import history_db
from .ui import (
    detect_ui,
    UI_IMAGE_UPLOAD,
    UI_MESSAGE,
    UI_POST_SUBMIT,
    build_draft_selection_ui,
    build_category_list_ui,
    _build_address_selection_ui,
)
from .dispatcher import dispatch_seller_tool, TokenExpiredError
from .handlers import fetch_user_info


# ---------------------------------------------------------------------------
# Response factory
# ---------------------------------------------------------------------------

def _make_response(
    reply: str,
    listing_id,
    step: int,
    ui: dict,
    pending_confirmation=None,
) -> dict:
    return {
        "reply": reply,
        "listing_id": listing_id,
        "current_step": step,
        "pending_confirmation": pending_confirmation,
        "ui": ui,
    }


def _extract_exact_price(message: str) -> int | None:
    """Return a normalized price when the seller enters a plain numeric amount."""
    normalized = message.strip().replace(",", "")
    match = re.fullmatch(r"(?:[$₹]\s*)?(\d+)(?:\.0+)?", normalized)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Image-analysis save pipeline
# Deterministic: Python calls the tools directly in guaranteed order.
# The AI is NOT trusted to drive this sequence.
# ---------------------------------------------------------------------------

async def _save_image_analysis(session: dict, token: str, ia: dict) -> bool:
    """
    Save all image-analysis results to the backend in the correct order:
      1. create_draft      → obtain listing_id          (CRITICAL — aborts on failure)
      2. upload_images     → attach the raw image files  (CRITICAL — aborts on failure)
      3. save_category     → leafCategoryId from analysis
      4. save_brand        → brandId (only if detected)
      5. save_description  → description (only if detected)

    Returns:
        True  — images uploaded and listing created successfully.
        False — a critical step (create_draft or upload_images) failed;
                caller should show the image upload UI so the seller can retry.
    """
    print("[image_save] Starting deterministic image-analysis save...")

    # 1. Create draft (critical)
    try:
        draft_raw  = json.loads(await dispatch_seller_tool("create_draft", {}, token))
        listing_id = (
            (draft_raw.get("data") or {}).get("listing", {}).get("id")
            or (draft_raw.get("data") or {}).get("id")
            or draft_raw.get("listingId")
            or draft_raw.get("id")
        )
        if not listing_id:
            print("[image_save] create_draft returned no listing_id — aborting")
            return False
        session["listing_id"] = str(listing_id)
        print(f"[image_save] create_draft OK → listing_id={listing_id}")
    except Exception as e:
        print(f"[image_save] create_draft ERROR: {e}")
        return False

    listing_id = session["listing_id"]

    # 2. Upload images (critical)
    try:
        upload_raw = json.loads(
            await dispatch_seller_tool("upload_images", {"listingId": listing_id}, token)
        )
        if upload_raw.get("success") is False:
            print(f"[image_save] upload_images FAILED: {upload_raw.get('error')}")
            return False
        print("[image_save] upload_images OK")
    except Exception as e:
        print(f"[image_save] upload_images ERROR: {e}")
        return False

    # 3. Save category (best-effort — but VERIFY the API accepted it; a 400
    #    here means the detected category isn't a valid leaf in the catalog)
    cat_id = ia.get("leafCategoryId") or ia.get("categoryId")
    if cat_id:
        try:
            cat_raw = await dispatch_seller_tool("save_category", {"listingId": listing_id, "leafCategoryId": cat_id}, token)
            try:
                cat_resp = json.loads(cat_raw)
            except (json.JSONDecodeError, TypeError):
                cat_resp = {}
            if cat_resp.get("success") is True:
                print(f"[image_save] save_category OK → categoryId={cat_id}")
                # Pre-fetch attributes so the size widget shows real options later
                try:
                    attrs_raw = json.loads(await dispatch_seller_tool(
                        "fetch_category_attributes", {"categoryId": cat_id}, token
                    ))
                    session["category_attributes"] = attrs_raw.get("attributes", [])
                    print(f"[image_save] pre-fetched {len(session['category_attributes'])} attribute(s) for {cat_id}")
                except Exception as _ae:
                    print(f"[image_save] attribute pre-fetch failed (non-fatal): {_ae}")
                    session["category_attributes"] = []
            else:
                # Prefer the specific item type ("Sneakers") over the parent
                # category name ("Shoes") so the seller is told exactly what
                # we detected and why it has no matching subcategory.
                detected_name = (
                    ia.get("itemType")
                    or ia.get("leafCategoryName")
                    or ia.get("categoryName")
                )
                print(
                    f"[image_save] save_category NOT FOUND IN CATALOG → "
                    f"categoryId={cat_id} ({detected_name}) | "
                    f"api says: {cat_resp.get('message') or str(cat_raw)[:200]}"
                )
                # Wipe the invalid ids so nothing downstream reuses them, but
                # keep the detected name for the preview message.
                ia["_category_not_in_catalog"] = True
                ia["_detected_category_name"]  = detected_name
                ia["leafCategoryId"] = None
                ia["categoryId"]     = None
                ia["leafCategoryName"] = None
                ia["categoryName"]     = None
                session["_category_save_failed"] = True
        except Exception as e:
            print(f"[image_save] save_category ERROR: {e}")
            session["_category_save_failed"] = True
    else:
        print("[image_save] save_category SKIPPED — no categoryId detected")

    # 4. Save brand (best-effort — verify the API accepted it; a 4xx means the
    #    detected brandId isn't valid even though it came from the enum schema)
    brand_id = ia.get("brandId")
    if brand_id:
        try:
            brand_raw = await dispatch_seller_tool("save_brand", {"listingId": listing_id, "brandId": brand_id}, token)
            try:
                brand_resp = json.loads(brand_raw)
            except (json.JSONDecodeError, TypeError):
                brand_resp = {}
            if brand_resp.get("success") is True:
                print(f"[image_save] save_brand OK → brandId={brand_id}")
            else:
                print(
                    f"[image_save] save_brand NOT ACCEPTED → "
                    f"brandId={brand_id} ({ia.get('brandName')}) | "
                    f"api says: {brand_resp.get('message') or str(brand_raw)[:200]}"
                )
                ia["_brand_save_failed"] = True
                ia["brandId"] = None
                ia["brandName"] = None
        except Exception as e:
            print(f"[image_save] save_brand ERROR: {e}")
    else:
        print("[image_save] save_brand SKIPPED — no brandId detected")

    # 5. Save description (best-effort)
    description = ia.get("description")
    if description:
        try:
            await dispatch_seller_tool("save_description", {"listingId": listing_id, "description": description}, token)
            print("[image_save] save_description OK")
        except Exception as e:
            print(f"[image_save] save_description ERROR: {e}")
    else:
        print("[image_save] save_description SKIPPED — no description detected")

    print(f"[image_save] Done. listing_id={listing_id}")
    return True


# ---------------------------------------------------------------------------
# Conversational address collection — pure Python state machine, no AI
# ---------------------------------------------------------------------------

_ADDR_STEPS = [
    ("fullName",     "text",   "What's your full name?",                        "e.g. John Doe",           None),
    ("phoneNumber",  "tel",    "What's your phone number? (include country code)", "+1 4155552671",           None),
    ("addressLine1", "text",   "What's your street address?",                   "e.g. 123 Main Street",    None),
    ("addressLine2", "text",   "Apartment or suite number? (say 'skip' to leave blank)", "e.g. Apt 4B",   "skip"),
    ("city",         "text",   "Which city?",                                   "e.g. New York",           None),
    ("state",        "text",   "State or province?",                            "e.g. NY",                 None),
    ("postalCode",   "text",   "Postal code?",                                  "e.g. 10001",              None),
    ("country",      "text",   "Country?",                                      "e.g. US",                 None),
]

_ADDR_FIELD_NAMES = [s[0] for s in _ADDR_STEPS]


def _addr_text_input_ui(step_name: str, question: str, placeholder: str, hint: str | None, input_type: str = "text") -> dict:
    return {
        "type": "text_input",
        "title": question,
        "items": [],
        "input": {
            "fieldName": step_name,
            "inputType": input_type,
            "placeholder": placeholder,
            "hint": hint,
        },
    }


def _validate_addr_field(field_name: str, value: str) -> str | None:
    """
    Validate a single address field.
    Returns an error message string on failure, None on success.
    """
    v = value.strip()

    if field_name == "fullName":
        if len(v) < 3:
            return "Name is too short — please enter your first and last name."
        if not re.fullmatch(r"[A-Za-z\s\-'\.]+", v):
            return "Name should only contain letters. Please re-enter."
        if len(v.split()) < 2:
            return "Please enter both your first and last name."

    elif field_name == "phoneNumber":
        digits = re.sub(r"[\s\-\(\)\+]", "", v)
        # Strip leading country code 1 or 1 to get the 10-digit local number
        local = digits[1:] if digits.startswith("1") and len(digits) == 11 else digits
        if not local.isdigit() or len(local) != 10 or local[0] in ("0", "1"):
            return "Please enter a valid US phone number (10 digits), e.g. (415) 555-2671."

    elif field_name == "addressLine1":
        if len(v) < 5:
            return "Address is too short. Please enter your full street address."
        if not re.search(r"\d", v):
            return "Street address should include a number, e.g. '123 Main Street'."

    elif field_name == "city":
        if len(v) < 2:
            return "City name is too short."
        if not re.fullmatch(r"[A-Za-z\s\-'\.]+", v):
            return "City name should only contain letters. Please re-enter."

    elif field_name == "state":
        if len(v) < 2:
            return "Please enter a valid state or province."
        if not re.fullmatch(r"[A-Za-z\s\-]+", v):
            return "State should only contain letters. Please re-enter."

    elif field_name == "postalCode":
        if len(v) < 3:
            return "Postal code is too short. Please re-enter."
        if not re.fullmatch(r"[A-Za-z0-9\s\-]+", v):
            return "Postal code can only contain letters, numbers, or dashes."

    elif field_name == "country":
        if len(v) < 2:
            return "Please enter a valid country name or 2-letter code."
        if not re.fullmatch(r"[A-Za-z\s\-]+", v):
            return "Country should only contain letters. Please re-enter."

    return None  # valid


async def _handle_addr_collect(
    session: dict,
    token: str,
    user_message: str,
) -> dict | None:
    """
    If session has an active address collection, store the answer and ask
    the next question.  Returns a response dict, or None when not active.
    Called BEFORE the AI loop so the AI never sees these turns.
    """
    ac = session.get("_addr_collect")
    if not ac:
        return None

    step     = ac["step"]
    data     = ac["data"]
    listing_id = session.get("listing_id")

    # Find position of current step
    try:
        idx = _ADDR_FIELD_NAMES.index(step)
    except ValueError:
        # Unknown step — abort
        session.pop("_addr_collect", None)
        save_session(token, session)
        return None

    field_name, field_type, field_question, field_placeholder, skip_keyword = _ADDR_STEPS[idx]

    # Store answer (skip if optional and user typed 'skip')
    answer = user_message.strip()
    if skip_keyword and answer.lower() == skip_keyword.lower():
        answer = ""

    # Auto-format phone number to E.164 if user forgot the + prefix
    if field_name == "phoneNumber" and answer:
        digits_only = answer.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
        if not digits_only.startswith("+"):
            if len(digits_only) == 10:
                digits_only = "+1" + digits_only
            else:
                digits_only = "+" + digits_only
        answer = digits_only

    # Validate — skip validation for optional blank answers
    if answer:
        error_msg = _validate_addr_field(field_name, answer)
        if error_msg:
            save_session(token, session)
            return _make_response(
                error_msg,
                listing_id, 4,
                _addr_text_input_ui(field_name, field_question, field_placeholder, None, field_type),
            )

    data[field_name] = answer

    # Advance to the next step
    next_idx = idx + 1

    if next_idx < len(_ADDR_STEPS):
        # More fields to collect
        next_field, next_type, next_question, next_placeholder, next_hint = _ADDR_STEPS[next_idx]
        ac["step"] = next_field
        ac["data"] = data
        session["_addr_collect"] = ac
        save_session(token, session)
        return _make_response(
            next_question,
            listing_id, 4,
            _addr_text_input_ui(next_field, next_question, next_placeholder, next_hint, next_type),
        )

    # ── All fields collected — create the address ──────────────────────────
    print(f"[addr_collect] All fields collected: {data}")

    new_address_id = None
    try:
        raw = await dispatch_seller_tool("create_user_address", {
            "fullName":     data.get("fullName", ""),
            "phoneNumber":  data.get("phoneNumber", ""),
            "addressLine1": data.get("addressLine1", ""),
            "addressLine2": data.get("addressLine2") or None,
            "city":         data.get("city", ""),
            "state":        data.get("state", ""),
            "postalCode":   data.get("postalCode", ""),
            "country":      data.get("country", ""),
            "isDefault":    False,
        }, token)
        print(f"[addr_collect] create_user_address raw response: {raw}")
        created = json.loads(raw)

        # Try every common response shape to find the address ID
        def _dig_id(d):
            if not isinstance(d, dict):
                return None
            for key in ("id", "addressId", "address_id"):
                if d.get(key):
                    return str(d[key])
            for key in ("data", "address", "result"):
                nested = d.get(key)
                found = _dig_id(nested)
                if found:
                    return found
            return None

        new_address_id = _dig_id(created)
        print(f"[addr_collect] create_user_address OK → id={new_address_id}")
    except Exception as e:
        print(f"[addr_collect] create_user_address ERROR: {e}")

    if new_address_id:
        # Save collected data before clearing state (needed for confirmation message)
        saved_data = ac.get("data", {})
        # Only clear the collection state on success
        session.pop("_addr_collect", None)
        if listing_id:
            try:
                await dispatch_seller_tool("save_address", {"listingId": listing_id, "userAddressId": new_address_id}, token)
                print(f"[addr_collect] save_address OK")
            except Exception as e:
                print(f"[addr_collect] save_address ERROR: {e}")
        # Don't mark address as collected yet — let the seller confirm by tapping it
        save_session(token, session)

        # Build the address item from the data we just collected
        addr_line = ", ".join(filter(None, [
            data.get("addressLine1"),
            data.get("addressLine2"),
            data.get("city"),
            data.get("state"),
            data.get("postalCode"),
            data.get("country"),
        ]))

        return _make_response(
            reply="Address saved! Please confirm it below.",
            listing_id=listing_id,
            step=4,
            ui={
                "type":  "address_selection",
                "title": "Select Pickup Address",
                "items": [
                    {
                        "id":           new_address_id,
                        "label":        data.get("fullName", "New Address"),
                        "subtitle":     addr_line,
                        "imageUrl":     None,
                        "value":        new_address_id,
                        "editable":     False,
                        "isDefault":    True,
                        "fullName":     data.get("fullName"),
                        "phoneNumber":  data.get("phoneNumber"),
                        "addressLine1": data.get("addressLine1"),
                        "addressLine2": data.get("addressLine2"),
                        "city":         data.get("city"),
                        "state":        data.get("state"),
                        "postalCode":   data.get("postalCode"),
                        "country":      data.get("country"),
                    },
                    {
                        "id": "add_new", "label": "Add Different Address",
                        "subtitle": "Enter another address",
                        "imageUrl": None, "value": "add_new", "editable": False,
                    },
                    {
                        "id": "skip", "label": "Skip",
                        "subtitle": "I'll add this later",
                        "imageUrl": None, "value": "skip", "editable": False,
                    },
                ],
                "input": {
                    "fieldName":   "addressSearch",
                    "inputType":   "search",
                    "placeholder": "Search your addresses...",
                    "hint":        "Type to filter by name or city",
                },
            },
        )

    # Address creation failed — keep _addr_collect so the seller can retry
    # (restart from fullName)
    session["_addr_collect"] = {"step": "fullName", "data": {}}
    save_session(token, session)
    return _make_response(
        "Sorry, something went wrong saving that address. Let's try again — what's your full name?",
        listing_id, 4,
        _addr_text_input_ui("fullName", "What's your full name?", "e.g. John Doe", None),
    )


# ---------------------------------------------------------------------------
# Agentic continue — used after widget taps to generate the next reply
# ---------------------------------------------------------------------------

async def _agentic_continue(session: dict, token: str, trigger_message: str) -> dict:
    """
    Run the agentic loop with a synthesised trigger message (e.g. after a brand tap)
    and return a full response dict.
    """
    system_prompt = build_system_prompt(session)
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(session.get("conversation_history", []))
    messages.append({"role": "user", "content": trigger_message})

    reply, tools_called, tool_results = await run_agentic_loop(messages, token, session)

    history = session.get("conversation_history", [])
    history.append({"role": "user",      "content": trigger_message})
    history.append({"role": "assistant", "content": reply})
    session["conversation_history"] = history[-20:]

    ui = await detect_ui(tools_called, tool_results, reply, session, token)
    save_session(token, session)

    import re as _re
    clean_reply = _re.sub(r"\[SUGGESTED_PRICES?:[^\]]+\]", "", reply).strip()

    return _make_response(
        reply=clean_reply,
        listing_id=session.get("listing_id"),
        step=infer_step(tools_called, session),
        ui=ui,
    )


# ---------------------------------------------------------------------------
# UI widget-tap handler
# Widget taps bypass the AI — IDs flow directly to the backend.
# ---------------------------------------------------------------------------

async def _handle_ui_selection(session: dict, token: str, ui_selection: dict):
    """
    Handle a structured widget tap from the frontend.
    Returns a response dict, or None if the type is unrecognised
    (caller falls through to normal AI handling).
    """
    sel_type   = ui_selection.get("type")
    listing_id = session.get("listing_id")
    print(f"[ui_selection] type={sel_type} | listing_id={listing_id}")

    # ── Draft action choice (continue with drafts vs start new) ─────────────
    if sel_type == "draft_action_selection":
        action = ui_selection.get("action") or ui_selection.get("value") or ui_selection.get("id")
        if action in ("continue_drafts", "continue"):
            drafts = session.get("drafts", [])
            if not drafts:
                return _make_response(
                    "I couldn't find any drafts. Let's start fresh — please upload 1 or 2 clear photos of your item.",
                    None, 1, UI_IMAGE_UPLOAD,
                )
            return _make_response(
                "Great — here are your drafts. Tap one to continue or start a new listing.",
                None, 0, build_draft_selection_ui(session),
            )
        if action in ("new_listing", "add_new_item", "new"):
            reset_session(token)
            save_session(token, get_session(token))
            return _make_response(
                "Let's start fresh! Please upload 1 or 2 clear photos of your item.",
                None, 1, UI_IMAGE_UPLOAD,
            )
        return _make_response(
            "Please choose whether to continue with drafts or add a new item.",
            listing_id, 0, UI_MESSAGE,
        )

    # ── Draft chosen ──────────────────────────────────────────────────────
    if sel_type in ("draft_selected", "draft_selection"):
        # Accept draftId OR addressId (frontend sometimes sends wrong key)
        draft_id = ui_selection.get("draftId") or ui_selection.get("addressId")
        if draft_id == "new":
            # "new" means start fresh, not resume a draft
            reset_session(token)
            save_session(token, get_session(token))
            return _make_response(
                "Let's start fresh! Please upload 1 or 2 clear photos of your item.",
                None, 1, UI_IMAGE_UPLOAD,
            )
        if not draft_id:
            return _make_response("Something went wrong — no draft ID received. Please try again.", None, 0, UI_MESSAGE)
        await dispatch_seller_tool("resume_draft", {"listingId": draft_id}, token)
        session["listing_id"] = draft_id
        save_session(token, session)
        return await _agentic_continue(
            session, token,
            f"Draft {draft_id} has been resumed. Call get_listing to check its current step, "
            "then guide the seller from where they left off.",
        )

    # ── Start new listing ─────────────────────────────────────────────────
    if sel_type == "new_listing":
        reset_session(token)
        new_sess = get_session(token)
        save_session(token, new_sess)
        return _make_response(
            "Let's start fresh! Please upload 1 or 2 clear photos of your item.",
            None, 1, UI_IMAGE_UPLOAD,
        )

    # ── Post-submit: add a brand-new item ─────────────────────────────────
    if sel_type == "add_new_item":
        reset_session(token)
        save_session(token, get_session(token))
        return _make_response(
            "Let's list your next item! Upload 1 or 2 clear photos to get started.",
            None, 0, UI_IMAGE_UPLOAD,
        )

    # ── Post-submit: go back to drafts ────────────────────────────────────
    if sel_type == "view_drafts":
        reset_session(token)
        save_session(token, get_session(token))
        return await _agentic_continue(
            get_session(token), token,
            "The seller wants to see their drafts. Call check_draft_listings now.",
        )

    # ── Brand chosen ──────────────────────────────────────────────────────
    if sel_type == "brand_selected":
        brand_id = ui_selection.get("brandId")
        if not brand_id:
            return _make_response("Something went wrong — no brand ID received. Please try again.", listing_id, 0, UI_MESSAGE)
        if listing_id:
            await dispatch_seller_tool("save_brand", {"listingId": listing_id, "brandId": brand_id}, token)
        if session.get("image_analysis") is not None:
            session["image_analysis"]["brandId"] = brand_id
        session["_show_confirmation_preview"] = True
        save_session(token, session)
        return await _agentic_continue(session, token, f"Brand ID {brand_id} has been saved. Confirm to the seller and ask about condition next.")

    # ── Category chosen ───────────────────────────────────────────────────
    if sel_type in ("category_selected", "category_selection"):
        category_id = ui_selection.get("categoryId")
        if not category_id:
            return _make_response("Something went wrong — no category ID received. Please try again.", listing_id, 0, UI_MESSAGE)

        save_ok = True
        if listing_id:
            raw = await dispatch_seller_tool("save_category", {"listingId": listing_id, "leafCategoryId": category_id}, token)
            try:
                save_ok = json.loads(raw).get("success") is True
            except (json.JSONDecodeError, TypeError):
                save_ok = False

        if not save_ok:
            # Backend rejected this category too — keep the picker up so the
            # seller can choose a different one.
            cats = session.get("category_tree")
            if not cats:
                try:
                    cats_raw = json.loads(await dispatch_seller_tool("fetch_categories", {}, token))
                    cats = cats_raw.get("data", {}).get("categories", [])
                    session["category_tree"] = cats
                except Exception:
                    cats = []
            save_session(token, session)
            return _make_response(
                "Hmm, that category isn't available in our catalog. Please pick a different one.",
                listing_id, 2,
                build_category_list_ui(cats) if cats else UI_MESSAGE,
            )

        # Success — clear the not-in-catalog state and resolve the name from
        # the cached category tree so the preview shows it.
        session.pop("_category_save_failed", None)
        ia = session.get("image_analysis")
        if ia is not None:
            ia["leafCategoryId"] = category_id
            ia.pop("_category_not_in_catalog", None)
            ia.pop("_detected_category_name", None)
            for cat in session.get("category_tree") or []:
                if cat.get("id") == category_id:
                    ia["leafCategoryName"] = cat.get("name")
                    break
                for sub in cat.get("subcategories", []):
                    if sub.get("id") == category_id:
                        ia["leafCategoryName"] = sub.get("name")
                        break
        # Pre-fetch attributes for the saved category so they're ready for the size widget.
        try:
            attrs_raw = json.loads(await dispatch_seller_tool(
                "fetch_category_attributes", {"categoryId": category_id}, token
            ))
            session["category_attributes"] = attrs_raw.get("attributes", [])
            print(f"[category_saved] pre-fetched {len(session['category_attributes'])} attribute(s)")
        except Exception as _ae:
            print(f"[category_saved] attribute pre-fetch failed (non-fatal): {_ae}")
            session["category_attributes"] = []

        session["_show_confirmation_preview"] = True
        save_session(token, session)
        return await _agentic_continue(session, token, f"Category ID {category_id} has been saved. Confirm to the seller and ask about condition next.")

    # ── Condition chosen ──────────────────────────────────────────────────
    if sel_type in ("condition_selected", "condition_selection"):
        # Accept conditionId OR addressId (frontend sometimes sends the wrong key name)
        condition_id = (
            ui_selection.get("conditionId")
            or ui_selection.get("condition_selectionId")
            or ui_selection.get("addressId")
        )
        if not condition_id:
            return _make_response("Something went wrong — no condition ID received. Please try again.", listing_id, 0, UI_MESSAGE)
        session.setdefault("collected", {})["condition_id"] = condition_id
        save_session(token, session)
        return await _agentic_continue(
            session, token,
            f"Seller selected conditionId={condition_id}. "
            f"Condition is now saved in session. "
            f"Do NOT call fetch_conditions or any fetch tool. "
            f"Just confirm the selection casually and ask if they have an optional condition note "
            f"(e.g. 'minor wear on sleeves'). Say they can skip if they have nothing to add."
        )

    # ── Attribute / size chosen ───────────────────────────────────────────
    if sel_type in ("attribute_selected", "attribute_selection"):
        option_id = (
            ui_selection.get("attributeOptionId")
            or ui_selection.get("attribute_selectionId")
            or ui_selection.get("dattribute_selectionId")
            or ui_selection.get("value")
            or ui_selection.get("id")
        )
        if not option_id:
            return _make_response("Something went wrong — no attribute value received. Please try again.", listing_id, 0, UI_MESSAGE)

        collected = session.setdefault("collected", {})

        if option_id == "skip":
            collected["attributes_skipped"] = True
            save_session(token, session)
            return await _agentic_continue(
                session, token,
                "Seller skipped the size/attribute step. Do NOT ask about size again. Ask about price next."
            )

        # Resolve attribute metadata from session cache
        cat_attrs   = session.get("category_attributes", [])
        attr        = cat_attrs[0] if cat_attrs else {}
        attribute_id        = attr.get("attributeId")
        category_attr_id    = attr.get("categoryAttributeId")

        # Resolve human-readable value label for the confirmation message
        value_label = option_id
        for v in attr.get("values", []):
            if v["id"] == option_id:
                value_label = v["value"]
                break

        # Upsert into session — replace existing entry for this attributeId
        existing = [a for a in collected.get("attributes", []) if a.get("attributeId") != attribute_id]
        existing.append({
            "attributeId":        attribute_id,
            "categoryAttributeId": category_attr_id,
            "attributeOptionId":  option_id,
        })
        collected["attributes"] = existing

        # Call save_details directly — endpoint upserts so it's safe to call again
        condition_id = collected.get("condition_id")
        save_ok = False
        if condition_id and listing_id:
            try:
                det_raw = await dispatch_seller_tool("save_details", {
                    "listingId":   listing_id,
                    "conditionId": condition_id,
                    "attributes": [
                        {"attributeId": a["attributeId"], "attributeOptionId": a["attributeOptionId"]}
                        for a in existing
                    ],
                }, token)
                det_resp = json.loads(det_raw)
                save_ok = det_resp.get("success") is True
                if not save_ok:
                    print(f"[attribute_save] save_details not accepted: {det_resp.get('message') or det_raw[:200]}")
            except Exception as _e:
                print(f"[attribute_save] ERROR calling save_details: {_e}")
        else:
            print(f"[attribute_save] condition not set yet — attribute stored, will save with condition later")

        save_session(token, session)
        attr_name = attr.get("name", "attribute")
        saved_note = "Saved successfully." if save_ok else "Stored — will be saved once condition is confirmed."
        return await _agentic_continue(
            session, token,
            f"Seller selected {attr_name}: {value_label}. {saved_note} "
            f"Do NOT call any fetch tool or ask about size again. Ask about price next."
        )

    # ── Address chosen ────────────────────────────────────────────────────
    if sel_type in ("address_selected", "address_selection"):
        address_id = ui_selection.get("addressId")
        if not address_id:
            return _make_response("Something went wrong — no address ID received. Please try again.", listing_id, 0, UI_MESSAGE)

        # "add_new" tap → start conversational address collection
        if address_id == "add_new":
            session["_addr_collect"] = {"step": "fullName", "data": {}}
            save_session(token, session)
            return _make_response(
                "Sure! Let's add a new address. What's your full name?",
                listing_id, 4,
                {
                    "type": "text_input",
                    "title": "Full Name",
                    "items": [],
                    "input": {
                        "fieldName": "fullName",
                        "inputType": "text",
                        "placeholder": "e.g. John Doe",
                        "hint": None,
                    },
                },
            )

        if address_id != "skip":
            session.setdefault("collected", {})["address_id"] = address_id
            if listing_id:
                await dispatch_seller_tool("save_address", {"listingId": listing_id, "userAddressId": address_id}, token)
        save_session(token, session)
        return await _agentic_continue(session, token, f"Address ID {address_id} has been saved. What is the next step for the seller?")

    # ── New address form submitted ────────────────────────────────────────
    if sel_type == "address_created":
        new_address_id = ui_selection.get("addressId")
        if not new_address_id:
            try:
                raw = await dispatch_seller_tool("create_user_address", {
                    "fullName":     ui_selection.get("fullName", ""),
                    "phoneNumber":  ui_selection.get("phoneNumber", ""),
                    "country":      ui_selection.get("country", ""),
                    "state":        ui_selection.get("state", ""),
                    "city":         ui_selection.get("city", ""),
                    "postalCode":   ui_selection.get("postalCode", ""),
                    "addressLine1": ui_selection.get("addressLine1", ""),
                    "addressLine2": ui_selection.get("addressLine2"),
                    "isDefault":    ui_selection.get("isDefault", False),
                }, token)
                created = json.loads(raw)
                new_address_id = (
                    (created.get("data") or {}).get("address", {}).get("id")
                    or (created.get("data") or {}).get("id")
                    or created.get("id")
                )
            except Exception as e:
                print(f"[ui_selection] create_user_address ERROR: {e}")

        if new_address_id and listing_id:
            await dispatch_seller_tool("save_address", {"listingId": listing_id, "userAddressId": new_address_id}, token)
            session["collected"]["address_id"] = new_address_id
        save_session(token, session)
        return await _agentic_continue(session, token, "A new address was created and saved to the listing. What is the next step?")

    # ── "Add New Address" button ──────────────────────────────────────────
    if sel_type == "add_new_address":
        # Start conversational address collection — bypass the AI entirely
        session["_addr_collect"] = {"step": "fullName", "data": {}}
        save_session(token, session)
        return _make_response(
            "Sure! Let's add a new address. What's your full name?",
            listing_id, 4,
            {
                "type": "text_input",
                "title": "Full Name",
                "items": [],
                "input": {
                    "fieldName": "fullName",
                    "inputType": "text",
                    "placeholder": "e.g. John Doe",
                    "hint": None,
                },
            },
        )

    # Unrecognised type — fall through to AI text handling
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def call_seller_openai(
    user_message: str,
    token: str,
    user_id: str | None = None,
    image_analysis: dict | None = None,
    images: list | None = None,
    ui_selection: dict | None = None,
    conversation_id: str | None = None,
) -> dict:
    """
    One turn of the AI-powered seller chatbot.

    Args:
        user_message:    Seller's latest text message.
        token:           Seller Bearer token — used as session key and forwarded to API calls.
        image_analysis:  Result from analyze_product_image() when photos were uploaded this turn.
        images:          Raw (bytes, mime_type) tuples stored for the upload_images tool.
        ui_selection:    Structured payload when the seller taps a UI widget chip.
        conversation_id: Optional UUID string. None on the very first turn — server
                         generates a new one and returns it. Subsequent turns echo it
                         back so messages append to the same chat.

    Returns:
        dict: { reply, listing_id, current_step, pending_confirmation, ui, conversation_id }
    """
    # ── 1. Resolve user_id (needed to scope the conversation row) ──
    session = get_session(token)
    if user_id and not session.get("user_id"):
        session["user_id"] = user_id
    resolved_user_id = session.get("user_id") or user_id
    if not resolved_user_id:
        try:
            info = await fetch_user_info(token, user_id=None)
            if info:
                resolved_user_id = info.get("user_id")
                session["user_id"]   = resolved_user_id or session.get("user_id")
                session["user_name"] = info.get("user_name") or session.get("user_name")
                save_session(token, session)
        except Exception as e:
            print(f"[history] could not resolve user_id for conversation: {e}")

    # ── 2. Resolve / create conversation_id ──
    conv_uuid = history_db.parse_conversation_id(conversation_id)
    if conv_uuid is not None and resolved_user_id:
        try:
            owns = await history_db.conversation_belongs_to_user(conv_uuid, resolved_user_id)
        except Exception as e:
            print(f"[history] ownership check failed: {e}")
            owns = False
        if not owns:
            conv_uuid = None  # treat as "new chat"

    if conv_uuid is None and resolved_user_id:
        try:
            conv_uuid = await history_db.create_conversation(resolved_user_id)
            print(f"[history] new conversation {conv_uuid} for user {resolved_user_id}")
        except Exception as e:
            print(f"[history] create_conversation failed: {e}")
            conv_uuid = None

    # ── 3. Persist the incoming user message (best-effort) ──
    if conv_uuid is not None:
        try:
            ui_meta = {"ui_selection": ui_selection} if ui_selection else None
            await history_db.append_message(
                conv_uuid, "user", user_message or "", ui_json=ui_meta,
            )
        except Exception as e:
            print(f"[history] append user message failed: {e}")

    # ── 4. Run the existing agent loop ──
    try:
        result = await _call_seller_openai_inner(
            user_message=user_message,
            token=token,
            user_id=resolved_user_id,
            image_analysis=image_analysis,
            images=images,
            ui_selection=ui_selection,
        )
    except TokenExpiredError:
        reset_session(token)
        return {
            "reply": "Your session has expired. Please log in again and restart the chat.",
            "listing_id": None,
            "current_step": 0,
            "pending_confirmation": None,
            "ui": {"type": "message", "title": None, "items": [], "input": None},
            "conversation_id": str(conv_uuid) if conv_uuid else None,
        }

    # ── 5. Persist the assistant reply + touch the conversation ──
    if conv_uuid is not None:
        try:
            await history_db.append_message(
                conv_uuid, "assistant",
                result.get("reply") or "",
                ui_json=result.get("ui"),
                tool_calls_json=result.get("tools_called"),
            )
        except Exception as e:
            print(f"[history] append assistant message failed: {e}")

        # Auto-title from image_analysis on the first successful detection
        ia = (get_session(token) or {}).get("image_analysis") or {}
        auto_title = None
        brand_name = ia.get("brandName")
        cat_name   = ia.get("leafCategoryName") or ia.get("categoryName")
        if brand_name and cat_name:
            auto_title = f"{brand_name} {cat_name}"
        elif cat_name:
            auto_title = cat_name

        try:
            await history_db.touch_conversation(
                conv_uuid,
                listing_id=result.get("listing_id"),
                title=auto_title,
            )
        except Exception as e:
            print(f"[history] touch_conversation failed: {e}")

    # ── 6. Always echo conversation_id back to the frontend ──
    result["conversation_id"] = str(conv_uuid) if conv_uuid else None
    return result


async def _call_seller_openai_inner(
    user_message: str,
    token: str,
    user_id: str | None = None,
    image_analysis: dict | None = None,
    images: list | None = None,
    ui_selection: dict | None = None,
) -> dict:
    session = get_session(token)

    # ── Fetch user profile once per session (first message only) ─────────────
    # Store user_id if provided by the frontend (more reliable than JWT decode)
    if user_id and not session.get("user_id"):
        session["user_id"] = user_id

    if not session.get("user_name"):
        user_info = await fetch_user_info(token, user_id=session.get("user_id"))
        if user_info:
            session["user_name"] = user_info.get("user_name") or ""
            session["user_id"]   = user_info.get("user_id") or session.get("user_id") or ""
            save_session(token, session)

    # Store raw image bytes so the upload_images handler can read them
    if images:
        _IMAGE_STORE[token] = images

    # ── Image upload turn: deterministic save pipeline ────────────────────
    # Python drives create_draft → upload → save_category → save_brand → save_description
    # in guaranteed order. The AI is NOT trusted to orchestrate this.
    if image_analysis:
        session["image_analysis"] = image_analysis
        if not session.get("listing_id"):
            success = await _save_image_analysis(session, token, image_analysis)
            if success:
                session["_image_just_saved"] = True   # signal detect_ui to show preview
            save_session(token, session)
            if not success:
                # Critical step failed — clear partial state and ask seller to retry
                session["listing_id"]    = None
                session["image_analysis"] = None
                save_session(token, session)
                return _make_response(
                    reply="Something went wrong uploading your photos. Please try again.",
                    listing_id=None,
                    step=0,
                    ui=UI_IMAGE_UPLOAD,
                )

    # ── Widget tap: bypass the AI entirely ────────────────────────────────
    if ui_selection:
        result = await _handle_ui_selection(session, token, ui_selection)
        if result is not None:
            return result
        # result is None only for unrecognised types → fall through to AI

    # ── Price shortcut: save the exact typed/tapped amount before the AI can rewrite it ──
    price_value = _extract_exact_price(user_message)
    if (
        price_value is not None
        and session.get("listing_id")
        and session.get("collected", {}).get("condition_id") is not None
        and session.get("collected", {}).get("price") is None
    ):
        await dispatch_seller_tool(
            "save_price",
            {"listingId": session["listing_id"], "price": price_value},
            token,
        )
        session.setdefault("collected", {})["price"] = price_value
        save_session(token, session)
        return _make_response(
            f"Saved your price exactly as {price_value}.",
            session.get("listing_id"),
            4,
            await _build_address_selection_ui({}, token),
        )

    # ── Shortcut: typed text can explicitly ask to continue drafts without a UI selection
    normalized = user_message.strip().lower()
    if not ui_selection and "continue" in normalized and "draft" in normalized:
        if not session.get("drafts"):
            try:
                raw = await dispatch_seller_tool("check_draft_listings", {}, token)
                parsed = json.loads(raw)
                session["drafts"] = (parsed.get("_summary", {}).get("drafts") or [])
                save_session(token, session)
            except Exception as exc:
                print(f"[draft_shortcut] check_draft_listings failed: {exc}")
        if session.get("drafts"):
            return _make_response(
                "You've got several drafts to choose from. Which one would you like to continue with?",
                None,
                0,
                build_draft_selection_ui(session),
            )
        return _make_response(
            "I couldn't find any drafts right now — let's start a new listing instead.",
            None,
            1,
            UI_IMAGE_UPLOAD,
        )

    # ── Conversational address collection (state machine — no AI) ─────────
    addr_result = await _handle_addr_collect(session, token, user_message)
    if addr_result is not None:
        return addr_result

    # ── Build conversation messages ───────────────────────────────────────
    system_prompt = build_system_prompt(session, image_analysis)
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(session.get("conversation_history", []))

    # Tell the AI what was detected so it can write a natural confirmation.
    # The backend saves have already happened above — AI just confirms to the seller.
    user_content = user_message
    if image_analysis and session.get("listing_id"):
        brand    = image_analysis.get("brandName") or "not detected"
        category = image_analysis.get("leafCategoryName") or image_analysis.get("categoryName") or "not detected"
        desc     = (image_analysis.get("description") or "not detected")[:120]
        if image_analysis.get("_category_not_in_catalog"):
            detected = image_analysis.get("_detected_category_name") or "this item"
            user_content = (
                f"{user_message}\n\n"
                f"[PHOTOS SAVED — listing_id={session['listing_id']}. "
                f"Saved to API: brand={brand}, description={desc!r}. "
                f"CATEGORY NOT SAVED — we detected this item is '{detected}', and that specific type "
                f"is NOT in our catalog. Tell the seller their item ('{detected}') isn't a category we "
                f"have yet, and ask them to pick the closest match. Phrase it about the SPECIFIC item "
                f"type, not a broad parent. "
                f"DO NOT call save_category. DO NOT guess or pick a subcategory yourself. "
                f"Only the seller's tap on the category list saves the category — the system handles "
                f"that. You may call fetch_categories to show the options, then wait for their choice.]"
            )
        else:
            user_content = (
                f"{user_message}\n\n"
                f"[PHOTOS SAVED — listing_id={session['listing_id']}. "
                f"Already saved to API: category={category}, brand={brand}, "
                f"description={desc!r}. "
                f"Now ask the seller to confirm these details look correct.]"
            )

    messages.append({"role": "user", "content": user_content})

    # ── Agentic tool-calling loop ─────────────────────────────────────────
    try:
        reply, tools_called, tool_results = await run_agentic_loop(messages, token, session)
    except TokenExpiredError:
        reset_session(token)
        return _make_response(
            reply="Your session has expired. Please log in again and restart the chat.",
            listing_id=None,
            step=0,
            ui=UI_MESSAGE,
        )

    # Maintain a rolling 20-message conversation history (≈ 10 turns)
    history = session.get("conversation_history", [])
    history.append({"role": "user",      "content": user_content})
    history.append({"role": "assistant", "content": reply})
    session["conversation_history"] = history[-20:]

    # ── Determine the UI widget for this reply ────────────────────────────
    ui = await detect_ui(tools_called, tool_results, reply, session, token)

    # Strip internal tags from reply before sending to frontend
    import re as _re
    clean_reply = _re.sub(r"\[SUGGESTED_PRICES?:[^\]]+\]", "", reply).strip()

    # When the category picker is being forced (detected category not in the
    # catalog), the reply text MUST match the widget — override whatever the
    # AI said so the seller isn't asked to "confirm details" next to a
    # category list.
    if session.get("_category_save_failed") and ui.get("type") == "category_selection":
        detected = (session.get("image_analysis") or {}).get("_detected_category_name")
        clean_reply = (
            f"This looks like {detected}, but we don't have that exact category in "
            f"our catalog yet — please pick the closest match from the list below."
            if detected else
            "We don't have an exact category for this item in our catalog yet — "
            "please pick the closest match from the list below."
        )

    save_session(token, session)

    print(
        f"[seller] tools={tools_called} | "
        f"listing_id={session.get('listing_id')} | "
        f"ui={ui.get('type')}"
    )

    return _make_response(
        reply=clean_reply,
        listing_id=session.get("listing_id"),
        step=infer_step(tools_called, session),
        ui=ui,
    )
