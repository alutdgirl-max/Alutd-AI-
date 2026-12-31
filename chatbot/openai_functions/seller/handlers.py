"""
seller/handlers.py
------------------
Async HTTP handlers — one function per OpenAI tool.
Each handler makes the real API call using the seller's Bearer token and
returns a JSON string that is fed back to the AI as a tool result.

Handler naming convention:  handle_<tool_name>(token, args?) -> str
"""

import json
import base64
import traceback
import httpx

from .config import SELLER_API_BASE_URL, REQUEST_TIMEOUT, _IMAGE_STORE, _LISTING_STORE, _auth_headers
from ..brand_catalog import fetch_all_brands


# ===========================================================================
# User info
# ===========================================================================

def _decode_jwt_user_id(token: str) -> str | None:
    """
    Decode the JWT payload (no signature verification needed — just reading claims)
    and return the user ID from 'sub' or 'id' claim, or None if not found.
    """
    try:
        raw = token.strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        parts = raw.split(".")
        if len(parts) != 3:
            return None
        # Base64url decode with padding
        payload_b64 = parts[1]
        payload_b64 += "=" * (4 - len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
        return payload.get("sub") or payload.get("id") or payload.get("userId")
    except Exception as e:
        print(f"[jwt_decode] Failed: {e}")
        return None


async def fetch_user_info(token: str, user_id: str | None = None) -> dict:
    """
    Fetch the seller's profile from GET /api/v1/users/{id}.

    user_id priority:
      1. Explicit user_id passed by the frontend (most reliable)
      2. Decoded from the JWT 'sub' / 'id' / 'userId' claim (fallback)

    Returns { user_id, user_name, email } or empty dict on failure.
    """
    if not user_id:
        user_id = _decode_jwt_user_id(token)
    if not user_id:
        print("[fetch_user_info] Could not determine user_id — skipping profile fetch")
        return {}

    url = f"{SELLER_API_BASE_URL}/api/v1/users/{user_id}"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"[fetch_user_info] → {url}")
            resp = await client.get(url, headers=_auth_headers(token))
            data = resp.json()
            user = (data.get("data") or {}).get("user") or {}
            result = {
                "user_id":   user.get("id", user_id),
                "user_name": user.get("fullName") or user.get("name") or "",
                "email":     user.get("email", ""),
            }
            print(f"[fetch_user_info] OK → name={result['user_name']}")
            return result
    except Exception as e:
        print(f"[fetch_user_info] ERROR: {e}")
        return {}


# ===========================================================================
# Session control
# ===========================================================================

async def handle_start_new_item(token: str) -> str:
    """
    Clear all in-process stores for this token so the seller starts fresh.
    Session state (listing_id, image_analysis, collected fields) is wiped
    by _sync_session in agent.py when it sees this tool name.
    """
    _IMAGE_STORE.pop(token, None)
    _LISTING_STORE.pop(token, None)
    print(f"[start_new_item] Cleared image + listing stores for token session")
    return json.dumps({
        "success": True,
        "message": "Session cleared. Call check_draft_listings next to show drafts or start a new listing.",
    })


# ===========================================================================
# Draft management
# ===========================================================================

async def handle_check_draft_listings(token: str) -> str:
    """GET /api/v1/sellers/listings?filter[status]=draft"""
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings"
    headers = _auth_headers(token)

    print(f"\n{'='*80}")
    print(f"[check_draft_listings] → {url}")
    print(f"  Auth: {headers['Authorization'][:60]}...")
    print(f"{'='*80}")

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params={"filter[status]": "draft"}, headers=headers)

        print(f"[check_draft_listings] {resp.status_code} — {len(resp.text)} bytes")

        if resp.status_code != 200:
            return json.dumps({"success": False, "error": f"API returned {resp.status_code}", "details": resp.text})

        try:
            data = resp.json()
        except Exception:
            return json.dumps({"success": False, "error": f"Non-JSON response ({resp.status_code}): {resp.text[:200]}"})

        if not isinstance(data, dict):
            return json.dumps({"success": False, "error": f"Unexpected response format ({resp.status_code})"})

        listings = (
            data.get("data", {}).get("listings", [])
            if isinstance(data.get("data"), dict)
            else []
        )
        def _first_image(l: dict) -> str | None:
            for key in ("images", "listingImages", "media"):
                imgs = l.get(key)
                if imgs and isinstance(imgs, list):
                    url = imgs[0].get("url") or imgs[0].get("imageUrl")
                    if url:
                        return url
            return l.get("coverImageUrl") or l.get("imageUrl")

        data["_summary"] = {
            "draft_count": len(listings),
            "drafts": [
                {
                    "id": l["id"],
                    "currentStep": l.get("currentStep"),
                    "category": l.get("category"),
                    "title": l.get("title"),
                    "description": l.get("description"),
                    "imageUrl": _first_image(l),
                }
                for l in listings
            ],
        }
        print(f"[check_draft_listings] Found {len(listings)} draft(s)\n")
        return json.dumps(data)

    except Exception as e:
        print(f"[check_draft_listings] ERROR: {e}\n")
        traceback.print_exc()
        return json.dumps({"success": False, "error": str(e)})


async def handle_create_draft(token: str, args: dict) -> str:
    """POST /api/v1/sellers/listings — create a new draft."""
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[create_draft] → {url}")
            resp = await client.post(url, json={}, headers=_auth_headers(token))
            print(f"[create_draft] {resp.status_code} — {resp.text}\n")

            try:
                data = resp.json()
                listing_id = (
                    (data.get("data") or {}).get("listing", {}).get("id")
                    or (data.get("data") or {}).get("id")
                    or data.get("listingId")
                    or data.get("id")
                )
                if listing_id:
                    _LISTING_STORE[token] = str(listing_id)
                    print(f"[create_draft] Stored listingId={listing_id}\n")
            except Exception:
                pass

            return resp.text
    except Exception as e:
        print(f"[create_draft] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_resume_draft(token: str, args: dict) -> str:
    """POST /api/v1/sellers/listings with an existing listingId to resume it."""
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings"
    listing_id = args.get("listingId")
    if listing_id:
        _LISTING_STORE[token] = str(listing_id)
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[resume_draft] → {url} | listingId={listing_id}")
            resp = await client.post(url, json={"listingId": listing_id}, headers=_auth_headers(token))
            print(f"[resume_draft] {resp.status_code} — {resp.text}\n")
            return resp.text
    except Exception as e:
        print(f"[resume_draft] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_get_listing(token: str, args: dict) -> str:
    """GET /api/v1/sellers/listings/{id}"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[get_listing] → {url}")
            resp = await client.get(url, headers=_auth_headers(token))
            print(f"[get_listing] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[get_listing] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


# ===========================================================================
# Catalog lookups
# ===========================================================================

def _total_pages(pg) -> int:
    """Best-effort total page count from a pagination object of unknown shape."""
    if not isinstance(pg, dict):
        return 0
    for k in ("totalPages", "total_pages", "pageCount", "pages", "lastPage"):
        v = pg.get(k)
        if isinstance(v, int) and v > 0:
            return v
    total = pg.get("total") or pg.get("totalItems") or pg.get("totalCount") or pg.get("count")
    limit = pg.get("limit") or pg.get("perPage") or pg.get("pageSize")
    if isinstance(total, int) and isinstance(limit, int) and limit > 0:
        return (total + limit - 1) // limit
    return 0


async def handle_fetch_brands(token: str) -> str:
    """GET /api/v1/brands — returns ALL brands across every page (paginated)."""
    try:
        all_brands = await fetch_all_brands(token)
        print(f"[fetch_brands] {len(all_brands)} brands across pages\n")
        return json.dumps({
            "success": True,
            "data": {"brands": all_brands},
            "_summary": {
                "brand_count": len(all_brands),
                "brands": [{"id": b["id"], "name": b["name"]} for b in all_brands],
            },
        })

    except Exception as e:
        print(f"[fetch_brands] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_fetch_categories(token: str) -> str:
    """GET /api/v1/categories?include=subcategories — returns the full category tree."""
    url = f"{SELLER_API_BASE_URL}/api/v1/categories"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[fetch_categories] → {url}")
            resp = await client.get(url, params={"include": "subcategories"}, headers=_auth_headers(token))
            print(f"[fetch_categories] {resp.status_code}")

        try:
            data = resp.json()
        except Exception:
            return json.dumps({"success": False, "error": f"Non-JSON response ({resp.status_code})"})

        if not isinstance(data, dict):
            return json.dumps({"success": False, "error": f"Unexpected response format ({resp.status_code})"})

        categories = (
            data.get("data", {}).get("categories", [])
            if isinstance(data.get("data"), dict)
            else []
        )
        tree = [
            {
                "id": cat["id"],
                "name": cat["name"],
                "isLeaf": cat.get("isLeaf", False),
                "subcategories": [
                    {"id": s["id"], "name": s["name"], "isLeaf": s.get("isLeaf", True)}
                    for s in cat.get("subcategories", [])
                ],
            }
            for cat in categories
        ]
        print(f"[fetch_categories] {len(tree)} top-level categories\n")
        return json.dumps({"success": True, "data": {"categories": tree, "totalCount": len(tree)}})

    except Exception as e:
        print(f"[fetch_categories] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_fetch_conditions(token: str) -> str:
    """GET /api/v1/conditions — returns all available item conditions with IDs."""
    url = f"{SELLER_API_BASE_URL}/api/v1/conditions"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[fetch_conditions] → {url}")
            resp = await client.get(url, headers=_auth_headers(token))
            print(f"[fetch_conditions] {resp.status_code}")

        try:
            data = resp.json()
        except Exception:
            return json.dumps({"success": False, "error": f"Non-JSON response ({resp.status_code})"})

        conditions = (
            data.get("data", {}).get("conditions", [])
            if isinstance(data.get("data"), dict)
            else []
        )

        # Return compact list: id, name, score (sorted by score ascending)
        conditions_sorted = sorted(conditions, key=lambda c: c.get("score", 0))
        result = [
            {"id": c["id"], "name": c["name"], "score": c.get("score", 0)}
            for c in conditions_sorted
        ]
        print(f"[fetch_conditions] {len(result)} conditions\n")
        return json.dumps({"success": True, "data": {"conditions": result}})

    except Exception as e:
        print(f"[fetch_conditions] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_fetch_category_attributes(token: str, args: dict) -> str:
    """GET /api/v1/categories/{categoryId}?include=attributes"""
    category_id = args.get("categoryId", "")
    if not category_id:
        return json.dumps({"success": False, "error": "categoryId is required"})

    url = f"{SELLER_API_BASE_URL}/api/v1/categories/{category_id}"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[fetch_category_attributes] → {url}")
            resp = await client.get(url, params={"include": "attributes"}, headers=_auth_headers(token))
            print(f"[fetch_category_attributes] {resp.status_code}")

        try:
            data = resp.json()
        except Exception:
            return json.dumps({"success": False, "error": f"Non-JSON response ({resp.status_code})"})

        category = (data.get("data") or {}).get("category", {})
        attributes = category.get("attributes", [])

        # Compact shape — only what the UI and AI need
        result = [
            {
                "attributeId":        a.get("attributeId") or a.get("id"),
                "categoryAttributeId": a.get("categoryAttributeId"),
                "name":               a.get("name"),
                "code":               a.get("code"),
                "dataType":           a.get("dataType"),
                "isRequired":         a.get("isRequired", False),
                "values": [
                    {"id": v["id"], "value": v["value"]}
                    for v in a.get("values", [])
                ],
            }
            for a in attributes
        ]
        print(f"[fetch_category_attributes] {len(result)} attribute(s) for category {category_id}\n")
        return json.dumps({"success": True, "categoryId": category_id, "attributes": result})

    except Exception as e:
        print(f"[fetch_category_attributes] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


# ===========================================================================
# Listing field saves
# ===========================================================================

async def handle_save_category(token: str, args: dict) -> str:
    """PATCH /api/v1/sellers/listings/{id}/category"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/category"
    body = {"categoryId": args.get("leafCategoryId") or args.get("categoryId")}
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[save_category] → {url} | body={body}")
            resp = await client.patch(url, json=body, headers=_auth_headers(token))
            if resp.status_code >= 400:
                print(f"[save_category] {resp.status_code} FAILED — {resp.text[:300]}\n")
            else:
                print(f"[save_category] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[save_category] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_save_brand(token: str, args: dict) -> str:
    """PATCH /api/v1/sellers/listings/{id}/brand"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/brand"
    body = {"brandId": args.get("brandId")}
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[save_brand] → {url} | body={body}")
            resp = await client.patch(url, json=body, headers=_auth_headers(token))
            print(f"[save_brand] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[save_brand] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_save_details(token: str, args: dict) -> str:
    """PATCH /api/v1/sellers/listings/{id}/details"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/details"
    body: dict = {}
    if args.get("conditionId"):
        body["conditionId"] = args["conditionId"]
    if args.get("conditionNote"):
        body["conditionNote"] = args["conditionNote"]
    if args.get("affiliatedLink"):
        body["affiliatedLink"] = args["affiliatedLink"]
    # Package weight + dimensions (asked after the address step).
    for key in (
        "packageWeight", "packageWeightUnit",
        "packageLength", "packageWidth", "packageHeight", "packageDimensionUnit",
    ):
        if args.get(key) is not None:
            body[key] = args[key]
    if args.get("attributes"):
        body["attributes"] = args["attributes"]
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[save_details] → {url} | body={json.dumps(body)}")
            resp = await client.patch(url, json=body, headers=_auth_headers(token))
            print(f"[save_details] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[save_details] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_save_description(token: str, args: dict) -> str:
    """PATCH /api/v1/sellers/listings/{id}/description"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/description"
    body = {"description": args.get("description")}
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[save_description] → {url} | desc_len={len(args.get('description', ''))}")
            resp = await client.patch(url, json=body, headers=_auth_headers(token))
            print(f"[save_description] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[save_description] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_save_price(token: str, args: dict) -> str:
    """PATCH /api/v1/sellers/listings/{id}/price"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/price"
    body = {"price": args.get("price")}
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[save_price] → {url} | body={body}")
            resp = await client.patch(url, json=body, headers=_auth_headers(token))
            print(f"[save_price] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[save_price] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


# ===========================================================================
# Address management
# ===========================================================================

async def handle_fetch_user_addresses(token: str) -> str:
    """GET /api/v1/users/addresses — fetch all saved addresses for the seller."""
    url = f"{SELLER_API_BASE_URL}/api/v1/users/addresses"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[fetch_user_addresses] → {url}")
            resp = await client.get(url, headers=_auth_headers(token))
            print(f"[fetch_user_addresses] {resp.status_code}")
            print(f"[fetch_user_addresses] raw: {resp.text[:500]}\n")

        try:
            data = resp.json()
        except Exception:
            return json.dumps({"success": False, "error": f"Non-JSON response ({resp.status_code}): {resp.text[:200]}"})

        if not isinstance(data, dict):
            return json.dumps({"success": False, "error": f"Unexpected response format ({resp.status_code})"})

        # Try every common response shape to find the addresses list
        addresses = None
        for candidate in [
            (data.get("data") or {}).get("addresses"),
            (data.get("data") or {}).get("userAddresses"),
            data.get("addresses"),
            data.get("userAddresses"),
            data.get("data") if isinstance(data.get("data"), list) else None,
        ]:
            if isinstance(candidate, list):
                addresses = candidate
                break
        if addresses is None:
            addresses = []

        print(f"[fetch_user_addresses] parsed {len(addresses)} addresses\n")

        # Store full address objects in _summary so detect_ui can build complete items
        data["_summary"] = {
            "address_count": len(addresses),
            "addresses": [a for a in addresses if isinstance(a, dict)],
        }
        return json.dumps(data)

    except Exception as e:
        print(f"[fetch_user_addresses] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_save_address(token: str, args: dict) -> str:
    """PATCH /api/v1/sellers/listings/{id}/address"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/address"
    body = {"userAddressId": args.get("userAddressId")}
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[save_address] → {url} | body={body}")
            resp = await client.patch(url, json=body, headers=_auth_headers(token))
            print(f"[save_address] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[save_address] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_create_user_address(token: str, args: dict) -> str:
    """POST /api/v1/users/addresses — create a new address for the seller."""
    url = f"{SELLER_API_BASE_URL}/api/v1/users/addresses"
    body = {
        "fullName": args.get("fullName"),
        "phoneNumber": args.get("phoneNumber"),
        "country": args.get("country"),
        "state": args.get("state"),
        "city": args.get("city"),
        "postalCode": args.get("postalCode"),
        "addressLine1": args.get("addressLine1"),
        "isDefault": args.get("isDefault", False),
    }
    if args.get("addressLine2"):
        body["addressLine2"] = args["addressLine2"]
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[create_user_address] → {url} | body={json.dumps(body)}")
            resp = await client.post(url, json=body, headers=_auth_headers(token))
            print(f"[create_user_address] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[create_user_address] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


# ===========================================================================
# Images & submission
# ===========================================================================

async def handle_upload_images(token: str, args: dict) -> str:
    """POST /api/v1/sellers/listings/{id}/images — upload images for the listing."""
    listing_id = args.get("listingId") or _LISTING_STORE.get(token)
    if not listing_id:
        return json.dumps({
            "success": False,
            "error": "listingId is required but was not provided and no draft exists in session",
        })

    images = _IMAGE_STORE.get(token)
    if not images:
        return json.dumps({"success": False, "error": "No images found to upload"})

    _ext_map = {
        "image/jpeg": "jpg", "image/jpg": "jpg",
        "image/png": "png", "image/webp": "webp", "image/heic": "heic",
    }
    files = [
        ("files", (f"image_{idx + 1}.{_ext_map.get((mime or '').lower(), 'jpg')}", img_bytes, mime))
        for idx, (img_bytes, mime) in enumerate(images)
    ]
    headers = {
        "Authorization": _auth_headers(token)["Authorization"],
        "Accept": "application/json",
    }
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/images"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[upload_images] → {url} | {len(files)} file(s)")
            resp = await client.post(url, files=files, headers=headers)
            print(f"[upload_images] {resp.status_code}\n")
            if resp.status_code not in (200, 201):
                return json.dumps({
                    "success": False,
                    "error": f"Image upload failed (status {resp.status_code})",
                    "details": resp.text,
                })
            return resp.text
    except Exception as e:
        print(f"[upload_images] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})


async def handle_submit_listing(token: str, args: dict) -> str:
    """POST /api/v1/sellers/listings/{id}/submit"""
    listing_id = args.get("listingId")
    url = f"{SELLER_API_BASE_URL}/api/v1/sellers/listings/{listing_id}/submit"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            print(f"\n[submit_listing] → {url}")
            resp = await client.post(url, headers=_auth_headers(token))
            if resp.status_code >= 400:
                print(f"[submit_listing] {resp.status_code} FAILED — {resp.text[:300]}\n")
            else:
                print(f"[submit_listing] {resp.status_code}\n")
            return resp.text
    except Exception as e:
        print(f"[submit_listing] ERROR: {e}\n")
        return json.dumps({"success": False, "error": str(e)})
