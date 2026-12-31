"""
image_analyzer.py
-----------------
Analyzes a product image using GPT-6 Luna Vision.

Flow:
  1. Fetch all brands from   GET /api/v1/brands
  2. Fetch all categories from GET /api/v1/categories?include=attributes,subcategories
  3. Send image + both lists to GPT-6 Luna
  4. AI returns matched brandId, categoryId, subcategoryId, attributes, description
  5. Return structured result with real IDs ready for the listing API

All API calls use the seller's Bearer token for authentication.
"""

import os
import json
import base64
import httpx
from openai import AsyncOpenAI
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SELLER_API_BASE_URL = os.getenv("SELLER_API_BASE_URL", "https://api.yourplatform.com")
REQUEST_TIMEOUT = 30


def _auth_headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


# ---------------------------------------------------------------------------
# API Fetchers
# ---------------------------------------------------------------------------

def _extract_brands(body) -> list:
    """Pull the brand list out of common response shapes."""
    d = body.get("data") if isinstance(body, dict) else None
    if isinstance(d, dict):
        return d.get("brands") or d.get("items") or d.get("results") or []
    if isinstance(d, list):
        return d
    return body.get("brands", []) if isinstance(body, dict) else []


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


async def fetch_brands(token: str) -> list:
    """Fetch ALL brands from GET /api/v1/brands across every page.

    The API is JSON:API-style: pagination is page[number]/page[size] (scalar
    page/limit are rejected by the whitelist). We request a large page[size]
    to grab everything at once, and still follow data.pagination.totalPages.
    """
    url = f"{SELLER_API_BASE_URL}/api/v1/brands"
    all_brands: list = []
    seen: set = set()
    total_pages = 0
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as http:
            for page in range(1, 201):  # hard safety cap
                params = {"page[number]": page, "page[size]": 100}
                resp = await http.get(url, params=params, headers=_auth_headers(token))
                if resp.status_code != 200:
                    if page == 1:
                        print(f"[image_analyzer] brands page1 {resp.status_code}: {resp.text[:200]}")
                    break
                body = resp.json()
                brands = _extract_brands(body)
                data = body.get("data") if isinstance(body, dict) else None
                pagination = data.get("pagination") if isinstance(data, dict) else None
                if page == 1:
                    total_pages = _total_pages(pagination)
                    print(f"[image_analyzer] brands pagination={pagination} total_pages={total_pages}")
                if not brands:
                    break
                new = [b for b in brands if b.get("id") not in seen]
                for b in new:
                    seen.add(b.get("id"))
                all_brands.extend(new)
                if not new:
                    break
                if total_pages and page >= total_pages:
                    break
        print(f"[image_analyzer] fetched {len(all_brands)} brands across pages")
        return all_brands
    except Exception as e:
        print(f"[image_analyzer] Failed to fetch brands: {e}")
        return []


async def fetch_categories(token: str) -> list:
    """Fetch all categories with attributes + subcategories."""
    url = f"{SELLER_API_BASE_URL}/api/v1/categories"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as http:
            resp = await http.get(
                url,
                params={"include": "attributes,subcategories"},
                headers=_auth_headers(token)
            )
            data = resp.json()
            return data.get("data", {}).get("categories", [])
    except Exception as e:
        print(f"[image_analyzer] Failed to fetch categories: {e}")
        return []


# ---------------------------------------------------------------------------
# Data Builders — compact summaries for the AI prompt
# ---------------------------------------------------------------------------

def _build_brand_summary(brands: list) -> list:
    """Strip to just id + name for the AI."""
    return [
        {"id": b["id"], "name": b["name"], "code": b.get("code", "")}
        for b in brands
    ]


def _build_category_summary(categories: list) -> list:
    """
    Build a compact category tree for the AI.
    Each entry has: id, name, isLeaf, attributes (with values), subcategories.
    """
    summary = []
    for cat in categories:
        attributes = []
        for attr in cat.get("attributes", []):
            attributes.append({
                "attributeId": attr["attributeId"],
                "categoryAttributeId": attr.get("categoryAttributeId"),
                "name": attr["name"],
                "code": attr.get("code", ""),
                "dataType": attr.get("dataType", "select"),
                "isRequired": attr.get("isRequired", False),
                "values": [
                    {"id": v["id"], "value": v["value"]}
                    for v in attr.get("values", [])
                ]
            })

        subcategories = []
        for sub in cat.get("subcategories", []):
            # Subcategories may also have attributes — include them
            sub_attrs = []
            for attr in sub.get("attributes", []):
                sub_attrs.append({
                    "attributeId": attr["attributeId"],
                    "name": attr["name"],
                    "values": [{"id": v["id"], "value": v["value"]} for v in attr.get("values", [])]
                })
            subcategories.append({
                "id": sub["id"],
                "name": sub["name"],
                "isLeaf": sub.get("isLeaf", True),
                "attributes": sub_attrs
            })

        summary.append({
            "id": cat["id"],
            "name": cat["name"],
            "isLeaf": cat.get("isLeaf", False),
            "attributes": attributes,
            "subcategories": subcategories
        })

    return summary


# ---------------------------------------------------------------------------
# Structured-output schema — prevents hallucinated IDs at the model level
# ---------------------------------------------------------------------------

def _build_response_schema(brands: list, categories: list) -> dict:
    """
    Build an OpenAI structured-output JSON Schema.
    brandId and leafCategoryId are constrained to enum arrays of valid IDs
    fetched from the platform — the model physically cannot return an ID
    that isn't in the catalog.
    """
    brand_ids = [b["id"] for b in brands if b.get("id")]

    leaf_ids: list[str] = []
    parent_ids: list[str] = []
    for cat in categories:
        if cat.get("id"):
            parent_ids.append(cat["id"])
            if cat.get("isLeaf"):
                leaf_ids.append(cat["id"])
        for sub in cat.get("subcategories", []):
            if sub.get("id"):
                leaf_ids.append(sub["id"])

    all_cat_ids = list(set(parent_ids + leaf_ids))

    def _nullable_enum(ids: list) -> dict:
        if ids:
            return {"anyOf": [{"type": "string", "enum": ids}, {"type": "null"}]}
        return {"anyOf": [{"type": "string"}, {"type": "null"}]}

    nullable_str = {"anyOf": [{"type": "string"}, {"type": "null"}]}

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "product_analysis",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "brandId", "brandName",
                    "categoryId", "categoryName",
                    "leafCategoryId", "leafCategoryName",
                    "itemType", "description",
                    "attributes", "confidence", "reasoning",
                ],
                "properties": {
                    "brandId": _nullable_enum(brand_ids),
                    "brandName": nullable_str,
                    "categoryId": _nullable_enum(all_cat_ids),
                    "categoryName": nullable_str,
                    "leafCategoryId": _nullable_enum(leaf_ids or all_cat_ids),
                    "leafCategoryName": nullable_str,
                    "itemType": {"type": "string"},
                    "description": nullable_str,
                    "attributes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "attributeId", "categoryAttributeId",
                                "attributeName", "value", "attributeOptionId",
                            ],
                            "properties": {
                                "attributeId": nullable_str,
                                "categoryAttributeId": nullable_str,
                                "attributeName": nullable_str,
                                "value": nullable_str,
                                "attributeOptionId": nullable_str,
                            },
                        },
                    },
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reasoning": nullable_str,
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# AI Vision Prompt
# ---------------------------------------------------------------------------

def _build_vision_prompt(brand_summary: list, category_summary: list) -> str:
    return f"""
You are a fashion product identifier. Analyze the image(s) and fill in the fields below.

BRANDS: {json.dumps(brand_summary, indent=2)}

CATEGORIES: {json.dumps(category_summary, indent=2)}

RULES:
- brandId / leafCategoryId / categoryId: use ONLY IDs from the lists above; null if not found
- If you cannot confidently identify brand → brandId: null, brandName: null
- If you cannot confidently identify category → categoryId: null, leafCategoryId: null, categoryName: null, leafCategoryName: null
- "itemType" is the plain-English name of the item as a shopper would say it
  (e.g. "Sneakers", "Sport Shoes", "Crossbody Bag", "Denim Jacket"). ALWAYS
  provide it even when you cannot map the item to a category above — it is what
  the seller is told when no catalog category matches. Be specific (prefer
  "Sneakers" over "Shoes", "Tote Bag" over "Bag").
- If you cannot write a meaningful description → description: null
- If category has subcategories, leafCategoryId must be a subcategory ID (isLeaf=true)
- Only include attributes you can clearly see in the image
"""


# ---------------------------------------------------------------------------
# Main Analyzer Function
# ---------------------------------------------------------------------------

async def analyze_product_image(
    images: list[tuple[bytes, str]],
    token: str
) -> dict:
    """
    Analyze 1 or 2 product images and return matched brand, category, attributes, and description.

    Args:
        images: List of (image_bytes, mime_type) tuples. Min 1, max 2.
        token:  Seller's Bearer token for API authentication.

    Returns:
        A dict with: brandId, brandName, categoryId, categoryName,
                     leafCategoryId, leafCategoryName, description,
                     attributes, confidence, reasoning,
                     auto_detected, missing_fields, requires_confirmation.
    """
    if not images or len(images) > 2:
        return {"error": "Please provide between 1 and 2 images for analysis."}

    # Step 1 & 2: Fetch brands and categories in parallel
    import asyncio
    brands, categories = await asyncio.gather(
        fetch_brands(token),
        fetch_categories(token)
    )

    brand_summary = _build_brand_summary(brands)
    category_summary = _build_category_summary(categories)

    print(f"[image_analyzer] {len(brand_summary)} brands sent to brand-identify: "
          f"{[b['name'] for b in brand_summary]}")

    # Step 3: Build schema (locks valid IDs as enum values) + vision prompt
    response_schema = _build_response_schema(brands, categories)
    vision_prompt = _build_vision_prompt(brand_summary, category_summary)

    content_blocks = []
    for idx, (img_bytes, mime_type) in enumerate(images, start=1):
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        label = "Front view" if idx == 1 else "Back / detail view"
        content_blocks.append({
            "type": "text",
            "text": f"Image {idx} ({label}):"
        })
        content_blocks.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{img_b64}",
                "detail": "high"
            }
        })

    content_blocks.append({
        "type": "text",
        "text": vision_prompt
    })

    # Step 4: Send to GPT-6 Luna Vision with structured outputs
    # temperature=0 removes sampling variance; structured output + ID enums
    # make hallucinated IDs structurally impossible.
    _analyze_model = os.getenv("ANALYZE_IMAGE_MODEL", "gpt-6-luna")
    response = await client.chat.completions.create(
        model=_analyze_model,
        messages=[
            {
                "role": "user",
                "content": content_blocks
            }
        ],
        response_format=response_schema,
        temperature=0,
        max_completion_tokens=1200,
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
    )

    raw = response.choices[0].message.content.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "error": "AI returned invalid JSON",
            "raw": raw
        }

    # Step 5: Compute which fields AI filled and which the user must provide manually
    auto_detected = []
    missing_fields = []

    # Brand
    if result.get("brandId"):
        auto_detected.append({
            "field": "brand",
            "label": "Brand",
            "value": result.get("brandName"),
            "id": result.get("brandId")
        })
    else:
        missing_fields.append({
            "field": "brand",
            "label": "Brand",
            "reason": "Brand not recognized in image or not in the platform's brand list.",
            "inputType": "text",
            "required": True
        })

    # Category
    if result.get("leafCategoryId"):
        auto_detected.append({
            "field": "category",
            "label": "Category",
            "value": result.get("leafCategoryName"),
            "id": result.get("leafCategoryId")
        })
    else:
        missing_fields.append({
            "field": "category",
            "label": "Category",
            "reason": "Could not confidently determine category from the image.",
            "inputType": "select",
            "required": True
        })

    # Description
    if result.get("description"):
        auto_detected.append({
            "field": "description",
            "label": "Description",
            "value": result.get("description"),
            "id": None
        })
    else:
        missing_fields.append({
            "field": "description",
            "label": "Description",
            "reason": "Could not generate a description from the image.",
            "inputType": "textarea",
            "required": True
        })

    # Attributes detected by AI
    detected_attrs = result.get("attributes", [])
    if detected_attrs:
        for attr in detected_attrs:
            auto_detected.append({
                "field": f"attribute_{attr.get('attributeId', '')}",
                "label": attr.get("attributeName", "Attribute"),
                "value": attr.get("value"),
                "id": attr.get("attributeOptionId")
            })

    # Fields AI can NEVER determine from an image — always ask user
    missing_fields.append({
        "field": "size",
        "label": "Size",
        "reason": "Size tag not visible in the image.",
        "inputType": "select",
        "required": False
    })
    missing_fields.append({
        "field": "condition",
        "label": "Condition",
        "reason": "Item condition (e.g. Like New, Good) must be assessed by the seller.",
        "inputType": "select",
        "options": ["New with tags", "Like New", "Good", "Fair"],
        "required": False
    })
    missing_fields.append({
        "field": "conditionNote",
        "label": "Condition Note",
        "reason": "Optional note about wear or defects — seller knows best.",
        "inputType": "textarea",
        "required": False
    })
    missing_fields.append({
        "field": "price",
        "label": "Price",
        "reason": "Price must be set by the seller.",
        "inputType": "number",
        "required": True
    })
    missing_fields.append({
        "field": "address",
        "label": "Pickup / Shipping Address",
        "reason": "Address is personal to the seller and cannot be detected from an image.",
        "inputType": "select",
        "required": False
    })

    result["auto_detected"] = auto_detected
    result["missing_fields"] = missing_fields
    result["requires_confirmation"] = True
    result["confirmation_message"] = (
        "Please review the details above. "
        "Fill in the missing fields, then confirm to save your listing."
    )

    # Step 6: Internal meta (not part of the user-facing response)
    result["_meta"] = {
        "totalBrandsFetched": len(brands),
        "totalCategoriesFetched": len(categories),
        "usage": {
            "model": _analyze_model,
            "promptTokens": response.usage.prompt_tokens,
            "completionTokens": response.usage.completion_tokens,
            "totalTokens": response.usage.total_tokens
        }
    }

    return result
