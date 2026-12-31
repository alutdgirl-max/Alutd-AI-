"""
brand_catalog.py
----------------
Single source of truth for fetching the COMPLETE brand catalog.

Why this module exists
----------------------
GET /api/v1/brands returns a small default page (10 items) and its accepted
pagination parameters are not documented. Earlier fixes each hard-coded one
guess -- ?page=, then ?pageNumber=/?pageSize=, then JSON:API page[number] --
and whenever the guess was wrong the endpoint silently ignored the parameter
and returned page 1 again. The paging loop then saw zero new IDs, stopped,
and the seller was shown only the first 10 brands with no error anywhere.

So this module does not guess. It fetches page 1 with no parameters (the call
that is known to work), reads the total from the pagination block, and if more
brands exist it probes the candidate parameter styles until one actually
returns a different set of IDs. The winning style is cached for the process,
so the probe cost is paid at most once per boot.

Used by the seller chatbot's fetch_brands tool.
"""

import os

import httpx
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

SELLER_API_BASE_URL = os.getenv("SELLER_API_BASE_URL", "https://api.yourplatform.com")
REQUEST_TIMEOUT = 30

# Stop runaway paging even if the API keeps handing back fresh IDs.
_MAX_PAGES = 200

# Remembers the pagination style that worked, so we probe once per process
# rather than once per request. None = not yet resolved.
_RESOLVED_STYLE: tuple | None = None

# Candidate pagination styles, most likely first. Each builds the query params
# for a given 1-based page number and page size. A style that the API rejects
# (non-200) or ignores (same IDs as page 1) is skipped during probing.
_PAGE_STYLES: list[tuple] = [
    ("page[number]/page[size]", lambda n, s: {"page[number]": n, "page[size]": s}),
    ("pageNumber/pageSize",     lambda n, s: {"pageNumber": n, "pageSize": s}),
    ("page/limit",              lambda n, s: {"page": n, "limit": s}),
    ("page/perPage",            lambda n, s: {"page": n, "perPage": s}),
    ("page/size",               lambda n, s: {"page": n, "size": s}),
    ("page/per_page",           lambda n, s: {"page": n, "per_page": s}),
    ("pageIndex/pageSize",      lambda n, s: {"pageIndex": n, "pageSize": s}),
    ("pageNo/pageSize",         lambda n, s: {"pageNo": n, "pageSize": s}),
    # Bare page number -- for APIs whose size parameter is not whitelisted.
    ("page (no size)",          lambda n, s: {"page": n}),
    ("pageNumber (no size)",    lambda n, s: {"pageNumber": n}),
    ("page[number] (no size)",  lambda n, s: {"page[number]": n}),
    # Offset-based variants.
    ("offset/limit",            lambda n, s: {"offset": (n - 1) * s, "limit": s}),
    ("skip/take",               lambda n, s: {"skip": (n - 1) * s, "take": s}),
]


def _auth_headers(token: str) -> dict:
    """Authorization + Accept headers, tolerating a token that already has the prefix."""
    token = (token or "").strip()
    if token.startswith("Bearer "):
        token = token[7:].strip()
    return {"Authorization": f"Bearer {token}", "Accept": "application/json"}


def _extract_brands(body) -> list:
    """Pull the brand list out of the response, tolerating the known shapes."""
    if not isinstance(body, dict):
        return []
    d = body.get("data")
    if isinstance(d, dict):
        return d.get("brands") or d.get("items") or d.get("results") or []
    if isinstance(d, list):
        return d
    return body.get("brands") or []


def _pagination(body) -> dict:
    """Return the pagination block wherever it lives in the response."""
    if not isinstance(body, dict):
        return {}
    d = body.get("data")
    if isinstance(d, dict) and isinstance(d.get("pagination"), dict):
        return d["pagination"]
    return body.get("pagination") if isinstance(body.get("pagination"), dict) else {}


def _total_count(pg: dict) -> int:
    """Total number of brands the API claims to have, or 0 when it does not say."""
    for k in ("total", "totalItems", "totalCount", "totalRecords", "count"):
        v = pg.get(k)
        if isinstance(v, int) and v > 0:
            return v
    return 0


def _ids(brands: list) -> set:
    return {b.get("id") for b in brands if isinstance(b, dict) and b.get("id") is not None}


async def _probe_style(http, url: str, token: str, page1_ids: set, page_size: int):
    """
    Find a pagination style the API actually honors.

    Asks each candidate for page 2 and keeps the first one that returns brands
    page 1 did not contain. Returns (name, builder) or None when the endpoint
    ignores or rejects every candidate.
    """
    for name, builder in _PAGE_STYLES:
        try:
            resp = await http.get(url, params=builder(2, page_size), headers=_auth_headers(token))
        except Exception as e:
            print(f"[brand_catalog] probe {name!r}: request failed ({e})")
            continue

        if resp.status_code != 200:
            print(f"[brand_catalog] probe {name!r}: HTTP {resp.status_code} -- not accepted")
            continue

        try:
            brands = _extract_brands(resp.json())
        except Exception:
            continue

        if brands and (_ids(brands) - page1_ids):
            print(f"[brand_catalog] pagination style resolved -> {name!r}")
            return name, builder

        print(f"[brand_catalog] probe {name!r}: accepted but returned page 1 again -- ignored")

    return None


async def fetch_all_brands(token: str) -> list:
    """
    Return every brand in the catalog, across all pages.

    Failure behaviour deliberately mirrors the paging loop this replaced, so
    handle_fetch_brands emits byte-identical JSON:
      * page 1 returns non-200  -> raise (caller turns it into success:false)
      * page 1 is not JSON      -> return [] (success:true, empty list)
      * a later page fails      -> stop and return what was collected
    """
    global _RESOLVED_STYLE

    url = f"{SELLER_API_BASE_URL}/api/v1/brands"

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as http:
        # Page 1 with no parameters -- the request known to be accepted.
        resp = await http.get(url, headers=_auth_headers(token))
        if resp.status_code != 200:
            raise RuntimeError(f"API returned {resp.status_code}")

        try:
            body = resp.json()
        except Exception:
            return []

        all_brands = list(_extract_brands(body))
        if not all_brands:
            return []

        seen = _ids(all_brands)
        page_size = len(all_brands)
        total = _total_count(_pagination(body))

        # The whole catalog already fits in the default page.
        if total and len(all_brands) >= total:
            print(f"[brand_catalog] {len(all_brands)} brands (single page)")
            return all_brands

        style = _RESOLVED_STYLE or await _probe_style(http, url, token, seen, page_size)
        if style is None:
            print(
                f"[brand_catalog] WARNING: no pagination style worked -- "
                f"returning {len(all_brands)} of {total or 'unknown'} brands"
            )
            return all_brands
        _RESOLVED_STYLE = style
        name, builder = style

        for page in range(2, _MAX_PAGES + 1):
            if total and len(all_brands) >= total:
                break

            resp = await http.get(url, params=builder(page, page_size), headers=_auth_headers(token))
            if resp.status_code != 200:
                print(f"[brand_catalog] page {page} -> HTTP {resp.status_code}, stopping")
                break

            try:
                brands = _extract_brands(resp.json())
            except Exception:
                break

            new = [b for b in brands if b.get("id") not in seen]
            if not new:
                break

            seen.update(_ids(new))
            all_brands.extend(new)

        print(f"[brand_catalog] {len(all_brands)} brands via {name!r} (total reported: {total or 'unknown'})")
        return all_brands
