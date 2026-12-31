"""
index_updater.py — Nightly recommendation index updater

Run this script once to build the index for the first time,
then schedule it to run every night to pick up new products.

Usage:
    python index_updater.py

Environment variables (set in .env or system):
    API_BASE_URL   — base URL of your backend  e.g. https://api.alutd.com
    API_TOKEN      — Bearer token for authenticating with your listings API

Cron example (runs every night at midnight):
    0 0 * * * cd /path/to/project && python index_updater.py >> logs/index.log 2>&1
"""

import os
import sys
import requests
from datetime import datetime

# ── Config ─────────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")
API_TOKEN    = os.getenv("API_TOKEN", "")

# Change this to match your actual listings endpoint and response shape
LISTINGS_ENDPOINT = f"{API_BASE_URL}/api/v1/listings"


def fetch_all_products():
    """
    Fetch all products from your listings API.

    Each product in the returned list must have:
        'id'        — unique product ID
        'image_url' — publicly accessible S3/CDN image URL

    Adjust the endpoint URL and response parsing below to match your API.
    """
    if not API_BASE_URL:
        print("ERROR: API_BASE_URL environment variable is not set.")
        print("       Set it to your backend URL, e.g. https://api.alutd.com")
        sys.exit(1)

    headers = {}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"

    print(f"Fetching products from {LISTINGS_ENDPOINT} ...")
    resp = requests.get(LISTINGS_ENDPOINT, headers=headers, timeout=30)
    resp.raise_for_status()

    data = resp.json()

    # Handle both list response and paginated response shapes:
    #   [{"id": ..., "image_url": ...}, ...]          ← plain list
    #   {"data": [...], "total": 100}                 ← paginated wrapper
    if isinstance(data, list):
        products = data
    elif isinstance(data, dict) and "data" in data:
        products = data["data"]
    else:
        print(f"ERROR: Unexpected response shape: {type(data)}")
        sys.exit(1)

    print(f"Fetched {len(products)} products.")
    return products


def main():
    print(f"\n{'='*50}")
    print(f"Index updater started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}")

    products = fetch_all_products()

    from recomendation import build_index_from_api
    build_index_from_api(products)

    print(f"\nDone at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Restart your FastAPI server so it reloads the updated index.")


if __name__ == "__main__":
    main()
