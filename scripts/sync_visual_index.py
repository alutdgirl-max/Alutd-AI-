"""
sync_visual_index.py — keep the visual-search index in step with the catalog
============================================================================

Diffs the live Listing table against chatbot_visual_index and applies only
the changes:

    NEW      (in Listing, not indexed)          → download image, embed, insert
    REMOVED  (indexed, no longer visible)       → delete row
    CHANGED  (cover image url differs)          → re-embed, update

Run offline — NOT inside the API container. It loads TensorFlow/ResNet50
(heavy) and downloads every new image, which would starve the API box of
memory. Run it on a scheduler and let the API pick up the table on restart.

    python sync_visual_index.py

Cron (nightly at 02:00):
    0 2 * * * cd /path/to/project && python sync_visual_index.py >> logs/index.log 2>&1
"""

import asyncio
import os
import sys
from datetime import datetime

import requests

# Allow running from scripts/ — put the repo root on the import path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database import close_db, get_pool, init_db
from recomendation import extract_features_from_bytes
from visual_index import delete_products, load_indexed_map, upsert_embedding

_IMAGE_DOWNLOAD_TIMEOUT = 20


async def _fetch_catalog(conn) -> dict[str, str]:
    """{product_id: cover_image_url} for every visible, published listing."""
    rows = await conn.fetch(
        """
        SELECT l.id::text AS id, li."imageUrl" AS image_url
        FROM  "Listing" l
        JOIN  "ListingImage" li
              ON li."listingId" = l.id AND li."isCover" = true
        WHERE l.status = 'published' AND l."isVisible" = true
          AND li."imageUrl" IS NOT NULL
        """
    )
    return {r["id"]: r["image_url"] for r in rows}


def _embed(image_url: str):
    """Download an image and return its ResNet50 fingerprint (blocking)."""
    resp = requests.get(image_url, timeout=_IMAGE_DOWNLOAD_TIMEOUT)
    resp.raise_for_status()
    return extract_features_from_bytes(resp.content)


async def sync() -> None:
    pool = get_pool()
    async with pool.acquire() as conn:
        catalog = await _fetch_catalog(conn)          # source of truth
        indexed = await load_indexed_map(conn)         # what we already have

    catalog_ids, indexed_ids = set(catalog), set(indexed)

    to_add     = catalog_ids - indexed_ids
    to_remove  = indexed_ids - catalog_ids
    to_refresh = {pid for pid in (catalog_ids & indexed_ids)
                  if catalog[pid] != indexed[pid]}     # cover image changed

    print(f"Catalog: {len(catalog_ids)} | Indexed: {len(indexed_ids)}")
    print(f"New: {len(to_add)} | Removed: {len(to_remove)} | Changed: {len(to_refresh)}")

    # NEW + CHANGED — embed and upsert (one connection, committed per row).
    embedded = failed = 0
    for pid in sorted(to_add | to_refresh):
        image_url = catalog[pid]
        try:
            vector = await asyncio.to_thread(_embed, image_url)
        except Exception as e:
            failed += 1
            print(f"  skip {pid}: {e}")
            continue
        async with pool.acquire() as conn:
            await upsert_embedding(conn, pid, image_url, vector)
        embedded += 1
        if embedded % 25 == 0:
            print(f"  embedded {embedded} ...")

    # REMOVED — drop rows for listings that are gone / hidden.
    if to_remove:
        async with pool.acquire() as conn:
            await delete_products(conn, sorted(to_remove))

    print(f"Done. Embedded/updated: {embedded} | Removed: {len(to_remove)} | Failed: {failed}")


async def main() -> None:
    print(f"\n{'='*60}")
    print(f"Visual index sync started {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'='*60}")
    await init_db()
    try:
        await sync()
    finally:
        await close_db()
    print("Restart (or reload) the API so it picks up the updated index.")


if __name__ == "__main__":
    asyncio.run(main())
