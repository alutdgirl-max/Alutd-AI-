"""
outfit/__init__.py
------------------
"Complete the Look" — build a full outfit around one anchor product.

Given a product (say a bag), the service pairs it with complementary
items from other categories (top, bottom, shoes...) drawn from live
inventory, personalized to the user's saved preferences, and returns a
few same-category alternatives as well.

Public API:
  from outfit import build_outfit
  result = await build_outfit(product_id, user_id)   # None if not found

Module map:
  config.py     — tunables + OpenAI client
  pairing.py    — category→group map and which groups complete a look
  repository.py — anchor / candidate / similar DB queries
  scoring.py    — rank candidates by the user's preferences
  curator.py    — GPT picks the cohesive set + writes the "why it works"
  service.py    — build_outfit (main entry point)
"""

from .service import build_combo, build_outfit

__all__ = ["build_outfit", "build_combo"]
