"""
tryon/service.py
----------------
Virtual try-on orchestration — the package's main entry point.

Pipeline per request:
  1. Generate the composite image on Vertex AI (vertex.py).
  2. Store it locally / on S3 (storage.py).
  3. Record the result in try-on history (history.py, fail-soft).
"""

import os
import uuid
from dataclasses import dataclass

from .history import save_tryon_history
from .storage import store_result_image

# Provider switch (temporary): OpenAI while Vertex billing is unavailable.
# Set TRYON_PROVIDER=vertex to switch back.
_PROVIDER = os.getenv("TRYON_PROVIDER", "openai").lower()
if _PROVIDER == "vertex":
    from .vertex import generate_tryon_image
else:
    from .openai_tryon import generate_tryon_image


@dataclass(frozen=True)
class TryOnResult:
    """Outcome of one try-on generation."""

    image_url: str
    filename: str
    is_s3: bool


async def run_virtual_tryon(
    person_image_bytes: bytes,
    garment_image_bytes: bytes,
    *,
    user_id: str,
    product_id: str,
) -> TryOnResult:
    """Generate, store, and record one try-on image.

    Raises on generation failure; storage falls back to a local URL and
    history persistence never raises.
    """
    print(f"[try-on] Starting — user={user_id} product={product_id} provider={_PROVIDER}")
    result_bytes = await generate_tryon_image(person_image_bytes, garment_image_bytes)
    print(f"[try-on] {_PROVIDER} returned result image.")

    image_id = str(uuid.uuid4())
    image_url, is_s3 = store_result_image(result_bytes, image_id)

    await save_tryon_history(image_id, user_id, product_id, image_url)

    return TryOnResult(image_url=image_url, filename=f"{image_id}_tryon.png", is_s3=is_s3)
